/* Copyright 2026 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#include "xla/backends/gpu/transforms/mori_fused_fsdp.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/backends/gpu/transforms/double_buffer_loop_unrolling.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/hlo/transforms/simplifiers/hlo_dce.h"
#include "xla/hlo/transforms/simplifiers/tuple_simplifier.h"
#include "xla/hlo/transforms/while_loop_trip_count_annotator.h"
#include "xla/service/hlo_cse.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

namespace m = ::xla::match;
using ::testing::Contains;
using ::testing::HasSubstr;
using ::testing::Not;

class MoriFusedFsdpTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> Run(
      absl::string_view hlo, bool expect_change, bool rotate_forward = true) {
    HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/1,
                                                    /*num_partitions=*/8);
    config.set_use_spmd_partitioning(true);
    ABSL_ASSIGN_OR_RETURN(auto module,
                          ParseAndReturnVerifiedModule(hlo, config));
    MoriFusedFsdp::Options options{/*workspace_bytes=*/int64_t{1} << 30,
                                   /*max_slots=*/16, rotate_forward};
    ABSL_ASSIGN_OR_RETURN(bool changed,
                          RunHloPass(MoriFusedFsdp(options), module.get()));
    EXPECT_EQ(changed, expect_change);
    return module;
  }
};

// The computation's mori_fused_op calls of `op`, in post order.
std::vector<HloInstruction*> FusedOps(const HloComputation* comp,
                                      absl::string_view op) {
  std::vector<HloInstruction*> out;
  for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
    if (instr->opcode() == HloOpcode::kCustomCall &&
        instr->custom_call_target() == "mori_fused_op" &&
        absl::StrContains(instr->raw_backend_config_string(),
                          absl::StrCat("op = \"", op, "\""))) {
      out.push_back(instr);
    }
  }
  return out;
}

int64_t Count(const HloModule& module, HloOpcode opcode) {
  int64_t count = 0;
  for (const HloComputation* comp : module.computations()) {
    for (const HloInstruction* instr : comp->instructions()) {
      count += instr->opcode() == opcode;
    }
  }
  return count;
}

TEST_F(MoriFusedFsdpTest, ForwardAndDataGradient) {
  constexpr absl::string_view kHlo = R"(
HloModule gathered

ENTRY %main {
  %x = bf16[2048,1024] parameter(0)
  %dy = bf16[2048,1024] parameter(1)
  %w_shard = bf16[128,1024] parameter(2)
  %v_shard = bf16[128,1024] parameter(3)
  %w = bf16[1024,1024] all-gather(%w_shard), channel_id=1,
    replica_groups=[1,8]<=[8], dimensions={0}, use_global_device_ids=true
  %y = bf16[2048,1024] dot(%x, %w), lhs_contracting_dims={1},
    rhs_contracting_dims={0}
  %v = bf16[1024,1024] all-gather(%v_shard), channel_id=2,
    replica_groups=[1,8]<=[8], dimensions={0}, use_global_device_ids=true
  %dx = bf16[2048,1024] dot(%dy, %v), lhs_contracting_dims={1},
    rhs_contracting_dims={1}
  ROOT %out = (bf16[2048,1024], bf16[2048,1024]) tuple(%y, %dx)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, Run(kHlo, /*expect_change=*/true));
  EXPECT_EQ(Count(*module, HloOpcode::kAllGather), 0);
  const HloComputation* entry = module->entry_computation();
  std::vector<HloInstruction*> starts = FusedOps(entry, "gather_start");
  std::vector<HloInstruction*> forward = FusedOps(entry, "matmul_gathered");
  std::vector<HloInstruction*> dgrad = FusedOps(entry, "matmul_gathered_t");
  ASSERT_EQ(starts.size(), 2);
  ASSERT_EQ(forward.size(), 1);
  ASSERT_EQ(dgrad.size(), 1);
  EXPECT_THAT(forward[0], GmockMatch(m::CustomCall(
                              m::CustomCall(m::Parameter(2)).Is(starts[0]),
                              m::Reshape(m::Parameter(0)))));
  EXPECT_THAT(dgrad[0], GmockMatch(m::CustomCall(
                            m::CustomCall(m::Parameter(3)).Is(starts[1]),
                            m::Reshape(m::Parameter(1)))));
  // A region per site, back to back from the start of MORI's data area, and
  // the workspace for MORI to set up.
  EXPECT_THAT(forward[0]->raw_backend_config_string(),
              HasSubstr("slot = 0 : i64, data_offset = 0 : i64, workspace = "
                        "1073741824 : i64"));
  EXPECT_THAT(dgrad[0]->raw_backend_config_string(),
              HasSubstr(absl::StrCat("slot = 1 : i64, data_offset = ",
                                     1024 * 1024 * 2, " : i64")));
  // Both starts before the first consumer, in the consumers' order.
  EXPECT_THAT(starts[1]->control_predecessors(), Contains(starts[0]));
  EXPECT_THAT(forward[0]->control_predecessors(), Contains(starts[1]));
}

constexpr absl::string_view kWeightGradient = R"(
HloModule weight_gradient

%sum {
  %a = bf16[] parameter(0)
  %b = bf16[] parameter(1)
  ROOT %add = bf16[] add(%a, %b)
}

ENTRY %main {
  %h = bf16[2,1024,1024] parameter(0)
  %dy = bf16[2,1024,$N] parameter(1)
  %dw = bf16[1024,$N] dot(%h, %dy), lhs_contracting_dims={0,1},
    rhs_contracting_dims={0,1}
  %sum_dw = bf16[1024,$N] all-reduce(%dw), channel_id=1,
    replica_groups=[1,8]<=[8], use_global_device_ids=true, to_apply=%sum
  %table = s32[8] constant({0,1,2,3,4,5,6,7})
  %pid = u32[] partition-id()
  %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
  %rank = s32[] reshape(%id)
  %rows = s32[] constant(128)
  %offset = s32[] multiply(%rank, %rows)
  %zero = s32[] constant(0)
  ROOT %band = bf16[128,$N] dynamic-slice(%sum_dw, %offset, %zero),
    dynamic_slice_sizes={128,$N}
}
)";

TEST_F(MoriFusedFsdpTest, WeightGradient) {
  ASSERT_OK_AND_ASSIGN(
      auto module,
      Run(absl::StrReplaceAll(kWeightGradient, {{"$N", "512"}}), true));
  EXPECT_EQ(Count(*module, HloOpcode::kAllReduce), 0);
  const HloInstruction* done = module->entry_computation()->root_instruction();
  EXPECT_THAT(done,
              GmockMatch(m::CustomCall(m::CustomCall(
                  m::Reshape(m::Parameter(0)), m::Reshape(m::Parameter(1))))));
  EXPECT_THAT(done->raw_backend_config_string(), HasSubstr("op = \"rs_done\""));
  const HloInstruction* start = done->operand(0);
  EXPECT_THAT(start->raw_backend_config_string(),
              HasSubstr("op = \"rs_start\", k = 2048 : i64, walk = 0 : i64"));
  // The GEMM's output, then a band from every rank.
  EXPECT_THAT(
      start->raw_backend_config_string(),
      HasSubstr(absl::StrCat("region_bytes = ", 2 * 1024 * 512 * 2, " : i64")));
  EXPECT_TRUE(ShapeUtil::Equal(start->operand(0)->shape(),
                               ShapeUtil::MakeShape(BF16, {2048, 1024})));
}

TEST_F(MoriFusedFsdpTest, WeightGradientOutsideSupport) {
  // N = 200: not a multiple of 128.
  ASSERT_OK_AND_ASSIGN(
      auto module,
      Run(absl::StrReplaceAll(kWeightGradient, {{"$N", "200"}}), false));
  EXPECT_EQ(Count(*module, HloOpcode::kAllReduce), 1);
}

TEST_F(MoriFusedFsdpTest, WeightGradientAroundDataGradient) {
  constexpr absl::string_view kHlo = R"(
HloModule linear_backward

%sum {
  %a = bf16[] parameter(0)
  %b = bf16[] parameter(1)
  ROOT %add = bf16[] add(%a, %b)
}

ENTRY %main {
  %h = bf16[2048,1024] parameter(0)
  %dy = bf16[2048,1024] parameter(1)
  %w_shard = bf16[128,1024] parameter(2)
  %w = bf16[1024,1024] all-gather(%w_shard), channel_id=1,
    replica_groups=[1,8]<=[8], dimensions={0}, use_global_device_ids=true
  %dh = bf16[2048,1024] dot(%dy, %w), lhs_contracting_dims={1},
    rhs_contracting_dims={1}
  %dw = bf16[1024,1024] dot(%h, %dy), lhs_contracting_dims={0},
    rhs_contracting_dims={0}
  %sum_dw = bf16[1024,1024] all-reduce(%dw), channel_id=2,
    replica_groups=[1,8]<=[8], use_global_device_ids=true, to_apply=%sum
  %table = s32[8] constant({0,1,2,3,4,5,6,7})
  %pid = u32[] partition-id()
  %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
  %rank = s32[] reshape(%id)
  %rows = s32[] constant(128)
  %offset = s32[] multiply(%rank, %rows)
  %zero = s32[] constant(0)
  %band = bf16[128,1024] dynamic-slice(%sum_dw, %offset, %zero),
    dynamic_slice_sizes={128,1024}
  ROOT %out = (bf16[2048,1024], bf16[128,1024]) tuple(%dh, %band)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, Run(kHlo, true));
  const HloComputation* entry = module->entry_computation();
  std::vector<HloInstruction*> dgrad = FusedOps(entry, "matmul_gathered_t");
  std::vector<HloInstruction*> start = FusedOps(entry, "rs_start");
  std::vector<HloInstruction*> done = FusedOps(entry, "rs_done");
  ASSERT_EQ(dgrad.size(), 1);
  ASSERT_EQ(start.size(), 1);
  ASSERT_EQ(done.size(), 1);
  // The bands move while the data gradient runs.
  EXPECT_THAT(dgrad[0]->control_predecessors(), Contains(start[0]));
  EXPECT_THAT(done[0]->control_predecessors(), Contains(dgrad[0]));
}

TEST_F(MoriFusedFsdpTest, WeightGradientBesideAnUnfusedDataGradient) {
  // The data gradient stays on XLA (its weight is not gathered): the weight
  // gradient is rewritten, and XLA's dot gets no control edges.
  constexpr absl::string_view kHlo = R"(
HloModule linear_backward

%sum {
  %a = bf16[] parameter(0)
  %b = bf16[] parameter(1)
  ROOT %add = bf16[] add(%a, %b)
}

ENTRY %main {
  %h = bf16[2048,1024] parameter(0)
  %dy = bf16[2048,1024] parameter(1)
  %w = bf16[1024,1024] parameter(2)
  %dh = bf16[2048,1024] dot(%dy, %w), lhs_contracting_dims={1},
    rhs_contracting_dims={1}
  %dw = bf16[1024,1024] dot(%h, %dy), lhs_contracting_dims={0},
    rhs_contracting_dims={0}
  %sum_dw = bf16[1024,1024] all-reduce(%dw), channel_id=1,
    replica_groups=[1,8]<=[8], use_global_device_ids=true, to_apply=%sum
  %table = s32[8] constant({0,1,2,3,4,5,6,7})
  %pid = u32[] partition-id()
  %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
  %rank = s32[] reshape(%id)
  %rows = s32[] constant(128)
  %offset = s32[] multiply(%rank, %rows)
  %zero = s32[] constant(0)
  %band = bf16[128,1024] dynamic-slice(%sum_dw, %offset, %zero),
    dynamic_slice_sizes={128,1024}
  ROOT %out = (bf16[2048,1024], bf16[128,1024]) tuple(%dh, %band)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, Run(kHlo, true));
  const HloComputation* entry = module->entry_computation();
  ASSERT_EQ(FusedOps(entry, "rs_start").size(), 1);
  ASSERT_EQ(FusedOps(entry, "rs_done").size(), 1);
  for (const HloInstruction* instr : entry->instructions()) {
    if (instr->opcode() == HloOpcode::kDot) {
      EXPECT_TRUE(instr->control_predecessors().empty());
      EXPECT_TRUE(instr->control_successors().empty());
    }
  }
}

constexpr absl::string_view kLoop = R"(
HloModule loop

%cond {
  %p = (s32[], bf16[$M,1024], bf16[4,128,1024], bf16[4,128,1024]) parameter(0)
  %i = s32[] get-tuple-element(%p), index=0
  %n = s32[] constant(4)
  ROOT %lt = pred[] compare(%i, %n), direction=LT
}

%body {
  %p = (s32[], bf16[$M,1024], bf16[4,128,1024], bf16[4,128,1024]) parameter(0)
  %i = s32[] get-tuple-element(%p), index=0
  %x = bf16[$M,1024] get-tuple-element(%p), index=1
  %wa = bf16[4,128,1024] get-tuple-element(%p), index=2
  %wb = bf16[4,128,1024] get-tuple-element(%p), index=3
  %zero = s32[] constant(0)
  %a_slice = bf16[1,128,1024] dynamic-slice(%wa, %i, %zero, %zero),
    dynamic_slice_sizes={1,128,1024}
  %a_shard = bf16[128,1024] reshape(%a_slice)
  %a = bf16[1024,1024] all-gather(%a_shard), channel_id=1,
    replica_groups=[1,8]<=[8], dimensions={0}, use_global_device_ids=true
  %y = bf16[$M,1024] dot(%x, %a), lhs_contracting_dims={1},
    rhs_contracting_dims={$C}
  %b_slice = bf16[1,128,1024] dynamic-slice(%wb, %i, %zero, %zero),
    dynamic_slice_sizes={1,128,1024}
  %b_shard = bf16[128,1024] reshape(%b_slice)
  %b = bf16[1024,1024] all-gather(%b_shard), channel_id=2,
    replica_groups=[1,8]<=[8], dimensions={0}, use_global_device_ids=true
  %z = bf16[$M,1024] dot(%y, %b), lhs_contracting_dims={1},
    rhs_contracting_dims={$C}
  %one = s32[] constant(1)
  %next = s32[] add(%i, %one)
  ROOT %out = (s32[], bf16[$M,1024], bf16[4,128,1024], bf16[4,128,1024])
    tuple(%next, %z, %wa, %wb)
}

ENTRY %main {
  %x = bf16[$M,1024] parameter(0)
  %wa = bf16[4,128,1024] parameter(1)
  %wb = bf16[4,128,1024] parameter(2)
  %zero = s32[] constant(0)
  %init = (s32[], bf16[$M,1024], bf16[4,128,1024], bf16[4,128,1024])
    tuple(%zero, %x, %wa, %wb)
  %loop = (s32[], bf16[$M,1024], bf16[4,128,1024], bf16[4,128,1024])
    while(%init), condition=%cond, body=%body
  ROOT %z = bf16[$M,1024] get-tuple-element(%loop), index=1
}
)";

// The loop of a forward (C = 0) or data gradient (C = 1) over M rows.
std::string LoopHlo(int64_t m, int contracting) {
  return absl::StrReplaceAll(
      kLoop, {{"$M", absl::StrCat(m)}, {"$C", absl::StrCat(contracting)}});
}

// The entry computation's loop.
const HloInstruction* Loop(const HloModule& module) {
  for (const HloInstruction* instr :
       module.entry_computation()->instructions()) {
    if (instr->opcode() == HloOpcode::kWhile) return instr;
  }
  return nullptr;
}

TEST_F(MoriFusedFsdpTest, RotatesLoop) {
  ASSERT_OK_AND_ASSIGN(auto module, Run(LoopHlo(2048, 0), true));
  const HloInstruction* loop = Loop(*module);
  ASSERT_NE(loop, nullptr);
  // A token per site joins the loop state, from a start before the loop on
  // the first iteration's shard.
  ASSERT_EQ(loop->shape().tuple_shapes().size(), 6);
  for (int s = 0; s < 2; ++s) {
    const HloInstruction* first = loop->operand(0)->operand(4 + s);
    EXPECT_THAT(first->raw_backend_config_string(),
                HasSubstr("op = \"gather_start\""));
    EXPECT_THAT(first->raw_backend_config_string(), Not(HasSubstr("when")));
    EXPECT_THAT(first, GmockMatch(m::CustomCall(m::Reshape(m::DynamicSlice(
                           m::Parameter(1 + s), m::ConstantScalar(0),
                           m::ConstantScalar(0), m::ConstantScalar(0))))));
  }
  const HloComputation* body = loop->while_body();
  const HloInstruction* param = body->parameter_instruction(0);
  std::vector<HloInstruction*> starts = FusedOps(body, "gather_start");
  std::vector<HloInstruction*> gemms = FusedOps(body, "matmul_gathered");
  ASSERT_EQ(starts.size(), 2);
  ASSERT_EQ(gemms.size(), 2);
  for (int s = 0; s < 2; ++s) {
    // Each consumer takes its token from the loop state, and its site's start
    // gathers the next iteration's shard, skipped after the last.
    EXPECT_THAT(gemms[s]->operand(0),
                GmockMatch(m::GetTupleElement(m::Op().Is(param), 4 + s)));
    EXPECT_THAT(starts[s]->raw_backend_config_string(),
                HasSubstr("when = 1 : i64"));
    EXPECT_THAT(starts[s],
                GmockMatch(m::CustomCall(
                    m::Reshape(m::DynamicSlice(
                        m::GetTupleElement(m::Op().Is(param), 2 + s),
                        m::Add(m::GetTupleElement(m::Op().Is(param), 0),
                               m::ConstantScalar(1)),
                        m::Op(), m::Op())),
                    m::Reshape(m::Convert(m::Compare())))));
    EXPECT_EQ(body->root_instruction()->operand(4 + s), starts[s]);
    // Once its consumer has read the region.
    EXPECT_THAT(starts[s]->control_predecessors(), Contains(gemms[s]));
  }
  // And before the next site's consumer.
  EXPECT_THAT(gemms[1]->control_predecessors(), Contains(starts[0]));
}

TEST_F(MoriFusedFsdpTest, LoopNotRotated) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       Run(LoopHlo(2048, 0), true, /*rotate_forward=*/false));
  const HloInstruction* loop = Loop(*module);
  ASSERT_NE(loop, nullptr);
  EXPECT_EQ(loop->shape().tuple_shapes().size(), 4);
  std::vector<HloInstruction*> starts =
      FusedOps(loop->while_body(), "gather_start");
  ASSERT_EQ(starts.size(), 2);
  for (const HloInstruction* start : starts) {
    EXPECT_EQ(start->operand_count(), 1);
  }
}

// Whether every two of the computation's mori_fused_op calls on one control
// slot are ordered, one reaching the other: no two uses of a region overlap.
bool RegionsInOrder(const HloComputation* comp) {
  std::unique_ptr<HloReachabilityMap> reach = HloReachabilityMap::Build(comp);
  absl::flat_hash_map<std::string, std::vector<const HloInstruction*>> slots;
  for (const HloInstruction* instr : comp->instructions()) {
    if (instr->opcode() != HloOpcode::kCustomCall ||
        instr->custom_call_target() != "mori_fused_op") {
      continue;
    }
    const std::string& config = instr->raw_backend_config_string();
    size_t at = config.find("slot = ");
    slots[config.substr(at, config.find(' ', at + 7) - at)].push_back(instr);
  }
  for (const auto& [slot, calls] : slots) {
    for (size_t a = 0; a < calls.size(); ++a) {
      for (size_t b = a + 1; b < calls.size(); ++b) {
        if (!reach->IsReachable(calls[a], calls[b]) &&
            !reach->IsReachable(calls[b], calls[a])) {
          return false;
        }
      }
    }
  }
  return true;
}

TEST_F(MoriFusedFsdpTest, UnrolledLoopKeepsEachRegionInOrder) {
  // Double buffering after the pass puts two copies of every site in a loop
  // body. The second copy's calls are still ordered after the first's on the
  // same region, whether the loop rotates or not: the unroller orders the
  // second copy's readers of the loop state after the first copy's results.
  for (bool rotate : {true, false}) {
    ASSERT_OK_AND_ASSIGN(
        auto module, Run(LoopHlo(2048, 0), true, /*rotate_forward=*/rotate));
    // As the pipeline simplifies before it: the rotated loop reads the
    // induction variable through the re-narrowed state and its own copy.
    ASSERT_OK(RunHloPass(TupleSimplifier(), module.get()).status());
    ASSERT_OK(RunHloPass(HloCSE(/*is_layout_sensitive=*/false), module.get())
                  .status());
    ASSERT_OK(RunHloPass(WhileLoopTripCountAnnotator(), module.get()).status());
    ASSERT_OK_AND_ASSIGN(bool unrolled,
                         RunHloPass(DoubleBufferLoopUnrolling(), module.get()));
    EXPECT_TRUE(unrolled);
    ASSERT_OK(RunHloPass(TupleSimplifier(), module.get()).status());
    ASSERT_OK(RunHloPass(HloDCE(), module.get()).status());
    const HloInstruction* loop = Loop(*module);
    ASSERT_NE(loop, nullptr);
    HloComputation* body = loop->while_body();
    EXPECT_EQ(FusedOps(body, "matmul_gathered").size(), 4) << rotate;
    EXPECT_TRUE(RegionsInOrder(body)) << rotate;
    if (!rotate) {
      // The order rests on control edges: without them the second copy's
      // starts could overtake the first copy's consumers.
      for (HloInstruction* instr : body->instructions()) {
        ASSERT_OK(instr->DropAllControlDeps());
      }
      EXPECT_FALSE(RegionsInOrder(body));
    }
  }
}

// A MORI GEMM of M tokens beside three of XLA's collectives: a small one, a
// large one, and a small one the GEMM reads.
std::string CollectivesHlo(int64_t m) {
  return absl::StrReplaceAll(R"(
HloModule collectives

ENTRY %main {
  %x = bf16[$M,1024] parameter(0)
  %t = s32[1] parameter(1)
  %g_shard = bf16[128] parameter(2)
  %h_shard = bf16[131072,8] parameter(3)
  %k_shard = bf16[128] parameter(4)
  %gs = (bf16[128], bf16[1024]) all-gather-start(%g_shard), channel_id=1,
    replica_groups=[1,8]<=[8], dimensions={0}, use_global_device_ids=true
  %gd = bf16[1024] all-gather-done(%gs)
  %hs = (bf16[131072,8], bf16[1048576,8]) all-gather-start(%h_shard),
    channel_id=2, replica_groups=[1,8]<=[8], dimensions={0},
    use_global_device_ids=true
  %hd = bf16[1048576,8] all-gather-done(%hs)
  %ks = (bf16[128], bf16[1024]) all-gather-start(%k_shard), channel_id=3,
    replica_groups=[1,8]<=[8], dimensions={0}, use_global_device_ids=true
  %kd = bf16[1024] all-gather-done(%ks)
  %kb = bf16[$M,1024] broadcast(%kd), dimensions={1}
  %xk = bf16[$M,1024] add(%x, %kb)
  %y = bf16[$M,1024] custom-call(%t, %xk), custom_call_target="mori_fused_op",
    api_version=API_VERSION_TYPED_FFI,
    backend_config="{op = \"matmul_gathered\", m = $M : i64, n = 1024 : i64, k = 1024 : i64}"
  ROOT %out = (bf16[$M,1024], bf16[1024], bf16[1048576,8]) tuple(%y, %gd, %hd)
}
)",
                             {{"$M", absl::StrCat(m)}});
}

TEST_F(MoriFusedFsdpTest, SmallCollectivesStartAfterMoriCalls) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(CollectivesHlo(2048)));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       RunHloPass(MoriFusedFsdpCollectives(), module.get()));
  EXPECT_TRUE(changed);
  HloComputation* entry = module->entry_computation();
  const HloInstruction* gemm = entry->GetInstructionWithName("y");
  // The small collective the GEMM does not wait for starts after it; the
  // large one, and the one it reads, keep their places.
  EXPECT_THAT(entry->GetInstructionWithName("gs")->control_predecessors(),
              Contains(gemm));
  EXPECT_TRUE(
      entry->GetInstructionWithName("hs")->control_predecessors().empty());
  EXPECT_TRUE(
      entry->GetInstructionWithName("ks")->control_predecessors().empty());
}

TEST_F(MoriFusedFsdpTest, UnrollingKeptForShortGemms) {
  // Loops keep their unrolling below 4,096 tokens per GPU, or when asked.
  for (int64_t m : {2048, 4096}) {
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(CollectivesHlo(m)));
    EXPECT_EQ(MoriFusedTokensPerGpu(*module), m);
    EXPECT_EQ(MoriFusedKeepsUnrolling(*module), m < 4096) << m;
    module->mutable_config()
        .mutable_debug_options()
        .set_xla_gpu_experimental_mori_fused_unroll_loops(true);
    EXPECT_TRUE(MoriFusedKeepsUnrolling(*module)) << m;
  }
}

// A backward loop of two linears: each gathers its weight for its data
// gradient and reduce-scatters its weight gradient into a stacked buffer.
constexpr absl::string_view kBackwardLoop = R"(
HloModule backward

%sum {
  %a = bf16[] parameter(0)
  %b = bf16[] parameter(1)
  ROOT %add = bf16[] add(%a, %b)
}

%cond {
  %p = (s32[], bf16[2048,1024], bf16[2048,1024], bf16[4,128,1024],
    bf16[4,128,1024], bf16[4,128,1024], bf16[4,128,1024]) parameter(0)
  %i = s32[] get-tuple-element(%p), index=0
  %n = s32[] constant(4)
  ROOT %lt = pred[] compare(%i, %n), direction=LT
}

%body {
  %p = (s32[], bf16[2048,1024], bf16[2048,1024], bf16[4,128,1024],
    bf16[4,128,1024], bf16[4,128,1024], bf16[4,128,1024]) parameter(0)
  %i = s32[] get-tuple-element(%p), index=0
  %dy = bf16[2048,1024] get-tuple-element(%p), index=1
  %h = bf16[2048,1024] get-tuple-element(%p), index=2
  %wa = bf16[4,128,1024] get-tuple-element(%p), index=3
  %wb = bf16[4,128,1024] get-tuple-element(%p), index=4
  %ga = bf16[4,128,1024] get-tuple-element(%p), index=5
  %gb = bf16[4,128,1024] get-tuple-element(%p), index=6
  %zero = s32[] constant(0)
  %table = s32[8] constant({0,1,2,3,4,5,6,7})
  %pid = u32[] partition-id()
  %id = s32[1] dynamic-slice(%table, %pid), dynamic_slice_sizes={1}
  %rank = s32[] reshape(%id)
  %rows = s32[] constant(128)
  %offset = s32[] multiply(%rank, %rows)
  %a_slice = bf16[1,128,1024] dynamic-slice(%wa, %i, %zero, %zero),
    dynamic_slice_sizes={1,128,1024}
  %a_shard = bf16[128,1024] reshape(%a_slice)
  %a = bf16[1024,1024] all-gather(%a_shard), channel_id=1,
    replica_groups=[1,8]<=[8], dimensions={0}, use_global_device_ids=true
  %da = bf16[2048,1024] dot(%dy, %a), lhs_contracting_dims={1},
    rhs_contracting_dims={1}
  %dwa = bf16[1024,1024] dot(%h, %dy), lhs_contracting_dims={0},
    rhs_contracting_dims={0}
  %sa = bf16[1024,1024] all-reduce(%dwa), channel_id=2,
    replica_groups=[1,8]<=[8], use_global_device_ids=true, to_apply=%sum
  %band_a = bf16[128,1024] dynamic-slice(%sa, %offset, %zero),
    dynamic_slice_sizes={128,1024}
  %band_a3 = bf16[1,128,1024] reshape(%band_a)
  %ga_next = bf16[4,128,1024] dynamic-update-slice(%ga, %band_a3, %i, %zero,
    %zero)
  %b_slice = bf16[1,128,1024] dynamic-slice(%wb, %i, %zero, %zero),
    dynamic_slice_sizes={1,128,1024}
  %b_shard = bf16[128,1024] reshape(%b_slice)
  %b = bf16[1024,1024] all-gather(%b_shard), channel_id=3,
    replica_groups=[1,8]<=[8], dimensions={0}, use_global_device_ids=true
  %db = bf16[2048,1024] dot(%da, %b), lhs_contracting_dims={1},
    rhs_contracting_dims={1}
  %dwb = bf16[1024,1024] dot(%h, %da), lhs_contracting_dims={0},
    rhs_contracting_dims={0}
  %sb = bf16[1024,1024] all-reduce(%dwb), channel_id=4,
    replica_groups=[1,8]<=[8], use_global_device_ids=true, to_apply=%sum
  %band_b = bf16[128,1024] dynamic-slice(%sb, %offset, %zero),
    dynamic_slice_sizes={128,1024}
  %band_b3 = bf16[1,128,1024] reshape(%band_b)
  %gb_next = bf16[4,128,1024] dynamic-update-slice(%gb, %band_b3, %i, %zero,
    %zero)
  %one = s32[] constant(1)
  %next = s32[] add(%i, %one)
  ROOT %out = (s32[], bf16[2048,1024], bf16[2048,1024], bf16[4,128,1024],
    bf16[4,128,1024], bf16[4,128,1024], bf16[4,128,1024])
    tuple(%next, %db, %h, %wa, %wb, %ga_next, %gb_next)
}

ENTRY %main {
  %dy = bf16[2048,1024] parameter(0)
  %h = bf16[2048,1024] parameter(1)
  %wa = bf16[4,128,1024] parameter(2)
  %wb = bf16[4,128,1024] parameter(3)
  %ga = bf16[4,128,1024] parameter(4)
  %gb = bf16[4,128,1024] parameter(5)
  %zero = s32[] constant(0)
  %init = (s32[], bf16[2048,1024], bf16[2048,1024], bf16[4,128,1024],
    bf16[4,128,1024], bf16[4,128,1024], bf16[4,128,1024])
    tuple(%zero, %dy, %h, %wa, %wb, %ga, %gb)
  %loop = (s32[], bf16[2048,1024], bf16[2048,1024], bf16[4,128,1024],
    bf16[4,128,1024], bf16[4,128,1024], bf16[4,128,1024])
    while(%init), condition=%cond, body=%body
  %ga_out = bf16[4,128,1024] get-tuple-element(%loop), index=5
  %gb_out = bf16[4,128,1024] get-tuple-element(%loop), index=6
  ROOT %r = (bf16[4,128,1024], bf16[4,128,1024]) tuple(%ga_out, %gb_out)
}
)";

TEST_F(MoriFusedFsdpTest, LastBackwardGathersAfterTheirReduceScatters) {
  for (int64_t late : {0, 1}) {
    HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/1,
                                                    /*num_partitions=*/8);
    config.set_use_spmd_partitioning(true);
    ASSERT_OK_AND_ASSIGN(auto module,
                         ParseAndReturnVerifiedModule(kBackwardLoop, config));
    MoriFusedFsdp::Options options{/*workspace_bytes=*/int64_t{1} << 30,
                                   /*max_slots=*/16};
    options.late_backward_gathers = late;
    ASSERT_OK_AND_ASSIGN(bool changed,
                         RunHloPass(MoriFusedFsdp(options), module.get()));
    EXPECT_TRUE(changed);
    const HloInstruction* loop = Loop(*module);
    ASSERT_NE(loop, nullptr);
    const HloComputation* body = loop->while_body();
    std::vector<HloInstruction*> dgrads = FusedOps(body, "matmul_gathered_t");
    std::vector<HloInstruction*> starts = FusedOps(body, "gather_start");
    std::vector<HloInstruction*> dones = FusedOps(body, "rs_done");
    ASSERT_EQ(dgrads.size(), 2);
    ASSERT_EQ(starts.size(), 2);
    ASSERT_EQ(dones.size(), 2);
    // A site's (next-layer) gather follows its own data gradient, and its
    // reduce-scatter's done follows that data gradient too.
    auto site_of = [&](const HloInstruction* instr) {
      for (int s = 0; s < 2; ++s) {
        if (absl::c_linear_search(instr->control_predecessors(), dgrads[s])) {
          return s;
        }
      }
      return -1;
    };
    // The data gradients in the layer's order: b's consumes a's result.
    if (dgrads[1]->operand_count() > 0 &&
        absl::c_linear_search(dgrads[0]->operands(), dgrads[1])) {
      std::swap(dgrads[0], dgrads[1]);
    }
    HloInstruction* start[2] = {nullptr, nullptr};
    HloInstruction* done[2] = {nullptr, nullptr};
    for (HloInstruction* s : starts) {
      int site = site_of(s);
      ASSERT_GE(site, 0);
      start[site] = s;
    }
    for (HloInstruction* d : dones) {
      int site = site_of(d);
      ASSERT_GE(site, 0);
      done[site] = d;
    }
    // The first site's gather starts before the next site's data gradient.
    EXPECT_THAT(dgrads[1]->control_predecessors(), Contains(start[0])) << late;
    EXPECT_THAT(start[0]->control_predecessors(), Not(Contains(done[0])))
        << late;
    // The last site's waits for its reduce-scatter only when it is late.
    if (late == 1) {
      EXPECT_THAT(start[1]->control_predecessors(), Contains(done[1]));
    } else {
      EXPECT_THAT(start[1]->control_predecessors(), Not(Contains(done[1])));
    }
  }
}

TEST_F(MoriFusedFsdpTest, BackwardLoopRotatesBelowThreshold) {
  // A loop of data gradients rotates below 4,096 tokens per GPU only.
  for (int64_t m : {2048, 4096}) {
    ASSERT_OK_AND_ASSIGN(auto module, Run(LoopHlo(m, 1), true));
    const HloInstruction* loop = Loop(*module);
    ASSERT_NE(loop, nullptr);
    EXPECT_EQ(loop->shape().tuple_shapes().size(), m < 4096 ? 6 : 4) << m;
    EXPECT_EQ(FusedOps(loop->while_body(), "matmul_gathered_t").size(), 2);
  }
}

}  // namespace
}  // namespace xla::gpu
