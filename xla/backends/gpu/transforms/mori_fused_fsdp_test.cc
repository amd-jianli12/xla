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
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/pattern_matcher.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

namespace m = ::xla::match;
using ::testing::Contains;
using ::testing::HasSubstr;

constexpr int64_t kControlArea = 331776;

class MoriFusedFsdpTest : public HloHardwareIndependentTestBase {
 protected:
  absl::StatusOr<std::unique_ptr<VerifiedHloModule>> Run(absl::string_view hlo,
                                                         bool expect_change) {
    HloModuleConfig config = GetModuleConfigForTest(/*replica_count=*/1,
                                                    /*num_partitions=*/8);
    config.set_use_spmd_partitioning(true);
    ABSL_ASSIGN_OR_RETURN(auto module,
                          ParseAndReturnVerifiedModule(hlo, config));
    MoriFusedFsdp::Options options{/*workspace_bytes=*/int64_t{1} << 30,
                                   /*control_area=*/kControlArea,
                                   /*max_slots=*/16};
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
  // A region per site, back to back past the control area.
  EXPECT_THAT(forward[0]->raw_backend_config_string(),
              HasSubstr(absl::StrCat(
                  "slot = 0 : i64, data_base = ", kControlArea, " : i64")));
  EXPECT_THAT(
      dgrad[0]->raw_backend_config_string(),
      HasSubstr(absl::StrCat("slot = 1 : i64, data_base = ",
                             kControlArea + 1024 * 1024 * 2, " : i64")));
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
      HasSubstr(absl::StrCat("region_end = ", kControlArea + 2 * 1024 * 512 * 2,
                             " : i64")));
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

}  // namespace
}  // namespace xla::gpu
