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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/comparison_util.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/analysis/while_loop_analysis.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/hlo/utils/hlo_query.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/collective_opt_utils.h"
#include "xla/service/hlo_creation_utils.h"
#include "xla/service/value_range.h"
#include "xla/service/while_util.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

constexpr absl::string_view kTarget = "mori_fused_op";

// One replica group holding every partition, global device ids.
bool GathersOverAllPartitions(const HloAllGatherInstruction* ag,
                              int64_t world) {
  const auto& groups = ag->device_list();
  return groups != nullptr && groups->num_replica_groups() == 1 &&
         groups->num_devices_per_group() == world;
}

HloInstruction* FusedOp(HloComputation* comp, const Shape& shape,
                        std::vector<HloInstruction*> operands,
                        const std::string& attrs) {
  HloInstruction* call = comp->AddInstruction(HloInstruction::CreateCustomCall(
      shape, operands, kTarget, /*opaque=*/"",
      CustomCallApiVersion::API_VERSION_TYPED_FFI));
  call->set_raw_backend_config_string(attrs);
  return call;
}

int64_t AlignUp(int64_t x) { return (x + 4095) / 4096 * 4096; }

// Collectives up to this many bytes of results are latency-bound: overlapping
// them with MORI's calls hides little and holds every rank to the slowest.
constexpr int64_t kSmallCollectiveBytes = int64_t{1} << 20;

int64_t ArrayBytes(const Shape& shape) {
  int64_t bytes = 0;
  ShapeUtil::ForEachLeafShape(shape, [&](const Shape& leaf, const ShapeIndex&) {
    bytes += ShapeUtil::ByteSizeOfElements(leaf);
  });
  return bytes;
}

// A mori_fused_op call, or a fusion around one (XLA wraps a call that reads a
// dynamic slice in a dynamic-slice fusion).
bool IsMoriCall(const HloInstruction* instr) {
  if (instr->opcode() == HloOpcode::kCustomCall) {
    return instr->custom_call_target() == kTarget;
  }
  if (instr->opcode() != HloOpcode::kFusion) return false;
  for (const HloInstruction* inner :
       instr->fused_instructions_computation()->instructions()) {
    if (IsMoriCall(inner)) return true;
  }
  return false;
}

// The weight gradient: a dot that contracts every dimension but the last of
// both operands (h [.., M], dy [.., N] -> dW [M, N], BF16), all-reduced with
// add over every partition, and this rank's rows of the sum: the reduce-scatter
// ReduceScatterCreator would make of it. Returns its dynamic slice, or null.
HloInstruction* MatchWeightGradient(HloInstruction* instr, int64_t world,
                                    int64_t replicas) {
  if (instr->opcode() != HloOpcode::kAllReduce) return nullptr;
  auto* ar = Cast<HloAllReduceInstruction>(instr);
  HloInstruction* dot = ar->mutable_operand(0);
  if (ar->operand_count() != 1 || dot->opcode() != HloOpcode::kDot ||
      dot->user_count() != 1 ||
      MatchReductionComputation(ar->to_apply()) != ReductionKind::SUM) {
    return nullptr;
  }
  auto spec = MatchReduceScatter(ar, world, replicas);
  if (!spec || spec->split_dim != 0 || spec->group_size != world)
    return nullptr;
  const DotDimensionNumbers& dn = dot->dot_dimension_numbers();
  const HloInstruction* h = dot->operand(0);
  const HloInstruction* dy = dot->operand(1);
  const int64_t h_rank = h->shape().dimensions().size();
  const int64_t dy_rank = dy->shape().dimensions().size();
  if (dn.lhs_batch_dimensions_size() != 0 ||
      dn.rhs_batch_dimensions_size() != 0 || h_rank < 2 || dy_rank != h_rank ||
      dn.lhs_contracting_dimensions_size() != h_rank - 1 ||
      dn.rhs_contracting_dimensions_size() != dy_rank - 1 ||
      h->shape().element_type() != BF16 || dy->shape().element_type() != BF16 ||
      dot->shape().element_type() != BF16) {
    return nullptr;
  }
  for (int64_t d = 0; d < h_rank - 1; ++d) {
    if (dn.lhs_contracting_dimensions(d) != d ||
        dn.rhs_contracting_dimensions(d) != d) {
      return nullptr;
    }
  }
  return spec->dynamic_slice;
}

// The data gradient of the linear layer whose output gradient is dy, when it
// runs on MORI: a matmul_gathered_t on dy through reshapes, bitcasts and
// copies, once the weight gradient's dot is gone. The pass orders only its own
// calls: XLA's later passes rewrite a dot, and the instruction that replaces it
// inherits its control edges, which then keep it from being removed.
HloInstruction* DataGradient(HloInstruction* dy) {
  std::vector<HloInstruction*> work = {dy};
  while (!work.empty()) {
    HloInstruction* v = work.back();
    work.pop_back();
    for (HloInstruction* u : v->users()) {
      switch (u->opcode()) {
        case HloOpcode::kReshape:
        case HloOpcode::kBitcast:
        case HloOpcode::kCopy:
          work.push_back(u);
          break;
        case HloOpcode::kCustomCall:
          if (u->custom_call_target() == kTarget &&
              absl::StrContains(u->raw_backend_config_string(),
                                "\"matmul_gathered_t\"")) {
            return u;
          }
          break;
        default:
          break;
      }
    }
  }
  return nullptr;
}

// A computation's rewritten sites, in program order.
struct Sites {
  // (start, consumer) per gathered weight.
  std::vector<std::pair<HloInstruction*, HloInstruction*>> gathers;
  // (start, data gradient, done) per weight gradient.
  std::vector<std::tuple<HloInstruction*, HloInstruction*, HloInstruction*>>
      reduce_scatters;
  // The gathered GEMMs' largest M (tokens per GPU), and whether any of them
  // is a data gradient.
  int64_t rows = 0;
  bool data_gradients = false;
  // The gathers' starts are for the next iteration (a rotated loop's body).
  bool rotated = false;
};

// An element of a while body's parameter that the body passes through.
bool IsInvariant(const HloComputation* body, int64_t index) {
  const HloInstruction* out = body->root_instruction()->operand(index);
  return out->opcode() == HloOpcode::kGetTupleElement &&
         out->operand(0) == body->parameter_instruction(0) &&
         out->tuple_index() == index;
}

bool IsShardOp(HloOpcode opcode) {
  switch (opcode) {
    case HloOpcode::kAdd:
    case HloOpcode::kSubtract:
    case HloOpcode::kMultiply:
    case HloOpcode::kMaximum:
    case HloOpcode::kMinimum:
    case HloOpcode::kClamp:
    case HloOpcode::kCompare:
    case HloOpcode::kSelect:
    case HloOpcode::kConvert:
    case HloOpcode::kBroadcast:
    case HloOpcode::kCopy:
    case HloOpcode::kBitcast:
    case HloOpcode::kReshape:
    case HloOpcode::kSlice:
    case HloOpcode::kDynamicSlice:
      return true;
    default:
      return false;
  }
}

// The operand a get-tuple-element reads through a tuple, or an optimization
// barrier of one (the barrier passes it through unchanged); null otherwise.
HloInstruction* ThroughTuple(HloInstruction* gte) {
  HloInstruction* tuple = gte->mutable_operand(0);
  if (tuple->opcode() == HloOpcode::kOptimizationBarrier) {
    tuple = tuple->mutable_operand(0);
  }
  return tuple->opcode() == HloOpcode::kTuple
             ? tuple->mutable_operand(gte->tuple_index())
             : nullptr;
}

// Whether a gather's shard is computed from the elements of a while body's
// parameter that `readable` accepts, by slicing, reshapes and scalar index
// arithmetic only.
bool CanCloneShard(HloInstruction* instr, const HloInstruction* param,
                   absl::FunctionRef<bool(int64_t)> readable) {
  if (instr->opcode() == HloOpcode::kGetTupleElement) {
    if (instr->operand(0) == param) return readable(instr->tuple_index());
    HloInstruction* through = ThroughTuple(instr);
    return through != nullptr && CanCloneShard(through, param, readable);
  }
  if (instr->opcode() == HloOpcode::kConstant) return true;
  if (!IsShardOp(instr->opcode())) return false;
  for (HloInstruction* operand : instr->operands()) {
    if (!CanCloneShard(operand, param, readable)) return false;
  }
  return true;
}

// Clones a shard CanCloneShard accepts into `into`, with element(i) in place of
// the parameter's element i.
HloInstruction* CloneShard(
    HloInstruction* instr, const HloInstruction* param,
    absl::FunctionRef<HloInstruction*(int64_t)> element, HloComputation* into,
    absl::flat_hash_map<const HloInstruction*, HloInstruction*>& cloned) {
  if (auto it = cloned.find(instr); it != cloned.end()) return it->second;
  HloInstruction* out;
  if (instr->opcode() == HloOpcode::kGetTupleElement) {
    out = instr->operand(0) == param
              ? element(instr->tuple_index())
              : CloneShard(ThroughTuple(instr), param, element, into, cloned);
  } else if (instr->opcode() == HloOpcode::kConstant) {
    out = into->AddInstruction(instr->Clone());
  } else {
    std::vector<HloInstruction*> operands;
    for (HloInstruction* operand : instr->operands()) {
      operands.push_back(CloneShard(operand, param, element, into, cloned));
    }
    out = into->AddInstruction(
        instr->CloneWithNewOperands(instr->shape(), operands));
  }
  cloned[instr] = out;
  return out;
}

// Rotates a loop's gathers a layer ahead: the body's start for each site
// gathers the next iteration's shard (skipped on the device in the last
// iteration), its token reaching the next iteration's consumer through the loop
// state, and the first iteration's starts run before the loop. The loop needs
// a trivial range (step 1) and shards sliced from elements the body passes
// through at the induction variable. Returns the new body, its sites updated,
// or null (the loop untouched).
absl::StatusOr<HloComputation*> RotateLoop(HloInstruction* loop, Sites& sites) {
  HloComputation* body = loop->while_body();
  HloInstruction* init = loop->mutable_operand(0);
  const HloInstruction* param = body->parameter_instruction(0);
  std::optional<int64_t> iv = GetLoopInductionVarTupleIdx(loop);
  std::optional<Range> range = MatchTrivialLoopRange(loop);
  if (!iv.has_value() || !range.has_value() || !range->IsBounded() ||
      !range->IsStepKnown() || range->step()->GetSignedValue() != 1 ||
      range->max()->GetSignedValue() < range->min().GetSignedValue() ||
      init->opcode() != HloOpcode::kTuple ||
      body->root_instruction()->opcode() != HloOpcode::kTuple) {
    return nullptr;
  }
  auto readable = [&](int64_t i) { return i == *iv || IsInvariant(body, i); };
  for (const auto& [start, consumer] : sites.gathers) {
    if (!CanCloneShard(start->mutable_operand(0), param, readable)) {
      return nullptr;
    }
  }
  HloComputation* parent = loop->parent();
  HloInstruction* first =
      MakeScalarLike(init->mutable_operand(*iv), range->min().GetSignedValue());
  std::vector<HloInstruction*> tokens;
  for (const auto& [start, consumer] : sites.gathers) {
    absl::flat_hash_map<const HloInstruction*, HloInstruction*> cloned;
    HloInstruction* shard = CloneShard(
        start->mutable_operand(0), param,
        [&](int64_t i) { return i == *iv ? first : init->mutable_operand(i); },
        parent, cloned);
    tokens.push_back(parent->AddInstruction(
        start->CloneWithNewOperands(start->shape(), {shard})));
  }
  ABSL_ASSIGN_OR_RETURN(WhileUtil::MakeInstructionsLiveInResult live,
                        WhileUtil::MakeInstructionsLiveIn(loop, tokens));
  HloComputation* new_body = live.new_while_instr->while_body();
  HloInstruction* new_param = new_body->parameter_instruction(0);
  HloInstruction* root = new_body->root_instruction();
  auto mapped = [&](HloInstruction* old) {
    return live.while_body_instruction_map.at(old);
  };
  ABSL_ASSIGN_OR_RETURN(HloInstruction * now,
                        MakeGetTupleElementHlo(new_param, *iv));
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * next,
      MakeBinaryHlo(HloOpcode::kAdd, now, MakeScalarLike(now, 1)));
  ABSL_ASSIGN_OR_RETURN(
      HloInstruction * more,
      MakeCompareHlo(Comparison::Direction::kLe, next,
                     MakeScalarLike(now, range->max()->GetSignedValue())));
  ABSL_ASSIGN_OR_RETURN(HloInstruction * when,
                        MakeReshapeHlo(ShapeUtil::MakeShape(S32, {1}),
                                       MakeConvertToHlo(more, S32)));
  std::vector<HloInstruction*> elements(
      new_param->shape().tuple_shapes().size(), nullptr);
  for (size_t s = 0; s < sites.gathers.size(); ++s) {
    HloInstruction* start = mapped(sites.gathers[s].first);
    HloInstruction* consumer = mapped(sites.gathers[s].second);
    HloInstruction* token = live.while_body_live_in_values[s];
    ABSL_RETURN_IF_ERROR(consumer->ReplaceOperandWith(0, token));
    absl::flat_hash_map<const HloInstruction*, HloInstruction*> cloned;
    HloInstruction* shard = CloneShard(
        start->mutable_operand(0), new_param,
        [&](int64_t i) {
          if (i == *iv) return next;
          if (elements[i] == nullptr) {
            elements[i] = MakeGetTupleElementHlo(new_param, i).value();
          }
          return elements[i];
        },
        new_body, cloned);
    std::string attrs = start->raw_backend_config_string();
    attrs.insert(1, "when = 1 : i64, ");
    HloInstruction* ahead =
        FusedOp(new_body, start->shape(), {shard, when}, attrs);
    ABSL_RETURN_IF_ERROR(root->ReplaceOperandWith(token->tuple_index(), ahead));
    ABSL_RETURN_IF_ERROR(new_body->RemoveInstruction(start));
    sites.gathers[s] = {ahead, consumer};
  }
  for (auto& [start, dgrad, done] : sites.reduce_scatters) {
    start = mapped(start);
    dgrad = mapped(dgrad);
    done = mapped(done);
  }
  sites.rotated = true;
  return new_body;
}

// u before v, unless v already reaches u.
absl::Status Order(HloComputation* comp, HloInstruction* u, HloInstruction* v) {
  std::unique_ptr<HloReachabilityMap> reach = HloReachabilityMap::Build(comp);
  if (reach->IsReachable(v, u)) return absl::OkStatus();
  return u->AddControlDependencyTo(v);
}

}  // namespace

absl::StatusOr<bool> MoriFusedFsdp::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const int64_t world = module->config().num_partitions();
  if (world < 2) return false;
  int64_t slot = 0;
  int64_t at = 0;
  bool changed = false;
  absl::flat_hash_map<HloComputation*, Sites> all_sites;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    Sites& sites = all_sites[comp];
    for (HloInstruction* dot : comp->MakeInstructionPostOrder()) {
      if (dot->opcode() != HloOpcode::kDot) continue;
      HloInstruction* gathered = dot->mutable_operand(1);
      if (gathered->opcode() != HloOpcode::kAllGather) continue;
      auto* ag = Cast<HloAllGatherInstruction>(gathered);
      const Shape& w = gathered->shape();
      if (ag->operand_count() != 1 || ag->all_gather_dimension() != 0 ||
          w.dimensions().size() != 2 || w.element_type() != BF16 ||
          gathered->user_count() != 1 || !GathersOverAllPartitions(ag, world)) {
        continue;
      }
      HloInstruction* lhs = dot->mutable_operand(0);
      const DotDimensionNumbers& dn = dot->dot_dimension_numbers();
      const int64_t lhs_rank = lhs->shape().dimensions().size();
      if (dn.lhs_batch_dimensions_size() != 0 ||
          dn.rhs_batch_dimensions_size() != 0 ||
          dn.lhs_contracting_dimensions_size() != 1 ||
          dn.lhs_contracting_dimensions(0) != lhs_rank - 1 ||
          dn.rhs_contracting_dimensions_size() != 1 ||
          lhs->shape().element_type() != BF16 ||
          dot->shape().element_type() != BF16) {
        continue;
      }
      // rhs contracting 0: the forward, x [.., K] @ W [K, N]; 1: the data
      // gradient, dy [.., K] @ W [N, K]^T.
      const bool forward = dn.rhs_contracting_dimensions(0) == 0;
      const int64_t rows = w.dimensions(0);
      const int64_t cols = w.dimensions(1);
      const int64_t k = forward ? rows : cols;
      const int64_t n = forward ? cols : rows;
      const int64_t m = ShapeUtil::ElementsIn(lhs->shape()) / k;
      // The operators' support: N a multiple of 128 of at least 256, K a
      // multiple of 128 of at least 512, the rows split evenly.
      if (rows % world != 0 || k % 128 != 0 || k < 512 || n % 128 != 0 ||
          n < 256) {
        VLOG(1) << "mori-fused-fsdp: unsupported " << dot->ToShortString();
        continue;
      }
      const int64_t bytes = (rows * cols * 2 + 4095) / 4096 * 4096;
      if (slot >= options_.max_slots || at + bytes > options_.workspace_bytes) {
        LOG(WARNING) << "mori-fused-fsdp: no room in MORI's workspace for "
                     << dot->ToShortString();
        continue;
      }
      const std::string region = absl::StrFormat(
          "world = %d : i64, slot = %d : i64, data_offset = %d : i64, "
          "workspace = %d : i64, queue = 1 : i64, chunks = 1 : i64",
          world, slot, at, options_.workspace_bytes);
      HloInstruction* start = FusedOp(
          comp, ShapeUtil::MakeShape(S32, {1}), {ag->mutable_operand(0)},
          absl::StrFormat(
              "{op = \"gather_start\", n = %d : i64, k = %d : i64, %s}", rows,
              cols, region));
      HloInstruction* lhs2d =
          comp->AddInstruction(HloInstruction::CreateReshape(
              ShapeUtil::MakeShape(BF16, {m, k}), lhs));
      HloInstruction* gemm = FusedOp(
          comp, ShapeUtil::MakeShape(BF16, {m, n}), {start, lhs2d},
          absl::StrFormat(
              "{op = \"%s\", m = %d : i64, n = %d : i64, k = %d : i64, %s}",
              forward ? "matmul_gathered" : "matmul_gathered_t", m, n, k,
              region));
      HloInstruction* out = comp->AddInstruction(
          HloInstruction::CreateReshape(dot->shape(), gemm));
      ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(dot, out));
      sites.gathers.push_back({start, gemm});
      sites.rows = std::max(sites.rows, m);
      sites.data_gradients |= !forward;
      VLOG(1) << "mori-fused-fsdp: " << (forward ? "forward" : "data gradient")
              << " " << m << "x" << n << "x" << k << " in slot " << slot;
      ++slot;
      at += bytes;
      changed = true;
    }
    // The weight gradients: GEMM + reduce-scatter in the GEMM core's order.
    for (HloInstruction* instr : comp->MakeInstructionPostOrder()) {
      HloInstruction* ds =
          MatchWeightGradient(instr, world, module->config().replica_count());
      if (ds == nullptr) continue;
      HloInstruction* dot = instr->mutable_operand(0);
      HloInstruction* h = dot->mutable_operand(0);
      HloInstruction* dy = dot->mutable_operand(1);
      const int64_t m = h->shape().dimensions().back();
      const int64_t n = dy->shape().dimensions().back();
      const int64_t k = ShapeUtil::ElementsIn(h->shape()) / m;
      // The operator's support: M split evenly, N a multiple of 128 of at
      // least 256, K (the tokens) a multiple of 128 of at least 512.
      if (m % world != 0 || n % 128 != 0 || n < 256 || k % 128 != 0 ||
          k < 512 || ShapeUtil::ElementsIn(dy->shape()) / n != k) {
        VLOG(1) << "mori-fused-fsdp: unsupported " << dot->ToShortString();
        continue;
      }
      // gemm_rs.Layout: the GEMM's output, then a band from every rank.
      const int64_t bytes = AlignUp(AlignUp(m * n * 2) + m * n * 2);
      if (slot >= options_.max_slots || at + bytes > options_.workspace_bytes) {
        LOG(WARNING) << "mori-fused-fsdp: no room in MORI's workspace for "
                     << dot->ToShortString();
        continue;
      }
      const std::string region = absl::StrFormat(
          "m = %d : i64, n = %d : i64, world = %d : i64, slot = %d : i64, "
          "data_offset = %d : i64, workspace = %d : i64",
          m, n, world, slot, at, options_.workspace_bytes);
      HloInstruction* h2d = comp->AddInstruction(
          HloInstruction::CreateReshape(ShapeUtil::MakeShape(BF16, {k, m}), h));
      HloInstruction* dy2d = comp->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(BF16, {k, n}), dy));
      HloInstruction* start = FusedOp(
          comp, ShapeUtil::MakeShape(S32, {1}), {h2d, dy2d},
          absl::StrFormat("{op = \"rs_start\", k = %d : i64, walk = 0 : i64, "
                          "region_bytes = %d : i64, %s}",
                          k, bytes, region));
      HloInstruction* done = FusedOp(
          comp, ds->shape(), {start},
          absl::StrFormat("{op = \"rs_done\", after = 0 : i64, %s}", region));
      ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(ds, done));
      if (HloInstruction* dgrad = DataGradient(dy)) {
        sites.reduce_scatters.push_back({start, dgrad, done});
      }
      VLOG(1) << "mori-fused-fsdp: weight gradient " << m << "x" << n << "x"
              << k << " in slot " << slot;
      ++slot;
      at += bytes;
      changed = true;
    }
  }
  // Loops whose bodies gather: each iteration starts the next one's gathers.
  if (options_.rotate_forward || options_.rotate_backward_below > 0) {
    std::vector<HloInstruction*> loops;
    for (HloComputation* comp :
         module->MakeNonfusionComputations(execution_threads)) {
      for (HloInstruction* instr : comp->instructions()) {
        if (instr->opcode() != HloOpcode::kWhile) continue;
        auto it = all_sites.find(instr->while_body());
        if (it == all_sites.end() || it->second.gathers.empty()) continue;
        // A backward loop's first data gradient already runs behind its
        // weight gradient: a layer ahead pays only where the GEMMs are shorter
        // than the copies, below rotate_backward_below tokens.
        const Sites& sites = it->second;
        if (sites.data_gradients ? sites.rows < options_.rotate_backward_below
                                 : options_.rotate_forward) {
          loops.push_back(instr);
        }
      }
    }
    for (HloInstruction* loop : loops) {
      HloComputation* body = loop->while_body();
      Sites sites = all_sites[body];
      ABSL_ASSIGN_OR_RETURN(HloComputation * rotated, RotateLoop(loop, sites));
      if (rotated == nullptr) {
        VLOG(1) << "mori-fused-fsdp: not rotating " << loop->ToShortString();
        continue;
      }
      all_sites.erase(body);
      all_sites[rotated] = std::move(sites);
    }
  }
  for (auto& [comp, sites] : all_sites) {
    auto& gathers = sites.gathers;
    if (sites.rotated) {
      // Each start (the next iteration's) once its consumer has read the
      // region, and before the next site's consumer: the copy engines move the
      // gathers in the consumers' order, a layer ahead. In a backward loop the
      // last sites' gathers, whose consumers come late in the next layer,
      // start after their own sites' reduce-scatters finish instead: the
      // bands, which this layer waits for, go first on the copy engines.
      for (size_t i = 0; i < gathers.size(); ++i) {
        ABSL_RETURN_IF_ERROR(Order(comp, gathers[i].second, gathers[i].first));
        HloInstruction* done = nullptr;
        if (sites.data_gradients &&
            i + options_.late_backward_gathers >= gathers.size()) {
          for (auto [rs_start, dgrad, rs_done] : sites.reduce_scatters) {
            if (dgrad == gathers[i].second) done = rs_done;
          }
        }
        if (done != nullptr) {
          ABSL_RETURN_IF_ERROR(Order(comp, done, gathers[i].first));
        } else if (i + 1 < gathers.size()) {
          ABSL_RETURN_IF_ERROR(
              Order(comp, gathers[i].first, gathers[i + 1].second));
        }
      }
    } else {
      // Every start before the computation's first consumer, in the
      // consumers' order: the copy engines move the gathers in the order they
      // start (one queue), and each lands under the GEMMs before its own; left
      // alone, the scheduler would put each start just before its consumer.
      for (size_t i = 0; i < gathers.size(); ++i) {
        if (i > 0) {
          ABSL_RETURN_IF_ERROR(
              gathers[i - 1].first->AddControlDependencyTo(gathers[i].first));
        }
        if (gathers[i].first != gathers[0].second &&
            !gathers[0].second->IsUserOf(gathers[i].first)) {
          ABSL_RETURN_IF_ERROR(
              gathers[i].first->AddControlDependencyTo(gathers[0].second));
        }
      }
    }
    // Each weight gradient starts before the data gradient of its layer and
    // finishes after it: the copy engines move the bands while the data
    // gradient runs. Left alone, the scheduler puts each done right after its
    // start, and the done waits out the transfers.
    for (auto [start, dgrad, done] : sites.reduce_scatters) {
      ABSL_RETURN_IF_ERROR(Order(comp, start, dgrad));
      ABSL_RETURN_IF_ERROR(Order(comp, dgrad, done));
    }
  }
  return changed;
}

int64_t MoriFusedTokensPerGpu(const HloModule& module) {
  int64_t tokens = 0;
  for (const HloComputation* comp : module.computations()) {
    for (const HloInstruction* instr : comp->instructions()) {
      if (instr->opcode() != HloOpcode::kCustomCall ||
          instr->custom_call_target() != kTarget) {
        continue;
      }
      const std::string& config = instr->raw_backend_config_string();
      if (!absl::StrContains(config, "op = \"matmul_gathered")) continue;
      const size_t at = config.find(", m = ");
      int64_t m = 0;
      if (at != std::string::npos &&
          absl::SimpleAtoi(
              config.substr(at + 6, config.find(' ', at + 6) - at - 6), &m)) {
        tokens = std::max(tokens, m);
      }
    }
  }
  return tokens;
}

bool MoriFusedKeepsUnrolling(const HloModule& module) {
  const DebugOptions& opts = module.config().debug_options();
  if (opts.xla_gpu_experimental_mori_fused_unroll_loops()) return true;
  const int64_t tokens = MoriFusedTokensPerGpu(module);
  return tokens > 0 &&
         tokens < opts.xla_gpu_experimental_mori_fused_unroll_below_tokens();
}

absl::StatusOr<bool> MoriFusedFsdpCollectives::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    std::vector<HloInstruction*> calls, starts;
    for (HloInstruction* instr : comp->instructions()) {
      if (IsMoriCall(instr)) {
        calls.push_back(instr);
      } else if (hlo_query::IsAsyncCollectiveStartOp(
                     instr, /*include_send_recv=*/false) &&
                 instr->user_count() == 1 &&
                 ArrayBytes(instr->users()[0]->shape()) <=
                     kSmallCollectiveBytes) {
        starts.push_back(instr);
      }
    }
    if (calls.empty()) continue;
    for (HloInstruction* start : starts) {
      // A call the start does not reach cannot follow it: ordering the call
      // first closes no cycle.
      std::unique_ptr<HloReachabilityMap> reach =
          HloReachabilityMap::Build(comp);
      for (HloInstruction* call : calls) {
        if (!reach->IsReachable(call, start) &&
            !reach->IsReachable(start, call)) {
          ABSL_RETURN_IF_ERROR(call->AddControlDependencyTo(start));
          changed = true;
        }
      }
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
