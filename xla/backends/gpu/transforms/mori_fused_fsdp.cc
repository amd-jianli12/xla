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
#include <tuple>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/analysis/hlo_reachability.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/service/collective_ops_utils.h"
#include "xla/service/collective_opt_utils.h"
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

// The data gradient of the linear layer whose output gradient is dy: a GEMM on
// dy through reshapes, bitcasts and copies, once the weight gradient's dot is
// gone.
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
        case HloOpcode::kDot:
          return u;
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

}  // namespace

absl::StatusOr<bool> MoriFusedFsdp::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  const int64_t world = module->config().num_partitions();
  if (world < 2) return false;
  int64_t slot = 0;
  int64_t at = options_.control_area;
  bool changed = false;
  for (HloComputation* comp :
       module->MakeNonfusionComputations(execution_threads)) {
    // This computation's sites in program order: (start, consumer).
    std::vector<std::pair<HloInstruction*, HloInstruction*>> sites;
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
          "world = %d : i64, slot = %d : i64, data_base = %d : i64, "
          "queue = 1 : i64, chunks = 1 : i64",
          world, slot, at);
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
      sites.push_back({start, gemm});
      VLOG(1) << "mori-fused-fsdp: " << (forward ? "forward" : "data gradient")
              << " " << m << "x" << n << "x" << k << " in slot " << slot;
      ++slot;
      at += bytes;
      changed = true;
    }
    // The weight gradients: GEMM + reduce-scatter in the GEMM core's order.
    std::vector<std::tuple<HloInstruction*, HloInstruction*, HloInstruction*>>
        reduce_scatters;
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
          "data_base = %d : i64",
          m, n, world, slot, at);
      HloInstruction* h2d = comp->AddInstruction(
          HloInstruction::CreateReshape(ShapeUtil::MakeShape(BF16, {k, m}), h));
      HloInstruction* dy2d = comp->AddInstruction(HloInstruction::CreateReshape(
          ShapeUtil::MakeShape(BF16, {k, n}), dy));
      HloInstruction* start = FusedOp(
          comp, ShapeUtil::MakeShape(S32, {1}), {h2d, dy2d},
          absl::StrFormat("{op = \"rs_start\", k = %d : i64, walk = 0 : i64, "
                          "region_end = %d : i64, %s}",
                          k, at + bytes, region));
      HloInstruction* done = FusedOp(
          comp, ds->shape(), {start},
          absl::StrFormat("{op = \"rs_done\", after = 0 : i64, %s}", region));
      ABSL_RETURN_IF_ERROR(comp->ReplaceInstruction(ds, done));
      if (HloInstruction* dgrad = DataGradient(dy)) {
        reduce_scatters.push_back({start, dgrad, done});
      }
      VLOG(1) << "mori-fused-fsdp: weight gradient " << m << "x" << n << "x"
              << k << " in slot " << slot;
      ++slot;
      at += bytes;
      changed = true;
    }
    // Every start before the computation's first consumer, in the consumers'
    // order: the copy engines move the gathers in the order they start (one
    // queue), and each lands under the GEMMs before its own; left alone, the
    // scheduler would put each start just before its consumer.
    for (size_t i = 0; i < sites.size(); ++i) {
      if (i > 0) {
        ABSL_RETURN_IF_ERROR(
            sites[i - 1].first->AddControlDependencyTo(sites[i].first));
      }
      if (sites[i].first != sites[0].second &&
          !sites[0].second->IsUserOf(sites[i].first)) {
        ABSL_RETURN_IF_ERROR(
            sites[i].first->AddControlDependencyTo(sites[0].second));
      }
    }
    // Each weight gradient starts before the data gradient of its layer and
    // finishes after it: the copy engines move the bands while the data
    // gradient runs. Left alone, the scheduler puts each done right after its
    // start, and the done waits out the transfers.
    for (auto [start, dgrad, done] : reduce_scatters) {
      std::unique_ptr<HloReachabilityMap> reach =
          HloReachabilityMap::Build(comp);
      if (!reach->IsReachable(dgrad, start)) {
        ABSL_RETURN_IF_ERROR(start->AddControlDependencyTo(dgrad));
      }
      if (!reach->IsReachable(done, dgrad)) {
        ABSL_RETURN_IF_ERROR(dgrad->AddControlDependencyTo(done));
      }
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
