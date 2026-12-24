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
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_format.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"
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
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
