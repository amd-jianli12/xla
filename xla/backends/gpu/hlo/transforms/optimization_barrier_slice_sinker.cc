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

#include "xla/backends/gpu/hlo/transforms/optimization_barrier_slice_sinker.h"

#include <cstdint>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_casting_utils.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/ir/hlo_opcode.h"

namespace xla {
namespace gpu {
namespace {

bool MayUpdateInPlace(const HloInstruction* user, const HloInstruction* value) {
  switch (user->opcode()) {
    case HloOpcode::kDynamicUpdateSlice:
    case HloOpcode::kScatter:
      return user->operand(0) == value;
    case HloOpcode::kWhile:
    case HloOpcode::kConditional:
    case HloOpcode::kCall:
      return true;
    default:
      break;
  }
  if (const auto* callable = DynCast<HloCallableInstruction>(user)) {
    for (const auto& [output, operand] :
         callable->output_to_operand_aliasing()) {
      if (user->operand(operand.first) == value) {
        return true;
      }
    }
  }
  return false;
}

// Whether `value` is a parameter of its computation or an element of one,
// through tuples, that nothing on the way may update in place.
bool IsUnchangedParameterOrElement(const HloInstruction* value) {
  while (true) {
    if (absl::c_any_of(value->users(), [&](const HloInstruction* user) {
          return MayUpdateInPlace(user, value);
        })) {
      return false;
    }
    if (value->opcode() == HloOpcode::kParameter) {
      return true;
    }
    if (value->opcode() != HloOpcode::kGetTupleElement) {
      return false;
    }
    const HloInstruction* tuple = value->operand(0);
    value = tuple->opcode() == HloOpcode::kTuple
                ? tuple->operand(value->tuple_index())
                : tuple;
  }
}

// The slice feeding a barrier's tuple operand, then the reshapes and bitcasts
// after it; empty when it cannot move.
std::vector<HloInstruction*> SliceChain(HloInstruction* operand) {
  std::vector<HloInstruction*> chain;
  HloInstruction* current = operand;
  while (HloPredicateIsOp<HloOpcode::kReshape, HloOpcode::kBitcast>(current)) {
    chain.push_back(current);
    current = current->mutable_operand(0);
  }
  if (!HloPredicateIsOp<HloOpcode::kDynamicSlice, HloOpcode::kSlice>(current)) {
    return {};
  }
  chain.push_back(current);
  for (const HloInstruction* instruction : chain) {
    if (instruction->user_count() != 1 ||
        instruction->HasControlDependencies()) {
      return {};
    }
  }
  if (!IsUnchangedParameterOrElement(current->operand(0))) {
    return {};
  }
  absl::c_reverse(chain);
  return chain;
}

absl::StatusOr<bool> SinkSlices(HloInstruction* barrier) {
  HloInstruction* tuple = barrier->mutable_operand(0);
  if (tuple->opcode() != HloOpcode::kTuple || tuple->user_count() != 1) {
    return false;
  }
  for (const HloInstruction* user : barrier->users()) {
    if (user->opcode() != HloOpcode::kGetTupleElement ||
        user->HasControlDependencies()) {
      return false;
    }
  }
  std::vector<HloInstruction*> operands(tuple->operands().begin(),
                                        tuple->operands().end());
  absl::flat_hash_map<int64_t, std::vector<HloInstruction*>> chains;
  for (int64_t i = 0; i < tuple->operand_count(); ++i) {
    std::vector<HloInstruction*> chain = SliceChain(tuple->mutable_operand(i));
    if (chain.empty()) {
      continue;
    }
    operands[i] = chain.front()->mutable_operand(0);
    chains[i] = std::move(chain);
  }
  if (chains.empty()) {
    return false;
  }

  HloComputation* computation = barrier->parent();
  HloInstruction* new_tuple =
      computation->AddInstruction(HloInstruction::CreateTuple(operands));
  HloInstruction* new_barrier =
      computation->AddInstruction(HloInstruction::CreateUnary(
          new_tuple->shape(), HloOpcode::kOptimizationBarrier, new_tuple));
  new_barrier->set_metadata(barrier->metadata());
  new_barrier->set_frontend_attributes(barrier->frontend_attributes());
  ABSL_RETURN_IF_ERROR(new_barrier->CopyAllControlDepsFrom(barrier));
  ABSL_RETURN_IF_ERROR(barrier->DropAllControlDeps());

  std::vector<HloInstruction*> users(barrier->users().begin(),
                                     barrier->users().end());
  for (HloInstruction* user : users) {
    const int64_t index = user->tuple_index();
    HloInstruction* value = computation->AddInstruction(
        HloInstruction::CreateGetTupleElement(new_barrier, index));
    value->set_metadata(user->metadata());
    if (auto it = chains.find(index); it != chains.end()) {
      for (const HloInstruction* instruction : it->second) {
        std::vector<HloInstruction*> new_operands(
            instruction->operands().begin(), instruction->operands().end());
        new_operands[0] = value;
        value = computation->AddInstruction(instruction->CloneWithNewOperands(
            instruction->shape(), new_operands));
      }
    }
    ABSL_RETURN_IF_ERROR(user->ReplaceAllUsesWith(value));
    ABSL_RETURN_IF_ERROR(computation->RemoveInstruction(user));
  }
  ABSL_RETURN_IF_ERROR(
      computation->RemoveInstructionAndUnusedOperands(barrier));
  return true;
}

}  // namespace

absl::StatusOr<bool> OptimizationBarrierSliceSinker::RunImpl(
    HloModule* module,
    const absl::flat_hash_set<absl::string_view>& execution_threads) {
  bool changed = false;
  for (HloComputation* computation :
       module->MakeNonfusionComputations(execution_threads)) {
    std::vector<HloInstruction*> barriers;
    for (HloInstruction* instruction : computation->instructions()) {
      if (instruction->opcode() == HloOpcode::kOptimizationBarrier) {
        barriers.push_back(instruction);
      }
    }
    for (HloInstruction* barrier : barriers) {
      ABSL_ASSIGN_OR_RETURN(bool sunk, SinkSlices(barrier));
      changed |= sunk;
    }
  }
  return changed;
}

}  // namespace gpu
}  // namespace xla
