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

#ifndef XLA_BACKENDS_GPU_HLO_TRANSFORMS_OPTIMIZATION_BARRIER_SLICE_SINKER_H_
#define XLA_BACKENDS_GPU_HLO_TRANSFORMS_OPTIMIZATION_BARRIER_SLICE_SINKER_H_

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {
namespace gpu {

// Moves slices across optimization barriers. The backward of a rematerialized
// scan passes each layer's slices of the stacked residuals through an
// optimization barrier, so every slice has to exist as a buffer before the
// barrier: a copy, which neither fusion nor dynamic-slice fusion can fold
// across it. This pass makes the barrier pass the sliced value whole and takes
// the slice, with the reshapes and bitcasts after it, at the barrier's users,
// where a fusion reads it in place and a library call through a dynamic-slice
// fusion.
//
// A slice moves when it and the reshapes and bitcasts after it have no other
// users and no control dependencies, and it slices a parameter of the
// computation or an element of one (also through tuples, as in a loop whose
// state another pass widened), which nothing may update in place (a
// dynamic-update-slice or scatter into it, an operand aliased with an output,
// or a while, conditional or call taking it): the later slice then reads the
// same buffer, and keeps none alive longer.
class OptimizationBarrierSliceSinker : public HloModulePass {
 public:
  absl::string_view name() const override {
    return "optimization-barrier-slice-sinker";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_HLO_TRANSFORMS_OPTIMIZATION_BARRIER_SLICE_SINKER_H_
