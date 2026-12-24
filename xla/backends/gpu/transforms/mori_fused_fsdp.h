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

#ifndef XLA_BACKENDS_GPU_TRANSFORMS_MORI_FUSED_FSDP_H_
#define XLA_BACKENDS_GPU_TRANSFORMS_MORI_FUSED_FSDP_H_

#include <cstdint>

#include "absl/container/flat_hash_set.h"
#include "absl/status/statusor.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/pass/hlo_pass_interface.h"

namespace xla {
namespace gpu {

// Rewrites FSDP's all-gather -> dot pairs into MORI's fused operators: an
// all-gather of a weight sharded on its first axis, feeding a dot that
// contracts the gathered rows (the forward, x @ W) or columns (the data
// gradient, dy @ W^T), becomes a mori_fused_op "gather_start" custom call on
// the shard and a mori_fused_op "matmul_gathered" or "matmul_gathered_t" call
// that runs the GEMM on the gathered weight as it lands. The weight gradient,
// a dot contracting every dimension but the last of h and dy, all-reduced over
// every partition and sliced to this rank's rows, becomes an "rs_start" (the
// GEMM, its tiles' bands sent as they finish) and an "rs_done" (this rank's
// band reduced), placed around the data gradient of the same layer. Each
// rewritten site gets a region of MORI's workspace: a control slot and room for
// its data, laid out after the control area in program order. Sites outside
// the operators' support (dtype, shapes, one replica group of every partition)
// or past the workspace stay as they are.
class MoriFusedFsdp : public HloModulePass {
 public:
  static constexpr int kRotateForward = 1;   // loops of forward GEMMs
  static constexpr int kRotateBackward = 2;  // loops of data gradients

  struct Options {
    int64_t workspace_bytes;  // the workspace mori.jax.cco.init allocates
    int64_t control_area;     // its control slots and queue state, from 0
    int64_t max_slots;        // control slots
    // The loops whose gathers start a layer ahead (bits): kRotateForward,
    // kRotateBackward.
    int rotate_loops = kRotateForward | kRotateBackward;
    // Backward loops rotate only below this many tokens per GPU (the gathered
    // GEMMs' M).
    int64_t rotate_backward_below = 4096;
  };

  explicit MoriFusedFsdp(Options options) : options_(options) {}

  absl::string_view name() const override { return "mori-fused-fsdp"; }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;

 private:
  Options options_;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_TRANSFORMS_MORI_FUSED_FSDP_H_
