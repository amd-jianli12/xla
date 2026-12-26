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
// its data, laid out in program order from the start of MORI's data area. Sites
// outside the operators' support (dtype, shapes, one replica group of every
// partition) or past the workspace stay as they are.
class MoriFusedFsdp : public HloModulePass {
 public:
  struct Options {
    int64_t workspace_bytes;     // MORI's workspace for the operators' data
    int64_t max_slots;           // control slots
    bool rotate_forward = true;  // a forward loop's gathers a layer ahead
    // A backward loop's gathers a layer ahead below this many tokens per GPU
    // (the gathered GEMMs' M; 0: never).
    int64_t rotate_backward_below = 4096;
    // In a rotated backward loop, the next layer's gathers of this many last
    // sites (whose data gradients come last in a layer) start after their own
    // weight gradients' reduce-scatters finish, not before the next site's
    // data gradient.
    int64_t late_backward_gathers = 2;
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

// The most tokens per GPU (the M) of the module's gathered GEMMs on MORI's
// fused operators, or 0 without any.
int64_t MoriFusedTokensPerGpu(const HloModule& module);

// Whether the module's while loops keep the unrolling (double buffering) its
// options ask for with MORI's fused operators: always with
// xla_gpu_experimental_mori_fused_unroll_loops, else when the gathered GEMMs
// take fewer tokens per GPU than ..._unroll_below_tokens. Unrolling speeds the
// steps with short GEMMs up and slows the ones with long GEMMs down.
bool MoriFusedKeepsUnrolling(const HloModule& module);

// Keeps XLA's small asynchronous collectives (up to 1 MiB of results) off
// MORI's fused operators: each starts after every mori_fused_op call (or fusion
// wrapping one) of its computation that it is not already ordered with, so it
// overlaps XLA's own work rather than MORI's GEMMs and the drains that spin on
// peers. Large collectives still overlap MORI's calls. Runs right before
// scheduling, after the collectives are asynchronous and the loops unrolled.
class MoriFusedFsdpCollectives : public HloModulePass {
 public:
  absl::string_view name() const override {
    return "mori-fused-fsdp-collectives";
  }

 protected:
  absl::StatusOr<bool> RunImpl(
      HloModule* module,
      const absl::flat_hash_set<absl::string_view>& execution_threads) override;
};

}  // namespace gpu
}  // namespace xla

#endif  // XLA_BACKENDS_GPU_TRANSFORMS_MORI_FUSED_FSDP_H_
