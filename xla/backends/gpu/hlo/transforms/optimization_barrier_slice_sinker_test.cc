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

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "absl/status/status_macros.h"
#include "absl/strings/string_view.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/testlib/hlo_hardware_independent_test_base.h"
#include "xla/hlo/testlib/pattern_matcher_gmock.h"
#include "xla/service/pattern_matcher.h"

namespace xla {
namespace gpu {
namespace {

namespace m = ::xla::match;

using OptimizationBarrierSliceSinkerTest = HloHardwareIndependentTestBase;

// A scan's backward body: each step's slice of a stacked residual passes
// through the rematerialization's barrier, the stack itself through the loop.
constexpr absl::string_view kBackwardBody = R"(
HloModule m

add {
  l = f32[] parameter(0)
  r = f32[] parameter(1)
  ROOT s = f32[] add(l, r)
}

body {
  p = (s32[], f32[4,8,16], f32[8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  stack = f32[4,8,16] get-tuple-element(p), index=1
  acc = f32[8] get-tuple-element(p), index=2
  c0 = s32[] constant(0)
  ds = f32[1,8,16] dynamic-slice(stack, i, c0, c0), dynamic_slice_sizes={1,8,16}
  slice = f32[8,16] reshape(ds)
  t = (f32[8,16], f32[8]) tuple(slice, acc)
  b = (f32[8,16], f32[8]) opt-barrier(t)
  x = f32[8,16] get-tuple-element(b), index=0
  a = f32[8] get-tuple-element(b), index=1
  zero = f32[] constant(0)
  sum = f32[8] reduce(x, zero), dimensions={1}, to_apply=add
  next_acc = f32[8] add(a, sum)
  c1 = s32[] constant(1)
  next_i = s32[] add(i, c1)
  ROOT r = (s32[], f32[4,8,16], f32[8]) tuple(next_i, stack, next_acc)
}

cond {
  p = (s32[], f32[4,8,16], f32[8]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  n = s32[] constant(4)
  ROOT lt = pred[] compare(i, n), direction=LT
}

ENTRY e {
  stack = f32[4,8,16] parameter(0)
  acc = f32[8] parameter(1)
  c0 = s32[] constant(0)
  init = (s32[], f32[4,8,16], f32[8]) tuple(c0, stack, acc)
  ROOT w = (s32[], f32[4,8,16], f32[8]) while(init), condition=cond, body=body
}
)";

TEST_F(OptimizationBarrierSliceSinkerTest, MovesSliceToBarrierUsers) {
  ASSERT_OK_AND_ASSIGN(auto module,
                       ParseAndReturnVerifiedModule(kBackwardBody));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierSliceSinker().Run(module.get()));
  EXPECT_TRUE(changed);
  HloComputation* body = module->GetComputationWithName("body");
  const HloInstruction* barrier = nullptr;
  EXPECT_THAT(
      body->GetInstructionWithName("sum")->operand(0),
      GmockMatch(m::Reshape(m::DynamicSlice(
          m::GetTupleElement(
              m::OptimizationBarrier(
                  &barrier, m::Tuple(m::GetTupleElement(m::Parameter(0), 1),
                                     m::GetTupleElement(m::Parameter(0), 2))),
              0),
          m::GetTupleElement(m::Parameter(0), 0), m::Constant(),
          m::Constant()))));
  EXPECT_THAT(body->GetInstructionWithName("next_acc")->operand(0),
              GmockMatch(m::GetTupleElement(m::Op().Is(barrier), 1)));
  int barriers = 0;
  for (const HloInstruction* instruction : body->instructions()) {
    barriers += instruction->opcode() == HloOpcode::kOptimizationBarrier;
  }
  EXPECT_EQ(barriers, 1);
}

TEST_F(OptimizationBarrierSliceSinkerTest, MovesSliceOfWidenedLoopState) {
  // A pass that widened the loop state re-narrows it with a tuple of the
  // parameter's elements, which the slice reads through.
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p = (s32[], f32[4,8,16], f32[2]) parameter(0)
  i = s32[] get-tuple-element(p), index=0
  wide_stack = f32[4,8,16] get-tuple-element(p), index=1
  narrow = (s32[], f32[4,8,16]) tuple(i, wide_stack)
  stack = f32[4,8,16] get-tuple-element(narrow), index=1
  c0 = s32[] constant(0)
  ds = f32[1,8,16] dynamic-slice(stack, i, c0, c0), dynamic_slice_sizes={1,8,16}
  slice = f32[8,16] reshape(ds)
  t = (f32[8,16]) tuple(slice)
  b = (f32[8,16]) opt-barrier(t)
  ROOT x = f32[8,16] get-tuple-element(b), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierSliceSinker().Run(module.get()));
  EXPECT_TRUE(changed);
  EXPECT_THAT(module->entry_computation()->root_instruction(),
              GmockMatch(m::Reshape(m::DynamicSlice(
                  m::GetTupleElement(m::OptimizationBarrier(m::Tuple(
                                         m::GetTupleElement(m::Tuple(), 1))),
                                     0),
                  m::GetTupleElement(m::Parameter(0), 0), m::Constant(),
                  m::Constant()))));
}

TEST_F(OptimizationBarrierSliceSinkerTest, KeepsSliceOfValueUpdatedInPlace) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  stack = f32[4,8,16] parameter(0)
  i = s32[] parameter(1)
  update = f32[1,8,16] parameter(2)
  c0 = s32[] constant(0)
  ds = f32[1,8,16] dynamic-slice(stack, i, c0, c0), dynamic_slice_sizes={1,8,16}
  slice = f32[8,16] reshape(ds)
  t = (f32[8,16]) tuple(slice)
  b = (f32[8,16]) opt-barrier(t)
  x = f32[8,16] get-tuple-element(b), index=0
  updated = f32[4,8,16] dynamic-update-slice(stack, update, i, c0, c0)
  ROOT r = (f32[8,16], f32[4,8,16]) tuple(x, updated)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierSliceSinker().Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(OptimizationBarrierSliceSinkerTest, KeepsSliceOfComputedValue) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  p = f32[4,8,16] parameter(0)
  i = s32[] parameter(1)
  stack = f32[4,8,16] negate(p)
  c0 = s32[] constant(0)
  ds = f32[1,8,16] dynamic-slice(stack, i, c0, c0), dynamic_slice_sizes={1,8,16}
  slice = f32[8,16] reshape(ds)
  t = (f32[8,16]) tuple(slice)
  b = (f32[8,16]) opt-barrier(t)
  ROOT x = f32[8,16] get-tuple-element(b), index=0
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierSliceSinker().Run(module.get()));
  EXPECT_FALSE(changed);
}

TEST_F(OptimizationBarrierSliceSinkerTest, KeepsSliceWithOtherUsers) {
  constexpr absl::string_view kHlo = R"(
HloModule m

ENTRY e {
  stack = f32[4,8,16] parameter(0)
  i = s32[] parameter(1)
  c0 = s32[] constant(0)
  ds = f32[1,8,16] dynamic-slice(stack, i, c0, c0), dynamic_slice_sizes={1,8,16}
  slice = f32[8,16] reshape(ds)
  t = (f32[8,16]) tuple(slice)
  b = (f32[8,16]) opt-barrier(t)
  x = f32[8,16] get-tuple-element(b), index=0
  y = f32[1,8,16] negate(ds)
  ROOT r = (f32[8,16], f32[1,8,16]) tuple(x, y)
}
)";
  ASSERT_OK_AND_ASSIGN(auto module, ParseAndReturnVerifiedModule(kHlo));
  ASSERT_OK_AND_ASSIGN(bool changed,
                       OptimizationBarrierSliceSinker().Run(module.get()));
  EXPECT_FALSE(changed);
}

}  // namespace
}  // namespace gpu
}  // namespace xla
