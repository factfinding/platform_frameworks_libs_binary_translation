// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstring>
#include <memory>

#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
#include "carry_oracle.inc"
class CarryOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(CarryOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  const auto& test = kCarryOracle[GetParam()];
  for (unsigned mode = 0; mode < 3; ++mode) {
    uint64_t hash = 14695981039346656037ULL;
    for (uint32_t word : test.code) {
      const auto pc = ToGuestAddr(&word);
      std::unique_ptr<ScopedExecRegion> exec;
      if (mode) {
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mode == 2;
        auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
        ASSERT_TRUE(ok) << test.name << " " << std::hex << word;
        ASSERT_EQ(end, pc + 4);
        exec = std::make_unique<ScopedExecRegion>(&code);
      }
      for (unsigned flags = 0; flags < 16; ++flags)
        for (const auto& input : kCarryValues) {
          ThreadState state{};
          state.cpu.x[10] = input[0];
          state.cpu.x[11] = input[1];
          state.cpu.x[12] = 0x5566;
          state.cpu.flags = flags;
          state.cpu.insn_addr = pc;
          state.cpu.sp = 0x1234567890;
          const CPUState initial = state.cpu;
          SetResidence(state, kOutsideGeneratedCode);
          if (!mode)
            InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
          else
            berberis_RunGeneratedCode(&state, AsHostCode(exec->GetHostCodeAddr()));
          for (unsigned r : {10u, 11u, 12u}) hash = (hash ^ state.cpu.x[r]) * 1099511628211ULL;
          hash = (hash ^ (uint64_t{state.cpu.flags} << 28)) * 1099511628211ULL;
          for (unsigned r = 0; r < 31; ++r)
            if (r != (word & 31)) ASSERT_EQ(state.cpu.x[r], initial.x[r]);
          ASSERT_EQ(state.cpu.sp, initial.sp);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4);
          ASSERT_EQ(memcmp(state.cpu.v, initial.v, sizeof(initial.v)), 0);
        }
    }
    EXPECT_EQ(hash, test.hash) << test.name << " mode=" << mode;
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms, CarryOracleTest, testing::Range(0u, 8u));

TEST(CarryTest, ChainAcrossIrAndLbtPreservesFlagsAndCachedRegisters) {
  InitHostEntries();
  // adds x10,x10,x11; adcs x12,x12,x11; sbcs x10,x10,x12;
  // adc x11,x11,xzr; cset x0,cs; eor x1,x10,x11
  const uint32_t words[] = {0xab0b014a, 0xba0b018c, 0xfa0c014a, 0x9a1f016b, 0x9a9f37e0, 0xca0b0141};
  const auto pc = ToGuestAddr(words);
  for (bool ir : {false, true})
    for (bool mapping : {false, true}) {
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + sizeof(words);
      params.allow_dispatch = false;
      params.enable_integer_ir = ir;
      params.enable_reg_mapping = mapping;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      ASSERT_TRUE(ok);
      ASSERT_EQ(end, params.end_pc);
      ScopedExecRegion exec(&code);
      for (const auto& input : kCarryValues) {
        ThreadState expected{}, actual{};
        expected.cpu.x[10] = input[0];
        expected.cpu.x[11] = input[1];
        expected.cpu.x[12] = UINT64_MAX;
        expected.cpu.insn_addr = pc;
        expected.cpu.flags = 0xb;
        actual.cpu = expected.cpu;
        InterpretBatch(
            &expected, std::size(words), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
        SetResidence(actual, kOutsideGeneratedCode);
        berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
        ASSERT_EQ(actual.cpu.insn_addr, expected.cpu.insn_addr);
        ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
        ASSERT_EQ(memcmp(actual.cpu.x, expected.cpu.x, sizeof(actual.cpu.x)), 0);
      }
    }
}
}  // namespace
}  // namespace berberis
