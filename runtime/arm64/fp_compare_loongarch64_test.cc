// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cstring>
#include <memory>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
#include "fp_compare_oracle.inc"
class FpCompareOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(FpCompareOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  const auto& test = kCompareOracle[GetParam()];
  for (unsigned mode = 0; mode < 3; ++mode) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned alias = 0; alias < 3; ++alias) {
      uint32_t word = test.code[alias];
      const GuestAddr pc = ToGuestAddr(&word);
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
      for (unsigned fz = 0; fz < 2; ++fz)
        for (unsigned l = 0; l < 26; ++l)
          for (unsigned r = 0; r < 26; ++r) {
            if (test.conditional && r != (l * 7 + 3) % 26) continue;
            for (unsigned flags = 0; flags < (test.conditional ? 16 : 1); ++flags) {
              ThreadState state{};
              const auto lhs = kCompareValues[test.width == 64][l];
              const auto rhs = kCompareValues[test.width == 64][r];
              for (unsigned n : {0u, 1u, 31u}) memcpy(&state.cpu.v[n], &lhs, 8);
              for (unsigned m : {2u, 30u}) memcpy(&state.cpu.v[m], &rhs, 8);
              state.cpu.flags = flags;
              state.cpu.cached_fpcr = fz << 24;
              state.cpu.emulated_fpsr = 0x08000002;
              state.cpu.insn_addr = pc;
              SetResidence(state, kOutsideGeneratedCode);
              const CPUState initial = state.cpu;
              if (!mode)
                InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
              else
                berberis_RunGeneratedCode(&state, AsHostCode(exec->GetHostCodeAddr()));
              hash = (hash ^ (uint64_t{state.cpu.flags} << 28)) * 1099511628211ULL;
              hash = (hash ^ state.cpu.emulated_fpsr) * 1099511628211ULL;
              ASSERT_EQ(memcmp(state.cpu.v, initial.v, sizeof(state.cpu.v)), 0);
              ASSERT_EQ(memcmp(state.cpu.x, initial.x, sizeof(state.cpu.x)), 0);
              ASSERT_EQ(state.cpu.insn_addr, pc + 4);
            }
          }
    }
    ASSERT_EQ(hash, test.hash) << test.name << " mode=" << mode;
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms,
                         FpCompareOracleTest,
                         testing::Range(0u, unsigned(std::size(kCompareOracle))));
TEST(FpCompareTest, ConsumesAndReplacesLbtFlagsInMixedRegions) {
  InitHostEntries();
  for (const auto& test : kCompareOracle)
    for (unsigned mode = 0; mode < 4; ++mode) {
      std::array<uint32_t, 3> words = {0xeb09011f, test.code[0], 0x9a8700c5};
      const auto pc = ToGuestAddr(words.data());
      ThreadState expected{};
      expected.cpu.x[6] = 123;
      expected.cpu.x[7] = 456;
      expected.cpu.x[8] = 7;
      expected.cpu.x[9] = mode;
      const uint64_t lhs = kCompareValues[test.width == 64][mode + 9];
      const uint64_t rhs = kCompareValues[test.width == 64][mode + 10];
      memcpy(&expected.cpu.v[1], &lhs, 8);
      memcpy(&expected.cpu.v[2], &rhs, 8);
      expected.cpu.insn_addr = pc;
      const auto initial = expected.cpu;
      InterpretBatch(
          &expected, words.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + words.size() * 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mode & 1;
      params.enable_lbt = mode & 2;
      params.enable_integer_ir = true;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      ASSERT_TRUE(ok) << test.name;
      ASSERT_EQ(end, params.end_pc);
      ScopedExecRegion exec(&code);
      ThreadState actual{};
      actual.cpu = initial;
      SetResidence(actual, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
      EXPECT_EQ(actual.cpu.flags, expected.cpu.flags) << test.name;
      EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr) << test.name;
      EXPECT_EQ(memcmp(actual.cpu.x, expected.cpu.x, sizeof(actual.cpu.x)), 0) << test.name;
    }
}

#include "vector_fcvt_oracle.inc"
class VectorFcvtOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(VectorFcvtOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  const auto& test = kVectorFcvtOracle[GetParam()];
  constexpr unsigned count = std::size(kVectorFcvtValues[0]);
  for (unsigned mode = 0; mode < 3; ++mode) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned alias = 0; alias < 3; ++alias) {
      uint32_t word = test.code[alias];
      const GuestAddr pc = ToGuestAddr(&word);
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
      for (unsigned control = 0; control < 16; ++control)
        for (unsigned seed = 0; seed < count; ++seed) {
          ThreadState state{};
          uint64_t src[2]{};
          for (unsigned lane = 0; lane < 128 / test.width; ++lane) {
            const auto value = kVectorFcvtValues[test.width == 64][(seed + lane * 17) % count];
            if (test.width == 64)
              src[lane] = value;
            else
              src[lane / 2] |= value << ((lane % 2) * 32);
          }
          memcpy(&state.cpu.v[0], src, 16);
          memcpy(&state.cpu.v[1], src, 16);
          memset(&state.cpu.v[31], 255, 16);
          state.cpu.flags = 0xb;
          state.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
          state.cpu.emulated_fpsr = 0x08000002;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          const CPUState initial = state.cpu;
          if (!mode)
            InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
          else
            berberis_RunGeneratedCode(&state, AsHostCode(exec->GetHostCodeAddr()));
          for (unsigned reg : {0u, 1u, 31u}) {
            uint64_t value[2];
            memcpy(value, &state.cpu.v[reg], 16);
            for (auto x : value) hash = (hash ^ x) * 1099511628211ULL;
          }
          hash = (hash ^ (uint64_t{state.cpu.flags} << 28)) * 1099511628211ULL;
          hash = (hash ^ state.cpu.emulated_fpsr) * 1099511628211ULL;
          for (unsigned reg = 0; reg < 32; ++reg)
            if (reg != (word & 31)) ASSERT_EQ(state.cpu.v[reg], initial.v[reg]);
          ASSERT_EQ(memcmp(state.cpu.x, initial.x, sizeof(state.cpu.x)), 0);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4);
        }
    }
    ASSERT_EQ(hash, test.hash) << test.name << " mode=" << mode;
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms,
                         VectorFcvtOracleTest,
                         testing::Range(0u, unsigned(std::size(kVectorFcvtOracle))));

#include "scalar_fcvt_oracle.inc"
class ScalarFcvtOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(ScalarFcvtOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  const auto& test = kScalarFcvtOracle[GetParam()];
  constexpr unsigned count = std::size(kScalarFcvtValues[0]);
  for (unsigned mode = 0; mode < 3; ++mode) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned alias = 0; alias < 3; ++alias) {
      uint32_t word = test.code[alias];
      const GuestAddr pc = ToGuestAddr(&word);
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
      for (unsigned control = 0; control < 16; ++control)
        for (unsigned seed = 0; seed < count; ++seed) {
          ThreadState state{};
          uint64_t src[2]{};
          for (unsigned lane = 0; lane < 128 / test.width; ++lane) {
            const auto value = kScalarFcvtValues[test.width == 64][(seed + lane * 17) % count];
            if (test.width == 64)
              src[lane] = value;
            else
              src[lane / 2] |= value << ((lane % 2) * 32);
          }
          memcpy(&state.cpu.v[0], src, 16);
          memcpy(&state.cpu.v[1], src, 16);
          memcpy(&state.cpu.v[31], src, 16);
          state.cpu.x[10] = 0x1122;
          state.cpu.x[11] = 0x3344;
          state.cpu.flags = 0xb;
          state.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
          state.cpu.emulated_fpsr = 0x08000002;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          const CPUState initial = state.cpu;
          if (!mode)
            InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
          else
            berberis_RunGeneratedCode(&state, AsHostCode(exec->GetHostCodeAddr()));
          for (unsigned reg : {0u, 1u, 31u}) {
            uint64_t value[2];
            memcpy(value, &state.cpu.v[reg], 16);
            for (auto x : value) hash = (hash ^ x) * 1099511628211ULL;
          }
          hash = (hash ^ (uint64_t{state.cpu.flags} << 28)) * 1099511628211ULL;
          hash = (hash ^ state.cpu.emulated_fpsr) * 1099511628211ULL;
          hash = (hash ^ state.cpu.x[10]) * 1099511628211ULL;
          hash = (hash ^ state.cpu.x[11]) * 1099511628211ULL;
          ASSERT_EQ(memcmp(state.cpu.v, initial.v, sizeof(state.cpu.v)), 0);
          for (unsigned reg = 0; reg < 31; ++reg)
            if (reg != (word & 31)) ASSERT_EQ(state.cpu.x[reg], initial.x[reg]);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4);
        }
    }
    ASSERT_EQ(hash, test.hash) << test.name << " mode=" << mode;
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms,
                         ScalarFcvtOracleTest,
                         testing::Range(0u, unsigned(std::size(kScalarFcvtOracle))));

TEST(FpCompareTest, ScalarConversionColdPathsRefreshMappedGprsAndReturnAcrossLargeRegions) {
  InitHostEntries();
  std::vector<uint32_t> words(256, 0x1e390020);           // FCVTZU W0,S1
  words.insert(words.begin(), {0x8b000002, 0x8b000003});  // read X0 before its writes
  words.insert(words.end(), {0x8b000004, 0x8b000005});    // read the final converted X0
  const auto pc = ToGuestAddr(words.data());
  for (bool mapping : {false, true}) {
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = pc + words.size() * 4;
    params.allow_dispatch = false;
    params.enable_integer_ir = true;
    params.enable_reg_mapping = mapping;
    auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
    ASSERT_TRUE(ok);
    ASSERT_EQ(end, params.end_pc);
    ScopedExecRegion exec(&code);
    for (uint32_t bits : {0x40000000u, 0x40200000u, 1u, 0x7fc00001u, 0x4f800000u, 0xcf000000u})
      for (unsigned fz : {0u, 1u << 24}) {
        ThreadState expected{}, actual{};
        expected.cpu.x[0] = 0x1234;
        expected.cpu.v[1] = bits;
        expected.cpu.cached_fpcr = fz;
        expected.cpu.emulated_fpsr = 0x08000002;
        expected.cpu.insn_addr = pc;
        actual.cpu = expected.cpu;
        InterpretBatch(
            &expected, words.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
        SetResidence(actual, kOutsideGeneratedCode);
        berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
        EXPECT_EQ(actual.cpu.insn_addr, expected.cpu.insn_addr);
        EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
        EXPECT_EQ(memcmp(actual.cpu.x, expected.cpu.x, sizeof(actual.cpu.x)), 0);
      }
  }
}

TEST(FpCompareTest, DistantColdStubReturnsAcrossLargeConversionRegion) {
  InitHostEntries();
  // Shared vector-conversion bodies are much smaller now. Keep the actual
  // long-distance branch requirement instead of relaxing the size check.
  std::vector<uint32_t> words(1024, 0x4ea1b820);  // FCVTZS V0.4S, V1.4S
  words.front() = 0x1e222020;                    // FCMP S1,S2
  const auto pc = ToGuestAddr(words.data());
  for (unsigned mode = 0; mode < 4; ++mode) {
    ThreadState expected{};
    const uint64_t lhs = mode & 1 ? 1 : 0x7fc00001;  // subnormal / qNaN
    memcpy(&expected.cpu.v[1], &lhs, 8);
    expected.cpu.cached_fpcr = (mode & 1) << 24;
    expected.cpu.insn_addr = pc;
    const auto initial = expected.cpu;
    InterpretBatch(
        &expected, words.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = pc + words.size() * 4;
    params.allow_dispatch = false;
    params.enable_reg_mapping = mode & 2;
    auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
    ASSERT_TRUE(ok);
    ASSERT_EQ(end, params.end_pc);
    ASSERT_GT(code.install_size(), 128u * 1024);
    ScopedExecRegion exec(&code);
    ThreadState actual{};
    actual.cpu = initial;
    SetResidence(actual, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
    EXPECT_EQ(actual.cpu.flags, expected.cpu.flags);
    EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
    EXPECT_EQ(actual.cpu.v[0], expected.cpu.v[0]);
    EXPECT_EQ(actual.cpu.insn_addr, params.end_pc);
  }
}

TEST(ScalarFcvtHotpathTest, SharedColdBodiesKeepPerSiteRegistersAndSignedness) {
  InitHostEntries();
  std::vector<uint32_t> words;
  for (unsigned i = 0; i < 32; ++i) {
    // Include WZR, mixed signedness, and different input/output registers.
    words.push_back(0x1e380000u | ((i & 1) << 16) | ((i % 4) << 5) | i);
  }
  const auto pc = ToGuestAddr(words.data());
  LiteTranslateParams p;
  p.end_pc = pc + words.size() * 4;
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, p)));
  ScopedExecRegion exec(&code);
  for (unsigned control = 0; control < 16; ++control)
    for (auto bits : kScalarFcvtValues[0]) {
      ThreadState expected{}, actual{};
      actual.cpu.v[0] = bits;
      actual.cpu.v[1] = 0x40200000;  // Ordinary fractional hot path.
      actual.cpu.v[2] = bits ^ 0x80000000u;
      actual.cpu.v[3] = 0x7fc00001;  // Always cold.
      actual.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
      actual.cpu.emulated_fpsr = 0x8000002;
      actual.cpu.insn_addr = pc;
      expected.cpu = actual.cpu;
      InterpretBatch(
          &expected, words.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
      SetResidence(actual, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
      EXPECT_EQ(memcmp(actual.cpu.x, expected.cpu.x, sizeof(actual.cpu.x)), 0);
      EXPECT_EQ(memcmp(actual.cpu.v, expected.cpu.v, sizeof(actual.cpu.v)), 0);
      EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
      EXPECT_EQ(actual.cpu.insn_addr, expected.cpu.insn_addr);
    }
}

TEST(ScalarFcvtHotpathTest, PreservesHostFcsrAndGuestState) {
  InitHostEntries();
  for (uint32_t word : {0x1e38002au, 0x1e39002au}) {
    const auto pc = ToGuestAddr(&word);
    LiteTranslateParams p;
    p.end_pc = pc + 4;
    p.allow_dispatch = false;
    MachineCode code;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, p)));
    ScopedExecRegion exec(&code);
    for (unsigned control = 0; control < 16; ++control)
      for (auto bits : kScalarFcvtValues[0]) {
        ThreadState expected{}, state{};
        state.cpu.v[1] = bits;
        state.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
        state.cpu.emulated_fpsr = 0x8000002;
        state.cpu.insn_addr = pc;
        expected.cpu = state.cpu;
        InterpretInsn(&expected);
        SetResidence(state, kOutsideGeneratedCode);
        uint64_t saved, after;
        // All trap enables, varying rounding, and unrelated sticky flags.
        const uint64_t sentinel = (uint64_t{control & 3} << 8) | 0x14001f;
        asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                     : "=&r"(saved)
                     : "r"(sentinel)
                     : "memory");
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                     : "=&r"(after)
                     : "r"(saved)
                     : "memory");
        EXPECT_EQ(after, sentinel);
        EXPECT_EQ(state.cpu.x[10], expected.cpu.x[10]);
        EXPECT_EQ(state.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
        EXPECT_TRUE(state.cpu.v[1] == expected.cpu.v[1]);
        EXPECT_EQ(state.cpu.insn_addr, pc + 4);
      }
  }
}

}  // namespace
}  // namespace berberis
