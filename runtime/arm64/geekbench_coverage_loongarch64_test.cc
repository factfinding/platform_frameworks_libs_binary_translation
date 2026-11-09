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
#include "geekbench_oracle.inc"

class GeekbenchOracleTest : public testing::TestWithParam<unsigned> {};
// Split by family, keeping exhaustive immediate/lane coverage in each case.
TEST_P(GeekbenchOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  unsigned family = 0;
  for (unsigned index = 0; index < std::size(kGeekbenchOracle); ++index) {
    const auto& test = kGeekbenchOracle[index];
    if (index && strcmp(test.name, kGeekbenchOracle[index - 1].name)) ++family;
    if (family != GetParam()) continue;
    for (unsigned mode = 0; mode < 3; ++mode) {
      uint64_t hash = 14695981039346656037ULL;
      auto mix = [&hash](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
      for (unsigned alias = 0; alias < 5; ++alias) {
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
        for (unsigned seed = 0; seed < std::size(kGeekbenchVectors); ++seed) {
          ThreadState state{};
          for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1122334455667788ULL + r;
          memcpy(state.cpu.v, kGeekbenchVectors[seed], sizeof(state.cpu.v));
          state.cpu.x[0] = 0x1122;
          state.cpu.x[1] = 0x3344;
          state.cpu.sp = 0x123456780;
          state.cpu.flags = 0xb;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          alignas(16) std::array<uint8_t, 128> bytes;
          for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = i * 73 + 19;
          const CPUState initial = state.cpu;
          if (!mode)
            InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
          else
            berberis_RunGeneratedCode(&state, AsHostCode(exec->GetHostCodeAddr()));
          const auto* vectors = reinterpret_cast<const uint64_t*>(state.cpu.v);
          for (unsigned i = 0; i < 64; ++i) mix(vectors[i]);
          mix(0);  // No scalar-register or memory result in this integer SIMD batch.
          mix(uint64_t{state.cpu.flags} << 28);
          mix(state.cpu.emulated_fpsr);
          for (auto byte : bytes) mix(byte);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4) << test.name;
          for (unsigned r = 0; r < 31; ++r)
            ASSERT_EQ(state.cpu.x[r], initial.x[r]) << test.name << " x" << r;
          ASSERT_EQ(state.cpu.sp, initial.sp);
        }
      }
      ASSERT_EQ(hash, test.hash) << test.name << " index=" << index << " mode=" << mode
                                 << " word=" << std::hex << test.code[0];
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms, GeekbenchOracleTest, testing::Range(0u, kGeekbenchFamilyCount));

TEST(GeekbenchTest, MixedRegionsPreserveAliasedRegisterCaches) {
  InitHostEntries();
  for (const auto& test : kGeekbenchOracle) {
    for (unsigned alias = 0; alias < 5; ++alias) {
      // Repeated vector reads make cache selection profitable. Include the
      // instruction after a read and before more reads of its destination.
      const unsigned rd = test.code[alias] & 31;
      std::vector<uint32_t> words(4, 0x4ea01c00u | (rd << 16) | (rd << 5) | 29);
      words.push_back(test.code[alias]);
      for (unsigned i = 0; i < 4; ++i) words.push_back(0x4ea01c00u | (rd << 16) | (rd << 5) | 28);
      const auto pc = ToGuestAddr(words.data());
      ThreadState reference{};
      memcpy(reference.cpu.v, kGeekbenchVectors[3], sizeof(reference.cpu.v));
      reference.cpu.insn_addr = pc;
      reference.cpu.flags = 0xb;
      reference.cpu.emulated_fpsr = 0x08000012;
      reference.cpu.cached_fpcr = 0x01c00000;
      const CPUState initial = reference.cpu;
      InterpretBatch(
          &reference, words.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
      for (bool mapping : {false, true}) {
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + words.size() * 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mapping;
        auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
        ASSERT_TRUE(ok) << test.name;
        ASSERT_EQ(end, params.end_pc);
        ScopedExecRegion exec(&code);
        ThreadState actual{};
        actual.cpu = initial;
        SetResidence(actual, kOutsideGeneratedCode);
        berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
        EXPECT_EQ(memcmp(actual.cpu.v, reference.cpu.v, sizeof(actual.cpu.v)), 0) << test.name;
        EXPECT_EQ(memcmp(actual.cpu.x, reference.cpu.x, sizeof(actual.cpu.x)), 0) << test.name;
        EXPECT_EQ(actual.cpu.emulated_fpsr, initial.emulated_fpsr) << test.name;
        EXPECT_EQ(actual.cpu.cached_fpcr, initial.cached_fpcr) << test.name;
        EXPECT_EQ(actual.cpu.flags, initial.flags) << test.name;
        EXPECT_EQ(actual.cpu.sp, initial.sp) << test.name;
        EXPECT_EQ(actual.cpu.insn_addr, params.end_pc) << test.name;
      }
    }
  }
}

TEST(GeekbenchTest, ObservedAndReservedEncodings) {
  InitHostEntries();
  for (bool mapping : {false, true}) {
    for (uint32_t word : {0x4e602a51u,
                          0x4eb03884u,
                          0x4ea654a5u,
                          0x2f0e4420u,
                          0x4eb03821u,
                          0x5ee28400u,
                          0x4e602a31u,
                          0x5ee18400u,
                          0x4ebe5631u,
                          0x4ea85694u,
                          0x4ebb5673u,
                          0x4ea454a5u,
                          0x4e602883u,
                          0x4e602842u,
                          0x4e607c41u,
                          0x4e607c64u,
                          0x2e247016u,
                          0x2e2470b5u,
                          0x2e267056u,
                          0x2e2670f5u,
                          0x2e2570d5u,
                          0x2e307073u,
                          0x4e602862u,
                          // Adjacent spaces are valid TRN1/MOVI/MVNI, not reserved shift forms.
                          0x4ec02820u,
                          0x0f004420u,
                          0x2f004420u}) {
      MachineCode code;
      const auto pc = ToGuestAddr(&word);
      LiteTranslateParams params;
      params.end_pc = pc + 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      ASSERT_TRUE(ok) << std::hex << word;
      EXPECT_EQ(end, pc + 4);
    }
    for (uint32_t word : {0x0ee02820u,
                          0x4ee02820u,
                          0x0eb03820u,
                          0x4ef03820u,
                          0x0ee25420u,
                          0x5e625420u,
                          0x2f404420u,
                          0x7f084420u,
                          0x2ee27020u,
                          0x4ee27c20u}) {
      MachineCode code;
      const auto pc = ToGuestAddr(&word);
      LiteTranslateParams params;
      params.end_pc = pc + 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      EXPECT_FALSE(ok) << std::hex << word;
    }
  }
}

}  // namespace
}  // namespace berberis
