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
#include "simd_tail_oracle.inc"

class SimdTailOracleTest : public testing::TestWithParam<unsigned> {};
// Split by family, keeping exhaustive immediate/lane coverage in each case.
TEST_P(SimdTailOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  unsigned family = 0;
  for (unsigned index = 0; index < std::size(kSimdTailOracle); ++index) {
    const auto& test = kSimdTailOracle[index];
    if (index && strcmp(test.name, kSimdTailOracle[index - 1].name)) ++family;
    if (family != GetParam()) continue;
    for (unsigned mode = 0; mode < 3; ++mode) {
      uint64_t hash = 14695981039346656037ULL;
      auto mix = [&hash](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
      for (unsigned alias = 0; alias < 5; ++alias) {
        uint32_t word = test.code[alias];
        const GuestAddr pc = ToGuestAddr(&word);
        const unsigned rd = word & 31, rn = (word >> 5) & 31;
        const bool memory = test.group == SimdTailGroup::kMemory;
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
        for (unsigned seed = 0; seed < 8; ++seed) {
          ThreadState state{};
          for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1122334455667788ULL + r;
          memcpy(state.cpu.v, kSimdTailVectors[seed], sizeof(state.cpu.v));
          state.cpu.x[0] = 0x1122;
          state.cpu.x[1] = 0x3344;
          state.cpu.sp = 0x123456780;
          state.cpu.flags = 0xb;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          alignas(16) std::array<uint8_t, 128> bytes;
          for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = i * 73 + 19;
          GuestAddr base = ToGuestAddr(bytes.data() + seed) | (GuestAddr{0xab} << 56);
          if (memory) {
            (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) = base;
            state.cpu.x[9] = 47;
          }
          const CPUState initial = state.cpu;
          if (!mode)
            InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
          else
            berberis_RunGeneratedCode(&state, AsHostCode(exec->GetHostCodeAddr()));
          const auto* vectors = reinterpret_cast<const uint64_t*>(state.cpu.v);
          for (unsigned i = 0; i < 64; ++i) mix(vectors[i]);
          uint64_t extra = 0;
          if (test.group == SimdTailGroup::kUmov && rd != 31) extra = state.cpu.x[rd];
          if (memory) extra = (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) - base;
          mix(extra);
          mix(uint64_t{state.cpu.flags} << 28);
          mix(state.cpu.emulated_fpsr);
          for (auto byte : bytes) mix(byte);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4) << test.name;
          for (unsigned r = 0; r < 31; ++r)
            if (!(memory && r == rn) && !(test.group == SimdTailGroup::kUmov && r == rd))
              ASSERT_EQ(state.cpu.x[r], initial.x[r]) << test.name << " x" << r;
          if (!memory || rn != 31) ASSERT_EQ(state.cpu.sp, initial.sp);
        }
      }
      ASSERT_EQ(hash, test.hash) << test.name << " index=" << index << " mode=" << mode
                                 << " word=" << std::hex << test.code[0];
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms, SimdTailOracleTest, testing::Range(0u, kSimdTailFamilyCount));

TEST(SimdTailTest, MixedRegionsPreserveAliasedRegisterCaches) {
  InitHostEntries();
  for (const auto& test : kSimdTailOracle) {
    const bool memory = test.group == SimdTailGroup::kMemory;
    for (unsigned alias = 0; alias < 5; ++alias) {
      // Repeated vector reads make cache selection profitable. Include the
      // instruction after a read and before more reads of its destination.
      const unsigned rd = test.code[alias] & 31;
      std::vector<uint32_t> words(4, 0x4ea01c00u | (rd << 16) | (rd << 5) | 29);
      words.push_back(test.code[alias]);
      for (unsigned i = 0; i < 4; ++i) words.push_back(0x4ea01c00u | (rd << 16) | (rd << 5) | 28);
      const auto pc = ToGuestAddr(words.data());
      ThreadState reference{};
      alignas(16) std::array<uint8_t, 32> bytes;
      for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = i * 73 + 19;
      if (memory) {
        const unsigned rn = (test.code[alias] >> 5) & 31;
        (rn == 31 ? reference.cpu.sp : reference.cpu.x[rn]) =
            ToGuestAddr(bytes.data()) | 0xab00000000000000ULL;
        reference.cpu.x[9] = 47;
      }
      memcpy(reference.cpu.v, kSimdTailVectors[3], sizeof(reference.cpu.v));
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

TEST(SimdTailTest, AcceptsObservedWordsAndRejectsReservedShiftForms) {
  InitHostEntries();
  for (bool mapping : {false, true}) {
    for (uint32_t word :
         {0x0f281420u, 0x4f90e227u, 0x6f2754c7u, 0x6f2c54b4u, 0x6f2754a6u, 0x0e201800u}) {
      MachineCode code;
      LiteTranslateParams params;
      const auto pc = ToGuestAddr(&word);
      params.end_pc = pc + 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      EXPECT_TRUE(ok) << std::hex << word;
      EXPECT_EQ(end, pc + 4);
    }
    // Q=0 cannot contain 64-bit vector elements; scalar shifts are D-only.
    for (uint32_t word :
         {0x0f401420u, 0x2f401420u, 0x2f405420u, 0x5f201420u, 0x7f201420u, 0x7f205420u}) {
      MachineCode code;
      LiteTranslateParams params;
      const auto pc = ToGuestAddr(&word);
      params.end_pc = pc + 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      EXPECT_FALSE(std::get<0>(TryLiteTranslateRegion(pc, &code, params))) << std::hex << word;
    }
  }
}

}  // namespace
}  // namespace berberis
