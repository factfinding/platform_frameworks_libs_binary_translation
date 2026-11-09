// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstring>
#include <memory>
#include <vector>

#include "berberis/assembler/loongarch64.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
#include "antutu_integer_oracle.inc"

class AntutuIntegerOracleTest : public testing::TestWithParam<unsigned> {};
// Split by family, keeping exhaustive immediate/lane coverage in each case.
TEST_P(AntutuIntegerOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  unsigned family = 0;
  for (unsigned index = 0; index < std::size(kAntutuIntegerOracle); ++index) {
    const auto& test = kAntutuIntegerOracle[index];
    if (index && strcmp(test.name, kAntutuIntegerOracle[index - 1].name)) ++family;
    if (family != GetParam()) continue;
    for (unsigned mode = 0; mode < 3; ++mode) {
      uint64_t hash = 14695981039346656037ULL;
      auto mix = [&hash](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
      for (unsigned alias = 0; alias < 5; ++alias) {
        uint32_t word = test.code[alias];
        const GuestAddr pc = ToGuestAddr(&word);
        const unsigned rd = word & 31, rn = (word >> 5) & 31;
        const bool memory = test.group == AntutuIntegerGroup::kMemory;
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
          memcpy(state.cpu.v, kAntutuIntegerVectors[seed], sizeof(state.cpu.v));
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
          if (test.group == AntutuIntegerGroup::kUmov && rd != 31) extra = state.cpu.x[rd];
          if (memory) extra = (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) - base;
          mix(extra);
          mix(uint64_t{state.cpu.flags} << 28);
          mix(state.cpu.emulated_fpsr);
          for (auto byte : bytes) mix(byte);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4) << test.name;
          for (unsigned r = 0; r < 31; ++r)
            if (!(memory && r == rn) && !(test.group == AntutuIntegerGroup::kUmov && r == rd))
              ASSERT_EQ(state.cpu.x[r], initial.x[r]) << test.name << " x" << r;
          if (!memory || rn != 31) ASSERT_EQ(state.cpu.sp, initial.sp);
        }
      }
      ASSERT_EQ(hash, test.hash) << test.name << " index=" << index << " mode=" << mode
                                 << " word=" << std::hex << test.code[0];
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms,
                         AntutuIntegerOracleTest,
                         testing::Range(0u, kAntutuIntegerFamilyCount));

TEST(AntutuIntegerTest, MixedRegionsPreserveAliasedRegisterCaches) {
  InitHostEntries();
  for (const auto& test : kAntutuIntegerOracle) {
    const bool memory = test.group == AntutuIntegerGroup::kMemory;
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
      memcpy(reference.cpu.v, kAntutuIntegerVectors[3], sizeof(reference.cpu.v));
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
        EXPECT_EQ(actual.cpu.emulated_fpsr, reference.cpu.emulated_fpsr) << test.name;
        EXPECT_EQ(actual.cpu.cached_fpcr, initial.cached_fpcr) << test.name;
        EXPECT_EQ(actual.cpu.flags, initial.flags) << test.name;
        EXPECT_EQ(actual.cpu.sp, initial.sp) << test.name;
        EXPECT_EQ(actual.cpu.insn_addr, params.end_pc) << test.name;
      }
    }
  }
}

#include "antutu_fp_oracle.inc"
class AntutuFpOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(AntutuFpOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  const auto& test = kAntutuFpOracle[GetParam()];
  for (unsigned mode = 1; mode < 3; ++mode) {
    for (unsigned alias = 0; alias < 3; ++alias) {
      uint32_t word = test.code[alias];
      std::vector<uint32_t> words;
      if (mode == 2)
        for (unsigned reg : {0u, 1u, 2u, 31u})
          for (unsigned i = 0; i < 3; ++i)
            words.push_back(0x4ea01c00u | (reg << 16) | (reg << 5) | 29u);
      words.push_back(word);
      if (mode == 2)
        for (unsigned i = 0; i < 3; ++i)
          words.push_back(0x4ea01c00u | ((word & 31) << 16) | ((word & 31) << 5) | 30u);
      const GuestAddr pc = ToGuestAddr(words.data());
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + words.size() * 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mode == 2;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      ASSERT_TRUE(ok) << test.name << " " << std::hex << word;
      ASSERT_EQ(end, params.end_pc);
      ScopedExecRegion exec(&code);
      for (unsigned control = 0; control < 64; ++control)
        for (unsigned block = 0; block < 16; ++block) {
          uint64_t hash = 14695981039346656037ULL;
          auto mix = [&](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
          for (unsigned seed = block * 8; seed < block * 8 + 8; ++seed) {
            ThreadState state{};
            for (unsigned reg = 0; reg < 4; ++reg) {
              const unsigned registers[] = {1, 2, 0, 31};
              for (unsigned lane = 0; lane < 128 / test.width; ++lane) {
                const uint64_t value = kAntutuFpValues[test.width == 16 ? 2 : test.width == 64]
                                                      [(seed + lane * 17 + reg * 29) % 128];
                state.cpu.v[registers[reg]] |= __uint128_t{value} << (lane * test.width);
              }
            }
            state.cpu.x[0] = uint64_t(state.cpu.v[1]);
            state.cpu.x[1] = uint64_t(state.cpu.v[2]);
            state.cpu.x[2] = uint64_t(state.cpu.v[0]);
            state.cpu.flags = 0xb;
            state.cpu.cached_fpcr =
                ((control & 3) << 22) | (((control >> 2) & 7) << 24) | ((control >> 5) << 19);
            state.cpu.emulated_fpsr = 0x08000002;
            state.cpu.insn_addr = pc;
            SetResidence(state, kOutsideGeneratedCode);
            if (mode) {
              uint32_t saved, observed;
              const uint32_t sentinel = 0x001f0300;
              asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                           : "=&r"(saved)
                           : "r"(sentinel)
                           : "memory");
              berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
              asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                           : "=&r"(observed)
                           : "r"(saved)
                           : "memory");
              ASSERT_EQ(observed, sentinel) << test.name;
            } else
              InterpretBatch(
                  &state, words.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
            if (mode == 2) ASSERT_EQ(state.cpu.v[30], state.cpu.v[word & 31]) << test.name;

            for (unsigned reg : {0u, 1u, 2u, 31u}) {
              mix(static_cast<uint64_t>(state.cpu.v[reg]));
              mix(static_cast<uint64_t>(state.cpu.v[reg] >> 64));
            }
            mix(state.cpu.x[0]);
            mix(state.cpu.x[1]);
            mix(uint64_t{state.cpu.flags} << 28);
            mix(state.cpu.emulated_fpsr);
            ASSERT_EQ(state.cpu.insn_addr, params.end_pc);
          }
          ASSERT_EQ(hash, test.hash[alias][control][block])
              << test.name << " mode=" << mode << " alias=" << alias << " control=" << control
              << " block=" << block << " code=" << std::hex << word;
        }
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms,
                         AntutuFpOracleTest,
                         testing::Range(0u, unsigned(std::size(kAntutuFpOracle))));

TEST(AntutuCoverageTest, AllObservedOrdinaryInstructionsTranslate) {
  InitHostEntries();
  constexpr uint32_t words[] = {
      0x0f1c94e7, 0x0f1c9610, 0x0f1c9442, 0x2f42a066, 0x6f42a063, 0x6f41a084, 0x6e614866,
      0x2f40a065, 0x6f40a063, 0x6e614844, 0x6f41a042, 0x2e2148c6, 0x0e614883, 0x0e614862,
      0x0f169446, 0x4f169466, 0x0f169487, 0x0e614842, 0x4f1694a7, 0x4e614862, 0x6e214886,
      0x2e214a27, 0x2e214884, 0x6e214844, 0x2e214a76, 0x6e214835, 0x0ea1d802, 0x0f0e9c21,
      0x4e08333f, 0x4e08507f, 0x4e1d527f, 0x0e217805, 0x0f0e9e64, 0x0ea1d840, 0x0e2178e7,
      0x0ea1d820, 0x0f0e9ce5, 0x0ea1da80, 0x0ea1da99, 0x0ea1d8c5, 0x0ea1db59, 0x0ea1da11,
      0x0ea1da05, 0x0ea1d860, 0x0ea1d804, 0x0ea1d867, 0x6e30f841, 0x0ea1da04, 0x0ea1da97,
      0x0ea1d8a7, 0x0ea1d861, 0x0ea1d862, 0x0ea1d8e6, 0x0ea1d890, 0x0e216800, 0x0e217800,
      0x0e216884, 0x0ea1d8d4, 0x0ea1d880, 0x0ea1d866, 0x0ea1d824, 0x0ea1d882, 0x0ea1d812,
      0x2e614801, 0x0ea1db7c, 0x2e614840, 0x0ea1d843, 0x0ea1d891, 0x0ea1da65, 0x0ea1d8c3,
      0x0ea1d8a6, 0x0ea1d883, 0x0ea1d8c4, 0x0e216801, 0x0ea1da23, 0x0ea1d881, 0x0ea1d823,
      0x2e614800, 0x0ea1d845};
  for (auto word : words) {
    MachineCode code;
    LiteTranslateParams params;
    const auto pc = ToGuestAddr(&word);
    params.end_pc = pc + 4;
    params.allow_dispatch = false;
    auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
    EXPECT_TRUE(ok) << std::hex << word;
    EXPECT_EQ(end, pc + 4) << std::hex << word;
  }
}

TEST(AntutuCoverageTest, FarConditionalBranchesExecuteBothPaths) {
  using Assembler = loongarch64::Assembler;
  for (unsigned form = 0; form < 6; ++form)
    for (bool backward : {false, true}) {
      MachineCode code;
      Assembler as(&code);
      auto* target = as.MakeLabel();
      auto* entry = as.MakeLabel();
      as.B(*entry);
      if (backward) {
        as.Bind(target);
        as.LiOptimized(Assembler::a0, 42);
        as.Ret();
        while (as.pc() < (form < 4 ? 131092u : 4194324u))
          as.Ori(Assembler::zero, Assembler::zero, 0);
      }
      as.Bind(entry);
      switch (form) {
        case 0:
          as.Beq(Assembler::a0, Assembler::a1, *target);
          break;
        case 1:
          as.Bne(Assembler::a0, Assembler::a1, *target);
          break;
        case 2:
          as.Bltu(Assembler::a0, Assembler::a1, *target);
          break;
        case 3:
          as.Bgeu(Assembler::a0, Assembler::a1, *target);
          break;
        case 4:
          as.Beqz(Assembler::a0, *target);
          break;
        case 5:
          as.Bnez(Assembler::a0, *target);
          break;
      }
      as.LiOptimized(Assembler::a0, 7);
      as.Ret();
      if (!backward) {
        while (as.pc() < (form < 4 ? 131092u : 4194324u))
          as.Ori(Assembler::zero, Assembler::zero, 0);
        as.Bind(target);
        as.LiOptimized(Assembler::a0, 42);
        as.Ret();
      }
      as.Finalize();
      ScopedExecRegion exec(&code);
      auto fn = reinterpret_cast<uint64_t (*)(uint64_t, uint64_t)>(exec.GetHostCodeAddr());
      for (uint64_t a : std::array<uint64_t, 4>{0, 1, 2, UINT64_MAX})
        for (uint64_t b : std::array<uint64_t, 4>{0, 1, 2, UINT64_MAX}) {
          const bool taken[] = {a == b, a != b, a < b, a >= b, a == 0, a != 0};
          EXPECT_EQ(fn(a, b), taken[form] ? 42u : 7u) << form << " backward=" << backward;
        }
    }
}

#include "antutu_half_oracle.inc"
TEST(AntutuCoverageTest, EveryHalfPatternUnderAllConversionControls) {
  InitHostEntries();
  uint32_t word = 0x0e217820;  // fcvtl v0.4s,v1.4h
  const auto pc = ToGuestAddr(&word);
  MachineCode code;
  LiteTranslateParams params;
  params.end_pc = pc + 4;
  params.allow_dispatch = false;
  auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
  ASSERT_TRUE(ok);
  ScopedExecRegion exec(&code);
  for (unsigned control = 0; control < 16; ++control) {
    uint64_t hash = 14695981039346656037ULL;
    for (uint64_t h = 0; h < 65536; h += 4) {
      ThreadState state{};
      state.cpu.v[1] = h | ((h + 1) << 16) | ((h + 2) << 32) | ((h + 3) << 48);
      state.cpu.cached_fpcr = ((control & 7) << 24) | ((control >> 3) << 19);
      state.cpu.insn_addr = pc;
      SetResidence(state, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      for (uint64_t value : {uint64_t(state.cpu.v[0]),
                             uint64_t(state.cpu.v[0] >> 64),
                             uint64_t(state.cpu.emulated_fpsr)})
        hash = (hash ^ value) * 1099511628211ULL;
    }
    EXPECT_EQ(hash, kAntutuHalfExhaustive[control]) << control;
  }
}

TEST(AntutuCoverageTest, LargeRegionWithOutlinedFpPathsExecutes) {
  InitHostEntries();
  // Shared FP slow paths make 192 repetitions too small to reach a distant
  // conditional branch. Keep exercising the >128 KiB branch relaxation.
  std::vector<uint32_t> words(1024, 0x4e22f420);  // fmax v0.4s,v1.4s,v2.4s
  const auto pc = ToGuestAddr(words.data());
  for (bool mapping : {false, true}) {
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = pc + words.size() * 4;
    params.allow_dispatch = false;
    params.enable_reg_mapping = mapping;
    auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
    ASSERT_TRUE(ok);
    ASSERT_EQ(end, params.end_pc);
    ASSERT_GT(code.install_size(), 131088u);
    ScopedExecRegion exec(&code);
    for (unsigned scenario = 0; scenario < 3; ++scenario) {
      ThreadState expected{};
      expected.cpu.v[1] = scenario == 1 ? __uint128_t{0x7f800001} : __uint128_t{0x3f800000};
      expected.cpu.v[2] = scenario == 2 ? __uint128_t{1} : __uint128_t{0x40000000};
      expected.cpu.cached_fpcr = scenario == 2 ? 1u << 24 : 0;
      expected.cpu.flags = 0xb;
      expected.cpu.emulated_fpsr = 0x08000002;
      expected.cpu.insn_addr = pc;
      ThreadState actual{};
      actual.cpu = expected.cpu;
      SetResidence(actual, kOutsideGeneratedCode);
      SetResidence(expected, kOutsideGeneratedCode);
      InterpretBatch(
          &expected, words.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
      berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
      EXPECT_EQ(memcmp(actual.cpu.v, expected.cpu.v, sizeof(actual.cpu.v)), 0);
      EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
      EXPECT_EQ(actual.cpu.flags, expected.cpu.flags);
      EXPECT_EQ(actual.cpu.insn_addr, params.end_pc);
    }
  }
}

TEST(AntutuCoverageTest, ExactNormalHalfConversionPreservesFlagsAndAliasedHalf) {
  InitHostEntries();
  // Independently representable pairs: -1, +2, +65504, +2^-14.
  const __uint128_t input =
      __uint128_t{0x40000000bf800000ULL} | (__uint128_t{0x38800000477fe000ULL} << 64);
  constexpr uint64_t half = 0x04007bff4000bc00ULL;
  for (bool high : {false, true})
    for (unsigned rd : {0u, 1u}) {
      uint32_t word = 0x0e216820 | rd | (high ? 1u << 30 : 0);
      const auto pc = ToGuestAddr(&word);
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + 4;
      params.allow_dispatch = false;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      ASSERT_TRUE(ok);
      ScopedExecRegion exec(&code);
      for (unsigned control = 0; control < 64; ++control) {
        ThreadState state{};
        state.cpu.v[0] = 0xdeadbeef12345678ULL;
        state.cpu.v[1] = input;
        const auto preserved = static_cast<uint64_t>(state.cpu.v[rd]);
        state.cpu.cached_fpcr =
            ((control & 3) << 22) | (((control >> 2) & 7) << 24) | ((control >> 5) << 19);
        state.cpu.emulated_fpsr = 0x08000083;
        state.cpu.insn_addr = pc;
        SetResidence(state, kOutsideGeneratedCode);
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        EXPECT_EQ(state.cpu.v[rd],
                  high ? (__uint128_t{half} << 64) | preserved : __uint128_t{half});
        EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000083u);
        EXPECT_EQ(state.cpu.insn_addr, pc + 4);
      }
    }
}

}  // namespace
}  // namespace berberis
