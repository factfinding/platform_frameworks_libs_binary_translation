// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <signal.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"
#include "host_fcsr_contract.h"

namespace berberis {
namespace {
#include "math_integer_oracle.inc"

class MathCoverageIntegerOracleTest : public testing::TestWithParam<unsigned> {};
// Split by family, keeping exhaustive immediate/lane coverage in each case.
TEST_P(MathCoverageIntegerOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  unsigned family = 0;
  for (unsigned index = 0; index < std::size(kMathIntegerOracle); ++index) {
    const auto& test = kMathIntegerOracle[index];
    if (index && strcmp(test.name, kMathIntegerOracle[index - 1].name)) ++family;
    if (family != GetParam()) continue;
    for (unsigned mode = 0; mode < 3; ++mode) {
      uint64_t hash = 14695981039346656037ULL;
      auto mix = [&hash](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
      for (unsigned alias = 0; alias < 3; ++alias) {
        uint32_t word = test.code[alias];
        const GuestAddr pc = ToGuestAddr(&word);
        const unsigned rd = word & 31, rn = (word >> 5) & 31;
        const bool memory = test.group == MathIntegerGroup::kMemory;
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
          memcpy(state.cpu.v, kMathIntegerVectors[seed], sizeof(state.cpu.v));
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
          if (test.group == MathIntegerGroup::kUmov && rd != 31) extra = state.cpu.x[rd];
          if (memory) extra = (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) - base;
          mix(extra);
          mix(uint64_t{state.cpu.flags} << 28);
          mix(state.cpu.emulated_fpsr);
          for (auto byte : bytes) mix(byte);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4) << test.name;
          for (unsigned r = 0; r < 31; ++r)
            if (!(memory && r == rn) && !(test.group == MathIntegerGroup::kUmov && r == rd))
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
                         MathCoverageIntegerOracleTest,
                         testing::Range(0u, kMathIntegerFamilyCount));

TEST(LsxCompletionIntegerTest, EveryByteIndexWithOverlappingAndWrappingTables) {
  InitHostEntries();
  for (unsigned count = 1; count <= 4; ++count)
    for (bool full : {false, true})
      for (bool extend : {false, true})
        for (auto regs : {std::array<unsigned, 3>{0, 1, 5}, {5, 1, 5}, {31, 31, 0}, {0, 31, 1}}) {
          const auto [rd, rn, rm] = regs;
          const uint32_t word = 0x0e000000 | (full << 30) | (extend << 12) | ((count - 1) << 13) |
                                (rm << 16) | (rn << 5) | rd;
          for (bool mapping : {false, true}) {
            std::vector<uint32_t> words;
            for (unsigned r : {rn, rm, rd})
              for (unsigned i = 0; i < 4; ++i)
                words.push_back(0x4ea01c00 | (r << 16) | (r << 5) | 20);
            words.push_back(word);
            for (unsigned i = 0; i < 4; ++i)
              words.push_back(0x4ea01c00 | (rd << 16) | (rd << 5) | 21);
            const auto pc = ToGuestAddr(words.data());
            LiteTranslateParams params;
            params.end_pc = pc + words.size() * 4;
            params.allow_dispatch = false;
            params.enable_reg_mapping = mapping;
            MachineCode code;
            ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
            ScopedExecRegion exec(&code);
            for (unsigned base = 0; base < 256; base += full ? 16 : 8) {
              ThreadState expected{};
              auto* bytes = reinterpret_cast<uint8_t*>(expected.cpu.v);
              for (unsigned i = 0; i < sizeof(expected.cpu.v); ++i) bytes[i] = i * 37 + 11;
              for (unsigned i = 0; i < 16; ++i) bytes[rm * 16 + i] = base + i;
              expected.cpu.emulated_fpsr = 0x08000012;
              expected.cpu.flags = 0xb;
              expected.cpu.insn_addr = pc;
              ThreadState actual{};
              actual.cpu = expected.cpu;
              InterpretBatch(
                  &expected, words.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
              SetResidence(actual, kOutsideGeneratedCode);
              berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
              ASSERT_EQ(memcmp(actual.cpu.v, expected.cpu.v, sizeof(actual.cpu.v)), 0)
                  << std::hex << word << " base=" << base << " mapping=" << mapping;
              ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
              ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
              ASSERT_EQ(actual.cpu.insn_addr, params.end_pc);
            }
          }
        }
}

TEST(LsxCompletionIntegerTest, EveryShiftByteAndSaturationBoundary) {
  InitHostEntries();
  for (unsigned size = 0; size < 4; ++size)
    for (bool full : {false, true}) {
      if (size == 3 && !full) continue;
      for (uint32_t base : {0x0e204400u, 0x2e204400u, 0x0e204c00u, 0x2e204c00u})
        for (unsigned alias = 0; alias < 3; ++alias)
          for (bool mapping : {false, true}) {
            const unsigned rd = alias, rn = 1, rm = 2, width = 8u << size;
            const uint32_t word = base | (size << 22) | (full << 30) | (rm << 16) | (rn << 5) | rd;
            std::vector<uint32_t> words;
            for (unsigned reg : {rn, rm, rd})
              for (unsigned i = 0; i < 4; ++i)
                words.push_back(0x4ea01c00 | (reg << 16) | (reg << 5) | 20);
            words.push_back(word);
            for (unsigned i = 0; i < 4; ++i)
              words.push_back(0x4ea01c00 | (rd << 16) | (rd << 5) | 21);
            const auto pc = ToGuestAddr(words.data());
            LiteTranslateParams params;
            params.end_pc = pc + words.size() * 4;
            params.allow_dispatch = false;
            params.enable_reg_mapping = mapping;
            MachineCode code;
            ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
            ScopedExecRegion exec(&code);
            const uint64_t sign = uint64_t{1} << (width - 1);
            for (unsigned shift = 0; shift < 256; ++shift)
              for (uint64_t value :
                   {uint64_t{0}, uint64_t{1}, sign - 1, sign, sign + 1, UINT64_MAX}) {
                ThreadState expected{};
                for (unsigned lane = 0; lane < 128 / width; ++lane) {
                  const uint64_t mask = width == 64 ? UINT64_MAX : (uint64_t{1} << width) - 1;
                  expected.cpu.v[rn] |= __uint128_t{value & mask} << (lane * width);
                  // Upper bits must not influence the signed low-byte count.
                  const uint64_t count = ((0x5aa55aa55aa50000ULL | shift) & mask);
                  expected.cpu.v[rm] |= __uint128_t{count} << (lane * width);
                }
                expected.cpu.emulated_fpsr = shift & 1 ? 0x08000012 : 0x12;
                expected.cpu.flags = 0xb;
                expected.cpu.insn_addr = pc;
                ThreadState actual{};
                actual.cpu = expected.cpu;
                InterpretBatch(&expected,
                               words.size(),
                               nullptr,
                               InterpreterCacheLookupMode::kNonSequentialOnly);
                SetResidence(actual, kOutsideGeneratedCode);
                berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
                ASSERT_EQ(memcmp(actual.cpu.v, expected.cpu.v, sizeof(actual.cpu.v)), 0)
                    << std::hex << word << " shift=" << shift << " value=" << value;
                ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr)
                    << std::hex << word << " shift=" << shift << " value=" << value;
                ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
                ASSERT_EQ(actual.cpu.insn_addr, params.end_pc);
              }
          }
    }
}

TEST(MathCoverageIntegerTest, MixedRegionsPreserveAliasedRegisterCaches) {
  InitHostEntries();
  const char* last = nullptr;
  for (const auto& test : kMathIntegerOracle) {
    const bool memory = test.group == MathIntegerGroup::kMemory;
    if (memory || (last && !strcmp(last, test.name))) continue;
    last = test.name;
    for (unsigned alias = 0; alias < 3; ++alias) {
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
      memcpy(reference.cpu.v, kMathIntegerVectors[3], sizeof(reference.cpu.v));
      reference.cpu.insn_addr = pc;
      reference.cpu.flags = 0xb;
      reference.cpu.emulated_fpsr = 0x08000012;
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
      }
    }
  }
}

#include "math_fp_oracle.inc"
template <typename Oracle>
void CheckMathFpOracle(const Oracle& test, const uint64_t (&values)[2][128]) {
  InitHostEntries();
  for (unsigned mode =
           (strncmp(test.name, "fmax", 4) == 0 || strncmp(test.name, "fmin", 4) == 0) ? 0 : 1;
       mode < 4;
       ++mode) {
    for (unsigned alias = 0; alias < 3; ++alias) {
      uint32_t word = test.code[alias];
      std::vector<uint32_t> words;
      if (mode >= 2)
        for (unsigned reg : {0u, 1u, 2u, 31u})
          for (unsigned i = 0; i < 3; ++i)
            words.push_back(0x4ea01c00u | (reg << 16) | (reg << 5) | 29u);
      // Pair the tested op with a harmless same-width sign op so the span
      // profitability gate also exercises isolated oracle instructions.
      if (mode == 3) words.push_back(test.width == 64 ? 0x4ee0fb9cu : 0x4ea0fb9cu);
      words.push_back(word);
      if (mode >= 2)
        for (unsigned i = 0; i < 3; ++i)
          words.push_back(0x4ea01c00u | ((word & 31) << 16) | ((word & 31) << 5) | 30u);
      const GuestAddr pc = ToGuestAddr(words.data());
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + words.size() * 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mode >= 2;
      params.enable_integer_ir = mode == 3;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      ASSERT_TRUE(ok) << test.name << " " << std::hex << word;
      ASSERT_EQ(end, params.end_pc);
      ScopedExecRegion exec(&code);
      for (unsigned control = 0; control < 16; ++control)
        for (unsigned block = 0; block < 16; ++block) {
          uint64_t hash = 14695981039346656037ULL;
          auto mix = [&](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
          for (unsigned seed = block * 8; seed < block * 8 + 8; ++seed) {
            ThreadState state{};
            for (unsigned reg = 0; reg < 4; ++reg) {
              const unsigned registers[] = {1, 2, 0, 31};
              for (unsigned lane = 0; lane < 128 / test.width; ++lane) {
                const uint64_t value =
                    values[test.width == 64][(seed + lane * 17 + reg * 29) % 128];
                state.cpu.v[registers[reg]] |= __uint128_t{value} << (lane * test.width);
              }
            }
            state.cpu.x[0] = uint64_t(state.cpu.v[1]);
            state.cpu.x[1] = uint64_t(state.cpu.v[2]);
            state.cpu.x[2] = uint64_t(state.cpu.v[0]);
            state.cpu.flags = 0xb;
            state.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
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
              ASSERT_TRUE(HostFcsrPreserved(observed, sentinel)) << test.name;
            } else
              InterpretBatch(
                  &state, words.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
            if (mode >= 2) ASSERT_EQ(state.cpu.v[30], state.cpu.v[word & 31]) << test.name;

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
class MathCoverageFpOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(MathCoverageFpOracleTest, MatchesIndependentArmExecution) {
  CheckMathFpOracle(kMathFpOracle[GetParam()], kMathFpValues);
}
#include "lsx_normal_fp_oracle.inc"
class LsxNormalFpOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(LsxNormalFpOracleTest, MatchesIndependentArmExecution) {
  CheckMathFpOracle(kLsxNormalFpOracle[GetParam()], kLsxNormalFpValues);
}
INSTANTIATE_TEST_SUITE_P(AllForms,
                         LsxNormalFpOracleTest,
                         testing::Range(0u, unsigned(std::size(kLsxNormalFpOracle))));

INSTANTIATE_TEST_SUITE_P(AllForms,
                         MathCoverageFpOracleTest,
                         testing::Range(0u, unsigned(std::size(kMathFpOracle))));

TEST(MathCoverageFpTest, SharedSlowPathsPreserveRegistersAndContinuations) {
  InitHostEntries();
  // Different register triples must share only the arithmetic, never their
  // operands, destination or continuation. Include Q=0, indexed, comparisons,
  // signed zeros, subnormals and NaNs; the single-instruction lowerings are
  // independently checked against ARM by MathCoverageFpOracleTest above.
  for (uint32_t base :
       {0x4e22cc20u, 0x4ea2cc20u, 0x0e22cc20u, 0x0f821020u, 0x0f829020u, 0x0fa29020u, 0x0f829820u,
        0x0fa29820u, 0x4f829020u, 0x4fa29020u, 0x4f829820u, 0x4fa29820u, 0x4e22f420u, 0x4ea2f420u,
        0x4e22c420u, 0x4ea2c420u, 0x4e22fc20u, 0x4ea2fc20u, 0x4e22e420u, 0x6ea2e420u, 0x6e22ec20u,
        0x6e22d420u, 0x6ee2f420u, 0x6ea2d420u, 0x4e62cc20u, 0x4e62e420u, 0x0e217820u, 0x4e217820u,
        0x0e216820u, 0x4e216820u, 0x6e30f820u, 0x6eb0f820u, 0x6e30c820u, 0x6eb0c820u}) {
    SCOPED_TRACE(testing::Message() << "base=" << std::hex << base);
    // Half conversions and scalar reductions encode an opcode, not Rm,
    // in bits 20:16. Vary only their real source/destination registers.
    const bool unary = base == 0x0e217820u || base == 0x4e217820u || base == 0x0e216820u ||
                       base == 0x4e216820u || base == 0x6e30f820u || base == 0x6eb0f820u ||
                       base == 0x6e30c820u || base == 0x6eb0c820u;
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 12; ++i) {
      unsigned rd = i % 5, rn = (i + 1) % 5, rm = (i + 2) % 5;
      if (i % 3 == 0) rn = rd;
      if (i % 3 == 1) rm = rd;
      words.push_back((base & ~(unary ? 0x000003ffu : 0x001f03ffu)) | rd | (rn << 5) |
                      (unary ? 0 : rm << 16));
    }
    const GuestAddr pc = ToGuestAddr(words.data());
    std::vector<std::unique_ptr<ScopedExecRegion>> singles;
    for (unsigned i = 0; i < words.size(); ++i) {
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + (i + 1) * 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = false;
      auto [ok, end] = TryLiteTranslateRegion(pc + i * 4, &code, params);
      ASSERT_TRUE(ok);
      ASSERT_EQ(end, params.end_pc);
      singles.push_back(std::make_unique<ScopedExecRegion>(&code));
    }
    for (bool mapping : {false, true}) {
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + words.size() * 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      ASSERT_TRUE(ok);
      ASSERT_EQ(end, params.end_pc);
      ScopedExecRegion first(&code), relocated(&code);
      for (unsigned control = 0; control < 32; ++control) {
        for (unsigned seed = 0; seed < 32; ++seed) {
          ThreadState initial{};
          for (unsigned r = 0; r < 32; ++r)
            for (unsigned lane = 0; lane < 4; ++lane)
              initial.cpu.v[r] |= __uint128_t{kMathFpValues[0][(seed + r * 29 + lane * 17) % 128]}
                                  << (lane * 32);
          for (unsigned r = 0; r < 31; ++r) initial.cpu.x[r] = r + 0x123456780ULL;
          initial.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
          initial.cpu.emulated_fpsr = 0x08000002;
          initial.cpu.flags = 0xb;
          initial.cpu.sp = 0x123456780;
          initial.cpu.insn_addr = pc;
          ThreadState expected{};
          expected.cpu = initial.cpu;
          for (const auto& single : singles) {
            SetResidence(expected, kOutsideGeneratedCode);
            berberis_RunGeneratedCode(&expected, AsHostCode(single->GetHostCodeAddr()));
          }
          ThreadState actual{};
          actual.cpu = initial.cpu;
          SetResidence(actual, kOutsideGeneratedCode);
          auto& exec = seed & 1 ? first : relocated;
          berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
          ASSERT_EQ(memcmp(actual.cpu.v, expected.cpu.v, sizeof(actual.cpu.v)), 0)
              << "mapping=" << mapping << " control=" << control << " seed=" << seed;
          EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
          EXPECT_EQ(actual.cpu.cached_fpcr, initial.cpu.cached_fpcr);
          EXPECT_EQ(memcmp(actual.cpu.x, initial.cpu.x, sizeof(actual.cpu.x)), 0);
          EXPECT_EQ(actual.cpu.flags, initial.cpu.flags);
          EXPECT_EQ(actual.cpu.sp, initial.cpu.sp);
          EXPECT_EQ(actual.cpu.insn_addr, params.end_pc);
        }
      }
    }
  }
}

#include "math_observed.inc"
TEST(MathCoverageTest, TranslatesEveryObservedOrdinaryInstruction) {
  InitHostEntries();
  for (const auto& entry : kMathObserved) {
    const GuestAddr pc = ToGuestAddr(&entry.word);
    for (bool mapping : {false, true}) {
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      EXPECT_TRUE(ok) << entry.assembly << " " << std::hex << entry.word;
      EXPECT_EQ(end, pc + 4) << entry.assembly;
    }
  }
}

std::array<std::pair<uintptr_t, uintptr_t>, 128> g_math_recovery;
unsigned g_math_recovery_count;
volatile sig_atomic_t g_math_fault_seen;
void RecoverMathFault(int signal, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  for (unsigned i = 0; i < g_math_recovery_count; ++i)
    if (uc->uc_mcontext.sc_pc == g_math_recovery[i].first) {
      g_math_fault_seen = 1;
      uc->uc_mcontext.sc_pc = g_math_recovery[i].second;
      return;
    }
  _exit(128 + signal);
}
TEST(MathCoverageMemoryTest, EveryStructureAccessFaultPreservesRegistersAndWriteback) {
  InitHostEntries();
  const size_t page = sysconf(_SC_PAGESIZE);
  auto* memory = static_cast<uint8_t*>(
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(memory, MAP_FAILED);
  memset(memory, 0xaa, page);
  ASSERT_EQ(mprotect(memory + page, page, PROT_NONE), 0);
  const char* last = nullptr;
  for (const auto& test : kMathIntegerOracle) {
    if (test.group != MathIntegerGroup::kMemory || (last && !strcmp(last, test.name))) continue;
    last = test.name;
    for (bool mapping : {false, true}) {
      // The first variant uses no writeback. Add the immediate post-index form
      // separately below, retaining wraparound V31,V0,... aliases.
      for (bool post : {false, true}) {
        uint32_t word = test.code[2];
        if (post) word |= 0x009f0000u;
        unsigned stride;
        if (word & 0x01000000u) {  // lane form: size depends on opcode and S:size.
          const unsigned op = (word >> 13) & 7;
          stride = op < 2 ? 1 : op < 4 ? 2 : ((word >> 10) & 1) ? 8 : 4;
        } else
          stride = 1u << ((word >> 10) & 3);
        const auto pc = ToGuestAddr(&word);
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mapping;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params))) << test.name;
        ScopedExecRegion exec(&code);
        g_math_recovery_count = exec.recovery_map().size();
        ASSERT_GT(g_math_recovery_count, 0u);
        ASSERT_LE(g_math_recovery_count, g_math_recovery.size());
        std::copy(exec.recovery_map().begin(), exec.recovery_map().end(), g_math_recovery.begin());
        const unsigned total =
            (word & 0x01000000u)
                ? (1 + ((((word >> 13) & 7) & 1) << 1) + ((word >> 21) & 1)) * stride
                : ((word & 0x4000) ? 3 : 4) * ((word & (1u << 30)) ? 16 : 8);
        // Test every byte boundary, independently of how many host memory
        // instructions the scalar and vector paths happen to generate.
        for (unsigned access = 0; access < total; ++access) {
          ThreadState state{};
          memcpy(state.cpu.v, kMathIntegerVectors[3], sizeof(state.cpu.v));
          const unsigned rn = (word >> 5) & 31;
          (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) =
              ToGuestAddr(memory + page - access) | 0xab00000000000000ULL;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          const CPUState initial = state.cpu;
          g_math_fault_seen = 0;
          struct sigaction action{}, previous{};
          action.sa_sigaction = RecoverMathFault;
          action.sa_flags = SA_SIGINFO;
          sigemptyset(&action.sa_mask);
          ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
          berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
          ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
          EXPECT_EQ(g_math_fault_seen, 1) << test.name << " access=" << access;
          EXPECT_EQ(state.cpu.insn_addr, pc) << test.name;
          EXPECT_EQ(memcmp(state.cpu.v, initial.v, sizeof(initial.v)), 0) << test.name;
          EXPECT_EQ(memcmp(state.cpu.x, initial.x, sizeof(initial.x)), 0) << test.name;
          EXPECT_EQ(state.cpu.sp, initial.sp) << test.name;
        }
      }
    }
  }
  EXPECT_EQ(munmap(memory, page * 2), 0);
}
TEST(MathCoverageTest, SystemRegistersPreserveGuestState) {
  InitHostEntries();
  for (uint32_t base :
       {0xd53b4200u, 0xd51b4200u, 0xd53b4400u, 0xd53b4420u, 0xd53b00e0u, 0xd53b0020u, 0xd5380000u})
    for (unsigned rd : {0u, 9u, 31u})
      for (unsigned flags = 0; flags < 16; ++flags) {
        uint32_t word = base | rd;
        const auto pc = ToGuestAddr(&word);
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
        ScopedExecRegion exec(&code);
        ThreadState state{};
        for (unsigned i = 0; i < 31; ++i) state.cpu.x[i] = 0x1122334455667788ULL;
        state.cpu.flags = flags;
        state.cpu.cached_fpcr = 0x03c00000;
        state.cpu.emulated_fpsr = 0x0800009f;
        state.cpu.insn_addr = pc;
        SetResidence(state, kOutsideGeneratedCode);
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        EXPECT_EQ(state.cpu.insn_addr, pc + 4);
        if (base == 0xd51b4200u)
          EXPECT_EQ(state.cpu.flags, rd == 31 ? 0u : 5u);
        else {
          EXPECT_EQ(state.cpu.flags, flags);
          uint64_t value = base == 0xd53b4200u   ? uint64_t(flags) << 28
                           : base == 0xd53b4400u ? 0x03c00000
                           : base == 0xd53b4420u ? 0x0800009f
                           : base == 0xd53b00e0u ? 0x10
                           : base == 0xd53b0020u ? 0x8444c004ULL
                                                 : 0x410fd034;
          if (rd != 31) EXPECT_EQ(state.cpu.x[rd], value);
        }
        EXPECT_EQ(state.cpu.cached_fpcr, 0x03c00000u);
        EXPECT_EQ(state.cpu.emulated_fpsr, 0x0800009fu);
      }
}

TEST(MathCoverageMemoryTest, SignedPairsAndSmallSimdAddressing) {
  InitHostEntries();
  const uint32_t words[] = {0x69400820u,
                            0x68c10820u,
                            0x69ff0820u,
                            0x69400bffu,
                            0x3d400c20u,
                            0x3c5fd020u,
                            0x3c403420u,
                            0x3c5fdc20u,
                            0x3c626820u,
                            0x7c626820u,
                            0x3d000c20u,
                            0x3c1fd020u,
                            0x3c003420u,
                            0x3c1fdc20u,
                            0x3c226820u,
                            0x7c226820u};
  for (uint32_t word : words)
    for (unsigned misalign = 0; misalign < 8; ++misalign)
      for (bool mapping : {false, true}) {
        const GuestAddr pc = ToGuestAddr(&word);
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mapping;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params))) << std::hex << word;
        ScopedExecRegion exec(&code);
        std::array<uint8_t, 96> bytes, copy;
        for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = i * 73 + 19;
        copy = bytes;
        ThreadState reference{}, actual{};
        reference.cpu.v[0] = ~__uint128_t{0};
        reference.cpu.x[0] = 0xdeadbeef;
        reference.cpu.x[2] = 7;
        reference.cpu.x[1] = ToGuestAddr(bytes.data() + 32 + misalign) | 0xab00000000000000ULL;
        reference.cpu.sp = reference.cpu.x[1];
        reference.cpu.insn_addr = pc;
        actual.cpu = reference.cpu;
        actual.cpu.x[1] = ToGuestAddr(copy.data() + 32 + misalign) | 0xab00000000000000ULL;
        actual.cpu.sp = actual.cpu.x[1];
        const auto refbase = reference.cpu.x[1], actualbase = actual.cpu.x[1];
        InterpretBatch(&reference, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
        SetResidence(actual, kOutsideGeneratedCode);
        berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
        EXPECT_EQ(memcmp(actual.cpu.v, reference.cpu.v, sizeof(actual.cpu.v)), 0)
            << std::hex << word;
        EXPECT_EQ(actual.cpu.x[0], reference.cpu.x[0]);
        EXPECT_EQ(actual.cpu.x[2], reference.cpu.x[2]);
        EXPECT_EQ(actual.cpu.x[1] - actualbase, reference.cpu.x[1] - refbase);
        EXPECT_EQ(actual.cpu.sp - actualbase, reference.cpu.sp - refbase);
        EXPECT_EQ(bytes, copy);
      }
}

#include "math_estimate_oracle.inc"
TEST(MathCoverageFpTest, EveryReciprocalSquareRootEstimateBucket) {
  InitHostEntries();
  for (uint32_t word : {0x7ea1d820u, 0x7ee1d820u, 0x2ea1d820u, 0x6ea1d820u, 0x6ee1d820u}) {
    const unsigned width = (word & (1u << 22)) ? 64 : 32;
    const unsigned lanes = (word & (1u << 28)) ? 1 : ((word & (1u << 30)) ? 128 : 64) / width;
    const auto pc = ToGuestAddr(&word);
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = pc + 4;
    params.allow_dispatch = false;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
    ScopedExecRegion exec(&code);
    for (const auto& test : kMathEstimate[width == 64]) {
      ThreadState state{};
      __uint128_t expected = 0;
      for (unsigned lane = 0; lane < 128 / width; ++lane)
        state.cpu.v[1] |= __uint128_t{test.input} << (lane * width);
      for (unsigned lane = 0; lane < lanes; ++lane)
        expected |= __uint128_t{test.result} << (lane * width);
      state.cpu.insn_addr = pc;
      state.cpu.emulated_fpsr = 0x08000002;
      SetResidence(state, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      ASSERT_EQ(state.cpu.v[0], expected) << std::hex << word << " input=" << test.input;
      EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000002u);
    }
  }
}

// Exercise exact signed zero separately from tiny values rounded to zero.
// Both vector lowering paths, both lane widths, inactive lanes, aliasing,
// rounding modes and FZ/DN must match independent native ARM64 execution.
#include "fp_zero_oracle.inc"
TEST(FpZeroFastPathTest, ZeroAndTinyResultsPreserveState) {
  InitHostEntries();
  const uint64_t values32[] = {0,
                               0x80000000,
                               1,
                               0x007fffff,
                               0x00800000,
                               0x00800001,
                               0x3f000000,
                               0x3f800000,
                               0xbf800000,
                               0x7f7fffff,
                               0x7f800000,
                               0x7fc00001,
                               0x7f800001};
  const uint64_t values64[] = {0,
                               0x8000000000000000ULL,
                               1,
                               0xfffffffffffffULL,
                               0x10000000000000ULL,
                               0x10000000000001ULL,
                               0x3fe0000000000000ULL,
                               0x3ff0000000000000ULL,
                               0xbff0000000000000ULL,
                               0x7fefffffffffffffULL,
                               0x7ff0000000000000ULL,
                               0x7ff8000000000001ULL,
                               0x7ff0000000000001ULL};
  unsigned oracle_index = 0;
  // Indexed FMUL 4S/2S/2D, FABD 4S/2D, FMLA 4S/2D: all enter
  // MathFpFastVector/Extended even outside an FP span.
  for (uint32_t base : {0x4f829020u,
                        0x0f829020u,
                        0x4fc29020u,
                        0x6ea2d420u,
                        0x6ee2d420u,
                        0x4e22cc20u,
                        0x4e62cc20u}) {
    const unsigned width = (base & (1u << 22)) ? 64 : 32;
    const auto* values = width == 64 ? values64 : values32;
    for (bool alias : {false, true})
      for (bool span : {false, true}) {
        const uint32_t word = base | (alias ? 1u : 0u);
        std::vector<uint32_t> words(span ? 3 : 1, word);
        const auto pc = ToGuestAddr(words.data());
        LiteTranslateParams params;
        params.end_pc = pc + words.size() * 4;
        params.allow_dispatch = false;
        params.enable_integer_ir = span;
        MachineCode code;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
        ScopedExecRegion exec(&code);
        for (unsigned control = 0; control < 16; ++control) {
          uint64_t hash = 14695981039346656037ULL;
          for (unsigned i = 0; i < std::size(values32); ++i)
            for (unsigned j = 0; j < std::size(values32); ++j) {
              ThreadState expected{}, actual{};
              for (unsigned lane = 0; lane < 128 / width; ++lane) {
                expected.cpu.v[0] |= __uint128_t{values[(i + j) % std::size(values32)]}
                                     << (lane * width);
                expected.cpu.v[1] |= __uint128_t{values[i]} << (lane * width);
                expected.cpu.v[2] |= __uint128_t{lane ? values[j] : 0} << (lane * width);
              }
              expected.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
              expected.cpu.emulated_fpsr = 0x08000002;
              expected.cpu.flags = 11;
              expected.cpu.insn_addr = pc;
              actual.cpu = expected.cpu;
              SetResidence(actual, kOutsideGeneratedCode);
              uint32_t saved, after;
              const uint32_t sentinel = 0x001f0300;
              asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                           : "=&r"(saved)
                           : "r"(sentinel)
                           : "memory");
              berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
              asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                           : "=&r"(after)
                           : "r"(saved)
                           : "memory");
              ASSERT_TRUE(HostFcsrPreserved(after, sentinel))
                  << std::hex << word << " c=" << control << " i=" << i << " j=" << j;
              for (unsigned reg = 0; reg < 3; ++reg) {
                hash = (hash ^ uint64_t(actual.cpu.v[reg])) * 1099511628211ULL;
                hash = (hash ^ uint64_t(actual.cpu.v[reg] >> 64)) * 1099511628211ULL;
              }
              hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
              ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
              ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
              ASSERT_EQ(actual.cpu.insn_addr, params.end_pc);
            }
          ASSERT_EQ(hash, kFpZeroOracle[oracle_index++])
              << std::hex << word << " control=" << control << " span=" << span;
        }
      }
  }
  EXPECT_EQ(oracle_index, std::size(kFpZeroOracle));
}

TEST(FpZeroFastPathTest, IndependentCostBenchmark) {
  if (!getenv("BERBERIS_FP_ZERO_BENCH")) GTEST_SKIP() << "Opt-in CPU microbenchmark";
  InitHostEntries();
  for (bool zero : {false, true})
    for (bool fz : {false, true}) {
      // Stable result: v0 = v1 * v2, with a zero lane or all normal lanes.
      std::vector<uint32_t> words(32, 0x4f829020u);
      const auto pc = ToGuestAddr(words.data());
      LiteTranslateParams params;
      params.end_pc = pc + words.size() * 4;
      params.allow_dispatch = false;
      params.enable_integer_ir = true;
      MachineCode code;
      ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
      ScopedExecRegion exec(&code);
      for (unsigned round = 0; round < 7; ++round) {
        ThreadState state{};
        for (unsigned lane = 0; lane < 4; ++lane) {
          state.cpu.v[1] |= __uint128_t{lane == 0 && zero ? 0u : 0x3f800000u} << (lane * 32);
          state.cpu.v[2] |= __uint128_t{0x40000000u} << (lane * 32);
        }
        state.cpu.cached_fpcr = fz ? 1u << 24 : 0;
        SetResidence(state, kOutsideGeneratedCode);
        timespec before{}, after{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
        for (unsigned n = 0; n < 30000; ++n) {
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        }
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after);
        const auto ns =
            (after.tv_sec - before.tv_sec) * 1000000000LL + after.tv_nsec - before.tv_nsec;
        EXPECT_EQ(state.cpu.emulated_fpsr, 0u);
        EXPECT_EQ(state.cpu.insn_addr, params.end_pc);
        const __uint128_t expected =
            zero ? state.cpu.v[2] & ~__uint128_t{0xffffffff} : state.cpu.v[2];
        EXPECT_EQ(state.cpu.v[0], expected);
        printf("FP_ZERO_COST {\"zero\":%u,\"fz\":%u,\"round\":%u,\"ops\":960000,\"cpu_ns\":%lld}\n",
               zero,
               fz,
               round,
               (long long)ns);
      }
    }
}

#include "fp_density_oracle.inc"
TEST(FpDensityTest, IndexedLanesAliasesAndSpecialValuesMatchNativeArm) {
  InitHostEntries();
  unsigned expected_index = 0;
  for (const auto& c : kFpDensityCases) {
    const auto pc = ToGuestAddr(c.words);
    LiteTranslateParams params;
    params.end_pc = pc + c.count * 4;
    params.allow_dispatch = false;
    params.enable_integer_ir = c.span;
    MachineCode code;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
    ScopedExecRegion exec(&code);
    const auto* values = kFpDensityValues[c.width == 64];
    for (unsigned control = 0; control < 16; ++control) {
      uint64_t hash = 14695981039346656037ULL;
      for (unsigned i = 0; i < 13; ++i)
        for (unsigned j = 0; j < 13; ++j) {
          ThreadState state{};
          for (unsigned lane = 0; lane < 128 / c.width; ++lane) {
            state.cpu.v[0] |= __uint128_t{values[(i + j + lane) % 13]} << (lane * c.width);
            state.cpu.v[1] |= __uint128_t{values[(i + lane) % 13]} << (lane * c.width);
            state.cpu.v[2] |= __uint128_t{values[(j + 2 * lane) % 13]} << (lane * c.width);
          }
          state.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
          state.cpu.emulated_fpsr = 0x08000002;
          state.cpu.flags = 11;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          uint32_t saved, after;
          const uint32_t sentinel = 0x001f0300;
          asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                       : "=&r"(saved)
                       : "r"(sentinel)
                       : "memory");
          berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
          asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                       : "=&r"(after)
                       : "r"(saved)
                       : "memory");
          ASSERT_TRUE(HostFcsrPreserved(after, sentinel));
          for (unsigned reg = 0; reg < 3; ++reg) {
            hash = (hash ^ uint64_t(state.cpu.v[reg])) * 1099511628211ULL;
            hash = (hash ^ uint64_t(state.cpu.v[reg] >> 64)) * 1099511628211ULL;
          }
          hash = (hash ^ state.cpu.emulated_fpsr) * 1099511628211ULL;
          ASSERT_EQ(state.cpu.cached_fpcr, ((control & 3) << 22) | ((control >> 2) << 24));
          ASSERT_EQ(state.cpu.flags, 11u);
          ASSERT_EQ(state.cpu.insn_addr, params.end_pc);
        }
      ASSERT_EQ(hash, kFpDensityOracle[expected_index++])
          << "case=" << (&c - kFpDensityCases) << " control=" << control;
    }
  }
}
TEST(FpDensityTest, RepresentativeCodeSize) {
  InitHostEntries();
  const uint32_t words[] = {
      0x3dc00018u, 0x4f989014u, 0x4fb89015u, 0x4f989816u, 0x4fb89817u, 0x4fb81034u, 0x4f981835u,
      0x4fb81836u, 0x4f981854u, 0x4fb81855u, 0x4fb81874u, 0x3cc10d18u, 0xeb01011fu, 0x4f981037u,
      0x4f981056u, 0x4f981075u, 0x4f981094u, 0x4fb81057u, 0x4fb81076u, 0x4fb81095u, 0x4fb810b4u,
      0x4f981877u, 0x4f981896u, 0x4f9818b5u, 0x4f9818d4u, 0x4fb81897u, 0x4fb818b6u, 0x4fb818d5u,
      0x4fb818f4u, 0xad416418u, 0xaa0803e0u, 0x4f9810b7u, 0x4f9810d6u, 0x4f9810f5u, 0x4f981214u,
      0x4fb810d7u, 0x4fb810f6u, 0x4fb81215u, 0x4fb81234u, 0x4f9818f7u, 0x4f981a16u, 0x4f981a35u,
      0x4f981a54u, 0x4fb81a17u, 0x4fb81a36u, 0x4fb81a55u, 0x4fb81a74u, 0x3dc00058u, 0x4f991237u,
      0x4f991256u, 0x4f991275u, 0x4eb4f718u, 0x4fb91257u, 0x4fb91276u, 0x4eb5f718u, 0x4f991a77u,
      0x4eb6f718u, 0x4eb7f718u, 0x3d800058u, 0x3dc00078u, 0x4e34f714u, 0x4e35f694u, 0x4e36f694u,
      0x4e37f694u};
  for (bool symbolic : {false, true}) {
    const auto pc = ToGuestAddr(words);
    LiteTranslateParams params;
    params.end_pc = pc + sizeof(words);
    params.enable_integer_ir = true;
    params.symbolic_references = symbolic;
    params.source =
        GuestCodeView{pc, std::span(reinterpret_cast<const uint8_t*>(words), sizeof(words))};
    params.target_hwcap = getauxval(AT_HWCAP);
    MachineCode code;
    code.RecordCodeReferences(true);
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
    printf("DENSITY_SIZE symbolic=%u guest_bytes=%zu host_bytes=%u refs=%zu\n",
           symbolic,
           sizeof(words),
           code.install_size(),
           code.code_references().size());
  }
}
}  // namespace
}  // namespace berberis
