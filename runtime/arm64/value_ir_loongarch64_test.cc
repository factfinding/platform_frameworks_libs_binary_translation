// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/arm64_extended_value_ir.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"
#include "host_fcsr_contract.h"

namespace berberis {
namespace {

uint64_t Random(uint64_t& seed) {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  return seed ^= seed << 17;
}

void Compare(const CPUState& a, const CPUState& b) {
  for (unsigned i = 0; i < 31; ++i) ASSERT_EQ(a.x[i], b.x[i]) << i;
  EXPECT_EQ(a.sp, b.sp);
  EXPECT_EQ(a.flags, b.flags);
  EXPECT_EQ(a.cached_fpcr, b.cached_fpcr);
  EXPECT_EQ(a.emulated_fpsr, b.emulated_fpsr);
  for (unsigned i = 0; i < 32; ++i) EXPECT_TRUE(a.v[i] == b.v[i]) << i;
  EXPECT_EQ(a.insn_addr, b.insn_addr);
}

void Compile(const std::vector<uint32_t>& words, MachineCode& code, LiteTranslateParams p) {
  InitHostEntries();
  p.end_pc = ToGuestAddr(words.data() + words.size());
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
}

void Execute(const ScopedExecRegion& exec, const std::vector<uint32_t>& words, ThreadState& state) {
  state.cpu.insn_addr = ToGuestAddr(words.data());
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
}

void Check(const std::vector<uint32_t>& words,
           unsigned trials,
           bool require_values = true,
           bool loop = false,
           bool finite_fp = false) {
  uint64_t seed = 0x773824ccbea73211;
  for (bool lbt : {false, true}) {
    TranslationMetrics metrics;
    LiteTranslateParams p;
    p.metrics = &metrics;
    p.enable_lbt = lbt;
    p.enable_forward_links = true;
    MachineCode code;
    Compile(words, code, p);
    if (require_values) ASSERT_GT(metrics.value_spans, 0u);
    ScopedExecRegion exec(&code);
    p.metrics = nullptr;
    p.enable_value_ir = false;
    MachineCode baseline;
    Compile(words, baseline, p);
    ScopedExecRegion reference(&baseline);
    for (unsigned i = 0; i < trials; ++i) {
      SCOPED_TRACE(i);
      ThreadState initial{}, expected{}, actual{}, old{};
      for (unsigned r = 0; r < 31; ++r) initial.cpu.x[r] = Random(seed);
      initial.cpu.x[9] = loop ? i % 8 + 1 : i % 4;
      initial.cpu.sp = Random(seed);
      initial.cpu.flags = Random(seed) & 15;
      initial.cpu.cached_fpcr = 0x1000000;
      initial.cpu.emulated_fpsr = 0x800001f;
      for (unsigned r = 0; r < 32; ++r) {
        initial.cpu.v[r] = finite_fp
                               ? (__uint128_t{0x3f8000003f800000ULL} << 64) | 0x3f8000003f800000ULL
                               : Random(seed);
      }
      expected.cpu = actual.cpu = old.cpu = initial.cpu;
      expected.cpu.insn_addr = ToGuestAddr(words.data());
      for (unsigned steps = 0; expected.cpu.insn_addr < ToGuestAddr(words.data() + words.size());
           ++steps) {
        ASSERT_LT(steps, 1000u);
        InterpretInsn(&expected);
      }
      Execute(exec, words, actual);
      Execute(reference, words, old);
      Compare(actual.cpu, expected.cpu);
      Compare(old.cpu, expected.cpu);
    }
  }
}

TEST(ValueIRTest, VersionsAliasesSpZeroAndDeadDefinitions) {
  // Copy old x1 to x0, redefine x1, then consume the old value through x0.
  Check({0xaa0103e0,
         0x8b030041,
         0xcb040002,
         0xca020020,
         0x910003ff,
         0x110007ff,
         0x910007e3,
         0x8b03007f,
         0x528001e4,
         0x52800104},
        128);
  Check({0x8b020020, 0xca040060, 0x8b010040, 0x8b040060}, 128);
}

TEST(ValueIRTest, LiveUncachedDefinitionsFeedConsumersWithoutReloads) {
  std::vector<uint32_t> words;
  for (unsigned reg = 0; reg < 16; ++reg)
    words.push_back(0x8b140000u | (((reg + 15) % 16) << 5) | reg);
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  MachineCode code;
  Compile(words, code, p);
  EXPECT_EQ(metrics.value_dead_instructions, 0u);
  EXPECT_GT(metrics.value_forwarded_reads, 0u);
  Check(words, 128);
}

TEST(ValueIRTest, RandomIntegerDataflowMatchesInterpreterAndOldLowering) {
  uint64_t seed = 0x5137237329874311;
  for (unsigned program = 0; program < 160; ++program) {
    SCOPED_TRACE(program);
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 48; ++i) {
      unsigned rd = Random(seed) % 8, rn = Random(seed) % 8, rm = Random(seed) % 8;
      if (Random(seed) % 8 == 0) rn = 31;
      if (Random(seed) % 8 == 0) rm = 31;
      const bool wide = Random(seed) & 1;
      unsigned kind = Random(seed) % 5, shift = Random(seed) % (wide ? 64 : 32);
      uint32_t word;
      if (kind < 2) {
        word = 0x0b000000 | (uint32_t(wide) << 31) | (kind << 30) | ((Random(seed) % 3) << 22) |
               (rm << 16) | (shift << 10) | (rn << 5) | rd;
      } else {
        word = 0x0a000000 | (uint32_t(wide) << 31) | ((kind - 2) << 29) |
               ((Random(seed) % 4) << 22) | ((Random(seed) & 1) << 21) | (rm << 16) |
               (shift << 10) | (rn << 5) | rd;
      }
      words.push_back(word);
    }
    // Force one dead pure definition while retaining randomized dataflow.
    words.insert(words.end(), {0xd280002a, 0xd280004a});
    Check(words, 16, false);  // Register pressure may legitimately reject a plan.
  }
}

TEST(ValueIRTest, MoveWideAndImmediateShiftsPreserveWidthAndOldVersions) {
  for (bool wide : {false, true}) {
    const unsigned width = wide ? 64 : 32;
    for (unsigned hw = 0; hw < width / 16; ++hw)
      for (unsigned shift : {0u, 1u, width / 2, width - 1}) {
        const uint32_t bits = wide ? 0x80400000 : 0;
        const uint32_t lsl = 0x53000000 | bits | (((width - shift) % width) << 16) |
                             ((width - shift - 1) << 10) | (1u << 5) | 2;
        const uint32_t asr =
            0x13000000 | bits | (shift << 16) | ((width - 1) << 10) | (2u << 5) | 3;
        const uint32_t lsr =
            0x53000000 | bits | (shift << 16) | ((width - 1) << 10) | (3u << 5) | 4;
        Check({0x72800000u | (uint32_t(wide) << 31) | (hw << 21) | (0xabcd << 5),
               0x914ffc01,
               lsl,
               asr,
               lsr,
               0x91000c20,
               0xd2800026,
               0xd2800046},
              32);
      }
  }
}

TEST(ValueIRTest, PressureFallbackAndBoundariesKeepArchitecturalState) {
  std::vector<uint32_t> pressure;
  for (unsigned i = 0; i < 16; ++i) pressure.push_back(0x91000400 | (20u << 5) | i);
  for (unsigned i = 0; i < 16; ++i) pressure.push_back(0x8b000000 | (i << 16) | (18u << 5) | 18);
  pressure.insert(pressure.end(), {0xd2800033, 0xd2800053});
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  p.enable_value_splitting = false;
  MachineCode code;
  Compile(pressure, code, p);
  EXPECT_GT(metrics.value_pressure_fallbacks, 0u);
  EXPECT_EQ(metrics.value_spans, 0u);
  Check(pressure, 32, false);
  // Forward edge enters the middle of what would otherwise be a pure span.
  Check({0xb40000a9,
         0x8b020020,
         0xca040060,
         0x8b010040,
         0x8b040060,
         0x11000400,
         0x11000801,
         0x11000c02,
         0x11001003},
        32,
        false);
  // Distinct FP, control-register and SIMD effects are barriers, not dead nodes.
  Check({0xd2800020,
         0xd2800040,
         0xd2800060,
         0xd2800080,
         0xd51b4420,
         0x4f00e420,
         0x6ea0f821,
         0xd28000a0,
         0xd28000c0,
         0xd28000e0,
         0xd2800100},
        8);
}

TEST(ExtendedValueIRTest, MemoryWidthsAddressesAndAliasesMatchInterpreter) {
  uint64_t seed = 0x1920aace5637ULL;
  unsigned accepted = 0;
  for (unsigned mode = 0; mode < 3; ++mode)
    for (unsigned size = 0; size < 4; ++size)
      for (unsigned opc = 0; opc < 4; ++opc) {
        if ((opc == 2 && size == 3) || (opc == 3 && size >= 2)) continue;
        for (unsigned extension : {2u, 3u, 6u, 7u}) {
          if (mode != 2 && extension != 2) continue;
          const uint32_t access =
              (mode == 0   ? 0x39000000u | (4u << 10)
               : mode == 1 ? 0x38000000u | (0x1f8u << 12)
                           : 0x38200800u | (11u << 16) | (extension << 13) | (1u << 12)) |
              (size << 30) | (opc << 22) | (10u << 5) | 3u;
          const std::vector<uint32_t> words = {0x8b020020,
                                               0x8b040003,
                                               access,
                                               0x8b030005,
                                               0xf9004145,
                                               0x910004a6,
                                               0x910004c7,
                                               0x910004e8};
          TranslationMetrics metrics;
          LiteTranslateParams p;
          p.metrics = &metrics;
          MachineCode code, old_code;
          Compile(words, code, p);
          accepted += metrics.extended_value_spans > 0;
          p.enable_extended_value_ir = false;
          p.metrics = nullptr;
          Compile(words, old_code, p);
          ScopedExecRegion exec(&code), old(&old_code);
          alignas(16) std::array<uint64_t, 128> memory, original, expected_memory;
          for (unsigned trial = 0; trial < 16; ++trial) {
            for (auto& x : original) x = Random(seed);
            ThreadState input{}, expected{}, actual{}, previous{};
            for (auto& x : input.cpu.x) x = Random(seed);
            input.cpu.x[10] = ToGuestAddr(memory.data() + 64);
            input.cpu.x[11] = trial & 3;
            if ((extension == 6 || extension == 7) && (trial & 4))
              input.cpu.x[11] = -input.cpu.x[11];
            input.cpu.flags = 9;
            expected.cpu = actual.cpu = previous.cpu = input.cpu;
            memory = original;
            expected.cpu.insn_addr = ToGuestAddr(words.data());
            for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
            expected_memory = memory;
            memory = original;
            Execute(exec, words, actual);
            Compare(actual.cpu, expected.cpu);
            EXPECT_EQ(memory, expected_memory);
            memory = original;
            Execute(old, words, previous);
            Compare(previous.cpu, expected.cpu);
            EXPECT_EQ(memory, expected_memory);
          }
        }
      }
  EXPECT_GT(accepted, 20u);
}

#include "fp_span_oracle.inc"

void RequireControlValues(const std::vector<uint32_t>& words) {
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  p.enable_forward_links = true;
  MachineCode code;
  Compile(words, code, p);
  ASSERT_GT(metrics.extended_value_spans, 0u);
  ASSERT_GT(metrics.value_branch_crossings, 0u);
}

TEST(ExtendedValueIRTest, RejectedPlanPreservesExistingTinyIslandCode) {
  const std::vector<uint32_t> words = {0xaa1f03e0,
                                       0xaa1f03e8,
                                       0x52820009,
                                       0xaa0b03ea,
                                       0xb8687948,
                                       0x71000529,
                                       0x8b080000,
                                       0x54ffffa1};
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  MachineCode code, baseline;
  Compile(words, code, p);
  ASSERT_EQ(metrics.extended_value_spans, 0u);
  p.metrics = nullptr;
  p.enable_extended_value_ir = false;
  Compile(words, baseline, p);
  ASSERT_EQ(code.install_size(), baseline.install_size());
  EXPECT_EQ(memcmp(code.AddrAs<uint8_t>(0), baseline.AddrAs<uint8_t>(0), code.install_size()), 0);
}

TEST(ExtendedValueIRTest, ContiguousFpKeepsItsSharedEnvironmentAndExistingCode) {
  std::vector<uint32_t> words{0x91000738};
  words.insert(words.end(), std::begin(kFpSpanWords[0]), std::end(kFpSpanWords[0]));
  words.push_back(0x91000718);
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  p.enable_unified_fp_values = false;  // Independently retained legacy environment path.
  MachineCode code, baseline;
  Compile(words, code, p);
  ASSERT_EQ(metrics.extended_value_spans, 0u);
  ASSERT_GT(metrics.fp_span_instructions, 0u);
  p.metrics = nullptr;
  p.enable_extended_value_ir = false;
  Compile(words, baseline, p);
  ASSERT_EQ(code.install_size(), baseline.install_size());
  EXPECT_EQ(memcmp(code.AddrAs<uint8_t>(0), baseline.AddrAs<uint8_t>(0), code.install_size()), 0);
}

std::vector<uint32_t> ValueLoop(bool flags) {
  constexpr unsigned regs[] = {0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19};
  std::vector<uint32_t> words;
  unsigned previous = 19;
  for (unsigned reg : regs) {
    words.push_back(0x91000400u | (previous << 5) | reg);
    previous = reg;
  }
  words.push_back((flags ? 0xf1000400u : 0xd1000400u) | (9u << 5) | 9);
  const unsigned offset = (0u - words.size()) & 0x7ffff;
  words.push_back(flags ? 0x54000001u | (offset << 5) : 0xb5000009u | (offset << 5));
  return words;
}

TEST(ExtendedValueIRTest, ForwardJoinsPreserveUnchangedAndReconcileChangedVersions) {
  std::vector<uint32_t> branches = {0xb4000009, 0x35000009, 0x36000009, 0xb7000009};
  for (unsigned cond = 0; cond < 16; ++cond) branches.push_back(0x54000000 | cond);
  for (uint32_t branch : branches) {
    SCOPED_TRACE(branch);
    std::vector<uint32_t> words{0x910005e0, 0x91000401, branch | (7u << 5)};
    for (unsigned r = 2; r < 8; ++r) words.push_back(0x91000400 | ((r - 1) << 5) | r);
    words.push_back(0x8b0100e8);  // x8 = x7 + x1, changed and unchanged inputs at the join.
    for (unsigned r = 10; r < 16; ++r)
      words.push_back(0x91000400 | ((r == 10 ? 8 : r - 1) << 5) | r);
    RequireControlValues(words);
    Check(words, 32);
  }
}

TEST(ExtendedValueIRTest, ConditionalBackedgesRetainAllocatedInputsAcrossIterations) {
  for (bool flags : {false, true}) {
    auto words = ValueLoop(flags);
    RequireControlValues(words);
    Check(words, 32, true, true);
  }
}

TEST(ExtendedValueIRTest, ParallelBackedgeMovesBreakRegisterCycles) {
  auto words = ValueLoop(false);
  // Rotate two entry values, then consume both. The loop's architectural
  // homes and allocated temporaries need not use the same permutations.
  words.insert(words.begin(), {0xaa1603f7, 0xaa1503f6, 0xaa1703f5, 0x8b1602b8});
  words.back() = 0xb5000009u | (((0u - (words.size() - 1)) & 0x7ffff) << 5);
  RequireControlValues(words);
  Check(words, 32, true, true);
}

TEST(ExtendedValueIRTest, LoopCarriesVectorAndIntegerValuesAcrossMemoryAndFp) {
  auto words = ValueLoop(false);
  words.insert(words.begin() + 8, {0xf9400155, 0x4e22cc20});
  words.back() = 0xb5000009u | (((0u - (words.size() - 1)) & 0x7ffff) << 5);
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  MachineCode code;
  Compile(words, code, p);
  ASSERT_GT(metrics.extended_value_spans, 0u);
  ASSERT_GT(metrics.value_memory_crossings, 0u);
  ASSERT_GT(metrics.value_fp_crossings, 0u);
  ASSERT_GT(metrics.value_branch_crossings, 0u);
  ScopedExecRegion exec(&code);
  const __uint128_t lanes =
      __uint128_t{0x0000000100000001ULL} | (__uint128_t{0x0000000100000001ULL} << 64);
  for (unsigned iterations = 1; iterations < 8; ++iterations) {
    uint64_t memory = 0xffadba9812376540;
    ThreadState state{}, expected{};
    for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = r;
    state.cpu.x[9] = iterations;
    state.cpu.x[10] = ToGuestAddr(&memory);
    state.cpu.v[0] = lanes * 0x3f000000;
    state.cpu.v[1] = lanes * 0x3f800000;
    state.cpu.v[2] = lanes * 0x3e800000;
    expected.cpu = state.cpu;
    expected.cpu.insn_addr = ToGuestAddr(words.data());
    for (unsigned i = 0; i < iterations * words.size(); ++i) InterpretInsn(&expected);
    Execute(exec, words, state);
    Compare(state.cpu, expected.cpu);
    EXPECT_EQ(memory, 0xffadba9812376540u);
  }
}

TEST(ExtendedValueIRTest, UnconditionalBackedgeChecksPendingSignalAfterReconciliation) {
  auto words = ValueLoop(false);
  words.resize(words.size() - 2);
  words.push_back(0x14000000u | ((0u - words.size()) & 0x3ffffff));
  RequireControlValues(words);
  MachineCode code;
  Compile(words, code, {});
  ScopedExecRegion exec(&code);
  ThreadState state{};
  state.pending_signals_status.store(kPendingSignalsPresent);
  Execute(exec, words, state);
  EXPECT_EQ(state.cpu.x[19], 16u);
  EXPECT_EQ(state.cpu.x[0], 1u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data()));
}

TEST(ExtendedValueIRTest, MixedFpPrefixesMatchIndependentArmAndPreserveIntegerValues) {
  for (unsigned seq = 0; seq < 6; ++seq)
    for (unsigned prefix = 2; prefix <= 6; ++prefix) {
      std::vector<uint32_t> words{0x91000738};  // x24 = x25 + 1.
      for (unsigned i = 0; i < prefix; ++i) {
        words.push_back(kFpSpanWords[seq][i]);
        words.push_back(0x91000718);  // x24 += 1, live through each FP operation.
      }
      TranslationMetrics metrics;
      LiteTranslateParams p;
      p.metrics = &metrics;
      MachineCode code;
      Compile(words, code, p);
      if ((seq == 0 || seq == 3) && prefix >= 5)
        ASSERT_GT(metrics.extended_value_spans + metrics.fp_span_instructions, 0u);
      ScopedExecRegion exec(&code);
      for (unsigned c = 0; c < 8; ++c)
        for (unsigned input = 0; input < 16; ++input) {
          SCOPED_TRACE(testing::Message() << seq << '/' << prefix << '/' << c << '/' << input);
          ThreadState state{};
          memcpy(state.cpu.v, kFpSpanInitial[seq][input], 64);
          for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 11 + r;
          state.cpu.cached_fpcr = kFpSpanControls[c];
          state.cpu.emulated_fpsr = 0x8000002;
          state.cpu.flags = 11;
          uint64_t saved, after;
          const uint64_t sentinel = (uint64_t{c & 3} << 8) | 0x140000;
          asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                       : "=&r"(saved)
                       : "r"(sentinel)
                       : "memory");
          Execute(exec, words, state);
          asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                       : "=&r"(after)
                       : "r"(saved)
                       : "memory");
          EXPECT_TRUE(HostFcsrPreserved(after, sentinel));
          const auto& expected = kFpSpanExpected[seq][prefix - 1][c][input];
          for (unsigned r = 0; r < 4; ++r) {
            EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[r]), expected[2 * r]);
            EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[r] >> 64), expected[2 * r + 1]);
          }
          for (unsigned r = 4; r < 32; ++r) EXPECT_TRUE(state.cpu.v[r] == 0);
          for (unsigned r = 0; r < 31; ++r)
            EXPECT_EQ(state.cpu.x[r], r == 24 ? 37u + prefix : 11u + r);
          EXPECT_EQ(state.cpu.emulated_fpsr, expected[8]);
          EXPECT_EQ(state.cpu.cached_fpcr, kFpSpanControls[c]);
          EXPECT_EQ(state.cpu.flags, 11u);
          EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + words.size()));
        }
    }
}

TEST(ExtendedValueIRTest, VectorOnlyDataflowCrossesMemoryAndForwardJoins) {
  for (bool branch : {false, true}) {
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 12; ++i) {
      if (i == 4) words.push_back(branch ? 0xb4000069u : 0xf9400155u);
      words.push_back(kFpSpanWords[0][i % 6]);
    }
    TranslationMetrics metrics;
    LiteTranslateParams p;
    p.enable_forward_links = true;
    // Contiguous FP environments win over this general allocator by default.
    // Exercise its vector-only boundary support with that independent tier off.
    p.enable_fp_spans = false;
    p.metrics = &metrics;
    MachineCode code;
    Compile(words, code, p);
    ASSERT_GT(metrics.extended_value_spans, 0u);
    ASSERT_GT(branch ? metrics.value_branch_crossings : metrics.value_memory_crossings, 0u);
    ScopedExecRegion exec(&code);
    p.metrics = nullptr;
    p.enable_extended_value_ir = false;
    MachineCode baseline;
    Compile(words, baseline, p);
    ScopedExecRegion reference(&baseline);
    for (unsigned c = 0; c < 8; ++c)
      for (unsigned input = 0; input < 16; ++input)
        for (unsigned condition : {0u, 1u}) {
          SCOPED_TRACE(testing::Message()
                       << branch << '/' << c << '/' << input << '/' << condition);
          uint64_t memory = 0x123456780badcafe;
          ThreadState state{}, expected{};
          memcpy(state.cpu.v, kFpSpanInitial[0][input], 64);
          state.cpu.x[9] = condition;
          state.cpu.x[10] = ToGuestAddr(&memory);
          state.cpu.cached_fpcr = kFpSpanControls[c];
          state.cpu.emulated_fpsr = 0x8000002;
          expected.cpu = state.cpu;
          Execute(reference, words, expected);
          Execute(exec, words, state);
          Compare(state.cpu, expected.cpu);
        }
  }
}

std::pair<uintptr_t, uintptr_t> fault_point;
volatile sig_atomic_t fault_seen;
void Recover(int sig, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  if (uc->uc_mcontext.sc_pc != fault_point.first) _exit(128 + sig);
  fault_seen = 1;
  uc->uc_mcontext.sc_pc = fault_point.second;
}

TEST(ExtendedValueIRTest, FaultCheckpointRestoresIntegerAndVectorVersionsBeforeAccess) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  for (bool bridge : {false, true})
    for (bool store : {false, true}) {
      std::vector<uint32_t> words{0x91000738};
      for (unsigned i = 0; i < 5; ++i) {
        words.push_back(kFpSpanWords[0][i]);
        words.push_back(0x91000718);
      }
      words.insert(words.end(),
                   {store ? 0xf9000158u : 0xf9400158u, 0x91000718, kFpSpanWords[0][5], 0x91000718});
      TranslationMetrics metrics;
      LiteTranslateParams p;
      p.metrics = &metrics;
      p.enable_fp_bridges = bridge;
      MachineCode code;
      Compile(words, code, p);
      if (bridge) {
        ASSERT_GT(metrics.fp_bridge_instructions, 0u);
        ASSERT_EQ(metrics.fp_environment_entries, 1u);
      } else {
        ASSERT_GT(metrics.extended_value_spans, 0u);
        ASSERT_GT(metrics.value_memory_crossings, 0u);
        ASSERT_GT(metrics.value_fp_crossings, 0u);
      }
      ScopedExecRegion exec(&code);
      ASSERT_EQ(exec.recovery_map().size(), 1u);
      fault_point = *exec.recovery_map().begin();
      for (unsigned c : {0u, 4u})
        for (unsigned input : {0u, 7u, 12u, 15u}) {
          ThreadState state{}, expected{};
          memcpy(state.cpu.v, kFpSpanInitial[0][input], 64);
          for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 11 + r;
          state.cpu.x[10] = ToGuestAddr(bad);
          state.cpu.cached_fpcr = kFpSpanControls[c];
          state.cpu.emulated_fpsr = 0x8000002;
          state.cpu.flags = 11;
          expected.cpu = state.cpu;
          expected.cpu.x[24] = 42;
          memcpy(expected.cpu.v, kFpSpanExpected[0][4][c][input], 64);
          expected.cpu.emulated_fpsr = kFpSpanExpected[0][4][c][input][8];
          expected.cpu.insn_addr = ToGuestAddr(words.data() + 11);
          fault_seen = 0;
          struct sigaction action{}, previous{};
          action.sa_sigaction = Recover;
          action.sa_flags = SA_SIGINFO;
          sigemptyset(&action.sa_mask);
          ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
          uint64_t saved, after;
          const uint64_t sentinel = 0x140300;
          asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                       : "=&r"(saved)
                       : "r"(sentinel)
                       : "memory");
          Execute(exec, words, state);
          asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                       : "=&r"(after)
                       : "r"(saved)
                       : "memory");
          EXPECT_EQ(after, sentinel);
          ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
          ASSERT_EQ(fault_seen, 1);
          Compare(state.cpu, expected.cpu);
        }
    }
  EXPECT_EQ(munmap(bad, 4096), 0);
}

TEST(ExtendedValueIRTest, LoopFaultRestoresValuesWrittenOnThePreviousIteration) {
  auto* pages = static_cast<uint8_t*>(
      mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(pages, MAP_FAILED);
  ASSERT_EQ(mprotect(pages + 4096, 4096, PROT_NONE), 0);
  for (bool joined : {false, true})
    for (bool vectors : {false, true}) {
      auto words = ValueLoop(false);
      words.insert(words.begin(), 0xf9400155);
      words.insert(words.end() - 2, 0x8b000019);  // x25 = x0+x0, a write-first cache slot.
      if (vectors) words.insert(words.end() - 2, {0x4e22cc20, 0x91000679, 0x4e22cc20});
      if (joined) words.insert(words.begin() + 9, 0x36000089);  // tbz w9,#0,+16
      words.insert(words.end() - 2, 0x9140054a);
      words.back() = 0xb5000009u | (((0u - (words.size() - 1)) & 0x7ffff) << 5);
      TranslationMetrics metrics;
      LiteTranslateParams p;
      p.metrics = &metrics;
      p.enable_fp_bridges = false;
      p.enable_forward_links = true;
      MachineCode code;
      Compile(words, code, p);
      ASSERT_GT(metrics.extended_value_spans, 0u);
      ASSERT_GT(metrics.value_branch_crossings, 0u);
      if (joined) ASSERT_GT(metrics.value_loop_joins, 0u);
      ScopedExecRegion exec(&code);
      ASSERT_EQ(exec.recovery_map().size(), 1u);
      fault_point = *exec.recovery_map().begin();
      for (bool second_iteration : {false, true}) {
        SCOPED_TRACE(second_iteration);
        ThreadState state{}, expected{};
        for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 37 + r;
        state.cpu.x[9] = 3;
        state.cpu.x[10] = ToGuestAddr(pages + (second_iteration ? 0 : 4096));
        const __uint128_t lanes =
            __uint128_t{0x0000000100000001ULL} | (__uint128_t{0x0000000100000001ULL} << 64);
        state.cpu.v[0] = state.cpu.v[1] = lanes * 0x3f800000;
        state.cpu.v[2] = lanes * 0x3e800000;
        expected.cpu = state.cpu;
        expected.cpu.insn_addr = ToGuestAddr(words.data());
        if (second_iteration) do {
            InterpretInsn(&expected);
          } while (expected.cpu.insn_addr != ToGuestAddr(words.data()));
        fault_seen = 0;
        struct sigaction action{}, previous{};
        action.sa_sigaction = Recover;
        action.sa_flags = SA_SIGINFO;
        sigemptyset(&action.sa_mask);
        ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
        Execute(exec, words, state);
        ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
        ASSERT_EQ(fault_seen, 1);
        Compare(state.cpu, expected.cpu);
      }
    }
  EXPECT_EQ(munmap(pages, 8192), 0);
}

TEST(ValueIRTest, RealMemoryFaultObservesFinalValueVersions) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  for (bool store : {false, true}) {
    for (bool cached : {false, true}) {
      std::vector<uint32_t> words =
          cached ? std::vector<uint32_t>{0x91000400, 0xd2800024, 0xd2800044, 0x91000800}
                 : std::vector<uint32_t>{0x8b020020, 0xca040060, 0x8b010040, 0x8b040060};
      words.insert(words.end(), {store ? 0xf9000140u : 0xf9400140u, 0x91000400});
      TranslationMetrics metrics;
      LiteTranslateParams p;
      p.metrics = &metrics;
      MachineCode code;
      Compile(words, code, p);
      ASSERT_GT(metrics.value_spans, 0u);
      ScopedExecRegion exec(&code);
      ASSERT_EQ(exec.recovery_map().size(), 1u);
      fault_point = *exec.recovery_map().begin();
      ThreadState state{}, expected{};
      for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 11 + r * 7;
      state.cpu.x[10] = ToGuestAddr(bad);
      expected.cpu = state.cpu;
      expected.cpu.insn_addr = ToGuestAddr(words.data());
      for (unsigned i = 0; i < 4; ++i) InterpretInsn(&expected);
      fault_seen = 0;
      struct sigaction action{}, previous{};
      action.sa_sigaction = Recover;
      action.sa_flags = SA_SIGINFO;
      sigemptyset(&action.sa_mask);
      ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
      Execute(exec, words, state);
      ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
      ASSERT_EQ(fault_seen, 1);
      Compare(state.cpu, expected.cpu);
    }
  }
  EXPECT_EQ(munmap(bad, 4096), 0);
}

ThreadState* interrupted;
volatile sig_atomic_t signal_seen;
void Interrupt(int) {
  signal_seen = 1;
  interrupted->pending_signals_status.store(kPendingSignalsPresent);
}

TEST(ExtendedValueIRTest, RealSignalExitsAnAllocatedLoopWithCurrentVersions) {
  const auto words = ValueLoop(false);
  RequireControlValues(words);
  MachineCode code;
  Compile(words, code, {});
  ScopedExecRegion exec(&code);
  ThreadState state{};
  constexpr uint64_t count = 100000000;
  state.cpu.x[9] = count;
  state.cpu.flags = 11;
  interrupted = &state;
  signal_seen = 0;
  struct sigaction action{}, previous{};
  action.sa_handler = Interrupt;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  const pthread_t target = pthread_self();
  std::thread sender([target] {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_EQ(pthread_kill(target, SIGUSR1), 0);
  });
  Execute(exec, words, state);
  sender.join();
  ASSERT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
  EXPECT_EQ(signal_seen, 1);
  EXPECT_GT(state.cpu.x[9], 0u);
  const uint64_t iterations = count - state.cpu.x[9];
  ASSERT_GT(iterations, 0u);
  EXPECT_EQ(state.cpu.x[19], iterations * 16);
  EXPECT_EQ(state.cpu.x[0], (iterations - 1) * 16 + 1);
  EXPECT_EQ(state.cpu.flags, 11u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data()));
}

TEST(ValueIRTest, RealSignalAndLoopBackedgeSynchronizeValues) {
  const std::vector<uint32_t> words = {
      0x91000400, 0xd2800024, 0xd2800044, 0x91000400, 0xf1000529, 0x54ffff61};
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  MachineCode code;
  Compile(words, code, p);
  ASSERT_GT(metrics.value_spans, 0u);
  ScopedExecRegion exec(&code);
  ThreadState state{};
  constexpr uint64_t count = 100000000;
  state.cpu.x[9] = count;
  interrupted = &state;
  signal_seen = 0;
  struct sigaction action{}, previous{};
  action.sa_handler = Interrupt;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  const pthread_t target = pthread_self();
  std::thread sender([target] {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_EQ(pthread_kill(target, SIGUSR1), 0);
  });
  Execute(exec, words, state);
  sender.join();
  ASSERT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
  EXPECT_EQ(signal_seen, 1);
  EXPECT_GT(state.cpu.x[9], 0u);
  EXPECT_EQ(state.cpu.x[0], 2 * (count - state.cpu.x[9]));
  EXPECT_EQ(state.cpu.x[4], 2u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data()));
}

TEST(GeneralValueIRTest, JoinedLoopsAlternateBothPathsAndKeepLoopInvariants) {
  for (bool flags : {false, true}) {
    auto words = ValueLoop(flags);
    words.insert(words.begin() + 5, 0x36000089);  // tbz w9,#0,+16, alternates by iteration
    words.insert(words.begin(), 0x8b160eb7);      // x23 = x21 + (x22 << 3), loop invariant
    words.back() =
        (flags ? 0x54000001u : 0xb5000009u) | (((0u - (words.size() - 1)) & 0x7ffff) << 5);
    TranslationMetrics metrics;
    LiteTranslateParams p;
    p.metrics = &metrics;
    p.enable_forward_links = true;
    MachineCode code;
    Compile(words, code, p);
    ASSERT_GT(metrics.value_loop_joins, 0u);
    ASSERT_GT(metrics.value_loop_invariants, 0u);
    Check(words, 64, true, true);
  }
}

TEST(GeneralValueIRTest, PressureSplitsRetainUsefulPrefixes) {
  std::vector<uint32_t> words;
  for (unsigned i = 0; i < 16; ++i) {
    words.push_back(0x91000400 | (20u << 5) | i);
    words.push_back(0x91000800 | (20u << 5) | i);  // overwritten pure definition
  }
  for (unsigned i = 0; i < 16; ++i) words.push_back(0x8b000000 | (i << 16) | (18u << 5) | 18);
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  MachineCode code;
  Compile(words, code, p);
  ASSERT_GT(metrics.value_pressure_fallbacks, 0u);
  ASSERT_GT(metrics.value_split_spans, 0u);
  ASSERT_GT(metrics.value_spans, 0u);
  Check(words, 64);
}

TEST(GeneralValueIRTest, CommonIntegerExpressionsPreserveNativeInstructionSemantics) {
  const std::vector<uint32_t> words{0x8b020c20,
                                    0x8b020c23,
                                    0x91000421,
                                    0x8b020c24,
                                    0x0b020c25,
                                    0x0b020c26,
                                    0x910043e7,
                                    0x910043e8,
                                    0x910007ff,
                                    0x910043e9,
                                    0x8b1f03ea};
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  MachineCode code;
  Compile(words, code, p);
  ASSERT_GE(metrics.value_common_expressions, 3u);
  Check(words, 256, false);
}

TEST(GeneralValueIRTest, CommonExpressionsAcrossStoresAndAliasedLoads) {
  const std::vector<uint32_t> words{
      0x8b020c20, 0x8b020c23, 0xf9000144, 0xf9400141, 0x8b020c25, 0x8b020c26};
  TranslationMetrics metrics;
  LiteTranslateParams p;
  p.metrics = &metrics;
  MachineCode code;
  Compile(words, code, p);
  ASSERT_EQ(metrics.value_common_expressions, 2u);
  ScopedExecRegion exec(&code);
  uint64_t seed = 0x1589bcda267;
  for (unsigned trial = 0; trial < 256; ++trial) {
    uint64_t memory = 0;
    ThreadState actual{}, expected{};
    for (unsigned r = 0; r < 31; ++r) actual.cpu.x[r] = Random(seed);
    actual.cpu.x[10] = ToGuestAddr(&memory);
    expected.cpu = actual.cpu;
    expected.cpu.insn_addr = ToGuestAddr(words.data());
    for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
    const uint64_t expected_memory = memory;
    memory = 0;
    Execute(exec, words, actual);
    Compare(actual.cpu, expected.cpu);
    EXPECT_EQ(memory, expected_memory);
  }
}

TEST(ValueIRTest, ExpandedMultiplyAndBitfieldVersionsMatchInterpreter) {
  uint64_t seed = 0x19a7cb387431;
  for (unsigned program = 0; program < 100; ++program) {
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 32; ++i) {
      const unsigned wide = Random(seed) & 1, width = wide ? 64 : 32;
      const unsigned rd = Random(seed) % 16, rn = Random(seed) % 32;
      if (Random(seed) & 1) {
        words.push_back(0x1b000000u | (wide << 31) | ((Random(seed) % 32) << 16) |
                        ((Random(seed) & 1) << 15) | ((Random(seed) % 32) << 10) | (rn << 5) | rd);
      } else {
        words.push_back(0x13000000u | (wide << 31) | (wide << 22) | ((Random(seed) % 3) << 29) |
                        ((Random(seed) % width) << 16) | ((Random(seed) % width) << 10) |
                        (rn << 5) | rd);
      }
    }
    Check(words, 16, false);
  }
  std::vector<uint32_t> chain;
  for (unsigned i = 0; i < 16; ++i)
    chain.push_back(0x9b140000u | (i << 10) | (((i + 15) % 16) << 5) | i);
  Check(chain, 64);
}

TEST(ValueIRTest, ExpandedSimdValuesRetainAliasesAndInactiveLanes) {
  // Each operation feeds another definition, including Q=0 normalization and
  // a source/destination alias. Pure overwritten vector values can die.
  for (unsigned size = 0; size < 4; ++size) {
    for (unsigned q = size == 3 ? 1 : 0; q < 2; ++q) {
      std::vector<uint32_t> families = {0x0e208400u,
                                        0x2e208400u,
                                        0x2e208c00u,
                                        0x2e203c00u,
                                        0x0e003800u,
                                        0x0e007800u,
                                        0x0e001800u,
                                        0x0e005800u,
                                        0x0e002800u,
                                        0x0e006800u};
      if (size < 3) families.push_back(0x0e209c00u);
      for (auto base : families) {
        const uint32_t op = base | (q << 30) | (size << 22);
        Check({op | (2 << 16) | (1 << 5), op | (3 << 16), op | (4 << 16), op | (5 << 16)}, 32);
      }
      const unsigned bits = 8u << size;
      for (unsigned shift : {1u, bits - 1}) {
        for (auto base : {0x0f005400u, 0x0f000400u, 0x2f000400u}) {
          const unsigned imm = base == 0x0f005400u ? bits + shift : 2 * bits - shift;
          const uint32_t op = base | (q << 30) | (imm << 16);
          Check({op | (1 << 5), op, op, op}, 32);
        }
      }
    }
  }
  for (unsigned q = 0; q < 2; ++q) {
    for (unsigned offset = 0; offset < (q ? 16u : 8u); ++offset) {
      const uint32_t op = 0x2e000000u | (q << 30) | (offset << 11);
      Check({op | (2 << 16) | (1 << 5), op | (3 << 16), op | (4 << 16), op | (5 << 16)}, 32);
    }
  }
}

TEST(ExtendedValueIRTest, VectorConstantScratchExpiresAcrossFpAndForwardEdges) {
  const std::vector<uint32_t> suffix{0x4e228484, 0x4e228484, 0x4e228484};
  for (bool branch : {false, true}) {
    std::vector<uint32_t> words{0x4f00e420};
    if (branch) words.push_back(0xb4000049);
    words.insert(words.end(), {0x6ea0f862, 0x4f00e421, 0x4e228463, 0x4f00e424});
    words.insert(words.end(), suffix.begin(), suffix.end());
    Check(words, 64);
  }
}

TEST(ExtendedValueIRTest, EdgeUsesSurviveFlagsAndFpInTheFinalPredecessor) {
  for (bool fp : {false, true}) {
    std::vector<uint32_t> words;
    for (unsigned r = 0; r < 8; ++r) words.push_back(0x91000400u | ((r ? r - 1 : 20) << 5) | r);
    words.insert(words.end(), {0xb4000069, 0x91000400, fp ? 0x4e22cc20u : 0xb1000442u});
    words.push_back(0x8b07000a);  // Consume the joined x0 and unchanged x7.
    for (unsigned r = 11; r < 20; ++r) words.push_back(0x91000400u | ((r - 1) << 5) | r);
    Check(words, 64, true, false, fp);
  }
}

TEST(ExtendedValueIRTest, JoinedLoopsKeepEdgeUsesAliveAfterFinalDefinition) {
  uint64_t seed = 0x194abcd617;
  for (unsigned trial = 0; trial < 100; ++trial) {
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 18; ++i) {
      if (i == 3 || i == 10) words.push_back(0x36000089);
      unsigned rd = Random(seed) % 6, rn = Random(seed) % 6;
      words.push_back(0x91000000 | ((Random(seed) % 64) << 10) | (rn << 5) | rd);
    }
    words.push_back(0xd1000529);
    words.push_back(0xb5000009u | (((0u - words.size()) & 0x7ffff) << 5));
    Check(words, 16, false, true);
  }
}

TEST(ExtendedValueIRTest, SpareVectorRegistersPreserveGprValuesAcrossFp) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 5; ++r) words.push_back(0x91000000u | ((r + 1) << 10) | (20u << 5) | r);
  words.insert(words.end(), std::begin(kFpSpanWords[0]), std::end(kFpSpanWords[0]));
  for (unsigned r = 1; r < 5; ++r) words.push_back(0x8b000000u | (r << 16));
  std::vector<arm64::IntegerIRInsn> ir;
  for (unsigned i = 0; i < words.size(); ++i) {
    auto x = arm64::DecodeIntegerIR(words[i], 0x1000 + i * 4, true, true, true);
    ASSERT_TRUE(x.has_value());
    ir.push_back(*x);
  }
  auto plan = arm64::BuildExtendedValuePlan(ir);
  ASSERT_TRUE(plan.allocated);
  EXPECT_FALSE(plan.nodes[5].fp_preserves.empty());
  EXPECT_FALSE(arm64::BuildExtendedValuePlan(ir, true, true, true, false).allocated);
  TranslationMetrics metrics;
  LiteTranslateParams params;
  params.metrics = &metrics;
  params.enable_value_cse = false;
  MachineCode code;
  Compile(words, code, params);
  ASSERT_GT(metrics.value_fp_preserves, 0u);
  ScopedExecRegion exec(&code);
  for (unsigned control = 0; control < 8; ++control)
    for (unsigned input = 0; input < 16; ++input) {
      ThreadState state{};
      memcpy(state.cpu.v, kFpSpanInitial[0][input], 64);
      state.cpu.cached_fpcr = kFpSpanControls[control];
      state.cpu.emulated_fpsr = 0x8000002;
      state.cpu.x[20] = UINT64_C(0x8123456789abcdef);
      Execute(exec, words, state);
      const auto& expected = kFpSpanExpected[0][5][control][input];
      for (unsigned r = 0; r < 4; ++r) {
        EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[r]), expected[2 * r]);
        EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[r] >> 64), expected[2 * r + 1]);
      }
      EXPECT_EQ(state.cpu.emulated_fpsr, expected[8]);
      EXPECT_EQ(state.cpu.x[0], state.cpu.x[20] * 5 + 15);
      for (unsigned r = 1; r < 5; ++r) EXPECT_EQ(state.cpu.x[r], state.cpu.x[20] + r + 1);
    }
}

TEST(ExtendedValueIRTest, ScalarSignsZeroInactiveLanesInsideAllocatedSpans) {
  for (uint32_t width : {0u, 0x00400000u}) {
    Check({0x1e20c020u | width,
           0x1e214000u | width,
           0x1e20c000u | width,
           0x1e214000u | width,
           0x1e20c002u | width,
           0x1e214043u | width},
          64);
  }
}

TEST(ExtendedValueIRTest, HotpathRegisterCompareBackedges) {
  for (uint32_t cmp : {0xeb1f013fu, 0x6b1f013fu}) {
    auto words = ValueLoop(false);
    words.pop_back();
    words.push_back(cmp);  // CMP X9/W9, ZR, retaining the whole loop value plan.
    words.push_back(0x54000001u | (((0u - words.size()) & 0x7ffff) << 5));
    RequireControlValues(words);
    Check(words, 64, true, true);
  }
  for (uint32_t cmp :
       {0xeb01001fu, 0x6b01001fu, 0xab01001fu, 0x2b01001fu, 0xeb1f03ffu, 0x2b1f03ffu}) {
    std::vector<uint32_t> words;
    for (unsigned r = 0; r < 16; ++r) words.push_back(0x91000400u | ((r ? r - 1 : 20) << 5) | r);
    words.push_back(cmp);
    words.push_back(0x9a8b014a);  // CSEL X10,X10,X11,EQ consumes the resulting flags.
    Check(words, 256, false);
  }
}

}  // namespace
}  // namespace berberis
