// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <csignal>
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
#include "geekbench2_oracle.inc"

class Geekbench2OracleTest : public testing::TestWithParam<unsigned> {};
// Split by family, keeping exhaustive immediate/lane coverage in each case.
TEST_P(Geekbench2OracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  unsigned family = 0;
  for (unsigned index = 0; index < std::size(kGeekbench2Oracle); ++index) {
    const auto& test = kGeekbench2Oracle[index];
    if (index && strcmp(test.name, kGeekbench2Oracle[index - 1].name)) ++family;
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
        for (unsigned seed = 0; seed < std::size(kGeekbench2Vectors); ++seed) {
          ThreadState state{};
          for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1122334455667788ULL + r;
          memcpy(state.cpu.v, kGeekbench2Vectors[seed], sizeof(state.cpu.v));
          state.cpu.x[0] = 0x1122;
          state.cpu.x[1] = 0x3344;
          state.cpu.sp = 0x123456780;
          state.cpu.flags = 0xb;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          alignas(16) std::array<uint8_t, 4096> bytes;
          for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = i * 73 + 19;
          state.cpu.x[1] = ToGuestAddr(bytes.data() + 2048 + (seed % 16));
          state.cpu.sp = state.cpu.x[1];
          const CPUState initial = state.cpu;
          if (!mode)
            InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
          else
            berberis_RunGeneratedCode(&state, AsHostCode(exec->GetHostCodeAddr()));
          const auto* vectors = reinterpret_cast<const uint64_t*>(state.cpu.v);
          for (unsigned i = 0; i < 64; ++i) mix(vectors[i]);
          mix(0);  // Pair memory operations do not write back their base.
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
INSTANTIATE_TEST_SUITE_P(AllForms,
                         Geekbench2OracleTest,
                         testing::Range(0u, kGeekbench2FamilyCount));

TEST(Geekbench2Test, MixedRegionsPreserveAliasedRegisterCaches) {
  InitHostEntries();
  for (const auto& test : kGeekbench2Oracle) {
    if (test.group == Geekbench2Group::kMemory) continue;
    for (unsigned alias = 0; alias < 5; ++alias) {
      // Repeated vector reads make cache selection profitable. Include the
      // instruction after a read and before more reads of its destination.
      const unsigned rd = test.code[alias] & 31;
      std::vector<uint32_t> words(4, 0x4ea01c00u | (rd << 16) | (rd << 5) | 29);
      words.push_back(test.code[alias]);
      for (unsigned i = 0; i < 4; ++i) words.push_back(0x4ea01c00u | (rd << 16) | (rd << 5) | 28);
      const auto pc = ToGuestAddr(words.data());
      ThreadState reference{};
      memcpy(reference.cpu.v, kGeekbench2Vectors[3], sizeof(reference.cpu.v));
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

TEST(Geekbench2Test, EveryObservedEncodingTranslates) {
  InitHostEntries();
  for (bool mapping : {false, true})
    for (uint32_t word :
         {0x4e647461u, 0x4e617441u, 0x6ebaef7au, 0x6eb3efbcu, 0x4e606840u, 0x4e607800u, 0x4e607821u,
          0x6e762676u, 0x4e7d0691u, 0x4e7d2685u, 0x4e782721u, 0x4e7b0646u, 0x4e7b2652u, 0x4e780734u,
          0x4e7626a0u, 0x4e7204d8u, 0x4e732635u, 0x4e7224c5u, 0x4e7024e7u, 0x0e657485u, 0x0e637443u,
          0x4e606862u, 0x4e606882u, 0x4e607842u, 0x4e7516c5u, 0x4e601421u, 0x4e601442u, 0x6c3b5113u,
          0x4e631482u, 0x5e614821u, 0x2e225020u, 0x0e632424u, 0x0e612464u, 0x4f28e421u, 0x4f28e4a5u,
          0x4f28e4e7u, 0x2e2450a0u, 0x2e2650a1u, 0x0ea07421u, 0x0ea07441u, 0x4e606843u, 0x4e701484u,
          0x2e2450c1u, 0x6e607800u, 0x6e607b01u, 0x4e601425u, 0x2e235040u, 0x2e2350a1u, 0x6e607821u,
          0x6e607863u, 0x6e607842u, 0x6e607a04u, 0x2e752695u, 0x6e60796bu, 0x6e607884u, 0x6e607a94u,
          0x6e607b50u, 0x2e772697u, 0x6e6078a3u, 0x4e671484u, 0x0f38fca6u}) {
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
}

volatile sig_atomic_t pair_fault_seen;
uintptr_t pair_fault_pc, pair_recovery_pc;
void RecoverPairFault(int signo, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  if (uc->uc_mcontext.sc_pc != pair_fault_pc) _exit(128 + signo);
  pair_fault_seen = 1;
  uc->uc_mcontext.sc_pc = pair_recovery_pc;
}
TEST(Geekbench2Test, NonTemporalPairsRecoverEveryMemoryAccess) {
  InitHostEntries();
  for (const auto& test : kGeekbench2Oracle) {
    if (test.group != Geekbench2Group::kMemory || ((test.code[0] >> 15) & 127)) continue;
    for (bool mapping : {false, true}) {
      uint32_t word = test.code[0];
      const auto pc = ToGuestAddr(&word);
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
      ScopedExecRegion exec(&code);
      unsigned size = 4u << (word >> 30), step = std::min(size, 8u);
      unsigned count = 2 * size / step;
      const bool vector_load = size == 16 && (word & (1u << 26)) && (word & (1u << 22));
      ASSERT_EQ(exec.recovery_map().size(), vector_load ? 2u : count);
      std::vector<std::pair<uintptr_t, uintptr_t>> points(exec.recovery_map().begin(),
                                                          exec.recovery_map().end());
      std::sort(points.begin(), points.end());
      for (unsigned access = 0; access < count; ++access) {
        // Retain all four 64-bit boundary scenarios even though Q loads
        // now issue two vector accesses. Either half faults at the same PC.
        const unsigned point = vector_load ? access / 2 : access;
        pair_fault_pc = points[point].first;
        pair_recovery_pc = points[point].second;
        pair_fault_seen = 0;
        size_t page = getpagesize();
        void* memory =
            mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(memory, MAP_FAILED);
        memset(memory, 0x5a, page);
        ASSERT_EQ(mprotect(static_cast<char*>(memory) + page, page, PROT_NONE), 0);
        ThreadState state{};
        memcpy(state.cpu.v, kGeekbench2Vectors[3], sizeof(state.cpu.v));
        state.cpu.x[1] = (ToGuestAddr(memory) + page - access * step) | 0xab00000000000000ULL;
        state.cpu.flags = 0xb;
        state.cpu.emulated_fpsr = 0x08000012;
        state.cpu.insn_addr = pc;
        auto initial = state.cpu;
        SetResidence(state, kOutsideGeneratedCode);
        struct sigaction action{}, previous{};
        action.sa_sigaction = RecoverPairFault;
        action.sa_flags = SA_SIGINFO;
        sigemptyset(&action.sa_mask);
        ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        int restored = sigaction(SIGSEGV, &previous, nullptr);
        int unmapped = munmap(memory, page * 2);
        ASSERT_EQ(restored, 0);
        ASSERT_EQ(unmapped, 0);
        EXPECT_EQ(pair_fault_seen, 1);
        EXPECT_EQ(memcmp(state.cpu.v, initial.v, sizeof(initial.v)), 0);
        EXPECT_EQ(memcmp(state.cpu.x, initial.x, sizeof(initial.x)), 0);
        EXPECT_EQ(state.cpu.flags, initial.flags);
        EXPECT_EQ(state.cpu.emulated_fpsr, initial.emulated_fpsr);
        EXPECT_EQ(state.cpu.insn_addr, pc);
        EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
      }
    }
  }
}

#include "geekbench2_fp_oracle.inc"
class Geekbench2FpOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(Geekbench2FpOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  const auto& test = kGeekbench2FpOracle[GetParam()];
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
                    kGeekbench2FpValues[test.width == 64][(seed + lane * 17 + reg * 29) % 128];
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
                         Geekbench2FpOracleTest,
                         testing::Range(0u, unsigned(std::size(kGeekbench2FpOracle))));

}  // namespace
}  // namespace berberis
