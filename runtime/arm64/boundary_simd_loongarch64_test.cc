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
#include "boundary_simd_oracle.inc"

class BoundarySimdOracleTest : public testing::TestWithParam<unsigned> {};
// Split by family, keeping exhaustive immediate/lane coverage in each case.
TEST_P(BoundarySimdOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  unsigned family = 0;
  for (unsigned index = 0; index < std::size(kBoundarySimdOracle); ++index) {
    const auto& test = kBoundarySimdOracle[index];
    if (index && strcmp(test.name, kBoundarySimdOracle[index - 1].name)) ++family;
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
        for (unsigned seed = 0; seed < std::size(kBoundarySimdVectors); ++seed) {
          ThreadState state{};
          for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1122334455667788ULL + r;
          memcpy(state.cpu.v, kBoundarySimdVectors[seed], sizeof(state.cpu.v));
          state.cpu.x[0] = 0x1122;
          state.cpu.x[1] = 0x3344;
          state.cpu.sp = 0x123456780;
          state.cpu.flags = 0xb;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          alignas(16) std::array<uint8_t, 128> bytes;
          for (unsigned i = 0; i < bytes.size(); ++i) bytes[i] = i * 73 + 19;
          state.cpu.x[1] = ToGuestAddr(bytes.data() + 64 + (seed % 8));
          state.cpu.sp = state.cpu.x[1];
          state.cpu.x[9] = 47;
          const CPUState initial = state.cpu;
          if (!mode)
            InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
          else
            berberis_RunGeneratedCode(&state, AsHostCode(exec->GetHostCodeAddr()));
          const auto* vectors = reinterpret_cast<const uint64_t*>(state.cpu.v);
          for (unsigned i = 0; i < 64; ++i) mix(vectors[i]);
          mix(test.group == BoundarySimdGroup::kMemory
                  ? (alias == 4 ? state.cpu.sp - initial.sp : state.cpu.x[1] - initial.x[1])
                  : 0);
          mix(uint64_t{state.cpu.flags} << 28);
          mix(state.cpu.emulated_fpsr);
          for (auto byte : bytes) mix(byte);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4) << test.name;
          for (unsigned r = 0; r < 31; ++r)
            if (test.group != BoundarySimdGroup::kMemory || r != 1)
              ASSERT_EQ(state.cpu.x[r], initial.x[r]) << test.name << " x" << r;
          if (test.group != BoundarySimdGroup::kMemory) ASSERT_EQ(state.cpu.sp, initial.sp);
        }
      }
      ASSERT_EQ(hash, test.hash) << test.name << " index=" << index << " mode=" << mode
                                 << " word=" << std::hex << test.code[0];
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms,
                         BoundarySimdOracleTest,
                         testing::Range(0u, kBoundarySimdFamilyCount));

TEST(BoundarySimdTest, MixedRegionsPreserveAliasedRegisterCaches) {
  InitHostEntries();
  for (const auto& test : kBoundarySimdOracle) {
    if (test.group == BoundarySimdGroup::kMemory) continue;
    for (unsigned alias = 0; alias < 5; ++alias) {
      // Repeated vector reads make cache selection profitable. Include the
      // instruction after a read and before more reads of its destination.
      const unsigned rd = test.code[alias] & 31;
      std::vector<uint32_t> words(4, 0x4ea01c00u | (rd << 16) | (rd << 5) | 29);
      words.push_back(test.code[alias]);
      for (unsigned i = 0; i < 4; ++i) words.push_back(0x4ea01c00u | (rd << 16) | (rd << 5) | 28);
      const auto pc = ToGuestAddr(words.data());
      ThreadState reference{};
      memcpy(reference.cpu.v, kBoundarySimdVectors[3], sizeof(reference.cpu.v));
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

TEST(BoundarySimdTest, EveryObservedEncodingTranslates) {
  InitHostEntries();
  for (bool mapping : {false, true})
    for (uint32_t word :
         {0x6e203820u, 0x6e2038c3u, 0x6e2038a2u, 0x0de7e040u, 0x0dffe170u, 0x0de7c040u,
          0x2ebf5404u, 0x4de7e040u, 0x4f117610u, 0x0f117610u, 0xd5033fdfu, 0xd4000001u,
          0xd51b4428u, 0xd51b4400u, 0xd51b4408u, 0xd50b7529u, 0xd50b7b2au, 0xd50b7e29u,
          0xd53be049u, 0xd53be048u, 0xd53be055u, 0xd53be04au, 0xd53be057u}) {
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
volatile sig_atomic_t replicate_fault_seen;
uintptr_t replicate_fault_pc, replicate_recovery_pc;
void RecoverPairFault(int signo, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  if (uc->uc_mcontext.sc_pc != replicate_fault_pc) _exit(128 + signo);
  replicate_fault_seen = 1;
  uc->uc_mcontext.sc_pc = replicate_recovery_pc;
}
TEST(BoundarySimdTest, ReplicateLoadsRecoverEveryMemoryAccess) {
  InitHostEntries();
  for (const auto& test : kBoundarySimdOracle) {
    if (test.group != BoundarySimdGroup::kMemory) continue;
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
      unsigned step = 1u << ((word >> 10) & 3);
      unsigned count = 1 + ((word >> 21) & 1) + 2 * ((word >> 13) & 1);
      ASSERT_EQ(exec.recovery_map().size(), count);
      std::vector<std::pair<uintptr_t, uintptr_t>> points(exec.recovery_map().begin(),
                                                          exec.recovery_map().end());
      std::sort(points.begin(), points.end());
      for (unsigned access = 0; access < count; ++access) {
        replicate_fault_pc = points[access].first;
        replicate_recovery_pc = points[access].second;
        replicate_fault_seen = 0;
        size_t page = getpagesize();
        void* memory =
            mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(memory, MAP_FAILED);
        memset(memory, 0x5a, page);
        ASSERT_EQ(mprotect(static_cast<char*>(memory) + page, page, PROT_NONE), 0);
        ThreadState state{};
        memcpy(state.cpu.v, kBoundarySimdVectors[3], sizeof(state.cpu.v));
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
        EXPECT_EQ(replicate_fault_seen, 1);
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

}  // namespace
}  // namespace berberis
