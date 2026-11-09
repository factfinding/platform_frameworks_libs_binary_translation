// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <signal.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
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
#include "general_simd_oracle.inc"

class GeneralSimdOracleTest : public testing::TestWithParam<unsigned> {};
// Split by family, keeping exhaustive immediate/lane coverage in each case.
TEST_P(GeneralSimdOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  unsigned family = 0;
  for (unsigned index = 0; index < std::size(kGeneralOracle); ++index) {
    const auto& test = kGeneralOracle[index];
    if (index && strcmp(test.name, kGeneralOracle[index - 1].name)) ++family;
    if (family != GetParam()) continue;
    for (unsigned mode = 0; mode < 3; ++mode) {
      uint64_t hash = 14695981039346656037ULL;
      auto mix = [&hash](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
      for (unsigned alias = 0; alias < 3; ++alias) {
        uint32_t word = test.code[alias];
        const GuestAddr pc = ToGuestAddr(&word);
        const unsigned rd = word & 31, rn = (word >> 5) & 31;
        const bool memory = test.group == GeneralGroup::kMemory;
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
        for (unsigned seed = 0; seed < 4; ++seed) {
          ThreadState state{};
          for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1122334455667788ULL + r;
          memcpy(state.cpu.v, kGeneralVectors[seed], sizeof(state.cpu.v));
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
          if (test.group == GeneralGroup::kUmov && rd != 31) extra = state.cpu.x[rd];
          if (memory) extra = (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) - base;
          mix(extra);
          mix(uint64_t{state.cpu.flags} << 28);
          mix(state.cpu.emulated_fpsr);
          for (auto byte : bytes) mix(byte);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4) << test.name;
          for (unsigned r = 0; r < 31; ++r)
            if (!(memory && r == rn) && !(test.group == GeneralGroup::kUmov && r == rd))
              ASSERT_EQ(state.cpu.x[r], initial.x[r]) << test.name << " x" << r;
          if (!memory || rn != 31) ASSERT_EQ(state.cpu.sp, initial.sp);
        }
      }
      ASSERT_EQ(hash, test.hash) << test.name << " index=" << index << " mode=" << mode
                                 << " word=" << std::hex << test.code[0];
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms, GeneralSimdOracleTest, testing::Range(0u, 152u));
TEST(GeneralSimdTest, RejectsReservedFormsAndDisabledMemory) {
  for (uint32_t word : {0x0e003c20u,
                        0x4e103c20u,
                        0x4e043c20u,
                        0x0e083c20u,
                        0x2ee23c20u,
                        0x0eb1b820u,
                        0x4ef1b820u,
                        0x0ee1b820u,
                        0x1e612028u,
                        0x2ee28c20u,  // CMEQ V.1D is reserved.
                        0x0ee09820u,
                        0x6ee2a420u,     // UMAXP D elements are reserved.
                        0x6ea00820u,     // REV32 S elements are reserved.
                        0xdc000000u,     // SIMD literal opc=3 is reserved.
                        0x1eb80000u}) {  // FCVTZS ftype=2 is reserved.
    MachineCode code;
    LiteTranslateParams params;
    const auto pc = ToGuestAddr(&word);
    params.end_pc = pc + 4;
    params.allow_dispatch = false;
    auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
    EXPECT_FALSE(ok) << std::hex << word;
    EXPECT_EQ(end, pc);
  }
  for (const auto& test : kGeneralOracle) {
    if (test.group != GeneralGroup::kMemory) continue;
    MachineCode code;
    LiteTranslateParams params;
    const auto pc = ToGuestAddr(test.code);
    params.end_pc = pc + 4;
    params.allow_dispatch = false;
    params.enable_guest_memory = false;
    auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
    EXPECT_FALSE(ok) << test.name;
    EXPECT_EQ(end, pc);
  }
}

TEST(GeneralSimdTest, MixedRegionsPreserveAliasedRegisterCaches) {
  InitHostEntries();
  const char* last = nullptr;
  for (const auto& test : kGeneralOracle) {
    const bool memory = test.group == GeneralGroup::kMemory;
    if ((memory && strncmp(test.name, "LD1R_", 5)) || (last && !strcmp(last, test.name))) continue;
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
      memcpy(reference.cpu.v, kGeneralVectors[3], sizeof(reference.cpu.v));
      reference.cpu.insn_addr = pc;
      reference.cpu.flags = 0xb;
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
      }
    }
  }
}

std::array<std::pair<uintptr_t, uintptr_t>, 8> g_general_recovery;
unsigned g_general_recovery_count;
volatile sig_atomic_t g_general_fault_seen;
void RecoverGeneralSimdFault(int signal, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  for (unsigned i = 0; i < g_general_recovery_count; ++i) {
    auto [fault, recovery] = g_general_recovery[i];
    if (uc->uc_mcontext.sc_pc == fault) {
      g_general_fault_seen = 1;
      uc->uc_mcontext.sc_pc = recovery;
      return;
    }
  }
  _exit(128 + signal);
}

TEST(GeneralSimdTest, StructureLoadFaultKeepsAllVectorsAndWritebackUnchanged) {
  InitHostEntries();
  const size_t page = sysconf(_SC_PAGESIZE);
  auto* memory = static_cast<uint8_t*>(
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(memory, MAP_FAILED);
  memset(memory, 0xaa, page);
  ASSERT_EQ(mprotect(memory + page, page, PROT_NONE), 0);
  for (unsigned q = 0; q < 2; ++q)
    for (unsigned opcode : {7u, 10u, 6u, 2u})
      for (bool mapping : {false, true}) {
        uint32_t word = 0x0cdf003fu | (q << 30) | (opcode << 12);  // LD1 V31..., [X1], #size
        const auto pc = ToGuestAddr(&word);
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mapping;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
        ScopedExecRegion exec(&code);
        g_general_recovery_count = exec.recovery_map().size();
        ASSERT_LE(g_general_recovery_count, g_general_recovery.size());
        std::copy(
            exec.recovery_map().begin(), exec.recovery_map().end(), g_general_recovery.begin());
        for (unsigned index = 0; index < g_general_recovery_count; ++index) {
          ThreadState state{};
          memcpy(state.cpu.v, kGeneralVectors[3], sizeof(state.cpu.v));
          state.cpu.x[1] = ToGuestAddr(memory + page - index * 8) | 0xab00000000000000ULL;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          const CPUState initial = state.cpu;
          g_general_fault_seen = 0;
          struct sigaction action{}, previous{};
          action.sa_sigaction = RecoverGeneralSimdFault;
          action.sa_flags = SA_SIGINFO;
          sigemptyset(&action.sa_mask);
          ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
          berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
          EXPECT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
          EXPECT_EQ(g_general_fault_seen, 1);
          EXPECT_EQ(state.cpu.insn_addr, pc);
          EXPECT_EQ(memcmp(state.cpu.v, initial.v, sizeof(state.cpu.v)), 0);
          EXPECT_EQ(state.cpu.x[1], initial.x[1]);
        }
      }
  EXPECT_EQ(munmap(memory, page * 2), 0);
}

#include "literal_encodings.inc"
TEST(GeneralSimdTest, LiteralLoadsAllWidthsOffsetsAndZeroRegisters) {
  InitHostEntries();
  for (const auto& test : kLiteralCases) {
    MachineCode code;
    LiteTranslateParams params;
    const auto pc = ToGuestAddr(&test.code);
    params.end_pc = pc + 4;
    params.allow_dispatch = false;
    params.enable_guest_memory = false;
    auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
    EXPECT_FALSE(ok) << test.name;
    EXPECT_EQ(end, pc);
  }
  std::vector<uint32_t> memory(3 * 1024 * 1024 / 4, 0xfedcba98);
  auto* word = memory.data() + 1024 * 1024 / 4;
  const auto pc = ToGuestAddr(word);
  for (const auto& test : kLiteralCases)
    for (unsigned mode = 0; mode < 3; ++mode) {
      *word = test.code;
      ThreadState state{};
      memset(state.cpu.v, 0xcd, sizeof(state.cpu.v));
      for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0xffffffffffffffff;
      state.cpu.sp = 0xabc123;
      state.cpu.flags = 0xb;
      state.cpu.insn_addr = pc;
      const CPUState initial = state.cpu;
      CPUState expected = initial;
      const auto* address = reinterpret_cast<const uint8_t*>(word) + test.offset;
      if (test.simd) {
        expected.v[test.rd] = 0;
        memcpy(&expected.v[test.rd], address, test.size);
      } else if (test.rd != 31) {
        uint64_t value = 0;
        memcpy(&value, address, test.size);
        expected.x[test.rd] = test.sign ? uint64_t(int64_t(int32_t(value))) : value;
      }
      if (!mode)
        InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
      else {
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mode == 2;
        auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
        ASSERT_TRUE(ok) << test.name;
        ASSERT_EQ(end, pc + 4);
        ScopedExecRegion exec(&code);
        SetResidence(state, kOutsideGeneratedCode);
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      }
      EXPECT_EQ(memcmp(state.cpu.x, expected.x, sizeof(expected.x)), 0)
          << test.name << " mode=" << mode;
      EXPECT_EQ(memcmp(state.cpu.v, expected.v, sizeof(expected.v)), 0)
          << test.name << " mode=" << mode;
      EXPECT_EQ(state.cpu.sp, expected.sp);
      EXPECT_EQ(state.cpu.flags, expected.flags);
      EXPECT_EQ(state.cpu.insn_addr, pc + 4);
    }
}

TEST(GeneralSimdTest, LiteralDestinationsStayCoherentWithRepeatedVectorReads) {
  InitHostEntries();
  for (uint32_t load : {0x1c000000u, 0x5c000000u, 0x9c000000u}) {
    std::array<uint32_t, 13> words{};
    std::fill(words.begin(), words.begin() + 9, 0x4ea01c01);  // mov v1.16b,v0.16b
    words[4] = load | (5u << 5);  // data immediately after the nine-instruction region
    for (unsigned i = 9; i < 13; ++i) words[i] = 0x12345678 + i;
    const auto pc = ToGuestAddr(words.data());
    ThreadState expected{};
    memcpy(expected.cpu.v, kGeneralVectors[3], sizeof(expected.cpu.v));
    expected.cpu.insn_addr = pc;
    const auto initial = expected.cpu;
    InterpretBatch(&expected, 9, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
    for (bool mapping : {false, true}) {
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + 36;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
      ASSERT_TRUE(ok);
      ASSERT_EQ(end, params.end_pc);
      ScopedExecRegion exec(&code);
      ThreadState state{};
      state.cpu = initial;
      SetResidence(state, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      EXPECT_EQ(memcmp(state.cpu.v, expected.cpu.v, sizeof(state.cpu.v)), 0);
    }
  }
}

TEST(GeneralSimdTest, Ld1rAliasedPostIndexRetainsOriginalTaggedBase) {
  InitHostEntries();
  uint64_t data = 0xfedcba9876543210;
  const auto base = ToGuestAddr(&data) | 0xab00000000000000ULL;
  for (unsigned q = 0; q < 2; ++q)
    for (unsigned size = 0; size < 4; ++size) {
      uint32_t word = 0x0dc1c020 | (q << 30) | (size << 10);  // ld1r {v0...},[x1],x1
      const auto pc = ToGuestAddr(&word);
      for (bool mapping : {false, true}) {
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mapping;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
        ScopedExecRegion exec(&code);
        ThreadState state{};
        state.cpu.x[1] = base;
        state.cpu.insn_addr = pc;
        SetResidence(state, kOutsideGeneratedCode);
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        EXPECT_EQ(state.cpu.x[1], base + base);
        __uint128_t expected = 0;
        for (unsigned i = 0; i < (q ? 16 : 8); i += (1u << size))
          memcpy(reinterpret_cast<uint8_t*>(&expected) + i, &data, 1u << size);
        EXPECT_TRUE(state.cpu.v[0] == expected);
      }
    }
}

TEST(GeneralSimdTest, NewMemoryLoadsRecoverBeforeDestinationOrWritebackCommit) {
  InitHostEntries();
  const size_t page = sysconf(_SC_PAGESIZE);
  auto* memory = static_cast<uint8_t*>(
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(memory, MAP_FAILED);
  memset(memory, 0xba, page);
  ASSERT_EQ(mprotect(memory + page, page, PROT_NONE), 0);
  // All literal transfer widths, plus every LD1R Q/element/post-index form.
  std::vector<uint32_t> words = {
      0x18000000, 0x58000000, 0x98000000, 0x1c000000, 0x5c000000, 0x9c000000};
  for (unsigned q = 0; q < 2; ++q)
    for (unsigned size = 0; size < 4; ++size)
      for (unsigned mode = 0; mode < 3; ++mode)
        words.push_back(0x0d40c03f | (q << 30) | (size << 10) |
                        (mode ? (1u << 23) | ((mode == 1 ? 31u : 1u) << 16) : 0u));
  for (unsigned i = 0; i < words.size(); ++i)
    for (bool mapping : {false, true}) {
      const bool literal = i < 6;
      const unsigned accesses = i == 5 ? 2 : 1;
      for (unsigned access = 0; access < accesses; ++access) {
        auto* word = reinterpret_cast<uint32_t*>(memory + 64);
        *word = words[i];
        const auto pc = ToGuestAddr(word);
        if (literal) *word |= uint32_t((page - 64 - access * 8) / 4) << 5;
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mapping;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
        ScopedExecRegion exec(&code);
        g_general_recovery_count = exec.recovery_map().size();
        // A Q literal now uses one vector load; keep both half-boundary
        // fault scenarios above to verify its complete destination rollback.
        ASSERT_EQ(g_general_recovery_count, 1u);
        std::copy(
            exec.recovery_map().begin(), exec.recovery_map().end(), g_general_recovery.begin());
        ThreadState state{};
        memcpy(state.cpu.v, kGeneralVectors[3], sizeof(state.cpu.v));
        state.cpu.x[0] = 0x5566;
        state.cpu.x[1] = ToGuestAddr(memory + page) | 0xab00000000000000ULL;
        state.cpu.insn_addr = pc;
        state.cpu.flags = 0xb;
        const CPUState initial = state.cpu;
        SetResidence(state, kOutsideGeneratedCode);
        g_general_fault_seen = 0;
        struct sigaction action{}, previous{};
        action.sa_sigaction = RecoverGeneralSimdFault;
        action.sa_flags = SA_SIGINFO;
        sigemptyset(&action.sa_mask);
        ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        EXPECT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
        EXPECT_EQ(g_general_fault_seen, 1);
        EXPECT_EQ(state.cpu.insn_addr, pc);
        EXPECT_EQ(memcmp(state.cpu.v, initial.v, sizeof(initial.v)), 0);
        EXPECT_EQ(memcmp(state.cpu.x, initial.x, sizeof(initial.x)), 0);
        EXPECT_EQ(state.cpu.flags, initial.flags);
      }
    }
  EXPECT_EQ(munmap(memory, page * 2), 0);
}

}  // namespace
}  // namespace berberis
