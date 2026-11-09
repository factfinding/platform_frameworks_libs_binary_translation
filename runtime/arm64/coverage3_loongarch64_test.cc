// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <signal.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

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

namespace berberis {
namespace {
#include "coverage3_oracle.inc"

class Coverage3SimdOracleTest : public testing::TestWithParam<unsigned> {};
// Split by family, keeping exhaustive immediate/lane coverage in each case.
TEST_P(Coverage3SimdOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  unsigned family = 0;
  for (unsigned index = 0; index < std::size(kCoverage3Oracle); ++index) {
    const auto& test = kCoverage3Oracle[index];
    if (index && strcmp(test.name, kCoverage3Oracle[index - 1].name)) ++family;
    if (family != GetParam()) continue;
    for (unsigned mode = 0; mode < 3; ++mode) {
      uint64_t hash = 14695981039346656037ULL;
      auto mix = [&hash](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
      for (unsigned alias = 0; alias < 3; ++alias) {
        uint32_t word = test.code[alias];
        const GuestAddr pc = ToGuestAddr(&word);
        const unsigned rd = word & 31, rn = (word >> 5) & 31;
        const bool memory = test.group == Coverage3Group::kMemory;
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
          memcpy(state.cpu.v, kCoverage3Vectors[seed], sizeof(state.cpu.v));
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
          if (test.group == Coverage3Group::kUmov && rd != 31) extra = state.cpu.x[rd];
          if (memory) extra = (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) - base;
          mix(extra);
          mix(uint64_t{state.cpu.flags} << 28);
          mix(state.cpu.emulated_fpsr);
          for (auto byte : bytes) mix(byte);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4) << test.name;
          for (unsigned r = 0; r < 31; ++r)
            if (!(memory && r == rn) && !(test.group == Coverage3Group::kUmov && r == rd))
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
                         Coverage3SimdOracleTest,
                         testing::Range(0u, kCoverage3FamilyCount));

#include "fixed_fcvt_oracle.inc"
class FixedFcvtOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(FixedFcvtOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  const auto& test = kFixedFcvtOracle[GetParam()];
  constexpr unsigned count = std::size(kFixedFcvtValues[0]);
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
            const auto value = kFixedFcvtValues[test.width == 64][(seed + lane * 17) % count];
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
                         FixedFcvtOracleTest,
                         testing::Range(0u, unsigned(std::size(kFixedFcvtOracle))));

TEST(Coverage3Test, UnaryFpDoesNotImportAmbientHostExceptions) {
  InitHostEntries();
  uint32_t saved;
  asm volatile("movfcsr2gr %0, $fcsr0" : "=r"(saved));
  uint32_t word = 0x1e624020;  // fcvt s0,d1
  auto pc = ToGuestAddr(&word);
  MachineCode code;
  LiteTranslateParams params;
  params.end_pc = pc + 4;
  params.allow_dispatch = false;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
  ScopedExecRegion exec(&code);
  for (bool mismatch : {false, true})
    for (bool inexact : {false, true}) {
      ThreadState state{};
      state.cpu.v[1] = uint64_t{0x3ff0000000000000} + inexact;
      state.cpu.cached_fpcr = mismatch ? 1u << 22 : 0;  // Round toward +infinity.
      state.cpu.insn_addr = pc;
      SetResidence(state, kOutsideGeneratedCode);
      const unsigned host = 0x10100000;  // Ambient invalid Flags and Cause.
      asm volatile("movgr2fcsr $fcsr0, %0" : : "r"(host) : "memory");
      berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      unsigned after;
      asm volatile("movfcsr2gr %0, $fcsr0" : "=r"(after));
      EXPECT_EQ(state.cpu.emulated_fpsr, inexact ? 16u : 0u);
      EXPECT_TRUE(state.cpu.v[0] == __uint128_t{0x3f800000u + (inexact && mismatch)});
      EXPECT_EQ(after & 0x00100300u, host & 0x00100300u);
    }
  asm volatile("movgr2fcsr $fcsr0, %0" : : "r"(saved) : "memory");
}

TEST(Coverage3Test, BitwiseAtomicsAllWidthsOrderingAndAliases) {
  InitHostEntries();
  for (unsigned op = 1; op <= 3; ++op)
    for (unsigned size = 0; size < 4; ++size)
      for (unsigned order = 0; order < 4; ++order)
        for (unsigned alias = 0; alias < 5; ++alias)
          for (bool mapping : {false, true}) {
            const unsigned rs = alias == 3 ? 31 : 0;
            const unsigned rt = alias == 1 ? 0 : alias == 2 ? 2 : alias == 4 ? 31 : 1;
            // GNU/LLVM checked LSE encoding: LDCLR/LDEOR/LDSET, B/H/W/D.
            uint32_t word =
                0x38200000 | (size << 30) | (order << 22) | (rs << 16) | (op << 12) | (2 << 5) | rt;
            const auto pc = ToGuestAddr(&word);
            MachineCode code;
            LiteTranslateParams params;
            params.end_pc = pc + 4;
            params.allow_dispatch = false;
            params.enable_reg_mapping = mapping;
            auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
            ASSERT_TRUE(ok) << std::hex << word;
            ASSERT_EQ(end, pc + 4);
            ScopedExecRegion exec(&code);
            for (unsigned offset = 0; offset < 8; offset += 1u << size) {
              alignas(8) uint64_t memory = 0x87654321fedcba98ULL;
              const uint64_t operand = rs == 31 ? 0 : 0xab12cd34ef567809ULL;
              const uint64_t mask = UINT64_MAX >> (64 - (8u << size));
              uint64_t old = (memory >> (offset * 8)) & mask;
              uint64_t value = op == 1 ? (old & ~operand) : op == 2 ? old ^ operand : old | operand;
              uint64_t expected =
                  (memory & ~(mask << (offset * 8))) | ((value & mask) << (offset * 8));
              ThreadState state{};
              state.cpu.x[0] = operand;
              state.cpu.x[1] = UINT64_MAX;
              state.cpu.x[2] =
                  ToGuestAddr(reinterpret_cast<uint8_t*>(&memory) + offset) | 0xab00000000000000ULL;
              state.cpu.flags = 0xb;
              state.cpu.insn_addr = pc;
              SetResidence(state, kOutsideGeneratedCode);
              const auto initial = state.cpu;
              berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
              EXPECT_EQ(memory, expected) << std::hex << word;
              for (unsigned r = 0; r < 31; ++r)
                EXPECT_EQ(state.cpu.x[r], r == rt ? old : initial.x[r]) << r;
              EXPECT_EQ(state.cpu.flags, initial.flags);
              EXPECT_EQ(state.cpu.insn_addr, pc + 4);
            }
          }
}

TEST(Coverage3Test, UnalignedAtomicsExitBeforeChangingMemoryOrRegisters) {
  InitHostEntries();
  for (unsigned size = 1; size < 4; ++size)
    for (unsigned op = 1; op <= 3; ++op) {
      uint32_t word = 0x38e00040 | (size << 30) | (op << 12);
      auto pc = ToGuestAddr(&word);
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + 4;
      params.allow_dispatch = false;
      ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
      ScopedExecRegion exec(&code);
      alignas(16) std::array<uint8_t, 32> memory;
      memory.fill(0xa5);
      const auto initial_memory = memory;
      for (unsigned offset = 1; offset < (1u << size); ++offset) {
        ThreadState state{};
        state.cpu.x[0] = 0x5a5a;
        state.cpu.x[2] = ToGuestAddr(memory.data() + offset);
        state.cpu.insn_addr = pc;
        SetResidence(state, kOutsideGeneratedCode);
        const auto initial = state.cpu;
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        EXPECT_EQ(memory, initial_memory);
        EXPECT_EQ(memcmp(initial.x, state.cpu.x, sizeof(initial.x)), 0);
        EXPECT_EQ(state.cpu.insn_addr, pc);
      }
    }
}

TEST(Coverage3Test, BitwiseAtomicXorLinearizesUnderContention) {
  InitHostEntries();
  for (unsigned size = 0; size < 4; ++size) {
    uint32_t word = 0x38e02040 | (size << 30);  // ldeoral[b/h] r0,r0,[x2]
    const auto pc = ToGuestAddr(&word);
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = pc + 4;
    params.allow_dispatch = false;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
    ScopedExecRegion exec(&code);
    alignas(8) uint64_t memory = 0;
    std::atomic<unsigned> saw_zero{0};
    std::vector<std::thread> threads;
    for (unsigned t = 0; t < 4; ++t) {
      threads.emplace_back([&] {
        ThreadState state{};
        state.cpu.x[2] = ToGuestAddr(&memory);
        for (unsigned i = 0; i < 10001; ++i) {
          state.cpu.x[0] = 1;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
          if (state.cpu.x[0] == 0) ++saw_zero;
        }
      });
    }
    for (auto& thread : threads) thread.join();
    EXPECT_EQ(memory, 0u);
    EXPECT_EQ(saw_zero.load(), 20002u);
  }
}

#include "unary_fp_oracle.inc"
class UnaryFpOracleTest : public testing::TestWithParam<unsigned> {};
TEST_P(UnaryFpOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  const auto& test = kUnaryFpOracle[GetParam()];
  constexpr unsigned count = std::size(kUnaryFpValues[0]);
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
            const auto value = kUnaryFpValues[test.width == 64][(seed + lane * 17) % count];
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
                         UnaryFpOracleTest,
                         testing::Range(0u, unsigned(std::size(kUnaryFpOracle))));

TEST(Coverage3SimdTest, MixedRegionsPreserveAliasedRegisterCaches) {
  InitHostEntries();
  const char* last = nullptr;
  for (const auto& test : kCoverage3Oracle) {
    const bool memory = test.group == Coverage3Group::kMemory;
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
      memcpy(reference.cpu.v, kCoverage3Vectors[3], sizeof(reference.cpu.v));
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

std::array<std::pair<uintptr_t, uintptr_t>, 8> g_coverage3_recovery;
unsigned g_coverage3_recovery_count;
volatile sig_atomic_t g_coverage3_fault_seen;
void RecoverCoverage3SimdFault(int signal, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  for (unsigned i = 0; i < g_coverage3_recovery_count; ++i) {
    auto [fault, recovery] = g_coverage3_recovery[i];
    if (uc->uc_mcontext.sc_pc == fault) {
      g_coverage3_fault_seen = 1;
      uc->uc_mcontext.sc_pc = recovery;
      return;
    }
  }
  _exit(128 + signal);
}

TEST(Coverage3SimdTest, StructureStoreFaultKeepsVectorsAndWritebackUnchanged) {
  InitHostEntries();
  const size_t page = sysconf(_SC_PAGESIZE);
  auto* memory = static_cast<uint8_t*>(
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(memory, MAP_FAILED);
  memset(memory, 0xaa, page);
  ASSERT_EQ(mprotect(memory + page, page, PROT_NONE), 0);
  for (unsigned q = 0; q < 2; ++q)
    for (unsigned size = 0; size < 4; ++size)
      for (bool mapping : {false, true}) {
        if (!q && size == 3) continue;
        uint32_t word = 0x0c9f803fu | (q << 30) | (size << 10);  // ST2 V31,V0, [X1], #size
        const auto pc = ToGuestAddr(&word);
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mapping;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
        ScopedExecRegion exec(&code);
        g_coverage3_recovery_count = exec.recovery_map().size();
        ASSERT_LE(g_coverage3_recovery_count, g_coverage3_recovery.size());
        std::copy(
            exec.recovery_map().begin(), exec.recovery_map().end(), g_coverage3_recovery.begin());
        for (unsigned index = 0; index < g_coverage3_recovery_count; ++index) {
          ThreadState state{};
          memcpy(state.cpu.v, kCoverage3Vectors[3], sizeof(state.cpu.v));
          state.cpu.x[1] = ToGuestAddr(memory + page - index * 16) | 0xab00000000000000ULL;
          state.cpu.insn_addr = pc;
          SetResidence(state, kOutsideGeneratedCode);
          const CPUState initial = state.cpu;
          g_coverage3_fault_seen = 0;
          struct sigaction action{}, previous{};
          action.sa_sigaction = RecoverCoverage3SimdFault;
          action.sa_flags = SA_SIGINFO;
          sigemptyset(&action.sa_mask);
          ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
          berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
          EXPECT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
          EXPECT_EQ(g_coverage3_fault_seen, 1);
          EXPECT_EQ(state.cpu.insn_addr, pc);
          EXPECT_EQ(memcmp(state.cpu.v, initial.v, sizeof(state.cpu.v)), 0);
          EXPECT_EQ(state.cpu.x[1], initial.x[1]);
        }
      }
  EXPECT_EQ(munmap(memory, page * 2), 0);
}

}  // namespace
}  // namespace berberis
