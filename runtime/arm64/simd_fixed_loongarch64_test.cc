// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <memory>

#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
#include "simd_fixed_oracle.inc"

class ScopedFpEnvironment {
 public:
  ScopedFpEnvironment() { asm volatile("movfcsr2gr %0, $fcsr0" : "=r"(saved_)); }
  ~ScopedFpEnvironment() { asm volatile("movgr2fcsr $fcsr0, %0" : : "r"(saved_)); }

 private:
  uint32_t saved_;
};
class SimdFixedOracleTest : public testing::TestWithParam<unsigned> {};

TEST_P(SimdFixedOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  ScopedFpEnvironment saved;
  const auto& test = kFixedOracle[GetParam()];
  const bool fixed = test.group == FixedGroup::kFixed, ld2 = test.group == FixedGroup::kLd2;
  // Read cumulative FCSR flags directly. The deployed libm fetestexcept
  // currently reads Cause[28:24], losing flags after an exact operation.
  constexpr uint32_t rounding_modes[] = {0, 2, 3, 1};
  alignas(16) std::array<uint8_t, 128> memory;
  for (unsigned i = 0; i < memory.size(); ++i) memory[i] = i * 73 + 19;
  // Interpreter as well as both JIT register-mapping modes are checked against
  // an independent oracle. Program host rounding directly: this tests lowering,
  // not the separate guest FPCR/FPSR system-register implementation.
  for (unsigned mode = 0; mode < 3; ++mode) {
    for (unsigned rounding = 0; rounding < (fixed ? 4u : 1u); ++rounding) {
      uint64_t hash = 14695981039346656037ULL;
      for (unsigned alias = 0; alias < 3; ++alias) {
        const unsigned rd = test.code[alias] & 31, rn = (test.code[alias] >> 5) & 31;
        std::array<uint32_t, 3> guest;
        guest.fill(test.code[alias]);
        const GuestAddr pc = ToGuestAddr(guest.data());
        const unsigned repeat_cases = test.group == FixedGroup::kXtn ? 2 : 1;
        std::array<std::unique_ptr<ScopedExecRegion>, 2> exec;
        for (unsigned i = 0; mode && i < repeat_cases; ++i) {
          MachineCode code;
          LiteTranslateParams params;
          params.end_pc = pc + (i ? 12 : 4);
          params.allow_dispatch = false;
          params.enable_reg_mapping = mode == 2;
          auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
          ASSERT_TRUE(ok) << test.name << " " << std::hex << guest[0];
          ASSERT_EQ(end, params.end_pc);
          exec[i] = std::make_unique<ScopedExecRegion>(&code);
          if (ld2) EXPECT_EQ(exec[i]->recovery_map().size(), (guest[0] >> 30) & 1 ? 2u : 1u);
        }
        for (unsigned seed = 0; seed < std::size(kFixedInputs); ++seed) {
          for (unsigned i = 0; i < repeat_cases; ++i) {
            SCOPED_TRACE(testing::Message()
                         << test.name << " mode=" << mode << " rounding=" << rounding
                         << " alias=" << alias << " seed=" << seed << " repeats=" << (i ? 3 : 1));
            ThreadState state{};
            for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1122334455667788ULL + r;
            for (unsigned r = 0; r < 32; ++r)
              state.cpu.v[r] = __uint128_t{kFixedVectors[seed][2 * r]} |
                               (__uint128_t{kFixedVectors[seed][2 * r + 1]} << 64);
            state.cpu.sp = 0x123456780;
            state.cpu.flags = 0xb;
            state.cpu.cached_fpcr = rounding << 22;
            state.cpu.insn_addr = pc;
            SetResidence(state, kOutsideGeneratedCode);
            if (fixed && rn != 31) state.cpu.x[rn] = kFixedInputs[seed];
            GuestAddr base = ToGuestAddr(memory.data() + seed);
            if (ld2) {
              // Exercise top-byte-ignore and unaligned vector reads too.
              base |= GuestAddr{0xab} << 56;
              (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) = base;
              state.cpu.x[9] = 47;
            }
            const auto initial = state.cpu;
            const uint32_t fcsr = rounding_modes[rounding] << 8;
            asm volatile("movgr2fcsr $fcsr0, %0" : : "r"(fcsr));
            if (mode == 0)
              InterpretBatch(
                  &state, i ? 3 : 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
            else
              berberis_RunGeneratedCode(&state, AsHostCode(exec[i]->GetHostCodeAddr()));
            uint32_t fcsr_after;
            asm volatile("movfcsr2gr %0, $fcsr0" : "=r"(fcsr_after));
            const uint32_t exceptions = (fcsr_after >> 16) & 31;
            EXPECT_EQ(exceptions & ~1u, 0u);
            const __uint128_t first = state.cpu.v[rd];
            const __uint128_t second = ld2 ? state.cpu.v[(rd + 1) & 31] : 0;
            const uint64_t delta = ld2 ? (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) - base : 0;
            for (uint64_t value : {uint64_t(first),
                                   uint64_t(first >> 64),
                                   uint64_t(second),
                                   uint64_t(second >> 64),
                                   delta,
                                   uint64_t(state.cpu.flags) << 28,
                                   uint64_t((exceptions & 1) ? 16 : 0)})
              hash = (hash ^ value) * 1099511628211ULL;
            for (unsigned r = 0; r < 32; ++r)
              if (r != rd && (!ld2 || r != ((rd + 1) & 31)))
                ASSERT_TRUE(state.cpu.v[r] == initial.v[r]) << "v" << r;
            for (unsigned r = 0; r < 31; ++r)
              if (!ld2 || r != rn) ASSERT_EQ(state.cpu.x[r], initial.x[r]) << "x" << r;
            if (!ld2 || rn != 31) ASSERT_EQ(state.cpu.sp, initial.sp);
            ASSERT_EQ(state.cpu.cached_fpcr, initial.cached_fpcr);
            ASSERT_EQ(state.cpu.insn_addr, pc + (i ? 12 : 4));
          }
        }
      }
      EXPECT_EQ(hash, test.hash[rounding])
          << test.name << " mode=" << mode << " round=" << rounding;
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms,
                         SimdFixedOracleTest,
                         testing::Range(0u, static_cast<unsigned>(std::size(kFixedOracle))));

TEST(SimdFixedTest, RejectsReservedShapesAndDisabledMemory) {
  constexpr uint32_t invalid[] = {0x0ee12820,
                                  0x4ee12820,
                                  0x0c408c20,
                                  0x0c418020,
                                  0x1e030020,
                                  0x1ec3fc20,
                                  0x1e03c020 | (1u << 19)};
  for (uint32_t insn : invalid) {
    MachineCode code;
    LiteTranslateParams params;
    const GuestAddr pc = ToGuestAddr(&insn);
    params.end_pc = pc + 4;
    params.allow_dispatch = false;
    EXPECT_FALSE(std::get<0>(TryLiteTranslateRegion(pc, &code, params))) << std::hex << insn;
  }
  uint32_t insn = 0x0c408800;
  MachineCode code;
  LiteTranslateParams params;
  const GuestAddr pc = ToGuestAddr(&insn);
  params.end_pc = pc + 4;
  params.allow_dispatch = false;
  params.enable_guest_memory = false;
  EXPECT_FALSE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
}
}  // namespace
}  // namespace berberis
