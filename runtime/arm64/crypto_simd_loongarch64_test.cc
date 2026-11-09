// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <memory>
#include <tuple>

#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

#include "crypto_simd_oracle.inc"

void InitializeOracleState(ThreadState& state, unsigned seed, GuestAddr pc) {
  const auto& input = kCryptoSimdInputs[seed];
  for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = input[r];
  for (unsigned r = 0; r < 32; ++r)
    state.cpu.v[r] = static_cast<__uint128_t>(input[31 + 2 * r]) |
                     (static_cast<__uint128_t>(input[32 + 2 * r]) << 64);
  state.cpu.sp = 0x123456780;
  state.cpu.flags = 0xb;
  state.cpu.emulated_fpsr = 0x08000001;
  state.cpu.insn_addr = pc;
  SetResidence(state, kOutsideGeneratedCode);
}

class CryptoSimdOracleTest : public testing::TestWithParam<unsigned> {};

TEST_P(CryptoSimdOracleTest, MatchesIndependentArmExecution) {
  const auto& test = kCryptoSimdOracle[GetParam()];
  InitHostEntries();
  // Each oracle hashes one and three repetitions, all alias arrangements,
  // zero/all-one/sign-boundary/random inputs, in the generator's exact order.
  for (unsigned mode = 0; mode < 3; ++mode) {
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned alias = 0; alias < 5; ++alias) {
      std::array<uint32_t, 3> guest{};
      guest.fill(test.code[alias]);
      const GuestAddr start = ToGuestAddr(guest.data());
      std::array<std::unique_ptr<ScopedExecRegion>, 2> exec;
      if (mode != 0) {
        for (unsigned i = 0; i < 2; ++i) {
          MachineCode code;
          LiteTranslateParams params;
          params.end_pc = start + (i == 0 ? 4 : 12);
          params.allow_dispatch = false;
          params.enable_reg_mapping = mode == 2;
          auto [ok, end] = TryLiteTranslateRegion(start, &code, params);
          ASSERT_TRUE(ok) << test.name << " " << std::hex << guest[0];
          ASSERT_EQ(end, params.end_pc) << test.name;
          exec[i] = std::make_unique<ScopedExecRegion>(&code);
        }
      }
      for (unsigned seed = 0; seed < 6; ++seed) {
        for (unsigned i = 0; i < 2; ++i) {
          const unsigned repeats = i == 0 ? 1 : 3;
          ThreadState actual{};
          InitializeOracleState(actual, seed, start);
          const auto initial = actual.cpu;
          SCOPED_TRACE(testing::Message() << test.name << " mode=" << mode << " alias=" << alias
                                          << " seed=" << seed << " repeat=" << repeats);
          if (mode == 0) {
            InterpretBatch(
                &actual, repeats, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
          } else {
            berberis_RunGeneratedCode(&actual, AsHostCode(exec[i]->GetHostCodeAddr()));
          }
          const unsigned rd = guest[0] & 31;
          const bool gpr = test.group == OracleGroup::kBit;
          const __uint128_t result = gpr ? (rd == 31 ? 0 : actual.cpu.x[rd]) : actual.cpu.v[rd];
          hash = (hash ^ static_cast<uint64_t>(result)) * 1099511628211ULL;
          hash = (hash ^ static_cast<uint64_t>(result >> 64)) * 1099511628211ULL;
          for (unsigned r = 0; r < 31; ++r)
            if (!gpr || r != rd) ASSERT_EQ(actual.cpu.x[r], initial.x[r]) << "x" << r;
          for (unsigned r = 0; r < 32; ++r)
            if (gpr || r != rd) ASSERT_TRUE(actual.cpu.v[r] == initial.v[r]) << "v" << r;
          ASSERT_EQ(actual.cpu.sp, initial.sp);
          ASSERT_EQ(actual.cpu.flags, initial.flags);
          ASSERT_EQ(actual.cpu.cached_fpcr, initial.cached_fpcr);
          ASSERT_EQ(actual.cpu.emulated_fpsr, initial.emulated_fpsr);
          ASSERT_EQ(actual.cpu.insn_addr, start + repeats * 4);
        }
      }
    }
    EXPECT_EQ(hash, test.hash) << test.name << " mode=" << mode;
  }
}

INSTANTIATE_TEST_SUITE_P(AllForms,
                         CryptoSimdOracleTest,
                         testing::Range(0u, static_cast<unsigned>(std::size(kCryptoSimdOracle))));

TEST(CryptoSimdTest, RejectsReservedCryptoAndVectorShapes) {
  constexpr uint32_t invalid[] = {
      0x0e284820,  // AES has no Q=0 encoding.
      0x4e684820,  // AES size must be 00.
      0x5e027020,  // SHA three-register opcode 111.
      0x5e283820,  // SHA two-register opcode 11.
      0x5e684820,  // Wrong SHA size field.
      0x0ee28420,  // ADD 1D vector encoding is unallocated.
      0x4ee29c20,  // MUL 2D vector encoding is unallocated.
      0x6ee04820,  // CLZ 2D vector encoding is unallocated.
      0x5ac00c20,  // REV64 is not allocated for W registers.
  };
  for (auto insn : invalid) {
    for (bool mapping : {false, true}) {
      MachineCode code;
      const GuestAddr start = ToGuestAddr(&insn);
      LiteTranslateParams params;
      params.end_pc = start + 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      const auto [ok, end] = TryLiteTranslateRegion(start, &code, params);
      EXPECT_FALSE(ok) << std::hex << insn;
      EXPECT_EQ(end, start) << std::hex << insn;
    }
  }
}

}  // namespace
}  // namespace berberis
