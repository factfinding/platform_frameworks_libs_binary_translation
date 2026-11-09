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
#include "vp9_oracle.inc"

class Vp9SimdOracleTest : public testing::TestWithParam<unsigned> {};
// Split by family, keeping exhaustive immediate/lane coverage in each case.
TEST_P(Vp9SimdOracleTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  unsigned family = 0;
  for (unsigned index = 0; index < std::size(kVp9Oracle); ++index) {
    const auto& test = kVp9Oracle[index];
    if (index && strcmp(test.name, kVp9Oracle[index - 1].name)) ++family;
    if (family != GetParam()) continue;
    for (unsigned mode = 0; mode < 3; ++mode) {
      uint64_t hash = 14695981039346656037ULL;
      auto mix = [&hash](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
      for (unsigned alias = 0; alias < 3; ++alias) {
        uint32_t word = test.code[alias];
        const GuestAddr pc = ToGuestAddr(&word);
        const unsigned rd = word & 31, rn = (word >> 5) & 31;
        const bool memory = test.group == Vp9Group::kMemory;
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
          memcpy(state.cpu.v, kVp9Vectors[seed], sizeof(state.cpu.v));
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
          if (test.group == Vp9Group::kUmov && rd != 31) extra = state.cpu.x[rd];
          if (memory) extra = (rn == 31 ? state.cpu.sp : state.cpu.x[rn]) - base;
          mix(extra);
          mix(uint64_t{state.cpu.flags} << 28);
          mix(state.cpu.emulated_fpsr);
          for (auto byte : bytes) mix(byte);
          ASSERT_EQ(state.cpu.insn_addr, pc + 4) << test.name;
          for (unsigned r = 0; r < 31; ++r)
            if (!(memory && r == rn) && !(test.group == Vp9Group::kUmov && r == rd))
              ASSERT_EQ(state.cpu.x[r], initial.x[r]) << test.name << " x" << r;
          if (!memory || rn != 31) ASSERT_EQ(state.cpu.sp, initial.sp);
        }
      }
      ASSERT_EQ(hash, test.hash) << test.name << " index=" << index << " mode=" << mode
                                 << " word=" << std::hex << test.code[0];
    }
  }
}
INSTANTIATE_TEST_SUITE_P(AllForms, Vp9SimdOracleTest, testing::Range(0u, kVp9FamilyCount));

TEST(Vp9SimdTest, MixedRegionsPreserveAliasedRegisterCaches) {
  InitHostEntries();
  const char* last = nullptr;
  for (const auto& test : kVp9Oracle) {
    const bool memory = test.group == Vp9Group::kMemory;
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
      memcpy(reference.cpu.v, kVp9Vectors[3], sizeof(reference.cpu.v));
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

TEST(Vp9SimdTest, InactiveLanesDoNotSetQcAndExistingFlagsSurvive) {
  InitHostEntries();
  for (uint32_t word : {0x0e620c20u, 0x2e620c20u, 0x2e62b420u}) {
    const auto pc = ToGuestAddr(&word);
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = pc + 4;
    params.allow_dispatch = false;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
    ScopedExecRegion exec(&code);
    for (unsigned fpsr : {0x12u, 0x08000012u}) {
      ThreadState actual{}, reference{};
      actual.cpu.v[1] = (__uint128_t{0x8000800080008000ULL} << 64) | 0x0001000100010001ULL;
      actual.cpu.v[2] = actual.cpu.v[1];
      actual.cpu.insn_addr = pc;
      actual.cpu.flags = 0xb;
      actual.cpu.emulated_fpsr = fpsr;
      reference.cpu = actual.cpu;
      SetResidence(actual, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
      InterpretBatch(&reference, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
      EXPECT_EQ(actual.cpu.emulated_fpsr, fpsr);
      EXPECT_EQ(reference.cpu.emulated_fpsr, fpsr);
      EXPECT_EQ(actual.cpu.flags, 0xbu);
      EXPECT_EQ(actual.cpu.v[0], reference.cpu.v[0]);
      EXPECT_EQ(uint64_t(actual.cpu.v[0] >> 64), 0u);
    }
  }
}

TEST(Vp9SimdTest, AcceptsEveryObservedDecoderOpcode) {
  InitHostEntries();
  const uint32_t words[] = {
      0xd001c02,  0xd002230,  0xd0022d0,  0xd002370,  0xd002430,  0xd0024d0,  0xd0025b0,
      0xd0025d0,  0xd0025f0,  0xd0028f0,  0xd002a90,  0xd002ab0,  0xd002ad0,  0xd002d70,
      0xd002d90,  0xd002e50,  0xd002e70,  0xd002eb0,  0xd002f10,  0xd003150,  0xd003170,
      0xd003230,  0xd003250,  0xd0032b0,  0xd0032d0,  0xd003510,  0xd0035b0,  0xd0035f0,
      0xd003790,  0xd0038d0,  0xd003930,  0xd003970,  0xd003ab0,  0xd003b10,  0xd003cd0,
      0xd003cf0,  0xd003d10,  0xd003db0,  0xd003e30,  0xd202150,  0xd202190,  0xd2022b0,
      0xd2022f0,  0xd202390,  0xd202470,  0xd202630,  0xd2026b0,  0xd202a70,  0xd202a90,
      0xd202ad0,  0xd202c30,  0xd202cd0,  0xd202df0,  0xd202e70,  0xd202eb0,  0xd2032d0,
      0xd203370,  0xd203430,  0xd2035b0,  0xd203610,  0xd203770,  0xd203850,  0xd203990,
      0xd2039b0,  0xd203c30,  0xd203dd0,  0xe200ca5,  0xe200ef7,  0xe210e73,  0xe270c07,
      0xe270c21,  0xe272c42,  0xe320e32,  0xe360cc6,  0xe60a248,  0xe60c131,  0xe610c63,
      0xe61205b,  0xe613081,  0xe618127,  0xe618146,  0xe61a1b7,  0xe61c195,  0xe61c2b1,
      0xe62014a,  0xe6280a1,  0xe6280a7,  0xe6280c1,  0xe6280e1,  0xe628147,  0xe628165,
      0xe628180,  0xe6281e0,  0xe628207,  0xe628236,  0xe628240,  0xe628245,  0xe62824b,
      0xe628250,  0xe628271,  0xe6282a8,  0xe62a008,  0xe62a0a1,  0xe62a0c7,  0xe62a0e6,
      0xe62a147,  0xe62a16a,  0xe62a185,  0xe62a1e8,  0xe62a209,  0xe62a228,  0xe62a235,
      0xe62a241,  0xe62a247,  0xe62a2a0,  0xe62c000,  0xe62c008,  0xe62c021,  0xe62c0a5,
      0xe62c0e7,  0xe62c0f6,  0xe62c108,  0xe62c129,  0xe62c177,  0xe6300fb,  0xe6302ba,
      0xe6302f7,  0xe630399,  0xe632030,  0xe6321a3,  0xe632243,  0xe63a0e6,  0xe63a201,
      0xe63c000,  0xe63c021,  0xe63c0a1,  0xe63c0a7,  0xe6401d2,  0xe640339,  0xe640e10,
      0xe642294,  0xe64c001,  0xe64c005,  0xe64c026,  0xe64c0ac,  0xe64c0c7,  0xe64c1ec,
      0xe6501f2,  0xe6502b2,  0xe6502cd,  0xe650d08,  0xe6521a5,  0xe6521ce,  0xe6522a4,
      0xe65a1eb,  0xe6600ef,  0xe6601c3,  0xe660232,  0xe6603bd,  0xe663021,  0xe668145,
      0xe668223,  0xe668243,  0xe670252,  0xe672063,  0xe6720c7,  0xe6723b3,  0xe680063,
      0xe682084,  0xe6820a1,  0xe6820e7,  0xe682294,  0xe688141,  0xe688167,  0xe6881cd,
      0xe688207,  0xe688260,  0xe6883a1,  0xe68c000,  0xe68c021,  0xe68c0a5,  0xe68c0ce,
      0xe68c1e1,  0xe68c24a,  0xe6902cf,  0xe69224a,  0xe69824a,  0xe69a145,  0xe69a160,
      0xe69a1c1,  0xe69a26a,  0xe69c007,  0xe69c02d,  0xe69c0a1,  0xe69c1e7,  0xe69c240,
      0xe69c261,  0xe6a02fb,  0xe6a2041,  0xe6b2181,  0xe6b2231,  0xe6c016b,  0xe6ca241,
      0xe6cc108,  0xe6cc26a,  0xe6d006e,  0xe6d00a3,  0xe6d039e,  0xe6d236d,  0xe6e00bd,
      0xe6e03ee,  0xe6e0d6b,  0xe6e208e,  0xe6e20ce,  0xe6e22f7,  0xe6f0339,  0xe6f20af,
      0xe700253,  0xe702084,  0xe702290,  0xe708223,  0xe710021,  0xe710161,  0xe7120d1,
      0xe720132,  0xe722210,  0xe7223b2,  0xe72c12b,  0xe7302d3,  0xe7302e9,  0xe73c001,
      0xe73c0eb,  0xe740207,  0xe74035a,  0xe74a145,  0xe74c007,  0xe74c053,  0xe74c0c6,
      0xe74c0e7,  0xe74c109,  0xe74c187,  0xe7500b5,  0xe752235,  0xe752395,  0xe75a269,
      0xe7620b6,  0xe7622f6,  0xe762396,  0xe76c285,  0xe76c2b7,  0xe77035a,  0xe77207a,
      0xe772337,  0xe772397,  0xe77800b,  0xe778221,  0xe77c025,  0xe77c16d,  0xe77c1eb,
      0xe78c0a5,  0xe7902f3,  0xe792087,  0xe7921f5,  0xe7980c1,  0xe7981a5,  0xe79c007,
      0xe79c02b,  0xe79c0b0,  0xe79c0b1,  0xe7aa187,  0xe7aa291,  0xe7ac021,  0xe7ac0a5,
      0xe7b01b6,  0xe7b8246,  0xe7ba225,  0xe7ba2cb,  0xe7bc0cd,  0xe7bc18e,  0xe7c0e31,
      0xe7c21bc,  0xe7c2232,  0xe7ca00e,  0xe7ca24d,  0xe7cc0c6,  0xe7cc18c,  0xe7d00e7,
      0xe7d025a,  0xe7d20db,  0xe7ea0e5,  0xe7ea105,  0xe7ea28f,  0xe7ea2d4,  0xe7ec2ad,
      0xe7f21cf,  0xe7f80ed,  0xe7f828a,  0xe7fc145,  0xe7fc274,  0xe7fc2a5,  0xe7fc2cf,
      0xf0c848e,  0xf0c86e8,  0xf0c874f,  0xf0c8c00,  0xf0c8c02,  0xf0c8c03,  0xf0c8c04,
      0xf0c8c05,  0xf0c8c06,  0xf0c8c07,  0xf0c8c0a,  0xf0c8c1d,  0xf0c8c26,  0xf0c8c41,
      0xf0c8c4a,  0xf0c8c60,  0xf0c8c65,  0xf0c8c66,  0xf0c8ca5,  0xf0c8ca9,  0xf0c8cc6,
      0xf0c8cc8,  0xf0c8ce5,  0xf0c8cf7,  0xf0c8cfd,  0xf0c8de5,  0xf0c8e25,  0xf0c8e40,
      0xf0c8e57,  0xf0c8e65,  0xf0c8eb5,  0xf0c8ee6,  0xf0c8ef6,  0xf0c8ef7,  0xf0c8efd,
      0xf0c8f18,  0xf0c8f5a,  0xf0c8fbd,  0xf0c8fc0,  0xf0c8fc9,  0xf0c8fd7,  0xf0d8c00,
      0xf0d8c01,  0xf0d8c02,  0xf0d8c03,  0xf0d8c06,  0xf0d8c07,  0xf0d8c09,  0xf0d8c10,
      0xf0d8c15,  0xf0d8c17,  0xf0d8c21,  0xf0d8c23,  0xf0d8c26,  0xf0d8c27,  0xf0d8c28,
      0xf0d8c2f,  0xf0d8c31,  0xf0d8c39,  0xf0d8c63,  0xf0d8c64,  0xf0d8c86,  0xf0d8c87,
      0xf0d8c91,  0xf0d8cc2,  0xf0d8e26,  0xf0d8e47,  0xf0f24f0,  0xf128c00,  0xf128c01,
      0xf128c09,  0xf128c21,  0xf128c23,  0xf128c25,  0xf128c31,  0xf128c42,  0xf128c43,
      0xf128c45,  0xf128c46,  0xf128c5b,  0xf128c62,  0xf128c63,  0xf128c64,  0xf128c84,
      0xf128c86,  0xf128c8b,  0xf128ca3,  0xf128ca5,  0xf128ca6,  0xf128ca7,  0xf128cab,
      0xf128cad,  0xf128cb6,  0xf128cc0,  0xf128cc3,  0xf128cc4,  0xf128cc5,  0xf128cc6,
      0xf128cc7,  0xf128ccd,  0xf128cdc,  0xf128ce2,  0xf128ce5,  0xf128ce7,  0xf128cf9,
      0xf128d07,  0xf128d08,  0xf128d09,  0xf128d29,  0xf128d3b,  0xf128d4a,  0xf128d4b,
      0xf128d56,  0xf128d6b,  0xf128d8c,  0xf128d95,  0xf128da6,  0xf128da7,  0xf128dad,
      0xf128dce,  0xf128de3,  0xf128dea,  0xf128dee,  0xf128def,  0xf128e0f,  0xf128e10,
      0xf128e12,  0xf128e31,  0xf128e52,  0xf128e73,  0xf128e83,  0xf128e94,  0xf128ea1,
      0xf128ea7,  0xf128eb5,  0xf128ec1,  0xf128ed4,  0xf128ed6,  0xf128ee6,  0xf128eec,
      0xf128ef0,  0xf128ef7,  0xf128ef8,  0xf128ef9,  0xf128f10,  0xf128f18,  0xf128f19,
      0xf128f21,  0xf128f24,  0xf128f39,  0xf128f5a,  0xf128f5e,  0xf128f72,  0xf128f7b,
      0xf128fbd,  0xf128fda,  0xf128fde,  0xf128fe6,  0xf128fff,  0xf40a042,  0xf40a063,
      0xf40a084,  0xf40a0a3,  0xf40a0a7,  0xf40a0b6,  0xf40a0c6,  0xf40a129,  0xf40a133,
      0xf40a134,  0xf40a2da,  0xf40a2e5,  0xf412066,  0xf41207f,  0xf4120d9,  0xf4120da,
      0xf4120e5,  0xf4120e6,  0xf4120f9,  0xf41210d,  0xf4121fe,  0xf41225e,  0xf412279,
      0xf4122cf,  0xf41233d,  0xf412378,  0xf41237d,  0xf416043,  0xf41a076,  0xf41a087,
      0xf41a0da,  0xf41a0de,  0xf41a214,  0xf41a241,  0xf41a264,  0xf41a273,  0xf41a2d2,
      0xf41a2d3,  0xf41a2d6,  0xf41a32c,  0xf41a3ff,  0xf42206a,  0xf42a0c6,  0xf42a0dd,
      0xf42a146,  0xf42a165,  0xf42a1bf,  0xf42a1ce,  0xf42a1ef,  0xf42a246,  0xf42a26f,
      0xf42a279,  0xf42a2ce,  0xf42a2d8,  0xf42a327,  0xf42a3b9,  0xf42a3bd,  0xf432112,
      0xf4321ff,  0xf4323e9,  0xf43626b,  0xf436378,  0xf43a005,  0xf43a045,  0xf43a228,
      0xf43a231,  0xf43a31b,  0xf43a37b,  0xf43a3cf,  0xf442050,  0xf44232d,  0xf44236b,
      0xf4423cf,  0xf44a04a,  0xf44a387,  0xf45207d,  0xf452169,  0xf4521e6,  0xf4521ed,
      0xf4522f3,  0xf452327,  0xf452356,  0xf45236b,  0xf4523ca,  0xf4523d7,  0xf45a004,
      0xf45a044,  0xf45a060,  0xf45a06f,  0xf45a1a6,  0xf45a1ad,  0xf45a265,  0xf462056,
      0xf4621be,  0xf4621ca,  0xf46225d,  0xf462271,  0xf4622ec,  0xf4622f6,  0xf462336,
      0xf462341,  0xf462396,  0xf4660f2,  0xf46a042,  0xf46a061,  0xf46a0e7,  0xf46a14a,
      0xf46a16b,  0xf46a273,  0xf472060,  0xf472162,  0xf4721e6,  0xf4721ed,  0xf472363,
      0xf472366,  0xf472369,  0xf472371,  0xf4723af,  0xf4723c6,  0xf47a06d,  0xf47a129,
      0xf47a267,  0xf47a273,  0xf47a280,  0xf47a2cd,  0xf47a33b,  0xf47a3bd,  0xf47a3c4,
      0xf48d01a,  0xf49225b,  0xf4922ac,  0xf4922bd,  0xf4922dd,  0xf496170,  0xf49a189,
      0xf49a236,  0xf49a292,  0xf49a2ec,  0xf49a2f7,  0xf49a35d,  0xf4a20af,  0xf4a20c7,
      0xf4a22ab,  0xf4a6301,  0xf4aa066,  0xf4aa1ad,  0xf4c206a,  0xf4c2074,  0xf4c207f,
      0xf4c20c4,  0xf4c20da,  0xf4c20de,  0xf4c20df,  0xf4c21fa,  0xf4d2109,  0xf4da3ff,
      0xf4e2212,  0xf4e22a5,  0xf4e236f,  0xf4e23e8,  0xf4ea06f,  0xf4ea0a4,  0xf4ea276,
      0xf4ea365,  0xf4ea37d,  0xf4ea38e,  0xf4ea38f,  0xf4ea3b3,  0xf4ea3de,  0xf4f2052,
      0xf4f21a4,  0xf4f22e7,  0xf4f22fb,  0xf4f232d,  0xf4f2366,  0xf4f23a1,  0xf4fa0aa,
      0xf4fa0c6,  0xf4fa122,  0xf4fa166,  0xf4fa172,  0xf4fa1ac,  0xf4fa216,  0xf4fa231,
      0xf4fa24f,  0xf4fa263,  0xf4fa273,  0xf4fa2d6,  0xf4fa361,  0xf4fa3a0,  0xf4fa3de,
      0xf502081,  0xf502202,  0xf502206,  0xf502285,  0xf5022a6,  0xf5022c6,  0xf506072,
      0xf506121,  0xf5061a4,  0xf506326,  0xf506386,  0xf50a042,  0xf50a063,  0xf50a084,
      0xf50a0b7,  0xf50a0c3,  0xf50a108,  0xf50a2f7,  0xf50a302,  0xf50a360,  0xf51204c,
      0xf5121d6,  0xf5160bc,  0xf51a083,  0xf51a0bc,  0xf51a0f6,  0xf51a126,  0xf51a288,
      0xf53a371,  0xf54a042,  0xf586325,  0xf5aa061,  0xf5d211b,  0xf5d2183,  0xf6020a4,
      0xf6020c1,  0xf602103,  0xf60213b,  0xf602143,  0xf60216d,  0xf602202,  0xf602218,
      0xf602230,  0xf6022af,  0xf6022c5,  0xf6022dc,  0xf6023c4,  0xf6023cc,  0xf6060d4,
      0xf6060e2,  0xf606101,  0xf606121,  0xf606148,  0xf6062e1,  0xf606350,  0xf606390,
      0xf60a021,  0xf60a02a,  0xf60a042,  0xf60a061,  0xf60a063,  0xf60a064,  0xf60a084,
      0xf60a0a4,  0xf60a0a5,  0xf60a0c7,  0xf60a242,  0xf60a37a,  0xf61632d,  0xf616386,
      0xf6163e3,  0xf61a0b5,  0xf61a0c7,  0xf61a0fe,  0xf61a2ab,  0xf6361d3,  0xf6460e5,
      0xf646247,  0xf64a021,  0xf65a000,  0xf65a063,  0xf66a042,  0xf66a0e2,  0xf66a2de,
      0xf682284,  0xf686266,  0xf68a021,  0xf68a125,  0xf6a6270,  0xf6aa119,  0xf6d6343,
      0xf7020e3,  0xf702187,  0xf70223b,  0xf702337,  0xf70238a,  0xf7060c1,  0xf7062a8,
      0xf7063c4,  0xf70a030,  0xf70a035,  0xf70a067,  0xf70a06c,  0xf70a086,  0xf70a08d,
      0xf70a0a6,  0xf70a102,  0xf70a118,  0xf70a1c6,  0xf70a1e4,  0xf70a202,  0xf70a252,
      0xf70a2c6,  0xf70a2e5,  0xf70a2e6,  0xf70a3fc,  0xf712285,  0xf71232b,  0xf712353,
      0xf71a065,  0xf71a0fc,  0xf71a215,  0xf71a3b3,  0xf73a138,  0xf74a046,  0xf75d031,
      0xf76217e,  0xf762376,  0xf766141,  0xf76a004,  0xf78a036,  0xf792258,  0xf79a005,
      0xf79a011,  0xf79a030,  0xf79a070,  0xf7a2278,  0xf7aa211,  0xf7aa311,  0xf7da3b8,
      0x2e200001, 0x2e200440, 0x2e200c21, 0x2e201420, 0x2e202800, 0x2e202c21, 0x2e210000,
      0x2e212800, 0x2e212812, 0x2e212821, 0x2e212827, 0x2e212834, 0x2e212842, 0x2e212863,
      0x2e212882, 0x2e212884, 0x2e2128a5, 0x2e2128c6, 0x2e2128e7, 0x2e2128fb, 0x2e212904,
      0x2e212908, 0x2e212929, 0x2e212948, 0x2e21294d, 0x2e21296b, 0x2e212970, 0x2e21298c,
      0x2e2129b9, 0x2e2129ce, 0x2e2129e4, 0x2e2129ef, 0x2e2129fb, 0x2e212a10, 0x2e212a29,
      0x2e212a52, 0x2e212a73, 0x2e212a94, 0x2e212ab5, 0x2e212ad6, 0x2e212add, 0x2e212af7,
      0x2e212af9, 0x2e212b18, 0x2e212b1b, 0x2e212bd5, 0x2e212bde, 0x2e212be8, 0x2e212bfc,
      0x2e2220e7, 0x2e230068, 0x2e232000, 0x2e232021, 0x2e232083, 0x2e240083, 0x2e2474e0,
      0x2e270ce7, 0x2e277436, 0x2e277442, 0x2e280100, 0x2e2b7527, 0x2e2e74b7, 0x2e2e7561,
      0x2e2e760a, 0x2e3034d0, 0x2e30679e, 0x2e316652, 0x2e3174a0, 0x2e337652, 0x2e3576c6,
      0x2e380300, 0x2e3b74fa, 0x2e3d375a, 0x2e620023, 0x2e630024, 0x2ea02848, 0x2ea028e7,
      0x2ea02af5, 0x2f098c21, 0x2f098c84, 0x2f098ca2, 0x2f098d08, 0x2f1a2400, 0x2f1b2400,
      0x2f1c2400, 0x4e081c00, 0x4e081c05, 0x4e081c06, 0x4e081c0a, 0x4e081c12, 0x4e081c19,
      0x4e081c1d, 0x4e081c21, 0x4e081c26, 0x4e081c28, 0x4e081c32, 0x4e081c40, 0x4e081c42,
      0x4e081c48, 0x4e081c4b, 0x4e081c51, 0x4e081c62, 0x4e081c63, 0x4e081c64, 0x4e081c7a,
      0x4e081c80, 0x4e081c83, 0x4e081c84, 0x4e081c86, 0x4e081c88, 0x4e081c89, 0x4e081c8b,
      0x4e081c8f, 0x4e081c92, 0x4e081c93, 0x4e081c97, 0x4e081c9a, 0x4e081c9b, 0x4e081ca4,
      0x4e081ca5, 0x4e081ca7, 0x4e081ca8, 0x4e081cab, 0x4e081cc0, 0x4e081cc3, 0x4e081cc5,
      0x4e081cc6, 0x4e081ce1, 0x4e081ce4, 0x4e081cf6, 0x4e081d01, 0x4e081d03, 0x4e081d06,
      0x4e081d08, 0x4e081d0b, 0x4e081d0f, 0x4e081d11, 0x4e081d1a, 0x4e081d1d, 0x4e081d20,
      0x4e081d23, 0x4e081d24, 0x4e081d25, 0x4e081d36, 0x4e081d41, 0x4e081d43, 0x4e081d45,
      0x4e081d46, 0x4e081d4f, 0x4e081d55, 0x4e081d63, 0x4e081d72, 0x4e081d75, 0x4e081d83,
      0x4e081d85, 0x4e081d8a, 0x4e081d8c, 0x4e081d8d, 0x4e081d92, 0x4e081d9d, 0x4e081da0,
      0x4e081da1, 0x4e081da4, 0x4e081da7, 0x4e081da9, 0x4e081daa, 0x4e081daf, 0x4e081db5,
      0x4e081dbc, 0x4e081dbd, 0x4e081dc3, 0x4e081dc8, 0x4e081dc9, 0x4e081dcc, 0x4e081dd5,
      0x4e081dd7, 0x4e081dd8, 0x4e081dda, 0x4e081ddf, 0x4e081de0, 0x4e081de1, 0x4e081de3,
      0x4e081de6, 0x4e081df3, 0x4e081df9, 0x4e081dfb, 0x4e081e03, 0x4e081e04, 0x4e081e06,
      0x4e081e0b, 0x4e081e20, 0x4e081e23, 0x4e081e24, 0x4e081e27, 0x4e081e2b, 0x4e081e38,
      0x4e081e3b, 0x4e081e40, 0x4e081e41, 0x4e081e43, 0x4e081e44, 0x4e081e46, 0x4e081e48,
      0x4e081e49, 0x4e081e52, 0x4e081e57, 0x4e081e58, 0x4e081e59, 0x4e081e5d, 0x4e081e63,
      0x4e081e64, 0x4e081e6b, 0x4e081e75, 0x4e081e80, 0x4e081e92, 0x4e081e9c, 0x4e081ea2,
      0x4e081ea3, 0x4e081ea5, 0x4e081eb7, 0x4e081ec3, 0x4e081ec5, 0x4e081ec8, 0x4e081ec9,
      0x4e081ecd, 0x4e081ee1, 0x4e081ee4, 0x4e081ee8, 0x4e081efb, 0x4e081f0c, 0x4e081f17,
      0x4e081f46, 0x4e081f53, 0x4e081f56, 0x4e081f57, 0x4e081f83, 0x4e081f85, 0x4e081f89,
      0x4e081f8f, 0x4e181c6d, 0x4e181c80, 0x4e181ca4, 0x4e181ca5, 0x4e181cac, 0x4e181cae,
      0x4e181cb5, 0x4e181cc2, 0x4e181cc3, 0x4e181cc6, 0x4e181ccb, 0x4e181cd7, 0x4e181cdd,
      0x4e181d00, 0x4e181d03, 0x4e181d06, 0x4e181d0c, 0x4e181d11, 0x4e181d14, 0x4e181d1d,
      0x4e181d23, 0x4e181d41, 0x4e181d43, 0x4e181d46, 0x4e181d48, 0x4e181d63, 0x4e181d64,
      0x4e181d68, 0x4e181d6f, 0x4e181d79, 0x4e181d80, 0x4e181d82, 0x4e181d83, 0x4e181d85,
      0x4e181d86, 0x4e181d8a, 0x4e181d90, 0x4e181d93, 0x4e181da0, 0x4e181da1, 0x4e181db6,
      0x4e181dc0, 0x4e181dc1, 0x4e181dc2, 0x4e181dc4, 0x4e181dc6, 0x4e181dc9, 0x4e181dd1,
      0x4e181de1, 0x4e181de2, 0x4e181de3, 0x4e181de7, 0x4e181de8, 0x4e181dea, 0x4e181df1,
      0x4e181df6, 0x4e181dfd, 0x4e181e01, 0x4e181e04, 0x4e181e07, 0x4e181e11, 0x4e181e1e,
      0x4e181e23, 0x4e181e25, 0x4e181e27, 0x4e181e28, 0x4e181e31, 0x4e181e33, 0x4e181e3b,
      0x4e181e43, 0x4e181e48, 0x4e181e4b, 0x4e181e53, 0x4e181e60, 0x4e181e63, 0x4e181e79,
      0x4e181e7b, 0x4e181e85, 0x4e181ea0, 0x4e181ea1, 0x4e181ea3, 0x4e181ea6, 0x4e181ea8,
      0x4e181eab, 0x4e181ebb, 0x4e181ec4, 0x4e181ec5, 0x4e181ee0, 0x4e181ee5, 0x4e181eeb,
      0x4e181eed, 0x4e181ef9, 0x4e181f00, 0x4e181f18, 0x4e181f20, 0x4e181f21, 0x4e181f23,
      0x4e181f26, 0x4e181f27, 0x4e181f28, 0x4e181f2b, 0x4e181f31, 0x4e181f32, 0x4e181f33,
      0x4e181f39, 0x4e181f3a, 0x4e181f40, 0x4e181f43, 0x4e181f60, 0x4e181f63, 0x4e181f64,
      0x4e181f66, 0x4e181f6a, 0x4e181f6b, 0x4e181f71, 0x4e181f79, 0x4e181f80, 0x4e181f8b,
      0x4e181f96, 0x4e181f99, 0x4e202f18, 0x4e210c01, 0x4e210da1, 0x4e230c03, 0x4e240c42,
      0x4e242c2d, 0x4e250c85, 0x4e252c21, 0x4e260c63, 0x4e262c00, 0x4e270c84, 0x4e312e14,
      0x4e340e31, 0x4e382ef3, 0x4e390c21, 0x4e600c60, 0x4e620c62, 0x4e670c21, 0x4e6c0c2b,
      0x4e6d0c00, 0x4e790dce, 0x4e7b0c84, 0x4e7c0c5c, 0x4e7c0c63, 0x4e7d0c63, 0x4e7d0d8c,
      0x4f0f2424, 0x4f0f24a7, 0x4f1a2400, 0x4f1a2421, 0x4f1a2442, 0x4f1a2463, 0x4f1a2482,
      0x4f1a2484, 0x4f1a24a5, 0x4f1a24c6, 0x4f1a24e7, 0x4f1a2505, 0x4f1a2529, 0x4f1a256b,
      0x4f1a258c, 0x4f1a258e, 0x4f1a25ce, 0x4f1a2652, 0x4f1a2673, 0x4f1a2694, 0x4f1a26c0,
      0x4f1a26f1, 0x4f1a26f7, 0x4f1a3401, 0x4f1a3404, 0x4f1a3406, 0x4f1a340e, 0x4f1a340f,
      0x4f1a3417, 0x4f1a3423, 0x4f1a3448, 0x4f1a344f, 0x4f1a3460, 0x4f1a3464, 0x4f1a3466,
      0x4f1a346d, 0x4f1a3476, 0x4f1a3480, 0x4f1a3495, 0x4f1a34a0, 0x4f1a34c5, 0x4f1a34e0,
      0x4f1a34e6, 0x4f1a3501, 0x4f1a3505, 0x4f1a350a, 0x4f1a350c, 0x4f1a3521, 0x4f1a353e,
      0x4f1a3540, 0x4f1a354b, 0x4f1a357f, 0x4f1a358b, 0x4f1a35aa, 0x4f1a35c2, 0x4f1a35f1,
      0x4f1a3603, 0x4f1a3622, 0x4f1a3641, 0x4f1a3643, 0x4f1a367d, 0x4f1a3690, 0x4f1a36ae,
      0x4f1a36c0, 0x4f1a36ef, 0x4f1a3711, 0x4f1a372e, 0x4f1a374e, 0x4f1a3752, 0x4f1a3760,
      0x4f1a3767, 0x4f1a3798, 0x4f1a379e, 0x4f1a37a3, 0x4f1a37b6, 0x4f1a37c1, 0x4f1a37c3,
      0x4f1a37e0, 0x4f1a37e2, 0x4f1b2400, 0x4f1b2463, 0x4f1b2480, 0x4f1b2484, 0x4f1b24c6,
      0x4f1b24e5, 0x4f1b26f7, 0x4f1c2401, 0x4f1c2463, 0x4f40d0a0, 0x4f40d0a8, 0x4f40d0b0,
      0x4f40d0b1, 0x4f40d10a, 0x4f40d22b, 0x4f40d236, 0x4f40d2c5, 0x4f40d34b, 0x4f40d35a,
      0x4f41d0c1, 0x4f41d0cf, 0x4f41d108, 0x4f41d10b, 0x4f41d14a, 0x4f41d161, 0x4f41d171,
      0x4f41d1a1, 0x4f41d1c1, 0x4f41d1dd, 0x4f41d202, 0x4f41d2a9, 0x4f41d339, 0x4f41d3a6,
      0x4f42d1a2, 0x4f42d3ab, 0x4f42d3c3, 0x4f42d3de, 0x4f43d05d, 0x4f43d216, 0x4f43d292,
      0x4f43d294, 0x4f44d210, 0x4f44d215, 0x4f44d2a4, 0x4f44d2ac, 0x4f44d313, 0x4f44d318,
      0x4f44d3a4, 0x4f44d3a5, 0x4f45d0e7, 0x4f45d0ed, 0x4f45d145, 0x4f45d203, 0x4f46d066,
      0x4f46d108, 0x4f46d109, 0x4f46d208, 0x4f46d20a, 0x4f46d2b1, 0x4f46d3e6, 0x4f48d1f7,
      0x4f48d1fb, 0x4f49d1ad, 0x4f49d2a9, 0x4f4ad1ce, 0x4f4ad28a, 0x4f4dd294, 0x4f55d271,
      0x4f56d2be, 0x4f72d317, 0x4f808021, 0x4f80802a, 0x4f808042, 0x4f808063, 0x4f808084,
      0x4f8080a0, 0x4f8080a5, 0x4f8080c6, 0x4f8080e6, 0x4f8080e7, 0x4f808108, 0x4f808129,
      0x4f80814a, 0x4f80816b, 0x4f8081ad, 0x4f8081c6, 0x4f8081ce, 0x4f8081ef, 0x4f808210,
      0x4f808228, 0x4f808231, 0x4f808252, 0x4f808273, 0x4f808294, 0x4f8082b3, 0x4f8082b5,
      0x4f8082c5, 0x4f8082d6, 0x4f8082e0, 0x4f8082f7, 0x4f808339, 0x4f808341, 0x4f80835a,
      0x4f80837b, 0x4f80838d, 0x4f8083a7, 0x4f8083bd, 0x4f8083de, 0x6e200460, 0x6e200c21,
      0x6e202800, 0x6e202801, 0x6e202821, 0x6e202822, 0x6e202842, 0x6e202c21, 0x6e202c42,
      0x6e206421, 0x6e206442, 0x6e211400, 0x6e220402, 0x6e220c21, 0x6e230442, 0x6e230483,
      0x6e231403, 0x6e231421, 0x6e240400, 0x6e241421, 0x6e241463, 0x6e2466e4, 0x6e247664,
      0x6e250486, 0x6e257640, 0x6e261421, 0x6e267520, 0x6e267620, 0x6e26775e, 0x6e267783,
      0x6e270ce7, 0x6e273463, 0x6e276421, 0x6e277644, 0x6e286463, 0x6e291421, 0x6e2a6631,
      0x6e2f646f, 0x6e3076a9, 0x6e3134c6, 0x6e3176c0, 0x6e337568, 0x6e3376c1, 0x6e357668,
      0x6e367463, 0x6e367664, 0x6e367724, 0x6e3776c6, 0x6e38768f, 0x6e3a1400, 0x6e3c777e,
      0x6e3e1763, 0x7f700440, 0x7f780441};
  for (const auto& word : words) {
    auto pc = ToGuestAddr(&word);
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = pc + 4;
    params.allow_dispatch = false;
    auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
    EXPECT_TRUE(ok) << std::hex << word;
    EXPECT_EQ(end, pc + 4) << std::hex << word;
  }
}
std::array<std::pair<uintptr_t, uintptr_t>, 8> g_vp9_recovery;
unsigned g_vp9_recovery_count;
volatile sig_atomic_t g_vp9_fault_seen;
void RecoverVp9SimdFault(int signal, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  for (unsigned i = 0; i < g_vp9_recovery_count; ++i) {
    auto [fault, recovery] = g_vp9_recovery[i];
    if (uc->uc_mcontext.sc_pc == fault) {
      g_vp9_fault_seen = 1;
      uc->uc_mcontext.sc_pc = recovery;
      return;
    }
  }
  _exit(128 + signal);
}

TEST(Vp9SimdTest, StructureStoreFaultKeepsVectorsAndWritebackUnchanged) {
  InitHostEntries();
  const size_t page = sysconf(_SC_PAGESIZE);
  auto* memory = static_cast<uint8_t*>(
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(memory, MAP_FAILED);
  memset(memory, 0xaa, page);
  ASSERT_EQ(mprotect(memory + page, page, PROT_NONE), 0);
  for (const auto& test : kVp9Oracle) {
    if (test.group != Vp9Group::kMemory) continue;
    uint32_t word = test.code[0];
    if (((word >> 23) & 1) == 0) continue;
    const unsigned scale = (word >> 14) & 3;
    const unsigned size = scale == 2 && (word & (1u << 10)) ? 3 : scale;
    for (bool mapping : {false, true}) {
      const auto pc = ToGuestAddr(&word);
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = pc + 4;
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
      ScopedExecRegion exec(&code);
      g_vp9_recovery_count = exec.recovery_map().size();
      ASSERT_LE(g_vp9_recovery_count, g_vp9_recovery.size());
      std::copy(exec.recovery_map().begin(), exec.recovery_map().end(), g_vp9_recovery.begin());
      for (unsigned index = 0; index < g_vp9_recovery_count; ++index) {
        ThreadState state{};
        memcpy(state.cpu.v, kVp9Vectors[3], sizeof(state.cpu.v));
        state.cpu.x[1] = ToGuestAddr(memory + page - (index << size)) | 0xab00000000000000ULL;
        state.cpu.insn_addr = pc;
        SetResidence(state, kOutsideGeneratedCode);
        const CPUState initial = state.cpu;
        g_vp9_fault_seen = 0;
        struct sigaction action{}, previous{};
        action.sa_sigaction = RecoverVp9SimdFault;
        action.sa_flags = SA_SIGINFO;
        sigemptyset(&action.sa_mask);
        ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        EXPECT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
        EXPECT_EQ(g_vp9_fault_seen, 1);
        EXPECT_EQ(state.cpu.insn_addr, pc);
        EXPECT_EQ(memcmp(state.cpu.v, initial.v, sizeof(state.cpu.v)), 0);
        EXPECT_EQ(state.cpu.x[1], initial.x[1]);
      }
    }
  }
  EXPECT_EQ(munmap(memory, page * 2), 0);
}

}  // namespace
}  // namespace berberis
