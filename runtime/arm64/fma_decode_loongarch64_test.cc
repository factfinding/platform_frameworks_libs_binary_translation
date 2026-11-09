// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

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
#include "fma_decode_oracle.inc"

class FmaDecodeTest : public testing::TestWithParam<unsigned> {};

// All S/D FMA variants, every addend register and seven overlap patterns, plus
// all 71 observed Genshin encodings. Exact finite inputs isolate decode/cache
// correctness from the pre-existing scalar FPCR/exception handling limitations.
TEST_P(FmaDecodeTest, MatchesIndependentArmExecution) {
  InitHostEntries();
  for (const auto& test : kFmaDecodeOracle) {
    if (test.group != GetParam()) continue;
    SCOPED_TRACE(testing::Message() << "word=" << std::hex << test.word);
    const GuestAddr pc = ToGuestAddr(&test.word);
    for (unsigned mode = 0; mode < 3; ++mode) {
      SCOPED_TRACE(testing::Message() << "mode=" << mode);
      std::unique_ptr<ScopedExecRegion> exec;
      if (mode) {
        MachineCode code;
        LiteTranslateParams params;
        params.end_pc = pc + 4;
        params.allow_dispatch = false;
        params.enable_reg_mapping = mode == 2;
        auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
        ASSERT_TRUE(ok);
        ASSERT_EQ(end, params.end_pc);
        exec = std::make_unique<ScopedExecRegion>(&code);
      }
      uint64_t hash = 14695981039346656037ULL;
      for (unsigned seed = 0; seed < 4; ++seed) {
        ThreadState state{};
        memcpy(state.cpu.v, kFmaDecodeVectors[(test.word >> 22) & 1][seed], sizeof(state.cpu.v));
        state.cpu.insn_addr = pc;
        state.cpu.flags = 0xb;
        state.cpu.sp = 0x123456780;
        for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1122334455667788ULL + r;
        const CPUState initial = state.cpu;
        SetResidence(state, kOutsideGeneratedCode);
        if (!mode)
          InterpretBatch(&state, 1, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
        else
          berberis_RunGeneratedCode(&state, AsHostCode(exec->GetHostCodeAddr()));
        const auto* vectors = reinterpret_cast<const uint64_t*>(state.cpu.v);
        for (unsigned i = 0; i < 64; ++i) hash = (hash ^ vectors[i]) * 1099511628211ULL;
        ASSERT_EQ(state.cpu.insn_addr, pc + 4);
        EXPECT_EQ(memcmp(state.cpu.x, initial.x, sizeof(state.cpu.x)), 0);
        EXPECT_EQ(state.cpu.flags, initial.flags);
        EXPECT_EQ(state.cpu.sp, initial.sp);
        EXPECT_EQ(state.cpu.emulated_fpsr, 0u);
        EXPECT_EQ(state.cpu.cached_fpcr, 0u);
      }
      EXPECT_EQ(hash, test.hash);
    }
  }
}

TEST_P(FmaDecodeTest, MixedRegionsPreserveRegisterCaches) {
  InitHostEntries();
  for (const auto& test : kFmaDecodeOracle) {
    if (test.group != GetParam()) continue;
    SCOPED_TRACE(testing::Message() << "word=" << std::hex << test.word);
    const unsigned rd = test.word & 31, rn = (test.word >> 5) & 31;
    const unsigned ra = (test.word >> 10) & 31, rm = (test.word >> 16) & 31;
    unsigned scratch = 0;
    while (scratch == rd || scratch == rn || scratch == ra || scratch == rm) ++scratch;
    std::vector<uint32_t> words;
    auto read_vector = [&](unsigned reg) {
      words.push_back(0x4ea01c00u | (reg << 16) | (reg << 5) | scratch);  // MOV .16B
    };
    // Read the destination often enough to select a stale cache entry if the
    // FMA is incorrectly classified as a StoreV-based SIMD writer. Repeated
    // source reads also exercise the actual scalar lowering's cached inputs.
    for (unsigned i = 0; i < 3; ++i)
      for (unsigned reg : {rd, rn, rm, ra}) read_vector(reg);
    words.push_back(test.word);
    for (unsigned i = 0; i < 4; ++i) read_vector(rd);
    const GuestAddr pc = ToGuestAddr(words.data());
    ThreadState reference{};
    memcpy(reference.cpu.v, kFmaDecodeVectors[(test.word >> 22) & 1][3], sizeof(reference.cpu.v));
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
      ASSERT_TRUE(ok);
      ASSERT_EQ(end, params.end_pc);
      ScopedExecRegion exec(&code);
      ThreadState state{};
      state.cpu = initial;
      SetResidence(state, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      EXPECT_EQ(memcmp(state.cpu.v, reference.cpu.v, sizeof(state.cpu.v)), 0) << mapping;
      EXPECT_EQ(memcmp(state.cpu.x, initial.x, sizeof(state.cpu.x)), 0);
      EXPECT_EQ(state.cpu.insn_addr, params.end_pc);
      EXPECT_EQ(state.cpu.flags, initial.flags);
      EXPECT_EQ(state.cpu.emulated_fpsr, 0u);
    }
  }
}

INSTANTIATE_TEST_SUITE_P(AllForms, FmaDecodeTest, testing::Range(0u, 9u));

}  // namespace
}  // namespace berberis
