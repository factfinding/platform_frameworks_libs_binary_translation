// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <vector>

#include "berberis/decoder/arm64/integer_immediates.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/arm64_integer_ir.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

void RunSimdIRRegion(const std::vector<uint32_t>& guest,
                     ThreadState* state,
                     bool mapping,
                     bool simd_ir = true,
                     TranslationMetrics* metrics = nullptr,
                     bool lbt = true) {
  InitHostEntries();
  LiteTranslateParams params;
  params.end_pc = ToGuestAddr(guest.data() + guest.size());
  params.allow_dispatch = false;
  params.enable_reg_mapping = mapping;
  params.enable_integer_ir = true;
  params.enable_simd_ir = simd_ir;
  params.enable_forward_links = true;
  params.enable_lbt = lbt;
  params.metrics = metrics;
  MachineCode code;
  auto result = TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params);
  ASSERT_TRUE(std::get<0>(result));
  if (mapping) {
    MachineCode reference;
    params.metrics = nullptr;
    params.use_direct_integer_ir_analysis = false;
    ASSERT_EQ(TryLiteTranslateRegion(ToGuestAddr(guest.data()), &reference, params), result);
    ASSERT_EQ(reference.install_size(), code.install_size());
    ASSERT_EQ(memcmp(reference.AddrAs<uint8_t>(0), code.AddrAs<uint8_t>(0), code.install_size()),
              0);
  }
  ScopedExecRegion exec(&code);
  SetInsnAddr(state->cpu, ToGuestAddr(guest.data()));
  SetResidence(*state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(state, AsHostCode(exec.GetHostCodeAddr()));
}

uint64_t Random(uint64_t& seed) {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  return seed;
}

void CompareState(const CPUState& actual, const CPUState& expected) {
  for (unsigned i = 0; i < 31; ++i) EXPECT_EQ(actual.x[i], expected.x[i]) << i;
  EXPECT_EQ(actual.sp, expected.sp);
  EXPECT_EQ(actual.flags, expected.flags);
  EXPECT_EQ(actual.cached_fpcr, expected.cached_fpcr);
  EXPECT_EQ(actual.emulated_fpsr, expected.emulated_fpsr);
  for (unsigned i = 0; i < 32; ++i) EXPECT_TRUE(actual.v[i] == expected.v[i]) << i;
  EXPECT_EQ(actual.insn_addr, expected.insn_addr);
}

void RunRegion(const std::vector<uint32_t>& guest,
               ThreadState* state,
               bool ir,
               bool mapping,
               TranslationMetrics* metrics = nullptr) {
  InitHostEntries();
  MachineCode code;
  LiteTranslateParams params;
  params.end_pc = ToGuestAddr(guest.data() + guest.size());
  params.allow_dispatch = false;
  params.enable_reg_mapping = mapping;
  params.enable_integer_ir = ir;
  params.enable_simd_ir = false;  // Preserve the historical integer-only reference.
  params.enable_fp_ir = false;
  params.enable_deferred_writeback = false;
  // Keep the original pure-integer selection/metrics contract under test.
  params.enable_memory_ir = false;
  params.metrics = metrics;
  const GuestAddr pc = ToGuestAddr(guest.data());
  auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
  ASSERT_TRUE(ok);
  ASSERT_EQ(end, params.end_pc);
  if (mapping) {
    // Independent implementation of usage analysis: emit the optimized IR
    // through the old analyzer and compare the entire generated region.
    MachineCode reference;
    params.metrics = nullptr;
    params.use_direct_integer_ir_analysis = false;
    ASSERT_EQ(TryLiteTranslateRegion(pc, &reference, params), std::make_tuple(ok, end));
    ASSERT_EQ(code.install_size(), reference.install_size());
    ASSERT_EQ(memcmp(code.AddrAs<uint8_t>(0), reference.AddrAs<uint8_t>(0), code.install_size()),
              0);
  }
  ScopedExecRegion exec(&code);
  SetInsnAddr(state->cpu, pc);
  SetResidence(*state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(state, AsHostCode(exec.GetHostCodeAddr()));
}

TEST(SimdIRTest, DecoderWidthsAliasesAndReservedShapes) {
  for (unsigned q : {0u, 1u}) {
    for (uint32_t base : {0x0e201c00u, 0x0ea01c00u, 0x2e201c00u, 0x0e601c00u, 0x0ee01c00u}) {
      for (unsigned dst : {0u, 1u, 31u})
        for (unsigned src : {0u, 1u, 31u})
          for (unsigned src2 : {0u, 1u, 31u}) {
            uint32_t code = base | (q << 30) | (src2 << 16) | (src << 5) | dst;
            auto ir = arm64::DecodeSimdIR(code);
            ASSERT_TRUE(ir);
            EXPECT_EQ(ir->dst, dst);
            EXPECT_EQ(ir->src, src);
            EXPECT_EQ(ir->src2, src2);
            EXPECT_EQ(ir->q, q != 0);
            EXPECT_FALSE(arm64::DecodeSimdIR(code | (1u << 31)));
            EXPECT_FALSE(arm64::DecodeSimdIR(code | (1u << 28)));
          }
    }
    for (unsigned size = 0; size < 4; ++size)
      for (unsigned sub : {0u, 1u}) {
        uint32_t code = 0x0e208420 | (q << 30) | (sub << 29) | (size << 22);
        EXPECT_EQ(arm64::DecodeSimdIR(code).has_value(), q || size != 3);
      }
  }
  for (unsigned cmode = 0; cmode < 16; ++cmode)
    for (unsigned q : {0u, 1u})
      for (unsigned op : {0u, 1u})
        for (unsigned imm = 0; imm < 256; ++imm) {
          uint32_t code = 0x0f000400 | (q << 30) | (op << 29) | (cmode << 12) | ((imm >> 5) << 16) |
                          ((imm & 31) << 5);
          EXPECT_EQ(arm64::DecodeSimdIR(code).has_value(),
                    cmode != 15 && !(cmode < 12 && (cmode & 1)));
        }
  for (uint32_t code :
       {0x4e22cc20u, 0x4e220c20u, 0x6e621c20u, 0x4e221c20u ^ (1u << 10), 0xd503201fu}) {
    // FP, saturating integer, BSL (reads its destination), malformed, barrier.
    EXPECT_FALSE(arm64::DecodeSimdIR(code)) << std::hex << code;
  }
}

TEST(SimdIRTest, ModifiedImmediateResultsMatchInterpreter) {
  for (unsigned cmode : {0u, 2u, 4u, 6u, 8u, 10u, 12u, 13u, 14u})
    for (unsigned op : {0u, 1u})
      for (unsigned q : {0u, 1u})
        for (unsigned imm : {0u, 1u, 31u, 128u, 255u}) {
          uint32_t code = 0x0f000400 | (q << 30) | (op << 29) | (cmode << 12) | ((imm >> 5) << 16) |
                          ((imm & 31) << 5);
          const std::vector<uint32_t> guest{code, 0x6e201c01};  // eor v1,v0,v0
          ThreadState expected{};
          expected.cpu.insn_addr = ToGuestAddr(guest.data());
          expected.cpu.v[0] = ~__uint128_t{0};
          InterpretInsn(&expected);
          auto decoded = arm64::DecodeSimdIR(code);
          ASSERT_TRUE(decoded);
          EXPECT_EQ(static_cast<uint64_t>(expected.cpu.v[0]), decoded->value.low);
          EXPECT_EQ(static_cast<uint64_t>(expected.cpu.v[0] >> 64), decoded->value.high);
          InterpretInsn(&expected);
          for (bool mapping : {false, true}) {
            ThreadState state{};
            state.cpu.v[0] = ~__uint128_t{0};
            RunSimdIRRegion(guest, &state, mapping);
            CompareState(state.cpu, expected.cpu);
          }
        }
}

TEST(SimdIRTest, FoldedAndLiveOperationsPreserveEveryPrefix) {
  uint64_t seed = 0x483831251947;
  for (unsigned round = 0; round < 24; ++round) {
    std::vector<uint32_t> sequence;
    ThreadState initial{};
    for (auto& v : initial.cpu.v) v = (__uint128_t{Random(seed)} << 64) | Random(seed);
    initial.cpu.flags = 11;
    initial.cpu.cached_fpcr = 0x400000;
    initial.cpu.emulated_fpsr = 0x800009f;
    for (unsigned i = 0; i < 16; ++i) {
      unsigned dst = Random(seed) % 4, src = Random(seed) % 4, src2 = Random(seed) % 4;
      unsigned q = Random(seed) & 1, size = Random(seed) % (q ? 4 : 3);
      const std::array<uint32_t, 9> ops = {0x0e201c00,
                                           0x0ea01c00,
                                           0x2e201c00,
                                           0x0e601c00,
                                           0x0ee01c00,
                                           0x2e205800,
                                           0x0e208400 | (size << 22),
                                           0x2e208400 | (size << 22),
                                           0x0f00e400};
      unsigned kind = Random(seed) % ops.size();
      uint32_t code = ops[kind] | (q << 30) | (src << 5) | dst;
      if (kind != 5 && kind != 8) code |= src2 << 16;
      sequence.push_back(code);
    }
    for (size_t length = 1; length <= sequence.size(); ++length) {
      std::vector<uint32_t> guest(sequence.begin(), sequence.begin() + length);
      ThreadState expected{};
      expected.cpu = initial.cpu;
      expected.cpu.insn_addr = ToGuestAddr(guest.data());
      for (size_t i = 0; i < length; ++i) InterpretInsn(&expected);
      for (bool mapping : {false, true})
        for (bool simd : {false, true}) {
          ThreadState actual{};
          actual.cpu = initial.cpu;
          RunSimdIRRegion(guest, &actual, mapping, simd);
          CompareState(actual.cpu, expected.cpu);
        }
    }
  }
}

TEST(SimdIRTest, LaneArithmeticHasIndependentWrappingModel) {
  uint64_t seed = 0x84005511;
  for (unsigned size = 0; size < 4; ++size)
    for (unsigned sub : {0u, 1u})
      for (unsigned round = 0; round < 256; ++round) {
        uint64_t a = Random(seed), b = Random(seed), expected = 0;
        // Byte carry/borrow model independent of the optimizer's lane masks.
        unsigned carry = sub;
        for (unsigned byte = 0; byte < 8; ++byte) {
          if (byte % (1u << size) == 0) carry = sub;
          unsigned x = (a >> (byte * 8)) & 255;
          unsigned y = (b >> (byte * 8)) & 255;
          unsigned sum = x + (sub ? 255 - y : y) + carry;
          expected |= uint64_t{sum & 255} << (byte * 8);
          carry = sum >> 8;
        }
        EXPECT_EQ(arm64::SimdIRArithmetic(a, b, size, sub), expected);
      }
}

TEST(SimdIRTest, MixedRegisterBanksAndScratchBarriers) {
  const std::vector<uint32_t> sequence = {0x528000e0,
                                          0x4f00e421,
                                          0x11000801,
                                          0x4e218420,
                                          0x11000422,
                                          0xd503201f,
                                          0x4f00e422,
                                          0x6e221c40,
                                          0x528000e3,
                                          0x4f00e423,
                                          0x11000464,
                                          0x2e201c00,
                                          0x4ea01c01};
  for (size_t length = 1; length <= sequence.size(); ++length) {
    std::vector<uint32_t> guest(sequence.begin(), sequence.begin() + length);
    ThreadState expected{};
    expected.cpu.insn_addr = ToGuestAddr(guest.data());
    for (size_t i = 0; i < length; ++i) InterpretInsn(&expected);
    for (bool mapping : {false, true}) {
      ThreadState state{};
      RunSimdIRRegion(guest, &state, mapping);
      CompareState(state.cpu, expected.cpu);
    }
  }
}

TEST(SimdIRTest, BackedgeEntryAndPendingSignalKeepArchitecturalState) {
  const std::vector<uint32_t> guest = {
      0x52800080, 0x4f00e420, 0x4f00e421, 0x4e218400, 0x4f00e4e2, 0x71000400, 0x54ffffa1};
  for (bool pending : {false, true})
    for (bool mapping : {false, true}) {
      ThreadState state{};
      if (pending) state.pending_signals_status.store(kPendingSignalsPresent);
      RunSimdIRRegion(guest, &state, mapping);
      const uint64_t byte_pattern = UINT64_C(0x0101010101010101) * (pending ? 2 : 5);
      EXPECT_EQ(state.cpu.v[0], __uint128_t{byte_pattern} | (__uint128_t{byte_pattern} << 64));
      EXPECT_EQ(state.cpu.x[0], pending ? 3u : 0u);
      EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + (pending ? 3 : 7)));
    }
}

TEST(SimdIRTest, ShortCopyPreservesFullWidthCachedInput) {
  const std::vector<uint32_t> guest = {0x0e211c20,   // and v0.8b,v1.8b,v1.8b -> short copy
                                       0x4ea11c22,   // orr v2.16b,v1.16b,v1.16b -> full copy
                                       0x4ea11c23,   // another read makes v1 cache-eligible
                                       0x4ea01c04};  // copy the zero-extended short result
  for (bool mapping : {false, true}) {
    ThreadState state{};
    state.cpu.v[1] = (__uint128_t{0xabcdef0123456789} << 64) | 0x9876543210fedcba;
    const auto original = state.cpu.v[1];
    RunSimdIRRegion(guest, &state, mapping);
    EXPECT_EQ(state.cpu.v[0], __uint128_t{0x9876543210fedcba});
    EXPECT_EQ(state.cpu.v[1], original);
    EXPECT_EQ(state.cpu.v[2], original);
    EXPECT_EQ(state.cpu.v[3], original);
    EXPECT_EQ(state.cpu.v[4], state.cpu.v[0]);
  }
}

TEST(SimdIRTest, UnmodeledVectorWriterInvalidatesFacts) {
  const std::vector<uint32_t> sequence = {0x4f00e420,
                                          0x4f00e421,  // known v0,v1
                                          0x4e040c21,  // dup v1.4s,w1 is a Lite barrier
                                          0x4e218420,
                                          0x4ea01c02,  // use updated v1
                                          0x4f00e420,
                                          0x4f00e421,
                                          0x3dc00141,  // ldr q1,[x10] is a Lite barrier
                                          0x4e218420,
                                          0x4ea01c02};
  std::array<uint64_t, 2> memory{0xabcdef0987654321, 0x1234567890abcdef};
  for (size_t length = 1; length <= sequence.size(); ++length) {
    std::vector<uint32_t> guest(sequence.begin(), sequence.begin() + length);
    ThreadState initial{}, expected{};
    initial.cpu.x[1] = 0x98765432;
    initial.cpu.x[10] = ToGuestAddr(memory.data());
    expected.cpu = initial.cpu;
    expected.cpu.insn_addr = ToGuestAddr(guest.data());
    for (size_t i = 0; i < length; ++i) InterpretInsn(&expected);
    for (bool mapping : {false, true}) {
      ThreadState state{};
      state.cpu = initial.cpu;
      RunSimdIRRegion(guest, &state, mapping);
      CompareState(state.cpu, expected.cpu);
    }
  }
}

TEST(SimdIRTest, IntegerConditionsSurvivePureVectorNodes) {
  for (unsigned cond = 0; cond < 16; ++cond)
    for (uint64_t lhs : {UINT64_C(0), UINT64_C(7), UINT64_C(8), UINT64_MAX}) {
      const std::vector<uint32_t> guest = {0xf1001cbf,  // cmp x5,#7
                                           0x4f00e421,
                                           0x4e218420,                   // constant SIMD nodes
                                           0x4ea21c43,                   // orr v3,v2,v2 -> copy
                                           0x4e241c64,                   // live AND
                                           0x9a8800e0u | (cond << 12)};  // csel x0,x7,x8,cond
      ThreadState original{}, expected{};
      original.cpu.x[5] = lhs;
      original.cpu.x[7] = 123;
      original.cpu.x[8] = 456;
      original.cpu.v[2] = (__uint128_t{0x123456789abcdef} << 64) | 0xfedcba987654321;
      original.cpu.v[4] = ~__uint128_t{0};
      expected.cpu = original.cpu;
      expected.cpu.insn_addr = ToGuestAddr(guest.data());
      for (size_t i = 0; i < guest.size(); ++i) InterpretInsn(&expected);
      for (bool lbt : {false, true}) {
        ThreadState state{};
        state.cpu = original.cpu;
        RunSimdIRRegion(guest, &state, true, true, nullptr, lbt);
        CompareState(state.cpu, expected.cpu);
      }
    }
}

TEST(SimdIRTest, ForwardEntryCannotReuseSkippedConstants) {
  const std::vector<uint32_t> guest = {0x4f00e420,
                                       0x4f00e421,
                                       0xb5000074,  // cbnz x20, index 5
                                       0x4f00e460,
                                       0x4f00e461,
                                       0x4e218400,
                                       0x4ea01c02};
  for (unsigned taken : {0u, 1u})
    for (bool mapping : {false, true}) {
      ThreadState state{};
      state.cpu.x[20] = taken;
      // Resume an ordinary side exit when forward linking is unavailable.
      RunSimdIRRegion(guest, &state, mapping);
      if (state.cpu.insn_addr != ToGuestAddr(guest.data() + guest.size())) {
        std::vector<uint32_t> tail(guest.begin() + 5, guest.end());
        RunSimdIRRegion(tail, &state, mapping);
      }
      uint64_t pattern = UINT64_C(0x0101010101010101) * (taken ? 2 : 6);
      EXPECT_EQ(state.cpu.v[0], __uint128_t{pattern} | (__uint128_t{pattern} << 64));
      EXPECT_EQ(state.cpu.v[2], state.cpu.v[0]);
    }
}

TEST(SimdIRTest, GprMemoryDoesNotClobberVectorFactsOrRecoveryMetadata) {
  const std::vector<uint32_t> guest = {
      0x4f00e420, 0x4f00e421, 0xf9400140, 0x4e218400, 0xf9000540, 0x4ea01c02};
  for (bool mapping : {false, true}) {
    std::array<uint64_t, 2> memory{0x123456789, 0};
    ThreadState state{};
    state.cpu.x[10] = ToGuestAddr(memory.data());
    RunSimdIRRegion(guest, &state, mapping);
    EXPECT_EQ(memory[0], memory[1]);
    uint64_t pattern = UINT64_C(0x0202020202020202);
    EXPECT_EQ(state.cpu.v[0], __uint128_t{pattern} | (__uint128_t{pattern} << 64));
    EXPECT_EQ(state.cpu.v[2], state.cpu.v[0]);
    LiteTranslateParams params;
    params.end_pc = ToGuestAddr(guest.data() + guest.size());
    params.allow_dispatch = false;
    params.enable_integer_ir = true;
    params.enable_reg_mapping = mapping;
    MachineCode code;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params)));
    ScopedExecRegion exec(&code);
    EXPECT_EQ(exec.recovery_map().size(), 2u);
  }
}

TEST(IntegerIRTest, SharedDecoderWidthsRolesAndReservedEncodings) {
  for (unsigned wide : {0u, 1u}) {
    for (unsigned opcode = 0; opcode < 4; ++opcode) {
      for (unsigned hw = 0; hw < 4; ++hw) {
        for (unsigned rd : {0u, 7u, 30u, 31u}) {
          uint32_t code =
              (wide << 31) | (opcode << 29) | 0x12800000 | (hw << 21) | (0xabcd << 5) | rd;
          auto d = arm64::DecodeMoveWide(code);
          EXPECT_EQ(d.has_value(), opcode != 1 && (wide || hw < 2));
          if (!d) continue;
          EXPECT_EQ(d->dst, rd);
          EXPECT_EQ(d->shift, hw * 16);
          EXPECT_EQ(d->imm, 0xabcd);
          EXPECT_EQ(d->is_64bit, wide != 0);
        }
      }
    }
    for (unsigned flags : {0u, 1u})
      for (unsigned sub : {0u, 1u}) {
        for (unsigned shift : {0u, 1u})
          for (unsigned imm : {0u, 1u, 2047u, 4095u}) {
            uint32_t code = (wide << 31) | (sub << 30) | (flags << 29) | 0x11000000 |
                            (shift << 22) | (imm << 10) | (31 << 5) | 31;
            auto d = arm64::DecodeAddSubImmediate(code);
            ASSERT_TRUE(d);
            EXPECT_EQ(d->imm, imm << (shift * 12));
            EXPECT_EQ(d->src, 31);
            EXPECT_EQ(d->dst, 31);
            EXPECT_EQ(d->set_flags, flags != 0);
            EXPECT_EQ(arm64::DecodeIntegerIR(code, 0).has_value(), flags == 0);
          }
      }
  }
  EXPECT_FALSE(arm64::DecodeAddSubImmediate(0x11800000));
  EXPECT_FALSE(arm64::DecodeMoveWide(0xd503201f));
  EXPECT_FALSE(arm64::DecodeIntegerIR(0xd65f03c0, 0));
  EXPECT_FALSE(arm64::DecodeIntegerIR(0xf9400000, 0));
}

TEST(IntegerIRTest, RandomRegionsMatchIndependentModelAndInterpreter) {
  uint64_t seed = 0xa1ddeb135799cafe;
  for (unsigned round = 0; round < 80; ++round) {
    ThreadState original{};
    for (unsigned r = 0; r < 31; ++r) original.cpu.x[r] = Random(seed);
    original.cpu.sp = Random(seed);
    original.cpu.flags = Random(seed) & 15;
    CPUState expected = original.cpu;
    std::vector<uint32_t> guest;
    for (unsigned i = 0; i < 64; ++i) {
      bool wide = Random(seed) & 1;
      unsigned rd = Random(seed) & 31;
      uint64_t mask = wide ? UINT64_MAX : UINT32_MAX;
      if (Random(seed) & 1) {
        unsigned opc = std::array<unsigned, 3>{0, 2, 3}[Random(seed) % 3];
        unsigned hw = Random(seed) % (wide ? 4 : 2);
        uint64_t imm = Random(seed) & 65535;
        guest.push_back((uint32_t{wide} << 31) | (opc << 29) | 0x12800000 | (hw << 21) |
                        (imm << 5) | rd);
        uint64_t value = imm << (hw * 16);
        if (opc == 0) value = ~value;
        if (opc == 3) value |= (rd == 31 ? 0 : expected.x[rd]) & ~(65535ULL << (hw * 16));
        if (rd != 31) expected.x[rd] = value & mask;
      } else {
        unsigned rn = Random(seed) & 31;
        bool sub = Random(seed) & 1;
        unsigned shift = Random(seed) & 1;
        uint32_t imm = Random(seed) & 4095;
        guest.push_back((uint32_t{wide} << 31) | (uint32_t{sub} << 30) | 0x11000000 |
                        (shift << 22) | (imm << 10) | (rn << 5) | rd);
        uint64_t src = rn == 31 ? expected.sp : expected.x[rn];
        uint64_t result = (sub ? src - (imm << (shift * 12)) : src + (imm << (shift * 12))) & mask;
        (rd == 31 ? expected.sp : expected.x[rd]) = result;
      }
    }
    expected.insn_addr = ToGuestAddr(guest.data() + guest.size());
    ThreadState interpreter{};
    interpreter.cpu = original.cpu;
    interpreter.cpu.insn_addr = ToGuestAddr(guest.data());
    InterpretBatch(
        &interpreter, guest.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
    CompareState(interpreter.cpu, expected);
    for (bool mapping : {false, true})
      for (bool ir : {false, true}) {
        ThreadState state{};
        state.cpu = original.cpu;
        TranslationMetrics metrics;
        RunRegion(guest, &state, ir, mapping, &metrics);
        CompareState(state.cpu, expected);
        EXPECT_EQ(metrics.ir_regions, ir ? 1u : 0u);
        EXPECT_EQ(metrics.ir_instructions, ir ? guest.size() : 0);
      }
  }
}

TEST(IntegerIRTest, ConstantsCommitAtEveryGuestBoundaryAndDoNotAliasSpWithZr) {
  const std::vector<uint32_t> sequence = {
      0xd2800020,  // movz x0,1
      0x9100001f,  // mov sp,x0
      0xd29fffff,  // movz xzr,65535 (must not change known SP)
      0x910007e1,  // add x1,sp,1
      0xf2bfffe1,  // movk x1,65535,lsl16
      0x51000422,  // sub w2,w1,1
      0x9100005f,  // mov sp,x2
      0xf2c0001f,  // movk xzr,0,lsl32
      0x910003e3,  // mov x3,sp
      0xd2800024,  // movz x4,1
      0x52800025,  // movz w5,1 (same constant, narrower destination)
      0x91000484,  // add x4,x4,1
      0x9100048b,  // add x11,x4,1
      0x910004e6,  // add x6,x7,1 (unknown input overwrites the emitter temporary)
      0xd2800028,  // movz x8,1 (must materialize again)
      0xf2800029,  // movk x9,1 (unknown upper bits)
      0xd280002a,  // movz x10,1 (must materialize again)
  };
  for (size_t length = 1; length <= sequence.size(); ++length) {
    std::vector<uint32_t> prefix(sequence.begin(), sequence.begin() + length);
    ThreadState expected{};
    expected.cpu.sp = 0x123456789;
    expected.cpu.x[7] = 0x100;
    expected.cpu.x[9] = 0xabcd000000000000;
    expected.cpu.insn_addr = ToGuestAddr(prefix.data());
    InterpretBatch(&expected, length, nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
    for (bool mapping : {false, true}) {
      ThreadState state{};
      state.cpu.sp = 0x123456789;
      state.cpu.x[7] = 0x100;
      state.cpu.x[9] = 0xabcd000000000000;
      RunRegion(prefix, &state, true, mapping);
      CompareState(state.cpu, expected.cpu);
    }
  }
}

TEST(IntegerIRTest, WideOnlyRegionRetainsBaselineCode) {
  std::vector<uint32_t> guest = {0xd2800020};  // movz x0,1
  guest.resize(64, 0x91000400);                // add x0,x0,1
  LiteTranslateParams params;
  params.enable_deferred_writeback = false;
  params.end_pc = ToGuestAddr(guest.data() + guest.size());
  params.allow_dispatch = false;
  MachineCode baseline, candidate;
  auto pc = ToGuestAddr(guest.data());
  auto before = TryLiteTranslateRegion(pc, &baseline, params);
  TranslationMetrics metrics;
  params.metrics = &metrics;
  params.enable_integer_ir = true;
  auto after = TryLiteTranslateRegion(pc, &candidate, params);
  ASSERT_EQ(before, after);
  ASSERT_TRUE(std::get<0>(after));
  ASSERT_EQ(baseline.install_size(), candidate.install_size());
  EXPECT_EQ(
      memcmp(baseline.AddrAs<uint8_t>(0), candidate.AddrAs<uint8_t>(0), candidate.install_size()),
      0);
  EXPECT_EQ(metrics.ir_regions, 0u);
}

TEST(IntegerIRTest, BackedgeFallsBackWithoutLeakingLinearConstants) {
  const std::vector<uint32_t> guest = {0xd2800080, 0xd2800001, 0x91000421, 0xf1000400, 0x54ffffc1};
  for (bool mapping : {false, true}) {
    ThreadState state{};
    TranslationMetrics metrics;
    RunRegion(guest, &state, true, mapping, &metrics);
    EXPECT_EQ(state.cpu.x[0], 0u);
    EXPECT_EQ(state.cpu.x[1], 4u);
    EXPECT_EQ(metrics.ir_regions, 0u);
  }
}

TEST(IntegerIRTest, MixedMemoryAndScratchClobbersPreserveEveryPrefix) {
  const std::vector<uint32_t> sequence = {
      0x528000e0,
      0x11000801,  // mov w0,7; add w1,w0,2
      0xf9000141,  // str x1,[x10]
      0x528000e2,
      0x11000443,  // mov w2,7; add w3,w2,1 (t0 was clobbered)
      0xf9400540,  // ldr x0,[x10,8] (w0 is no longer known)
      0x11000401,
      0x11000822,  // add w1,w0,1; add w2,w1,2
      0xca020020,  // eor x0,x1,x2 (Lite GPR write)
      0x11001003,
      0x11001464,  // add w3,w0,4; add w4,w3,5
      0x6e221c20,  // eor v0.16b,v1.16b,v2.16b
      0x528000e5,
      0x110008a6,  // mov w5,7; add w6,w5,2
      0xd503201f,  // nop (conservative boundary)
      0x110004c7,
      0x510004e7,  // add w7,w6,1; sub w7,w7,1
  };
  std::array<uint64_t, 2> memory;
  for (size_t length = 1; length <= sequence.size(); ++length) {
    std::vector<uint32_t> guest(sequence.begin(), sequence.begin() + length);
    ThreadState original{};
    original.cpu.x[10] = ToGuestAddr(memory.data());
    original.cpu.v[1] = (__uint128_t{0x123456789abcdef0} << 64) | 0x99aabbccddeeff00;
    original.cpu.v[2] = (__uint128_t{0xabcdef0123456789} << 64) | 0x0123456789abcdef;
    ThreadState expected{};
    expected.cpu = original.cpu;
    expected.cpu.insn_addr = ToGuestAddr(guest.data());
    memory = {0, 0xffff'ffff'1234'5678};
    for (size_t i = 0; i < length; ++i) InterpretInsn(&expected);
    auto expected_memory = memory;
    for (bool mapping : {false, true})
      for (bool ir : {false, true}) {
        memory = {0, 0xffff'ffff'1234'5678};
        ThreadState state{};
        state.cpu = original.cpu;
        TranslationMetrics metrics;
        RunRegion(guest, &state, ir, mapping, &metrics);
        CompareState(state.cpu, expected.cpu);
        EXPECT_EQ(memory, expected_memory);
        if (length == sequence.size() && ir) {
          EXPECT_EQ(metrics.ir_spans, 5u);
          EXPECT_EQ(metrics.ir_instructions, 13u);
          EXPECT_EQ(metrics.direct_analysis_instructions, mapping ? 13u : 0u);
        }
      }
  }
}

TEST(IntegerIRTest, BackedgeIntoIntegerSpanSplitsFactsAndScratchKnowledge) {
  const std::array<std::vector<uint32_t>, 5> cases = {{
      // Enter a span after its initial constants: w1 must accumulate.
      {0x52800080, 0x52800001, 0x11000421, 0x528000e2, 0x528000e3, 0x71000400, 0x54ffff81},
      // Repeated 7 must be materialized after the backedge stub clobbers t0.
      {0x52800080, 0x528000e1, 0x528000e2, 0x11000463, 0x71000400, 0x54ffffa1},
      // CBNZ has a different condition/displacement path from B.cond.
      {0x52800080, 0x52800001, 0x11000421, 0x51000400, 0x35ffffc0},
      // TBZ and an unconditional backward B, independently assembled fixtures.
      {0x52800020, 0x52800001, 0x11000421, 0x11000400, 0x3617ffc0},
      {0x52800080, 0x52800001, 0x11000421, 0x51000400, 0x34000040, 0x17fffffd},
  }};
  for (const auto& guest : cases) {
    ThreadState expected{};
    expected.cpu.insn_addr = ToGuestAddr(guest.data());
    unsigned steps = 0;
    while (expected.cpu.insn_addr != ToGuestAddr(guest.data() + guest.size()) && steps++ < 100) {
      InterpretInsn(&expected);
    }
    ASSERT_LT(steps, 100u);
    for (bool mapping : {false, true}) {
      ThreadState state{};
      TranslationMetrics metrics;
      RunRegion(guest, &state, true, mapping, &metrics);
      CompareState(state.cpu, expected.cpu);
      EXPECT_GT(metrics.ir_instructions, 0u);
    }
  }
}

TEST(IntegerIRTest, MixedBackedgeSignalExitKeepsCommittedState) {
  const std::vector<uint32_t> guest = {
      0x52800080, 0x52800001, 0x11000421, 0x11000822, 0x71000400, 0x54ffffa1};
  for (bool mapping : {false, true}) {
    ThreadState state{};
    state.pending_signals_status.store(kPendingSignalsPresent);
    RunRegion(guest, &state, true, mapping);
    EXPECT_EQ(state.cpu.x[0], 3u);
    EXPECT_EQ(state.cpu.x[1], 1u);
    EXPECT_EQ(state.cpu.x[2], 3u);
    EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + 2));
  }
}

TEST(IntegerIRTest, ForwardExitDoesNotCommitFollowingIntegerSpan) {
  const std::vector<uint32_t> guest = {0x528000e0,
                                       0x11000801,
                                       0xb5000094,  // cbnz x20,end
                                       0x528002a0,
                                       0x11000401,
                                       0x11000422};
  for (bool mapping : {false, true})
    for (uint64_t taken : {0u, 1u}) {
      ThreadState state{};
      state.cpu.x[20] = taken;
      RunRegion(guest, &state, true, mapping);
      EXPECT_EQ(state.cpu.x[0], taken ? 7u : 21u);
      EXPECT_EQ(state.cpu.x[1], taken ? 9u : 22u);
      EXPECT_EQ(state.cpu.x[2], taken ? 0u : 23u);
      EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + guest.size()));
    }
}

TEST(IntegerIRTest, MixedMemoryRetainsRecoveryEntries) {
  const std::vector<uint32_t> guest = {
      0x528000e0, 0x11000801, 0xf9400142, 0x11000443, 0x11000864, 0xf9000544};
  for (bool mapping : {false, true}) {
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = ToGuestAddr(guest.data() + guest.size());
    params.enable_integer_ir = true;
    params.enable_reg_mapping = mapping;
    params.allow_dispatch = false;
    auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params);
    ASSERT_TRUE(ok);
    ScopedExecRegion exec(&code);
    EXPECT_EQ(exec.recovery_map().size(), 2u);
  }
}

TEST(IntegerIRTest, RandomMixedRegionsMatchIndependentArithmeticAndMemoryModel) {
  uint64_t seed = 0x7a503bdfa4982c16;
  std::array<uint64_t, 2> memory;
  for (unsigned round = 0; round < 80; ++round) {
    ThreadState original{};
    for (unsigned r = 0; r < 31; ++r) original.cpu.x[r] = Random(seed);
    original.cpu.x[10] = ToGuestAddr(memory.data());
    original.cpu.sp = Random(seed);
    original.cpu.flags = Random(seed) & 15;
    CPUState expected = original.cpu;
    std::array<uint64_t, 2> initial = {Random(seed), Random(seed)};
    auto expected_memory = initial;
    std::vector<uint32_t> guest;
    for (unsigned i = 0; i < 64; ++i) {
      unsigned rd = Random(seed) & 7, rn = Random(seed) & 7, rm = Random(seed) & 7;
      unsigned imm = Random(seed) & 4095, slot = Random(seed) & 1;
      switch (Random(seed) % 6) {
        case 0:
          guest.push_back(0x52800000 | (imm << 5) | rd);
          expected.x[rd] = imm;
          break;
        case 1:
          guest.push_back(0x11000000 | (imm << 10) | (rn << 5) | rd);
          expected.x[rd] = uint32_t(expected.x[rn] + imm);
          break;
        case 2:
          guest.push_back(0x8b000000 | (rm << 16) | (rn << 5) | rd);
          expected.x[rd] = expected.x[rn] + expected.x[rm];
          break;
        case 3:
          guest.push_back(0xca000000 | (rm << 16) | (rn << 5) | rd);
          expected.x[rd] = expected.x[rn] ^ expected.x[rm];
          break;
        case 4:
          guest.push_back(0xf9400140 | (slot << 10) | rd);
          expected.x[rd] = expected_memory[slot];
          break;
        case 5:
          guest.push_back(0xf9000140 | (slot << 10) | rd);
          expected_memory[slot] = expected.x[rd];
          break;
      }
    }
    expected.insn_addr = ToGuestAddr(guest.data() + guest.size());
    for (bool mapping : {false, true})
      for (bool ir : {false, true}) {
        memory = initial;
        ThreadState state{};
        state.cpu = original.cpu;
        RunRegion(guest, &state, ir, mapping);
        CompareState(state.cpu, expected);
        EXPECT_EQ(memory, expected_memory);
      }
    memory = initial;
    ThreadState interpreter{};
    interpreter.cpu = original.cpu;
    interpreter.cpu.insn_addr = ToGuestAddr(guest.data());
    for (size_t i = 0; i < guest.size(); ++i) InterpretInsn(&interpreter);
    CompareState(interpreter.cpu, expected);
    EXPECT_EQ(memory, expected_memory);
  }
}

TEST(IntegerIRTest, EarlyReturnExcludesUnreachableTrailingInstructions) {
  InitHostEntries();
  const std::vector<uint32_t> guest = {0x528000e0, 0x11000801, 0xd65f03c0, 0x11000442, 0x11000443};
  for (bool mapping : {false, true}) {
    LiteTranslateParams params;
    params.end_pc = ToGuestAddr(guest.data() + guest.size());
    params.allow_dispatch = false;
    params.enable_integer_ir = true;
    params.enable_reg_mapping = mapping;
    MachineCode code;
    TranslationMetrics metrics;
    params.metrics = &metrics;
    auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params);
    ASSERT_TRUE(ok);
    EXPECT_EQ(end, ToGuestAddr(guest.data() + 3));
    EXPECT_EQ(metrics.ir_instructions, 2u);
    ScopedExecRegion exec(&code);
    ThreadState state{};
    state.cpu.x[30] = params.end_pc;
    SetInsnAddr(state.cpu, ToGuestAddr(guest.data()));
    SetResidence(state, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
    EXPECT_EQ(state.cpu.x[0], 7u);
    EXPECT_EQ(state.cpu.x[1], 9u);
    EXPECT_EQ(state.cpu.x[2], 0u);
    EXPECT_EQ(state.cpu.x[3], 0u);
    EXPECT_EQ(state.cpu.insn_addr, params.end_pc);
  }
}

TEST(IntegerIRTest, ReservedMoveRejectsInsteadOfFolding) {
  InitHostEntries();
  std::vector<uint32_t> guest = {0xd2800020, 0x52c00001};  // reserved MOVZ W hw=2
  MachineCode code;
  LiteTranslateParams params;
  params.end_pc = ToGuestAddr(guest.data() + guest.size());
  params.enable_integer_ir = true;
  params.allow_dispatch = false;
  auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params);
  EXPECT_FALSE(ok);
  EXPECT_EQ(end, ToGuestAddr(guest.data() + 1));
}

// A separate arithmetic oracle uses standard rotate/signed shift, not IR helpers.
uint64_t ReferenceShift(uint64_t value, unsigned type, unsigned amount, bool wide) {
  if (!wide) value = uint32_t(value);
  if (type == 0) return wide ? value << amount : uint32_t(value << amount);
  if (type == 1) return value >> amount;
  if (type == 2)
    return wide ? uint64_t(int64_t(value) >> amount) : uint32_t(int32_t(value) >> amount);
  return wide ? std::rotr(value, amount) : std::rotr(uint32_t(value), amount);
}

TEST(IntegerIRTest, ShiftedRegisterWidthsShiftsInversionAndAliases) {
  uint64_t seed = 0x397df03af521b670;
  for (bool wide : {false, true})
    for (bool logical : {false, true})
      for (unsigned opcode = 0; opcode < (logical ? 3u : 2u); ++opcode)
        for (unsigned shift = 0; shift < (logical ? 4u : 3u); ++shift)
          for (unsigned amount = 0; amount < (wide ? 64u : 32u); ++amount)
            for (bool invert : {false, true}) {
              if (invert && !logical) continue;
              const unsigned rn = Random(seed) & 31, rm = Random(seed) & 31;
              const unsigned rd = Random(seed) & 31;
              const uint32_t code =
                  (uint32_t(wide) << 31) |
                  (logical ? 0x0a000000u | (opcode << 29) | (uint32_t(invert) << 21)
                           : 0x0b000000u | (opcode << 30)) |
                  (shift << 22) | (rm << 16) | (amount << 10) | (rn << 5) | rd;
              std::vector<uint32_t> guest = {code};
              ThreadState original{};
              for (unsigned r = 0; r < 31; ++r) original.cpu.x[r] = Random(seed);
              original.cpu.sp = Random(seed);
              original.cpu.flags = Random(seed) & 15;
              CPUState expected = original.cpu;
              uint64_t lhs = rn == 31 ? 0 : original.cpu.x[rn];
              uint64_t rhs = ReferenceShift(rm == 31 ? 0 : original.cpu.x[rm], shift, amount, wide);
              if (invert) rhs = ~rhs;
              uint64_t result = !logical      ? (opcode ? lhs - rhs : lhs + rhs)
                                : opcode == 0 ? lhs & rhs
                                : opcode == 1 ? lhs | rhs
                                              : lhs ^ rhs;
              if (rd != 31) expected.x[rd] = wide ? result : uint32_t(result);
              expected.insn_addr = ToGuestAddr(guest.data() + 1);
              for (bool mapping : {false, true}) {
                ThreadState state{};
                state.cpu = original.cpu;
                RunRegion(guest, &state, true, mapping);
                CompareState(state.cpu, expected);
              }
              ThreadState interpreted{};
              interpreted.cpu = original.cpu;
              interpreted.cpu.insn_addr = ToGuestAddr(guest.data());
              InterpretInsn(&interpreted);
              CompareState(interpreted.cpu, expected);
            }
}

TEST(IntegerIRTest, ConstantRegisterChainsMatchIndependentModelAtEveryCommit) {
  uint64_t seed = 0x1a275bc382993afe;
  for (unsigned round = 0; round < 80; ++round) {
    std::vector<uint32_t> guest;
    ThreadState initial{};
    for (unsigned r = 0; r < 31; ++r) initial.cpu.x[r] = Random(seed);
    initial.cpu.sp = Random(seed);
    CPUState expected = initial.cpu;
    for (unsigned i = 0; i < 32; ++i) {
      const bool wide = Random(seed) & 1;
      const unsigned width = wide ? 64 : 32;
      const unsigned rd = Random(seed) % 4;
      const unsigned rn = (Random(seed) & 7) == 0 ? 31 : Random(seed) % 4;
      const unsigned rm = (Random(seed) & 7) == 0 ? 31 : Random(seed) % 4;
      uint64_t lhs = rn == 31 ? 0 : expected.x[rn];
      uint64_t rhs = rm == 31 ? 0 : expected.x[rm];
      uint64_t result;
      uint32_t code;
      switch (Random(seed) % 4) {
        case 0: {
          unsigned imm = Random(seed) & 65535;
          code = 0x52800000 | (uint32_t(wide) << 31) | (imm << 5) | rd;
          result = imm;
          break;
        }
        case 1: {
          unsigned kind = Random(seed) % 3, amount = Random(seed) % width;
          unsigned opc = kind == 2 ? 0 : 2;
          unsigned immr = kind == 0 ? (width - amount) % width : amount;
          unsigned imms = kind == 0 ? width - 1 - amount : width - 1;
          code = 0x13000000 | (uint32_t(wide) << 31) | (opc << 29) | (uint32_t(wide) << 22) |
                 (immr << 16) | (imms << 10) | (rn << 5) | rd;
          result = ReferenceShift(lhs, kind, amount, wide);
          break;
        }
        default: {
          bool logical = Random(seed) & 1, invert = logical && (Random(seed) & 1);
          unsigned opcode = Random(seed) % (logical ? 3 : 2);
          unsigned shift = Random(seed) % (logical ? 4 : 3), amount = Random(seed) % width;
          code = (uint32_t(wide) << 31) |
                 (logical ? 0x0a000000u | (opcode << 29) | (uint32_t(invert) << 21)
                          : 0x0b000000u | (opcode << 30)) |
                 (shift << 22) | (rm << 16) | (amount << 10) | (rn << 5) | rd;
          rhs = ReferenceShift(rhs, shift, amount, wide);
          if (invert) rhs = ~rhs;
          result = !logical      ? (opcode ? lhs - rhs : lhs + rhs)
                   : opcode == 0 ? lhs & rhs
                   : opcode == 1 ? lhs | rhs
                                 : lhs ^ rhs;
          break;
        }
      }
      expected.x[rd] = wide ? result : uint32_t(result);
      guest.push_back(code);
      expected.insn_addr = ToGuestAddr(guest.data() + guest.size());
      for (bool mapping : {false, true}) {
        ThreadState state{};
        state.cpu = initial.cpu;
        RunRegion(guest, &state, true, mapping);
        CompareState(state.cpu, expected);
      }
    }
  }
}

TEST(IntegerIRTest, DecodedLegacyEffectsMatchEmittingAnalysisWithFlagsAndBfm) {
  // Independently assembled below; flags and general BFM remain outside IR.
  const std::vector<uint32_t> guest = {
      0xf100041f,  // cmp x0,#1
      0x31000fe1,  // adds w1,wsp,#3
      0x6b827c22,  // subs w2,w1,w2,asr #31
      0xeae30c44,  // bics x4,x2,x3,ror #3
      0xb37c0c85,  // bfi x5,x4,#4,#4
      0x33105fe6,  // bfxil w6,wzr,#16,#8
      0x910010ff,  // add sp,x7,#4
      0xf10013ff,  // cmp sp,#4
  };
  ThreadState original{};
  for (unsigned r = 0; r < 31; ++r) original.cpu.x[r] = 0xa876543210fedcbaULL + r;
  original.cpu.sp = 0x123456789;
  ThreadState expected{};
  expected.cpu = original.cpu;
  expected.cpu.insn_addr = ToGuestAddr(guest.data());
  for (size_t i = 0; i < guest.size(); ++i) InterpretInsn(&expected);
  for (bool ir : {false, true}) {
    ThreadState state{};
    state.cpu = original.cpu;
    TranslationMetrics metrics;
    RunRegion(guest, &state, ir, true, &metrics);
    CompareState(state.cpu, expected.cpu);
    EXPECT_GT(metrics.decoded_analysis_instructions, 0u);
  }
}

TEST(IntegerIRTest, ReservedRegisterAndBitfieldEncodingsReject) {
  for (uint32_t code : {0x0bc00000u,
                        0x0b008000u,
                        0x0a008000u,
                        0x13400000u,
                        0x93000000u,
                        0x13200000u,
                        0x13008000u,
                        0x73000000u}) {
    EXPECT_FALSE(arm64::DecodeIntegerIR(code, 0));
    std::vector<uint32_t> guest = {code};
    for (bool ir : {false, true}) {
      MachineCode generated;
      LiteTranslateParams params;
      params.end_pc = ToGuestAddr(guest.data() + 1);
      params.enable_integer_ir = ir;
      params.enable_simd_ir = false;  // Preserve the historical integer-only reference.
      auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(guest.data()), &generated, params);
      EXPECT_FALSE(ok) << std::hex << code;
      EXPECT_EQ(end, ToGuestAddr(guest.data()));
    }
  }
}

TEST(IntegerIRTest, RegisterAndShiftBackedgeDoesNotReuseEntryConstants) {
  // NDK-assembled ADD/EOR/LSL loop. The target splits the initial constants.
  const std::vector<uint32_t> guest = {
      0xd2800000, 0xd2800041, 0x8b010000, 0xca010002, 0xd37ff842, 0xf1000463, 0x54ffff81};
  for (bool mapping : {false, true})
    for (bool pending : {false, true}) {
      ThreadState state{};
      state.cpu.x[3] = 4;
      if (pending) state.pending_signals_status.store(kPendingSignalsPresent);
      RunRegion(guest, &state, true, mapping);
      EXPECT_EQ(state.cpu.x[0], pending ? 2u : 8u);
      EXPECT_EQ(state.cpu.x[1], 2u);
      EXPECT_EQ(state.cpu.x[2], pending ? 0u : 20u);
      EXPECT_EQ(state.cpu.x[3], pending ? 3u : 0u);
      EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + (pending ? 2 : 7)));
    }
}

TEST(IntegerIRTest, LiveRegisterOnlyRegionUsesDirectAnalysisWithoutIrPlan) {
  std::vector<uint32_t> guest(64, 0x8b020020);  // add x0,x1,x2
  ThreadState state{};
  state.cpu.x[1] = 7;
  state.cpu.x[2] = 11;
  TranslationMetrics metrics;
  RunRegion(guest, &state, true, true, &metrics);
  EXPECT_EQ(state.cpu.x[0], 18u);
  EXPECT_EQ(metrics.ir_regions, 0u);
  EXPECT_EQ(metrics.decoded_analysis_instructions, 64u);
}

TEST(IntegerIRTest, FoldedSetupRetainsLoopSourcesAndSignalState) {
  // NDK-assembled FNV-1a byte loop. Folding MOVK after MOV X8,XZR removes
  // one setup read of W0; its one static loop read is still a repeated use.
  const std::vector<uint32_t> guest = {0x5293b8a0,
                                       0x5280326a,
                                       0xaa1f03e8,
                                       0x72b02380,
                                       0xd503201f,
                                       0xd503201f,
                                       0x72a0200a,
                                       0x3868692b,
                                       0x91000508,
                                       0xf100411f,
                                       0x4a0b000b,
                                       0x1b0a7d60,
                                       0x54ffff61,
                                       0xd503201f};
  std::array<uint8_t, 16> bytes{};
  uint64_t seed = 0xf17a;
  for (unsigned sample = 0; sample < 20; ++sample) {
    for (auto& byte : bytes) byte = Random(seed);
    for (bool ir : {false, true})
      for (bool mapping : {false, true})
        for (bool pending : {false, true}) {
          ThreadState state{};
          state.cpu.x[9] = ToGuestAddr(bytes.data());
          if (pending) state.pending_signals_status.store(kPendingSignalsPresent);
          RunRegion(guest, &state, ir, mapping);
          uint32_t expected = 2166136261u;
          uint32_t mixed = 0;
          size_t count = pending ? 1 : bytes.size();
          for (size_t i = 0; i < count; ++i) {
            mixed = expected ^ bytes[i];
            expected = mixed * 16777619u;
          }
          EXPECT_EQ(state.cpu.x[0], expected);
          EXPECT_EQ(state.cpu.x[8], count);
          EXPECT_EQ(state.cpu.x[9], ToGuestAddr(bytes.data()));
          EXPECT_EQ(state.cpu.x[10], 16777619u);
          EXPECT_EQ(state.cpu.x[11], mixed);
          EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + (pending ? 7 : 14)));
        }
  }
}
}  // namespace
}  // namespace berberis
