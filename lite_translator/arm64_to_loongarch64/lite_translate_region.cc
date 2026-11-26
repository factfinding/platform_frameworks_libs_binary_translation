/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/decoder/arm64/math_fp.h"
#include "berberis/lite_translator/arm64_extended_value_ir.h"
#include "berberis/lite_translator/arm64_integer_ir.h"
#include "berberis/lite_translator/arm64_value_ir.h"
#include "berberis/lite_translator/precise_fp_lane.h"
#include "berberis/lite_translator/unified_native.h"

#include <asm/hwcap.h>
#include <sys/auxv.h>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "berberis/assembler/loongarch64.h"
#include "berberis/base/checks.h"
#include "berberis/base/config.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {

using Assembler = loongarch64::Assembler;
using Register = loongarch64::Register;
using SimdRegister = loongarch64::SimdRegister;
using CachedXRegisterMap = std::array<int8_t, 32>;
using CachedVRegisterMap = std::array<int8_t, 32>;

uint32_t ReadInstruction(const LiteTranslateParams& params, GuestAddr pc) {
  if (!params.source) return *ToHostAddr<const uint32_t>(pc);
  const auto insn = params.source->ReadInstruction(pc);
  CHECK(insn.has_value());
  return *insn;
}

// SQSHL/UQSHL immediate. Scalar SIMD fixes bit 30 to one; ignoring both
// bits 28 and 30 also matches scalar FMADD/FNMADD with Ra=29. Classify the
// complete legal shape before claiming the instruction in either lowering or
// register-cache analysis (scalar FMA does not use write-through StoreV).
bool IsSaturatingLeftImmediate(uint32_t code) {
  const unsigned immh = (code >> 19) & 15;
  if (!immh) return false;
  const bool vector = (code & 0x9f80'fc00u) == 0x0f00'7400u;
  const bool scalar = (code & 0xdf80'fc00u) == 0x5f00'7400u;
  return scalar || (vector && ((code & (1u << 30)) || !(immh & 8)));
}

// ARMv8 crypto encodings, independently assembled with LLVM and GNU as.
// 0..3: AESE/AESD/AESMC/AESIMC; 4..10: SHA three-register;
// 11..13: SHA1H/SHA1SU1/SHA256SU0. Reserved shapes never enter the JIT.
int DecodeCrypto(uint32_t code) {
  if ((code & 0xffff'cc00u) == 0x4e28'4800u) return (code >> 12) & 3;
  if ((code & 0xffe0'8c00u) == 0x5e00'0000u && ((code >> 12) & 7) < 7)
    return 4 + ((code >> 12) & 7);
  if ((code & 0xffff'cc00u) == 0x5e28'0800u && ((code >> 12) & 3) < 3)
    return 11 + ((code >> 12) & 3);
  return -1;
}

// Integer SIMD families selected by the interpreter-heavy profile. All
// accepted forms normalize the complete destination before updating its cache.
int DecodeIntegerVector(uint32_t code) {
  const unsigned size = (code >> 22) & 3;
  const bool q = code & (1u << 30);
  const uint32_t three = code & 0xbf20'fc00u;
  if (three == 0x0e20'8400u || three == 0x2e20'8400u || three == 0x0e20'9c00u) {
    if (size == 3 && (!q || three == 0x0e20'9c00u)) return -1;
    return three == 0x0e20'9c00u ? 2 : (code >> 29) & 1;
  }
  const uint32_t shift = code & 0xbf80'fc00u;
  if (shift == 0x0f00'5400u || shift == 0x2f00'0400u || shift == 0x0f00'0400u) {
    const unsigned immh = (code >> 19) & 15;
    if (immh == 0 || ((immh & 8) && !q)) return -1;
    return shift == 0x0f00'5400u ? 3 : shift == 0x2f00'0400u ? 4 : 5;
  }
  if ((code & 0xbfff'fc00u) == 0x2e20'5800u) return 6;  // NOT
  if ((code & 0xbfff'fc00u) == 0x2e60'5800u) return 7;  // RBIT .8B/.16B
  const uint32_t count = code & 0xbf3f'fc00u;
  if (size != 3 && (count == 0x2e20'4800u || count == 0x0e20'4800u))
    return count == 0x2e20'4800u ? 8 : 9;
  const uint32_t logical = code & 0xbfe0'fc00u;
  if (logical == 0x0ee0'1c00u) return 10;  // ORN
  if (logical == 0x2ea0'1c00u) return 11;  // BIT
  if (logical == 0x2ee0'1c00u) return 12;  // BIF
  return -1;
}

// Shared by register-cache analysis and lowering. Reject reserved scalar and
// Q=0/64-bit-lane shift encodings before treating their fields as registers.
int DecodeSimdTail(uint32_t code) {
  const uint32_t shift = code & 0x8f80'fc00u;
  if (shift == 0x0f00'1400u ||
      ((shift == 0x0f00'5400u || shift == 0x0f00'4400u) && (code & (1u << 29)))) {
    const unsigned immh = (code >> 19) & 15;
    const bool q = code & (1u << 30), scalar = code & (1u << 28);
    if (!immh || (scalar ? (!q || !(immh & 8)) : (!q && (immh & 8)))) return -1;
    if (shift == 0x0f00'4400u) return 5;                  // SRI
    return shift == 0x0f00'5400u ? 2 : (code >> 29) & 1;  // SSRA/USRA/SLI
  }
  if ((code & 0x9fe0'fc00u) == 0x0e80'9400u || (code & 0x9fc0'f400u) == 0x0f80'e000u)
    return 3;                                           // SDOT/UDOT
  if ((code & 0xbfff'fc00u) == 0x0e20'1800u) return 4;  // REV16 .8B/.16B
  return -1;
}

// Extra integer SIMD families observed in Geekbench. Shared decoding keeps
// source selection and write-through destination caching in sync with lowering.
// 0 scalar ADD D; 1 SADDLP; 2 SADDLV; 3 SRSHL; 4 UABDL/2; 5 SABA.
int DecodeSimdIntegerExtra(uint32_t code) {
  const unsigned size = (code >> 22) & 3;
  const bool q = code & (1u << 30), scalar = code & (1u << 28);
  if ((code & 0xffe0'fc00u) == 0x5ee0'8400u) return 0;
  const uint32_t two = code & 0xbf3f'fc00u;
  if (two == 0x0e20'2800u && size < 3) return 1;
  if (two == 0x0e30'3800u && size < 3 && (size != 2 || q)) return 2;
  if ((code & 0xaf20'fc00u) == 0x0e20'5400u && (scalar ? (q && size == 3) : (size != 3 || q)))
    return 3;
  const uint32_t three = code & 0xbf20'fc00u;
  if (three == 0x2e20'7000u && size < 3) return 4;
  if (three == 0x0e20'7c00u && size < 3) return 5;
  return -1;
}

// Remaining Geekbench integer families. Keep cache selection and lowering
// on identical legal encodings, including scalar saturation's active lane.
int DecodeGeekbenchInteger(uint32_t code) {
  const unsigned size = (code >> 22) & 3;
  const bool q = code & (1u << 30), scalar = code & (1u << 28);
  const uint32_t three = code & 0xbf20fc00u;
  if (size < 3) {
    if (three == 0x0e207400u) return 0;                 // SABD
    if ((code & 0xbf3ffc00u) == 0x0e206800u) return 1;  // SADALP
    if (three == 0x0e200400u) return 2;                 // SHADD
    if (three == 0x0e202400u) return 3;                 // SHSUB
    if (three == 0x2e202400u) return 4;                 // UHSUB
    if (three == 0x0e201400u) return 5;                 // SRHADD
    if (three == 0x2e205000u) return 6;                 // UABAL/2
    if ((code & 0xff3ffc00u) == 0x5e214800u) return 9;  // scalar SQXTN
  }
  const uint32_t two = code & 0x9f3ffc00u;
  if ((two == 0x0e207800u || two == 0x1e207800u) && (scalar ? q : (size != 3 || q)))
    return (code & (1u << 29)) ? 8 : 7;  // SQNEG / SQABS
  return -1;
}

constexpr uint8_t AesMultiply(uint8_t a, uint8_t b) {
  uint8_t result = 0;
  for (unsigned i = 0; i < 8; ++i) {
    if (b & 1) result ^= a;
    a = static_cast<uint8_t>((a << 1) ^ ((a & 0x80) ? 0x1b : 0));
    b >>= 1;
  }
  return result;
}

// Build FIPS-197's substitution tables at compile time. The generated code
// scans all 16 rows at fixed addresses and selects bytes with LSX shuffles;
// it introduces no secret-dependent branch or table-load address.
constexpr auto MakeAesTables() {
  std::array<std::array<uint8_t, 256>, 2> tables{};
  for (unsigned i = 0; i < 256; ++i) {
    uint8_t inverse = 1, power = i;
    for (unsigned exponent = 254; exponent; exponent >>= 1) {
      if (exponent & 1) inverse = AesMultiply(inverse, power);
      power = AesMultiply(power, power);
    }
    uint8_t s = inverse ^ 0x63;
    for (unsigned shift = 1; shift <= 4; ++shift)
      s ^= static_cast<uint8_t>((inverse << shift) | (inverse >> (8 - shift)));
    tables[0][i] = s;
    tables[1][s] = i;
  }
  return tables;
}
alignas(16) constexpr auto kAesTables = MakeAesTables();
alignas(16) constexpr uint8_t kAesRows[2][16] = {
    {0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11},
    {0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3}};

struct XRegisterUsage {
  explicit XRegisterUsage(GuestAddr start_pc) : instruction_pc(start_pc) {}

  // Index 31 denotes SP only; XZR/WZR accesses never enter usage accounting.
  std::array<uint16_t, 32> reads{};
  std::array<uint16_t, 32> writes{};
  std::array<GuestAddr, 32> initial_load_pc{};
  std::array<bool, 32> needs_initial_load{};
  std::vector<std::pair<GuestAddr, GuestAddr>> backedges;
  std::vector<std::pair<GuestAddr, GuestAddr>> forward_edges;
  GuestAddr forward_limit = 0;
  // Preserve loop eligibility lost to folding, without promoting unrelated
  // single-use values. Remember the actual source site, not the block entry
  // used to schedule an initial load.
  std::array<GuestAddr, 32> first_read_pc{};
  GuestAddr instruction_pc;
  uint32_t loop_cache_candidates = 0;
  uint32_t loop_sources = 0;
  // Optional ordered effect trace for replay after folding mixed IR spans.
  // Bits 0..4 identify the register; bit 5 identifies a write. SP is slot 31.
  std::vector<uint8_t>* access_trace = nullptr;

  void RecordRead(uint32_t reg, GuestAddr pc) {
    if (access_trace) access_trace->push_back(reg);
    if (reads[reg] == 0) first_read_pc[reg] = instruction_pc;
    if (reads[reg] == 0 && writes[reg] == 0) {
      initial_load_pc[reg] = pc;
      needs_initial_load[reg] = true;
    }
    ++reads[reg];
  }
  void RecordWrite(uint32_t reg) {
    if (access_trace) access_trace->push_back(reg | 32);
    ++writes[reg];
  }

  void HoistLoopInitialLoads() {
    // A source read once in the static body is still repeated by a backedge.
    // Keep it eligible after folding removes a read in the initialization.
    for (auto [source, target] : backedges) {
      for (uint32_t reg = 0; reg < reads.size(); ++reg) {
        if (((loop_cache_candidates >> reg) & 1) && reads[reg] == 1 &&
            first_read_pc[reg] >= target && first_read_pc[reg] <= source) {
          loop_sources |= uint32_t{1} << reg;
        }
      }
    }
    // A backward edge can cross several straight-line blocks. Move their
    // initial loads before the loop target so no iteration reloads the cache.
    // Iterate to a fixed point for nested or overlapping loops.
    bool changed;
    do {
      changed = false;
      for (auto [source, target] : backedges) {
        for (uint32_t reg = 0; reg < needs_initial_load.size(); ++reg) {
          if (needs_initial_load[reg] && initial_load_pc[reg] > target &&
              initial_load_pc[reg] <= source) {
            initial_load_pc[reg] = target;
            changed = true;
          }
        }
      }
    } while (changed);
  }
};

void RecordIntegerIRUsage(XRegisterUsage& usage,
                          const arm64::IntegerIRInsn& insn,
                          GuestAddr block_start_pc) {
  switch (insn.op) {
    case arm64::IntegerIROp::kFp:
      if (insn.fp.reads_gpr && insn.fp.src != 31) usage.RecordRead(insn.fp.src, block_start_pc);
      if (insn.fp.writes_gpr && insn.fp.dst != 31) usage.RecordWrite(insn.fp.dst);
      return;
    case arm64::IntegerIROp::kSimd:
      return;  // Pure vector operations have no GPR effects.
    case arm64::IntegerIROp::kMemory: {
      const auto& mem = insn.memory;
      if (!mem.absolute) {
        usage.RecordRead(mem.base, block_start_pc);
        if (mem.register_offset && mem.index != 31) usage.RecordRead(mem.index, block_start_pc);
      }
      if (mem.reg != 31) {
        if (mem.opc)
          usage.RecordWrite(mem.reg);
        else if (!mem.store_value)
          usage.RecordRead(mem.reg, block_start_pc);
      }
      return;
    }
    case arm64::IntegerIROp::kRegister:
    case arm64::IntegerIROp::kMultiply:
    case arm64::IntegerIROp::kBitfield:
      if (insn.src != 31) usage.RecordRead(insn.src, block_start_pc);
      if (arm64::HasSecondIntegerValue(insn) && insn.src2 != 31)
        usage.RecordRead(insn.src2, block_start_pc);
      if (arm64::HasThirdIntegerValue(insn) && insn.src3 != 31)
        usage.RecordRead(insn.src3, block_start_pc);
      break;
    case arm64::IntegerIROp::kShiftImmediate:
    case arm64::IntegerIROp::kInsert16:
      if (insn.src != 31) usage.RecordRead(insn.src, block_start_pc);
      break;
    case arm64::IntegerIROp::kAddImmediate:
      usage.RecordRead(insn.src, block_start_pc);  // Register 31 is SP here.
      break;
    case arm64::IntegerIROp::kConstant:
      break;
    case arm64::IntegerIROp::kLite:
      LOG_ALWAYS_FATAL("Lite instruction has no integer IR usage description");
  }
  if (insn.dst != 31 || insn.dst_is_sp) usage.RecordWrite(insn.dst);
}

// Exact ordered GPR effects for audited non-memory, non-control instructions.
// This also covers flag-setting forms and BFM that are not optimizer IR nodes.
// Keep the emitting analyzer available as an independent effects implementation.
bool RecordDecodedIntegerUsage(XRegisterUsage& usage, uint32_t code, GuestAddr block) {
  if (!arm64::IsIntegerDataProcessingCandidate(code)) return false;
  auto read = [&](uint8_t reg) {
    if (reg != 31) usage.RecordRead(reg, block);
  };
  auto write = [&](uint8_t reg) {
    if (reg != 31) usage.RecordWrite(reg);
  };
  if (auto move = arm64::DecodeMoveWide(code)) {
    if (move->opcode == 3) read(move->dst);
    write(move->dst);
    return true;
  }
  if (auto add = arm64::DecodeAddSubImmediate(code)) {
    usage.RecordRead(add->src, block);  // SP, not ZR.
    if (!add->set_flags || add->dst != 31) usage.RecordWrite(add->dst);
    return true;
  }
  for (bool logical : {false, true}) {
    if (auto reg = arm64::DecodeShiftedRegister(code, logical)) {
      read(reg->src1);
      read(reg->src2);
      write(reg->dst);
      return true;
    }
  }
  if (auto bitfield = arm64::DecodeBitfield(code)) {
    if (bitfield->opcode == 1) read(bitfield->dst);
    read(bitfield->src);
    write(bitfield->dst);
    return true;
  }
  return false;
}

// A cheap shared-decoder preflight avoids allocating per-instruction metadata
// for unprofitable regions and isolated immediates. Repeated cached writes can
// also justify an all-X span once deferred writeback is enabled.
// This is only an over-approximation: real branch entries can split a span later.
// Only full-Q, non-writeback accesses with audited recovery and scratch use.
// These lowerings do not touch the a3-a6 FP environment registers.
bool IsFpVectorMemoryBridge(uint32_t w) {
  if ((w & 0xff800000u) == 0x3d800000u) return true;  // LDR/STR Q, unsigned offset.
  if ((w & 0xffa00c00u) == 0x3c800000u) return true;  // LDUR/STUR Q.
  if ((w & 0xff800000u) == 0xad000000u) {             // LDP/STP Q, offset.
    return !(w & (1u << 22)) || (w & 31) != ((w >> 10) & 31);
  }
  return false;
}

bool HasProfitableIntegerSpan(const LiteTranslateParams& params,
                              GuestAddr start,
                              GuestAddr end,
                              bool memory_ir,
                              bool simd_ir,
                              bool fp_ir,
                              bool deferred,
                              bool fp_spans,
                              bool value_ir,
                              bool extended_values,
                              bool expanded_values) {
  // A vector-memory bridge is not integer IR, but can connect useful FP spans.
  if (fp_ir && deferred && fp_spans) {
    unsigned count = 0, width = 0;
    for (GuestAddr pc = start; pc < end; pc += 4) {
      const uint32_t w = ReadInstruction(params, pc);
      const auto fp = arm64::DecodeFpSpan(w);
      if (fp.op != arm64::MathFpOp::kNone) {
        if (width != fp.width) count = 0;
        width = fp.width;
        if (++count >= 2) return true;
      } else if (!params.enable_fp_bridges || !params.enable_recovery_snapshots ||
                 !IsFpVectorMemoryBridge(w)) {
        count = width = 0;
      }
    }
  }
  unsigned length = 0;
  bool profitable = false;
  bool has_constant = false;
  bool has_vector_constant = false;
  bool extended_fp = false;
  uint32_t written_x = 0, written_v = 0;
  uint32_t value_written = 0, value_consumed = 0, cross_fp_x = 0;
  for (GuestAddr pc = start; pc < end; pc += 4) {
    auto insn = arm64::DecodeIntegerIR(
        ReadInstruction(params, pc), pc, memory_ir, simd_ir, fp_ir, expanded_values);
    if (!insn) {
      if (extended_values && length >= 2 && (value_written || extended_fp) &&
          arm64::DecodeValueControl({.pc = pc,
                                     .op = arm64::IntegerIROp::kLite,
                                     .original_code = ReadInstruction(params, pc)}) !=
              arm64::ValueControl::kNone)
        return true;
      length = 0;
      profitable = false;
      has_constant = false;
      has_vector_constant = false;
      extended_fp = false;
      written_x = written_v = 0;
      value_written = value_consumed = cross_fp_x = 0;
      continue;
    }
    ++length;
    using arm64::IntegerIROp;
    if (value_ir && arm64::IsValueIRInstruction(*insn)) {
      auto read = [&](unsigned reg, bool sp) {
        if (reg != 31 || sp) {
          value_consumed |= value_written & (uint32_t{1} << reg);
          profitable |= extended_values && (cross_fp_x & (uint32_t{1} << reg));
        }
      };
      if (insn->op != IntegerIROp::kConstant)
        read(insn->src, insn->op == IntegerIROp::kAddImmediate);
      if (arm64::HasSecondIntegerValue(*insn)) read(insn->src2, false);
      if (arm64::HasThirdIntegerValue(*insn)) read(insn->src3, false);
      if (insn->dst != 31 || insn->dst_is_sp) {
        value_written |= uint32_t{1} << insn->dst;
        cross_fp_x &= ~(uint32_t{1} << insn->dst);
      }
      // Seven fixed architectural cache slots cannot cover nine distinct
      // produced-and-consumed registers. Admit these live chains for the
      // value allocator's exact cache-aware profitability check as well.
      profitable |= __builtin_popcount(value_consumed) >= 9;
    } else {
      if (insn->op == IntegerIROp::kFp &&
          arm64::DecodeValueFp(insn->original_code).op != arm64::MathFpOp::kNone)
        cross_fp_x |= value_written;
      else
        cross_fp_x = 0;
      value_written = value_consumed = 0;
    }
    if (insn->op == IntegerIROp::kFp) {
      // Audited FP-only regions can share their environment and cached writes.
      // Other FP nodes only preserve unaffected integer/vector facts.
      const auto fp = arm64::DecodeValueFp(insn->original_code);
      extended_fp |= fp.op != arm64::MathFpOp::kNone;
      const auto next_fp = pc + 4 < end ? arm64::DecodeValueFp(ReadInstruction(params, pc + 4))
                                        : arm64::MathFpInsn{};
      profitable |= has_constant || has_vector_constant ||
                    (fp_spans && fp.op != arm64::MathFpOp::kNone &&
                     next_fp.op != arm64::MathFpOp::kNone && fp.width == next_fp.width);
      written_x = written_v = 0;
    } else if (insn->op == IntegerIROp::kSimd) {
      const auto& v = insn->simd;
      const bool constant = v.op == arm64::SimdIROp::kConstant;
      profitable |=
          constant || has_vector_constant || (v.op != arm64::SimdIROp::kNot && v.src == v.src2);
      has_vector_constant |= constant;
    } else if (insn->op == IntegerIROp::kMemory) {
      profitable = true;
    } else if (insn->op == IntegerIROp::kRegister) {
      // An unchanged register node uses exactly the Lite emitter. Without a
      // constant or input-independent identity it needs only direct analysis,
      // not an optimization plan and a second effects discovery pass.
      const bool identity = insn->src == insn->src2 && insn->shift == 0 &&
                            ((!insn->logical && insn->opcode == 1) ||
                             (insn->logical && (insn->opcode == 2 || insn->invert)));
      const bool zero = insn->src == 31 && insn->src2 == 31;
      const bool absorbing =
          insn->logical &&
          ((insn->opcode == 0 && (insn->src == 31 || (insn->src2 == 31 && !insn->invert))) ||
           (insn->opcode == 1 && insn->src2 == 31 && insn->invert));
      profitable |= has_constant || identity || zero || absorbing;
    } else if (insn->op == IntegerIROp::kShiftImmediate) {
      profitable |= has_constant || insn->src == 31;
    } else {
      profitable |= !insn->is_64bit || insn->op == IntegerIROp::kInsert16;
      has_constant |= insn->op == IntegerIROp::kConstant && insn->dst != 31;
    }
    if (deferred && insn->op != IntegerIROp::kFp && insn->op != IntegerIROp::kMemory) {
      if (insn->op == IntegerIROp::kSimd) {
        const uint32_t bit = uint32_t{1} << insn->simd.dst;
        profitable |= (written_v & bit) != 0;
        written_v |= bit;
      } else if (insn->dst != 31 || insn->dst_is_sp) {
        const uint32_t bit = uint32_t{1} << insn->dst;
        profitable |= (written_x & bit) != 0;
        written_x |= bit;
      }
    }
    if (profitable && (length >= 2 || end - start == 4)) return true;
  }
  return false;
}

constexpr int32_t kSpOffset = offsetof(ThreadState, cpu) + offsetof(CPUState, sp);
constexpr int32_t kFlagsOffset = offsetof(ThreadState, cpu) + offsetof(CPUState, flags);
constexpr int32_t kTlsOffset = offsetof(ThreadState, tls);
// Logical-immediate operations are enabled independently.  Validate each
// opcode in production workloads before adding it to this mask.
constexpr uint32_t kLogicalImmediateOpcMask =
    (1u << 0) | (1u << 1) | (1u << 2) | (1u << 3);  // AND, ORR, EOR, ANDS

constexpr int64_t SignExtend(uint64_t value, uint32_t width) {
  uint64_t sign = uint64_t{1} << (width - 1);
  uint64_t mask = (uint64_t{1} << width) - 1;
  return static_cast<int64_t>((value & mask) ^ sign) - static_cast<int64_t>(sign);
}

CachedXRegisterMap SelectCachedXRegisters(const XRegisterUsage& usage) {
  CachedXRegisterMap result{};
  result.fill(-1);
  std::array<bool, 32> selected{};
  for (int8_t slot = 0; slot < 7; ++slot) {
    uint32_t best_reg = usage.reads.size();
    uint32_t best_score = 0;
    for (uint32_t reg = 0; reg < usage.reads.size(); ++reg) {
      // A cached read replaces a ThreadState load.  A cached write remains
      // write-through and may need an additional register move, so use writes
      // only as a tie-break penalty and never cache destination-only values.
      uint32_t reads = usage.reads[reg] + ((usage.loop_sources >> reg) & 1);
      uint32_t score = 2 * reads - std::min<uint32_t>(reads, usage.writes[reg]);
      if (!selected[reg] && reads >= 2 && score > best_score) {
        best_reg = reg;
        best_score = score;
      }
    }
    if (best_reg == usage.reads.size()) {
      break;
    }
    result[best_reg] = slot;
    selected[best_reg] = true;
  }
  return result;
}

CachedVRegisterMap SelectCachedVRegisters(const LiteTranslateParams& params,
                                          GuestAddr start_pc,
                                          GuestAddr end_pc,
                                          const std::vector<bool>& fp_spans) {
  std::array<uint16_t, 32> reads{};
  std::array<bool, 32> unsafe_write{};
  auto mark_written = [&unsafe_write](uint32_t reg, bool cache_coherent = false) {
    if (!cache_coherent) {
      unsafe_write[reg & 31] = true;
    }
  };
  auto mark_read = [&reads](uint32_t reg) { ++reads[reg & 31]; };

  for (GuestAddr pc = start_pc; pc < end_pc; pc += sizeof(uint32_t)) {
    uint32_t insn = ReadInstruction(params, pc);

    if (IsFpVectorMemoryBridge(insn)) {
      const bool pair = (insn & 0xff800000u) == 0xad000000u;
      const bool load = insn & (1u << 22);
      if (load) {
        mark_written(insn, true);
        if (pair) mark_written(insn >> 10, true);
      } else {
        mark_read(insn);
        if (pair) mark_read(insn >> 10);
      }
      continue;
    }

    if ((insn & 0x3f00'0000u) == 0x1c00'0000u) {  // SIMD LDR literal.
      mark_written(insn);
      continue;
    }

    // Skip these extra decoders for integer, branch and memory instructions.
    if ((insn & 0x0e00'0000u) == 0x0e00'0000u) {
      if (int op = DecodeCrypto(insn); op >= 0) {
        mark_written(insn, true);
        mark_read(insn >> 5);
        if (op != 2 && op != 3 && op != 11) mark_read(insn);
        if (op >= 4 && op <= 10) mark_read(insn >> 16);
        continue;
      }

      if (int op = DecodeSimdTail(insn); op >= 0) {
        mark_written(insn, true);
        mark_read(insn >> 5);
        if (op != 4) mark_read(insn);  // Accumulator / preserved destination bits.
        if (op == 3) mark_read(insn >> 16);
        continue;
      }

      if (int op = DecodeSimdIntegerExtra(insn); op >= 0) {
        mark_written(insn, true);
        mark_read(insn >> 5);
        if (op == 0 || op >= 3) mark_read(insn >> 16);
        if (op == 5) mark_read(insn);
        continue;
      }

      if (int op = DecodeGeekbenchInteger(insn); op >= 0) {
        mark_written(insn, true);
        mark_read(insn >> 5);
        if (op == 0 || (op >= 2 && op <= 6)) mark_read(insn >> 16);
        if (op == 1 || op == 6) mark_read(insn);
        continue;
      }

      if (int op = DecodeIntegerVector(insn); op >= 0) {
        mark_written(insn, true);
        mark_read(insn >> 5);
        if (op < 3 || op >= 10) mark_read(insn >> 16);
        if (op >= 11) mark_read(insn);
        continue;
      }
    }

    if ((insn & 0xaf3ffc00u) == 0x2e203800u || IsSaturatingLeftImmediate(insn) ||
        (insn & 0xbf20fc00u) == 0x2e205400u || (insn & 0xffe0fc00u) == 0x7ee05400u) {
      mark_written(insn, true);
      mark_read(insn >> 5);
      if ((insn & 0xaf3ffc00u) == 0x2e203800u) mark_read(insn);
      if ((insn & 0xbf20fc00u) == 0x2e205400u || (insn & 0xffe0fc00u) == 0x7ee05400u)
        mark_read(insn >> 16);
      continue;
    }

    // UADDLV commits the complete normalized destination through StoreV.
    if ((insn & 0xbf3f'fc00u) == 0x2e30'3800u) {
      mark_written(insn, true);
      mark_read(insn >> 5);
      continue;
    }

    // These lowerings commit a complete, normalized vector through StoreV,
    // including zeroing the upper half of Q=0 results before updating cache.
    // Shift immediates have only Vn as a source; their immh:immb is not Rm.
    if ((insn & 0xbfe0'fc00u) == 0x0f20'5400u ||
        (insn & 0xbfe0'fc00u) == 0x2f20'0400u) {  // SHL/USHR Vd.2S/4S
      mark_written(insn, true);
      mark_read(insn >> 5);
      continue;
    }
    if ((insn & 0xffe0'fc00u) == 0x4e20'f400u ||
        (insn & 0xbfe0'fc00u) == 0x0ea0'8c00u) {  // FMAX 4S / CMTST 2S/4S
      mark_written(insn, true);
      mark_read(insn >> 5);
      mark_read(insn >> 16);
      continue;
    }

    if ((insn & 0xbfe0'fc00u) == 0x0e60'1c00u ||
        (insn & 0xffe0'fc00u) == 0x2e60'1c00u) {  // BIC 8B/16B / BSL 8B
      mark_written(insn, true);
      if ((insn & (1u << 29)) != 0) mark_read(insn);  // BSL reads its mask.
      mark_read(insn >> 5);
      mark_read(insn >> 16);
      continue;
    }
    if ((insn & 0xbfe0'fc00u) == 0x0e00'3c00u) {  // UMOV W/Xd,Vn.B/H/S/D[lane]
      mark_read(insn >> 5);
      continue;
    }

    // These hot 128-bit floating-point operations commit their destination
    // through StoreV(), which writes ThreadState first and then refreshes a
    // mapped LSX register.  Unlike partial/lane writes they are therefore
    // safe to cache even when Vd is also a destination.
    if ((insn & 0xffe0'fc00u) == 0x4e20'cc00u ||
        (insn & 0xffe0'fc00u) == 0x4ea0'cc00u) {  // FMLA/FMLS Vd.4S
      mark_written(insn, true);
      mark_read(insn);
      mark_read(insn >> 5);
      mark_read(insn >> 16);
      continue;
    }
    if ((insn & (1u << 30)) != 0 &&
        ((insn & 0xbf20'fc00u) == 0x2e20'dc00u || (insn & 0xbf20'fc00u) == 0x2e20'fc00u ||
         (insn & 0xbfa0'fc00u) == 0x0e20'd400u || (insn & 0xbfa0'fc00u) == 0x0ea0'd400u ||
         (insn & 0xbfa0'fc00u) == 0x0ea0'f400u)) {  // FMUL/FDIV/FADD/FSUB/FMIN
      mark_written(insn, true);
      mark_read(insn >> 5);
      mark_read(insn >> 16);
      continue;
    }
    if ((insn & 0xffc0'f400u) == 0x4f80'1000u) {  // FMLA Vd.4S, Vn.4S, Vm.S[i]
      mark_written(insn, true);
      mark_read(insn);
      mark_read(insn >> 5);
      mark_read((((insn >> 20) & 1) << 4) | ((insn >> 16) & 15));
      continue;
    }
    if ((insn & (1u << 30)) != 0 &&
        (insn & 0xbfc0'f400u) == 0x0f80'9000u) {  // FMUL Vd.4S, Vn.4S, Vm.S[i]
      mark_written(insn, true);
      mark_read(insn >> 5);
      mark_read((((insn >> 20) & 1) << 4) | ((insn >> 16) & 15));
      continue;
    }

    // FABS/FNEG Vd.4S, Vn.4S are unary.  Their bits 20:16 are part of the
    // opcode, not Rm; handling them before the conservative SIMD rule avoids
    // loading a phantom v0 into the region cache.
    if ((insn & 0xdfff'fc00u) == 0x4ea0'f800u) {
      mark_written(insn, !fp_spans.empty() && fp_spans[(pc - start_pc) / 4]);
      mark_read(insn >> 5);
      continue;
    }

    if ((insn & 0xfffffc00u) == 0x9eaf0000u) {
      mark_written(insn);
      continue;
    }

    // INS Vd.S[index], Wn uses the general register field in bits 9:5.  It is
    // a partial vector write, but has no vector source to count for caching.
    if ((insn & 0xffe0'fc00u) == 0x4e00'1c00u) {
      mark_written(insn);
      continue;
    }

    // Scalar FMUL by element splits Vm across bit 20 and bits 19:16.  Decode
    // that source explicitly rather than treating the lane bits as a vector
    // register number.
    if ((insn & 0xffc0'f400u) == 0x5f80'9000u || (insn & 0xbfc0'f400u) == 0x0f80'9000u) {
      mark_written(insn);
      mark_read(insn >> 5);
      mark_read((((insn >> 20) & 1) << 4) | ((insn >> 16) & 15));
      continue;
    }

    if ((insn & 0xbfe0'fc00u) == 0x0e00'0400u) {
      mark_written(insn);
      mark_read(insn >> 5);
      continue;
    }

    if ((insn & 0xbf3f'fc00u) == 0x0e21'2800u && ((insn >> 22) & 3) != 3) {
      mark_written(insn, true);  // XTN/XTN2 commit through StoreV.
      mark_read(insn >> 5);
      if (insn & (1u << 30)) mark_read(insn);
      continue;
    }

    // Unary narrowing/widening and scalar vector conversion have only Vn as
    // a vector source.  The general-register SCVTF forms have none.
    if ((insn & 0xffbf'fc00u) == 0x5e21'd800u || (insn & 0xffbf'fc00u) == 0x7e21'd800u ||
        (insn & 0xbfff'fc00u) == 0x0e21'd800u ||
        ((insn & 0xff80'fc00u) == 0x2f00'a400u && (((insn >> 19) & 0xeu) == 0x2u)) ||
        ((insn & 0xbf80'fc00u) == 0x0f00'a400u && (((insn >> 19) & 0xfu) == 0x1u)) ||
        (insn & 0xffff'fc00u) == 0x4ea1'd800u) {
      mark_written(insn);
      mark_read(insn >> 5);
      continue;
    }
    if ((insn & 0x7fbf'fc00u) == 0x1e22'0000u) {
      mark_written(insn);
      continue;
    }
    if ((insn & 0x7fbf'fc00u) == 0x1e23'0000u) {
      mark_written(insn);
      continue;
    }
    // Fixed-point integer-to-FP conversions have no vector source.
    if ((insn & 0x7fbe'0000u) == 0x1e02'0000u) {
      mark_written(insn);
      continue;
    }
    // DUP from a general register and modified-immediate constants have no
    // vector source.  UMOV is the opposite: it reads a vector but writes a
    // general register.  Handle them before the conservative SIMD rule.
    if ((insn & 0xbfff'fc00u) == 0x0e04'0c00u || (insn & 0xbff8'fc00u) == 0x0f00'f400u ||
        (insn & 0xfff8'fc00u) == 0x6f00'f400u || (insn & 0xffff'ffe0u) == 0x4f04'8400u ||
        (insn & 0xffff'ffe0u) == 0x4f04'6400u || (insn & 0xffff'ffe0u) == 0x4f05'67e0u ||
        (insn & 0xffff'ffe0u) == 0x4f03'f600u || (insn & 0xffff'ffe0u) == 0x4f06'f600u ||
        (insn & 0xffff'ffe0u) == 0x4f07'f600u || (insn & 0xffff'ffe0u) == 0x0f07'f600u) {
      mark_written(insn);
      continue;
    }
    if ((insn & 0xffe0'fc00u) == 0x0e00'3c00u && (((insn >> 16) & 3) == 2)) {
      mark_read(insn >> 5);
      continue;
    }
    if ((insn & 0xffff'fc00u) == 0x1e21'4000u || (insn & 0xffff'fc00u) == 0x1e61'4000u ||
        (insn & 0xffff'fc00u) == 0x1e20'c000u || (insn & 0xffff'fc00u) == 0x1e60'c000u ||
        (insn & 0xffff'fc00u) == 0x2e30'3800u) {
      mark_written(insn);
      mark_read(insn >> 5);
      continue;
    }

    // The span mask also contains audited integer/memory bridge instructions.
    if (!fp_spans.empty() && fp_spans[(pc - start_pc) / 4] &&
        (insn & 0x0e00'0000u) == 0x0e00'0000u) {
      const auto x = arm64::DecodeFpSpan(insn);
      CHECK(x.op != arm64::MathFpOp::kNone);
      mark_written(x.rd, true);
      mark_read(x.rn);
      if (x.op != arm64::MathFpOp::kAbs && x.op != arm64::MathFpOp::kNeg &&
          x.op != arm64::MathFpOp::kSqrt && !x.zero)
        mark_read(x.rm);
      if (x.op == arm64::MathFpOp::kFma || x.op == arm64::MathFpOp::kFms) mark_read(x.rd);
      continue;
    }

    // SIMD and scalar floating-point data-processing instructions use Rd in
    // bits 4:0.  Count the possible source fields conservatively; false
    // positives only waste a cache slot, while every possible destination is
    // excluded below to keep partial vector writes coherent.
    if ((insn & 0x0e00'0000u) == 0x0e00'0000u) {
      mark_written(insn);
      mark_read(insn >> 5);
      mark_read(insn >> 16);
      continue;
    }

    // SIMD load/store pairs encode Rt2 in bits 14:10.  Loads write both
    // vectors; stores read both vectors.
    if ((insn & 0x3e00'0000u) == 0x2c00'0000u) {
      uint32_t rt = insn & 31;
      uint32_t rt2 = (insn >> 10) & 31;
      if ((insn & (1u << 22)) != 0) {
        mark_written(rt);
        mark_written(rt2);
      } else {
        mark_read(rt);
        mark_read(rt2);
      }
      continue;
    }

    // Advanced SIMD structure transfers may touch one through four
    // consecutive registers.  Treat all four as live to cover every list
    // length without duplicating the architectural list decoder here.
    if ((insn & 0xbe00'0000u) == 0x0c00'0000u) {
      uint32_t rt = insn & 31;
      for (uint32_t i = 0; i < 4; ++i) {
        if ((insn & (1u << 22)) != 0) {
          mark_written(rt + i);
        } else {
          mark_read(rt + i);
        }
      }
      continue;
    }

    // Ordinary scalar/vector FP loads and stores use the normal load/store
    // encodings with the V bit set.  Rt is a destination for loads and a
    // source for stores.
    bool ordinary_load_store = (insn & 0x3b00'0000u) == 0x3900'0000u ||
                               (insn & 0x3b20'0000u) == 0x3800'0000u ||
                               (insn & 0x3b20'0c00u) == 0x3820'0800u;
    if (ordinary_load_store && (insn & (1u << 26)) != 0) {
      if ((insn & (1u << 22)) != 0) {
        mark_written(insn);
      } else {
        mark_read(insn);
      }
    }
  }

  CachedVRegisterMap result{};
  result.fill(-1);
  for (int8_t slot = 0; slot < 5; ++slot) {
    uint32_t best_reg = 32;
    for (uint32_t reg = 0; reg < reads.size(); ++reg) {
      // Cache written values only when every writer is a full-width,
      // StoreV()-based write-through lowering audited above.
      if (!unsafe_write[reg] && reads[reg] >= 2 &&
          (best_reg == 32 || reads[reg] > reads[best_reg])) {
        best_reg = reg;
      }
    }
    if (best_reg == 32) {
      break;
    }
    result[best_reg] = slot;
    reads[best_reg] = 0;
  }
  return result;
}

bool DecodeLogicalImmediate(uint32_t n,
                            uint32_t immr,
                            uint32_t imms,
                            uint32_t data_size,
                            uint64_t* result) {
  uint32_t len_source = (n << 6) | (~imms & 0x3f);
  int32_t len = -1;
  for (int32_t bit = 6; bit >= 0; --bit) {
    if ((len_source & (uint32_t{1} << bit)) != 0) {
      len = bit;
      break;
    }
  }
  if (len < 1) {
    return false;
  }
  uint32_t levels = (uint32_t{1} << len) - 1;
  uint32_t s = imms & levels;
  uint32_t r = immr & levels;
  if (s == levels) {
    return false;
  }

  uint32_t element_size = uint32_t{1} << len;
  if (element_size > data_size) {
    return false;
  }
  uint64_t element_mask = element_size == 64 ? UINT64_MAX : (uint64_t{1} << element_size) - 1;
  uint64_t element = (uint64_t{1} << (s + 1)) - 1;
  if (r != 0) {
    element = ((element >> r) | (element << (element_size - r))) & element_mask;
  }

  uint64_t value = 0;
  for (uint32_t offset = 0; offset < data_size; offset += element_size) {
    value |= element << offset;
  }
  *result = value;
  return true;
}

constexpr uint32_t ExpandFpImmediate32(uint8_t imm8) {
  const uint32_t sign = (imm8 >> 7) & 1;
  const uint32_t b = (imm8 >> 6) & 1;
  const uint32_t exponent = ((1 - b) << 7) | ((b ? 0x1fu : 0u) << 2) | ((imm8 >> 4) & 3);
  const uint32_t fraction = static_cast<uint32_t>(imm8 & 0xf) << 19;
  return (sign << 31) | (exponent << 23) | fraction;
}

constexpr uint64_t ExpandFpImmediate64(uint8_t imm8) {
  const uint64_t sign = (imm8 >> 7) & 1;
  const uint64_t b = (imm8 >> 6) & 1;
  const uint64_t exponent = ((1 - b) << 10) | ((b ? 0xffull : 0ull) << 2) | ((imm8 >> 4) & 3);
  const uint64_t fraction = static_cast<uint64_t>(imm8 & 0xf) << 48;
  return (sign << 63) | (exponent << 52) | fraction;
}

class LiteTranslator {
 public:
  explicit LiteTranslator(MachineCode* machine_code,
                          GuestAddr start_pc,
                          CachedXRegisterMap cached_x_registers,
                          CachedVRegisterMap cached_v_registers,
                          bool enable_guest_memory,
                          bool allow_dispatch,
                          XRegisterUsage* x_register_usage = nullptr,
                          const XRegisterUsage* initial_load_plan = nullptr,
                          bool enable_lbt = false,
                          bool enable_lbt_conditions = false,
                          bool enable_lbt_flag_spans = false,
                          bool enable_branchless_select = false,
                          bool enable_address_folding = false,
                          bool enable_forward_links = false,
                          const LiteTranslateParams* context = nullptr)
      : as_(machine_code),
        machine_code_(machine_code),
        diagnostics_(context && !x_register_usage ? context->diagnostics : nullptr),
        costs_(diagnostics_, machine_code, start_pc),
        start_pc_(start_pc),
        enable_guest_memory_(enable_guest_memory),
        allow_dispatch_(allow_dispatch),
        cached_x_registers_(cached_x_registers),
        cached_v_registers_(cached_v_registers),
        x_register_usage_(x_register_usage),
        block_start_pc_(start_pc) {
    symbolic_references_ = context && context->symbolic_references;
    lazy_fpsr_ = context && context->enable_lazy_fpsr;
    deferred_fpsr_ = context && DeferredFpsrFlags(*context);
    native_fz_ = context && NativeFz(*context);
    fz_ignore_ = context && context->enable_fz_ignore;
    fast_nan_ = context && context->enable_fast_nan;
    if (enable_lbt) {
      // HWCAP includes kernel support for saving/restoring LBT state. Do not
      // infer support from the CPU model or emit LBT on an unsupported host.
      const unsigned long hwcap =
          context && context->target_hwcap ? *context->target_hwcap : getauxval(AT_HWCAP);
      lbt_arm_ = (hwcap & HWCAP_LOONGARCH_LBT_ARM) != 0;
      // The 64-bit path uses x86 arithmetic but still exports with ARMMFFLAG.
      lbt_x86_ = lbt_arm_ && (hwcap & HWCAP_LOONGARCH_LBT_X86) != 0;
    }
    // The mapped-tier analysis records every internal entry. Without that
    // metadata (including in the analyzer itself), keep software conditions.
    if (lbt_arm_ && enable_lbt_conditions) lbt_entry_plan_ = initial_load_plan;
    lbt_flag_spans_ = enable_lbt_flag_spans;
    branchless_select_ = enable_branchless_select && initial_load_plan;
    address_folding_ = enable_address_folding;
    forward_links_ = enable_forward_links && config::kLinkJumpsWithinRegion;
    if (forward_links_ && initial_load_plan) {
      for (const auto& edge : initial_load_plan->forward_edges) {
        bool found = false;
        for (const auto& label : forward_code_labels_) found |= label.guest_pc == edge.second;
        if (!found) forward_code_labels_.push_back({edge.second, as_.MakeLabel()});
      }
    }
    // Mixed integer/SIMD regions are sensitive to their established entry
    // sequence on LA64: removing even a write-first GPR preload regressed the
    // mixed workload. Retain eager GPR loads when SIMD caching is active;
    // use demand initialization for integer-only cache mappings.
    const bool demand_x_loads = std::none_of(cached_v_registers_.begin(),
                                             cached_v_registers_.end(),
                                             [](int8_t slot) { return slot >= 0; });
    if (initial_load_plan != nullptr) {
      for (uint32_t reg = 0; reg < cached_x_registers_.size(); ++reg) {
        if (cached_x_registers_[reg] < 0) {
          continue;
        }
        // A forward edge can skip a linear write-first definition or an
        // initial load. Eager entry loads dominate every path in this tier.
        if (!demand_x_loads || !forward_code_labels_.empty()) {
          pending_x_loads_.push_back({start_pc, reg});
        } else if (initial_load_plan->needs_initial_load[reg]) {
          pending_x_loads_.push_back({initial_load_plan->initial_load_pc[reg], reg});
        }
      }
      std::sort(pending_x_loads_.begin(), pending_x_loads_.end());
    }
    // Keep entry GPR loads ahead of SIMD loads to hide load-to-use latency.
    EmitInitialXLoads(start_pc);
    for (uint32_t guest_reg = 0; guest_reg < cached_v_registers_.size(); ++guest_reg) {
      int slot = cached_v_registers_[guest_reg];
      if (slot >= 0) {
        as_.Vld(kCachedVHostRegisters[slot], Assembler::s8, VOffset(guest_reg));
      }
    }
    costs_.Area(CodeArea::kBody);
  }

  // Called before BeginInstruction binds a possible internal entry. Every
  // predecessor reaches a clean state before control flow, so a target never
  // executes a flush based on another predecessor's dirty-register mask.
  void PrepareIRInstruction(const arm64::IntegerIRInsn* ir,
                            uint32_t insn,
                            bool entry,
                            bool deferred,
                            bool recovery,
                            bool fp_spans,
                            bool fp_guards,
                            TranslationMetrics* metrics) {
    writeback_metrics_ = metrics;
    if (entry) FlushDeferredWrites();
    const auto fp = ir && ir->op == arm64::IntegerIROp::kFp && deferred && fp_spans
                        ? arm64::DecodeFpSpan(ir->original_code)
                        : MathFpInsn{};
    fp_span_current_ = fp.op != MathFpOp::kNone;
    // D keeps its runtime guard cache. S uses batched checks for new values
    // and tests validity only for unchanged, previously checked inputs.
    fp_guard_reuse_ = fp_guards && fp.width == 64;
    fp_s_guard_reuse_ = fp_guards && IsReusableSGuard(fp);
    const bool vector_memory = fp_spans && recovery && IsFpVectorMemoryBridge(insn);
    // Q bridges use vr0/vr1 only; StoreV expires the loaded destination proof.
    if (!fp_s_guard_reuse_ && !vector_memory) ResetSGuardKnowledge();
    const bool bridge =
        vector_memory ||
        (fp_spans && ir &&
         (arm64::IsValueIRInstruction(*ir) || (ir->op == arm64::IntegerIROp::kMemory && recovery)));
    if ((!fp_span_current_ && !bridge) ||
        (fp_span_current_ && fp_environment_active_ && fp.width != fp_span_width_))
      CloseFpEnvironment();
    if (fp_span_current_) fp_span_width_ = fp.width;
    if (bridge && fp_environment_active_ && metrics) ++metrics->fp_bridge_instructions;
    const bool audited =
        vector_memory || (ir && (fp_span_current_ || (ir->op != arm64::IntegerIROp::kFp &&
                                                      ir->op != arm64::IntegerIROp::kMemory)));
    const bool memory = ir && ir->op == arm64::IntegerIROp::kMemory && recovery;
    // Audited Q accesses consume cached sources and publish destinations only
    // after all faultable reads. Recovery snapshots retain the preceding state.
    if (!deferred || (!audited && !memory)) {
      FlushDeferredWrites();
    }
    // Loads still commit through StoreX. Their fault snapshot refers to the
    // previous cached destination; a successful load clears that dirty bit.
    defer_current_writes_ = deferred && audited;
  }

  void EmitWritebackSnapshot(uint32_t xs, uint32_t vs) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    if (!(xs | vs)) return;
    for (unsigned reg = 0; reg < 32; ++reg) {
      if (xs & (uint32_t{1} << reg)) {
        CHECK_GE(cached_x_registers_[reg], 0);
        as_.StD(kCachedXHostRegisters[cached_x_registers_[reg]],
                Assembler::s8,
                reg == 31 ? kSpOffset : XOffset(reg));
      }
      if (vs & (uint32_t{1} << reg)) {
        CHECK_GE(cached_v_registers_[reg], 0);
        as_.Vst(kCachedVHostRegisters[cached_v_registers_[reg]], Assembler::s8, VOffset(reg));
      }
    }
  }

  void FlushDeferredWrites() {
    CloseFpEnvironment();
    EmitWritebackSnapshot(dirty_x_, dirty_v_);
    if (writeback_metrics_)
      writeback_metrics_->writeback_stores +=
          __builtin_popcount(dirty_x_) + __builtin_popcount(dirty_v_);
    dirty_x_ = dirty_v_ = 0;
    defer_current_writes_ = false;
  }

  bool TranslateSimdIR(const arm64::IntegerIRInsn& insn) {
    const auto& v = insn.simd;
    if (v.op == arm64::SimdIROp::kConstant) {
      // vr0 is reusable only along this uninterrupted, single-entry constant
      // span. Every cache refresh is emitted; ThreadState stores may coalesce.
      if (simd_ir_constant_ != v.value) {
        if (v.value.low == 0 && v.value.high == 0) {
          as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
        } else {
          const uint32_t word = v.value.low;
          if (v.value.low == (uint64_t{word} | (uint64_t{word} << 32))) {
            as_.LiOptimized(Assembler::t0, static_cast<int64_t>(static_cast<int32_t>(word)));
            as_.Vreplgr2vrW(Assembler::vr0, Assembler::t0);
          } else {
            as_.LiOptimized(Assembler::t0, v.value.low);
            as_.Vreplgr2vrD(Assembler::vr0, Assembler::t0);
          }
          if (v.value.high != v.value.low) {
            if (v.value.high == 0) {
              as_.Vinsgr2vrD(Assembler::vr0, Assembler::zero, 1);
            } else {
              as_.LiOptimized(Assembler::t0, v.value.high);
              as_.Vinsgr2vrD(Assembler::vr0, Assembler::t0, 1);
            }
          }
        }
        simd_ir_constant_ = v.value;
      }
      StoreV(v.dst, Assembler::vr0);
      return true;
    }
    simd_ir_constant_.reset();
    if (v.op == arm64::SimdIROp::kCopy) {
      const auto source = ReadV(v.src, Assembler::vr1);
      if (v.q) {
        StoreV(v.dst, source);
      } else {
        // Never normalize an input cache register in place.
        as_.VorV(Assembler::vr0, source, source);
        as_.Vinsgr2vrD(Assembler::vr0, Assembler::zero, 1);
        StoreV(v.dst, Assembler::vr0);
      }
      return true;
    }
    return Translate(insn.original_code, insn.pc);
  }

  bool TranslateIntegerIR(const arm64::IntegerIRInsn& insn) {
    if (insn.op == arm64::IntegerIROp::kFp) {
      if (writeback_metrics_) ++writeback_metrics_->fp_ir_instructions;
      if (fp_span_current_) {
        integer_ir_constant_.reset();
        simd_ir_constant_.reset();
        memory_address_.reset();
        PreserveLbtFlags();
        if (writeback_metrics_) ++writeback_metrics_->fp_span_instructions;
        return TranslateMathFp(arm64::DecodeFpSpan(insn.original_code));
      }
      CHECK_EQ(dirty_x_ | dirty_v_, 0u);
      CHECK(!defer_current_writes_);
      return Translate(insn.original_code, insn.pc);
    }
    if (insn.op == arm64::IntegerIROp::kSimd) {
      integer_ir_constant_.reset();
      memory_address_.reset();
      PreserveLbtFlags();
      return TranslateSimdIR(insn);
    }
    simd_ir_constant_.reset();
    if (insn.op == arm64::IntegerIROp::kMemory) {
      integer_ir_constant_.reset();
      return TranslateMemoryIR(insn.memory, insn.pc);
    }
    memory_address_.reset();
    // This IR subset consists exclusively of pure non-flag-setting integers.
    PreserveLbtFlags();
    if (insn.op != arm64::IntegerIROp::kConstant) integer_ir_constant_.reset();
    // Audited arithmetic has no fault/helper boundary inside the instruction.
    // Produce a deferred value in its cache register, avoiding a serial copy
    // back from t0 on every update. Constants retain t0 reuse across the span.
    Register result = Assembler::t0;
    if (defer_current_writes_ && insn.op != arm64::IntegerIROp::kConstant &&
        (insn.dst != 31 || insn.dst_is_sp)) {
      int slot = FindCachedXRegister(insn.dst);
      if (slot >= 0) result = kCachedXHostRegisters[slot];
    }
    switch (insn.op) {
      case arm64::IntegerIROp::kLite:
      case arm64::IntegerIROp::kFp:
      case arm64::IntegerIROp::kSimd:
      case arm64::IntegerIROp::kMemory:
        return false;
      case arm64::IntegerIROp::kRegister:
      case arm64::IntegerIROp::kShiftImmediate:
      case arm64::IntegerIROp::kMultiply:
      case arm64::IntegerIROp::kBitfield:
        return Translate(insn.original_code, insn.pc);
      case arm64::IntegerIROp::kConstant:
        // Only single-entry IR spans reuse t0. Lite instructions and internal
        // branch targets reset this knowledge. BeginInstruction's GPR loads
        // and StoreX use no scratch registers. Dirty state is tracked separately.
        if (integer_ir_constant_ != insn.immediate) {
          as_.LiOptimized(Assembler::t0, insn.immediate);
          integer_ir_constant_ = insn.immediate;
        }
        break;
      case arm64::IntegerIROp::kInsert16:
        LoadXOrZero(insn.src, result);
        as_.LiOptimized(Assembler::t1, ~(uint64_t{0xffff} << insn.shift));
        as_.And(result, result, Assembler::t1);
        as_.LiOptimized(Assembler::t1, insn.immediate);
        as_.Or(result, result, Assembler::t1);
        break;
      case arm64::IntegerIROp::kAddImmediate:
        AddImmediate(result,
                     ReadXOrSp(insn.src, result),
                     static_cast<int64_t>(insn.immediate),
                     Assembler::t1);
        break;
    }
    // FoldIntegerIR already masks every constant to its architectural width.
    if (!insn.is_64bit && insn.op != arm64::IntegerIROp::kConstant) ZeroExtend32(result);
    // The StoreX contract either writes through or retains a recoverable cache value.
    if (insn.dst_is_sp)
      StoreXOrSp(insn.dst, result);
    else
      StoreXOrDiscard(insn.dst, result);
    return true;
  }

  void EmitIntegerValue(const arm64::IntegerIRInsn& insn,
                        Register lhs,
                        Register rhs,
                        Register dst,
                        Register third = Assembler::zero) {
    using arm64::IntegerIROp;
    switch (insn.op) {
      case IntegerIROp::kConstant:
        as_.LiOptimized(dst, insn.immediate);
        break;
      case IntegerIROp::kInsert16:
        as_.LiOptimized(Assembler::t1, ~(uint64_t{0xffff} << insn.shift));
        as_.And(dst, lhs, Assembler::t1);
        as_.LiOptimized(Assembler::t1, insn.immediate);
        as_.Or(dst, dst, Assembler::t1);
        break;
      case IntegerIROp::kAddImmediate:
        AddImmediate(dst, lhs, static_cast<int64_t>(insn.immediate), Assembler::t1);
        break;
      case IntegerIROp::kShiftImmediate:
        if (dst != lhs) as_.Move(dst, lhs);
        CHECK(ShiftOperand(dst, insn.shift_type, insn.shift, insn.is_64bit, true));
        break;
      case IntegerIROp::kMultiply:
        // The addend can share the destination. Compute the product in a
        // nonallocated scratch before consuming all three input versions.
        as_.MulD(Assembler::t0, lhs, rhs);
        if (insn.opcode)
          as_.SubD(dst, third, Assembler::t0);
        else
          as_.AddD(dst, Assembler::t0, third);
        break;
      case IntegerIROp::kBitfield: {
        const unsigned width = insn.is_64bit ? 64 : 32;
        const unsigned r = insn.shift, s = insn.immediate;
        const unsigned bits = r > s ? s + 1 : s - r + 1;
        const unsigned low = r > s ? width - r : 0;
        as_.BstrpickD(Assembler::t0, lhs, s, r > s ? 0 : r);
        if (insn.opcode == 0 && bits < 64) {
          as_.SlliD(Assembler::t0, Assembler::t0, 64 - bits);
          as_.SraiD(Assembler::t0, Assembler::t0, 64 - bits);
        }
        if (low) as_.SlliD(Assembler::t0, Assembler::t0, low);
        if (insn.opcode == 1) {
          const uint64_t mask = bits == 64 ? UINT64_MAX : ((uint64_t{1} << bits) - 1) << low;
          as_.LiOptimized(Assembler::t1, ~mask);
          as_.And(dst, rhs, Assembler::t1);
          as_.Or(dst, dst, Assembler::t0);
        } else {
          as_.Move(dst, Assembler::t0);
        }
        break;
      }
      case IntegerIROp::kRegister:
        if (insn.shift || insn.invert) {
          as_.Move(Assembler::t1, rhs);
          CHECK(ShiftOperand(
              Assembler::t1, insn.shift_type, insn.shift, insn.is_64bit, insn.logical));
          if (insn.invert) {
            as_.AddiD(Assembler::t2, Assembler::zero, -1);
            as_.Xor(Assembler::t1, Assembler::t1, Assembler::t2);
          }
          rhs = Assembler::t1;
        }
        if (insn.logical && (insn.opcode == 1 || insn.opcode == 2) && lhs == Assembler::zero) {
          if (dst != rhs) as_.Move(dst, rhs);
        } else if (!insn.logical) {
          if (insn.opcode)
            as_.SubD(dst, lhs, rhs);
          else
            as_.AddD(dst, lhs, rhs);
        } else {
          switch (insn.opcode) {
            case 0:
              as_.And(dst, lhs, rhs);
              break;
            case 1:
              as_.Or(dst, lhs, rhs);
              break;
            case 2:
              as_.Xor(dst, lhs, rhs);
              break;
            default:
              LOG_ALWAYS_FATAL("Flag-setting instruction in value IR");
          }
        }
        break;
      default:
        LOG_ALWAYS_FATAL("Effectful instruction in value IR");
    }
    if (!insn.is_64bit && insn.op != IntegerIROp::kConstant) ZeroExtend32(dst);
  }

  bool TryTranslateValueIR(std::span<const arm64::IntegerIRInsn> insns, bool* pressure = nullptr) {
    if (pressure) *pressure = false;
    auto outcome = [&](OptimizationRejection reason) {
      if (diagnostics_)
        diagnostics_->Attempt(
            insns.empty() ? start_pc_ : insns.front().pc, insns.size(), false, reason);
      return reason == OptimizationRejection::kNone;
    };
    using arm64::IntegerIROp;
    if (insns.size() < 4) return outcome(OptimizationRejection::kTooShort);
    if (!defer_current_writes_) return outcome(OptimizationRejection::kStatePolicy);
    // A no-allocation profitability prepass avoids building a graph for the
    // already optimal cached arithmetic chains. Architectural liveness is
    // sufficient to find a dead pure definition; allocation still uses the
    // independently versioned values below. Stop once either saving is proven.
    uint32_t needed = UINT32_MAX, definitions = 0;
    unsigned unneeded_publications = 0;
    bool useful = false;
    for (auto it = insns.rbegin(); it != insns.rend(); ++it) {
      const auto& insn = *it;
      const uint32_t bit = uint32_t{1} << insn.dst;
      if ((insn.dst == 31 && !insn.dst_is_sp) || !(needed & bit)) {
        useful = true;
        break;
      }
      if ((definitions & bit) && FindCachedXRegister(insn.dst) < 0 &&
          ++unneeded_publications >= 2) {
        useful = true;
        break;
      }
      definitions |= bit;
      needed &= ~bit;
      if (insn.op != IntegerIROp::kConstant &&
          (insn.src != 31 || insn.op == IntegerIROp::kAddImmediate))
        needed |= uint32_t{1} << insn.src;
      if (arm64::HasSecondIntegerValue(insn) && insn.src2 != 31) needed |= uint32_t{1} << insn.src2;
      if (arm64::HasThirdIntegerValue(insn) && insn.src3 != 31) needed |= uint32_t{1} << insn.src3;
    }
    unsigned forwarded_reads = 0;
    uint32_t produced = 0;
    for (const auto& insn : insns) {
      auto read = [&](unsigned reg, bool sp) {
        if ((reg != 31 || sp) && (produced & (uint32_t{1} << reg)) && FindCachedXRegister(reg) < 0)
          ++forwarded_reads;
      };
      if (insn.op != IntegerIROp::kConstant) read(insn.src, insn.op == IntegerIROp::kAddImmediate);
      if (arm64::HasSecondIntegerValue(insn)) read(insn.src2, false);
      if (arm64::HasThirdIntegerValue(insn)) read(insn.src3, false);
      if (insn.dst != 31 || insn.dst_is_sp) produced |= uint32_t{1} << insn.dst;
    }
    if (!useful && forwarded_reads < 2) return outcome(OptimizationRejection::kInsufficientSavings);
    arm64::IntegerValuePlan plan;
    {
      TranslationStageTimer timer(writeback_metrics_ ? &writeback_metrics_->value_analysis_ns
                                                     : nullptr);
      plan = arm64::BuildIntegerValuePlan(insns);
    }
    if (!plan.allocated) {
      if (pressure) *pressure = !plan.values.empty();
      if (writeback_metrics_) ++writeback_metrics_->value_pressure_fallbacks;
      return outcome(OptimizationRejection::kRegisterPressure);
    }
    unsigned avoided_stores = 0;
    for (size_t i = 0; i < insns.size(); ++i) {
      const auto& insn = insns[i];
      if (!plan.nodes[i].publish && (insn.dst != 31 || insn.dst_is_sp) &&
          FindCachedXRegister(insn.dst) < 0)
        ++avoided_stores;
    }
    // Cached ADD-immediate chains already update their host register directly.
    // Require dead arithmetic or repeated uncached publication to amortize
    // live-in copies and final cache refreshes. This is instruction/cost based,
    // with no application or benchmark identity involved.
    unsigned cached_inputs = 0;
    for (const auto& value : plan.values)
      if (value.live && value.input >= 0 && FindCachedXRegister(value.input) >= 0) ++cached_inputs;
    if (!plan.dead && avoided_stores < 2 && forwarded_reads < cached_inputs + 2)
      return outcome(OptimizationRejection::kInsufficientSavings);
    static constexpr std::array<Register, arm64::IntegerValuePlan::kRegisterCount> registers = {
        Assembler::t3,
        Assembler::t4,
        Assembler::t5,
        Assembler::t6,
        Assembler::t7,
        Assembler::t8,
        Assembler::a0,
        Assembler::a1,
        Assembler::a2};
    // Pure integer lowerings preserve the shared FP environment registers.
    ResetIntegerIRTemporary();
    if (writeback_metrics_) {
      ++writeback_metrics_->value_spans;
      writeback_metrics_->value_instructions += insns.size();
      writeback_metrics_->value_dead_instructions += plan.dead;
      writeback_metrics_->value_coalesced += plan.coalesced;
      writeback_metrics_->value_avoided_stores += avoided_stores;
      writeback_metrics_->value_forwarded_reads += forwarded_reads;
    }
    auto operand = [&](int value) {
      return value < 0 ? Assembler::zero : registers[plan.values[value].slot];
    };
    for (size_t i = 0; i < insns.size(); ++i) {
      const auto& insn = insns[i];
      if (i) BeginInstruction(insn.pc);
      PreserveLbtFlags();
      const auto& node = plan.nodes[i];
      const auto& value = plan.values[node.result];
      if (!value.live) continue;
      // Materialize each live-in at its first use, before any final definition
      // can overwrite its architectural cache/home. Sources live across a
      // later definition stay in their independent allocated value register.
      auto load_input = [&](int source) {
        if (source < 0) return;
        const auto& v = plan.values[source];
        if (v.input >= 0 && v.first == static_cast<int>(i)) LoadXOrSp(v.input, operand(source));
      };
      load_input(node.lhs);
      if (node.rhs != node.lhs) load_input(node.rhs);
      Register lhs = operand(node.lhs), rhs = operand(node.rhs), dst = registers[value.slot];
      load_input(node.third);
      EmitIntegerValue(insn, lhs, rhs, dst, operand(node.third));
      if (node.publish) {
        if (insn.dst_is_sp)
          StoreXOrSp(insn.dst, dst);
        else
          StoreXOrDiscard(insn.dst, dst);
      }
    }
    ResetIntegerIRTemporary();
    return outcome(OptimizationRejection::kNone);
  }

  static constexpr std::array<Register, 9> kValueXRegisters = {Assembler::t3,
                                                               Assembler::t4,
                                                               Assembler::t5,
                                                               Assembler::t6,
                                                               Assembler::t7,
                                                               Assembler::t8,
                                                               Assembler::a0,
                                                               Assembler::a1,
                                                               Assembler::a2};
  // Caller-saved LSX registers untouched by the audited FP leaf routines.
  static constexpr std::array<SimdRegister, 7> kValueVRegisters = {Assembler::vr17,
                                                                   Assembler::vr18,
                                                                   Assembler::vr19,
                                                                   Assembler::vr20,
                                                                   Assembler::vr21,
                                                                   Assembler::vr22,
                                                                   Assembler::vr23};
  struct ValueFpBindings {
    std::array<int8_t, 32> sources;
    unsigned destination;
    int result;
    ValueFpBindings() { sources.fill(-1); }
  };
  struct ValueMemoryBindings {
    std::array<int8_t, 32> sources;
    int destination = -1, result = -1;
    ValueMemoryBindings() { sources.fill(-1); }
  };
  std::optional<ValueFpBindings> value_fp_;
  bool allocated_fp_guards_ = false;
  std::optional<ValueMemoryBindings> value_memory_;
  GuestAddr value_forward_pc_ = 0;
  Assembler::Label* value_forward_label_ = nullptr;
  GuestAddr value_backedge_pc_ = 0;
  Assembler::Label* value_backedge_label_ = nullptr;

  bool TryTranslateExtendedValues(std::span<const arm64::IntegerIRInsn> insns,
                                  bool preserve_fp_spans,
                                  bool fp_bridges,
                                  bool loop_joins,
                                  bool fast_analysis,
                                  bool invariants,
                                  bool unified_fp,
                                  bool fp_preservation,
                                  bool edge_moves,
                                  bool value_fp_guards,
                                  bool* pressure = nullptr) {
    if (pressure) *pressure = false;
    auto outcome = [&](OptimizationRejection reason) {
      if (diagnostics_)
        diagnostics_->Attempt(
            insns.empty() ? start_pc_ : insns.front().pc, insns.size(), true, reason);
      return reason == OptimizationRejection::kNone;
    };
    using arm64::IntegerIROp;
    if (insns.size() < 4) return outcome(OptimizationRejection::kTooShort);
    if (preserve_fp_spans && !unified_fp) {
      unsigned previous_width = 0;
      for (const auto& node : insns) {
        if (node.op == IntegerIROp::kFp) {
          const auto fp = arm64::DecodeFpSpan(node.original_code);
          if (previous_width == fp.width) return outcome(OptimizationRejection::kStatePolicy);
          previous_width = fp.width;
        } else if (!fp_bridges ||
                   !(arm64::IsValueIRInstruction(node) || node.op == IntegerIROp::kMemory)) {
          previous_width = 0;
        }
      }
    }
    bool pure = false, effect = false, fp = false, simd = false;
    unsigned potential = 0;
    auto uncached = [&](unsigned r, bool sp = false) {
      potential += (r != 31 || sp) && FindCachedXRegister(r) < 0;
    };
    for (const auto& insn : insns) {
      pure |= arm64::IsValueIRInstruction(insn);
      effect |= !arm64::IsValueIRInstruction(insn);
      fp |= insn.op == IntegerIROp::kFp;
      simd |= insn.op == IntegerIROp::kSimd;
      if (potential >= 2) continue;
      if (arm64::IsValueIRInstruction(insn)) {
        uncached(insn.dst, insn.dst_is_sp);
        if (insn.op != IntegerIROp::kConstant)
          uncached(insn.src, insn.op == IntegerIROp::kAddImmediate);
        if (arm64::HasSecondIntegerValue(insn)) uncached(insn.src2);
        if (arm64::HasThirdIntegerValue(insn)) uncached(insn.src3);
      } else if (insn.op == IntegerIROp::kFp) {
        potential += 2;
      } else if (insn.op == IntegerIROp::kSimd) {
        potential += 2;
      } else if (insn.op == IntegerIROp::kMemory) {
        const auto& m = insn.memory;
        if (!m.absolute) {
          uncached(m.base, true);
          if (m.register_offset) uncached(m.index);
        }
        if (!m.opc && !m.store_value) uncached(m.reg);
      }
    }
    // Cached-only GPR work already avoids home loads. Reject it before graph
    // construction; the exact allocation-aware savings check follows below.
    if ((!pure || !effect) && !fp && !simd)
      return outcome(OptimizationRejection::kInsufficientSavings);
    if (potential < 2) return outcome(OptimizationRejection::kInsufficientSavings);
    arm64::ExtendedValuePlan plan;
    {
      TranslationStageTimer timer(writeback_metrics_ ? &writeback_metrics_->value_analysis_ns
                                                     : nullptr);
      plan = arm64::BuildExtendedValuePlan(
          insns, loop_joins, fast_analysis, invariants, fp_preservation, edge_moves);
      // Hoisting trades instructions for register lifetime. If that pressure
      // cannot be allocated, retain the ordinary mixed/control-flow plan.
      if (!plan.allocated && plan.invariants)
        plan = arm64::BuildExtendedValuePlan(
            insns, loop_joins, fast_analysis, false, fp_preservation, edge_moves);
    }
    if (!plan.allocated) {
      if (pressure) *pressure = !plan.values.empty();
      if (writeback_metrics_) ++writeback_metrics_->value_pressure_fallbacks;
      return outcome(plan.rejection);
    }
    if (!plan.memory_crossings && !plan.fp_crossings && !plan.branch_crossings && !simd && !fp)
      return outcome(OptimizationRejection::kInsufficientSavings);
    if (plan.control && ((plan.forward && !forward_links_) ||
                         (plan.loop && (profile_hot_exit_ || !config::kLinkJumpsWithinRegion))))
      return outcome(OptimizationRejection::kStatePolicy);
    unsigned savings = 0;
    auto cached = [&](int home) {
      return home >= 32 ? FindCachedVRegister(home - 32) >= 0 : FindCachedXRegister(home) >= 0;
    };
    for (unsigned i = 0; i < plan.nodes.size(); ++i) {
      const auto& n = plan.nodes[i];
      if (n.result >= 0 && !n.publish && (n.destination >= 32 || !cached(n.destination))) ++savings;
      for (int source : n.sources) {
        if (source < 0) continue;
        const auto& v = plan.values[source];
        if (!cached(v.home) && (v.input < 0 || v.first < static_cast<int>(i))) ++savings;
      }
    }
    if (savings < 2 && !plan.invariants)
      return outcome(OptimizationRejection::kInsufficientSavings);
    CloseFpEnvironment();
    if (plan.loop) {
      // On later iterations, a fault before this iteration's first write must
      // also export dirty versions carried from the previous backedge. Make
      // every published cache slot valid on the first entry, then conservatively
      // include the loop's complete write set in all recovery snapshots.
      FlushDeferredWrites();
      for (const auto& n : plan.nodes) {
        if (!n.publish) continue;
        if (n.destination >= 32) {
          if (FindCachedVRegister(n.destination - 32) >= 0)
            dirty_v_ |= uint32_t{1} << (n.destination - 32);
        } else if (FindCachedXRegister(n.destination) >= 0) {
          dirty_x_ |= uint32_t{1} << n.destination;
        }
      }
      for (unsigned r = 0; r < 32; ++r)
        if (dirty_x_ & (uint32_t{1} << r))
          as_.LdD(kCachedXHostRegisters[FindCachedXRegister(r)],
                  Assembler::s8,
                  r == 31 ? kSpOffset : XOffset(r));
      // SIMD caches are always initialized eagerly at region entry.
    }
    fp_span_current_ = false;
    defer_current_writes_ = true;
    ResetIntegerIRTemporary();
    if (writeback_metrics_) {
      ++writeback_metrics_->extended_value_spans;
      ++writeback_metrics_->value_spans;
      writeback_metrics_->value_instructions += insns.size();
      writeback_metrics_->value_dead_instructions += plan.dead;
      writeback_metrics_->value_coalesced += plan.coalesced;
      writeback_metrics_->value_memory_crossings += plan.memory_crossings;
      writeback_metrics_->value_fp_crossings += plan.fp_crossings;
      writeback_metrics_->value_branch_crossings += plan.branch_crossings;
    }
    auto xreg = [&](int value) {
      return value < 0 ? Assembler::zero : kValueXRegisters[plan.values[value].slot];
    };
    auto vreg = [&](int value) { return kValueVRegisters[plan.values[value].slot]; };
    if (writeback_metrics_) {
      writeback_metrics_->value_loop_invariants += plan.invariants;
      writeback_metrics_->value_loop_joins += plan.loop && plan.forward;
    }
    allocated_fp_guards_ = true;
    auto* loop_head = plan.loop ? as_.MakeLabel() : nullptr;
    auto* loop_edge = plan.loop ? as_.MakeLabel() : nullptr;
    auto* loop_done = plan.loop ? as_.MakeLabel() : nullptr;
    struct ValueEdge {
      Assembler::Label* stub;
      Assembler::Label* join;
      std::vector<std::pair<int, int>> moves;
    };
    std::vector<ValueEdge> edges;
    auto emit_moves = [&](const std::vector<std::pair<int, int>>& values) {
      for (bool vector : {false, true}) {
        std::vector<std::pair<int, int>> moves;
        for (auto [dest, source] : values) {
          const auto& d = plan.values[dest];
          const auto& src = plan.values[source];
          if (d.vector == vector && d.slot != src.slot) moves.emplace_back(d.slot, src.slot);
        }
        auto move = [&](int dst, int src) {
          if (writeback_metrics_) ++writeback_metrics_->value_edge_moves;
          if (vector) {
            const auto d = dst < 0 ? Assembler::vr0 : kValueVRegisters[dst];
            const auto v = src < 0 ? Assembler::vr0 : kValueVRegisters[src];
            as_.VorV(d, v, v);
          } else {
            as_.Move(dst < 0 ? Assembler::t0 : kValueXRegisters[dst],
                     src < 0 ? Assembler::t0 : kValueXRegisters[src]);
          }
        };
        while (!moves.empty()) {
          auto ready = std::find_if(moves.begin(), moves.end(), [&](const auto& m) {
            return std::none_of(moves.begin(), moves.end(), [&](const auto& other) {
              return other.second == m.first;
            });
          });
          if (ready == moves.end()) {
            const int saved = moves.front().first;
            move(-1, saved);
            for (auto& m : moves)
              if (m.second == saved) m.second = -1;
          } else {
            move(ready->first, ready->second);
            moves.erase(ready);
          }
        }
      }
    };
    for (size_t i = 0; i < insns.size(); ++i) {
      const auto& insn = insns[i];
      const auto& n = plan.nodes[i];
      if (n.join || n.control != arm64::ValueControl::kNone) ResetIntegerIRTemporary();
      // End the fallthrough environment before binding a join. Taken edges
      // already closed theirs, so they must skip this close sequence.
      if (n.join || n.control != arm64::ValueControl::kNone ||
          (!fp_bridges && n.fp.op == MathFpOp::kNone) ||
          (n.fp.op != MathFpOp::kNone && fp_environment_active_ && n.fp.width != fp_span_width_))
        CloseFpEnvironment();
      fp_span_current_ = unified_fp && preserve_fp_spans && n.fp.op != MathFpOp::kNone;
      if (fp_span_current_) {
        fp_span_width_ = n.fp.width;
        fp_guard_reuse_ = value_fp_guards && n.fp.width == 64;
      }
      fp_s_guard_reuse_ = value_fp_guards && fp_span_current_ && IsReusableSGuard(n.fp);
      if (!fp_s_guard_reuse_) ResetSGuardKnowledge();
      if (writeback_metrics_ && fp_environment_active_ && n.fp.op == MathFpOp::kNone)
        ++writeback_metrics_->fp_bridge_instructions;
      if (n.join) {
        std::vector<std::pair<int, int>> moves;
        for (const auto& phi : plan.phis) {
          if (!plan.values[phi.value].live ||
              plan.values[phi.value].materialize != static_cast<int>(i))
            continue;
          moves.emplace_back(phi.value, phi.predecessors.front().second);
        }
        emit_moves(moves);
      }
      if (i) BeginInstruction(insn.pc);
      PreserveLbtFlags();
      // Entry inputs dominate both sides of forward edges. Phi inputs load
      // their reconciled homes after BeginInstruction binds the join label.
      for (int source = n.first_input; source >= 0; source = plan.values[source].next_input) {
        const auto& v = plan.values[source];
        if (v.edge_phi) continue;
        if (v.vector) {
          LoadV(v.input - 32, vreg(source));
          fp_s_guard_known_ &= ~(1u << v.slot);
          if (fp_environment_active_ && fp_guard_reuse_)
            as_.Andi(Assembler::a6, Assembler::a6, 127 ^ (1u << v.slot));
        } else {
          LoadXOrSp(v.input, xreg(source));
        }
      }
      // The first entry initializes values; a backedge only shuffles them.
      if (i == 0 && plan.loop) {
        // Speculate only pure, nonfaulting values. Their architectural
        // destinations are still published at their original guest PCs.
        for (size_t j = 0; j < insns.size(); ++j) {
          const auto& invariant = plan.nodes[j];
          if (invariant.invariant)
            EmitIntegerValue(insns[j],
                             xreg(invariant.sources[0]),
                             xreg(invariant.sources[1]),
                             xreg(invariant.result),
                             xreg(invariant.sources[2]));
        }
        as_.Bind(loop_head);
      }
      if (!n.effect && (n.result < 0 || !plan.values[n.result].live)) continue;
      const auto control = n.control;
      if (control != arm64::ValueControl::kNone) {
        ValueMemoryBindings bindings;
        for (int source : n.sources)
          if (source >= 0) bindings.sources[plan.values[source].home] = plan.values[source].slot;
        bindings.destination = n.destination;
        if (n.result >= 0) bindings.result = plan.values[n.result].slot;
        value_memory_ = bindings;
        if (plan.loop && i + 1 == insns.size()) {
          value_backedge_pc_ = insns[0].pc;
          value_backedge_label_ = loop_edge;
        }
        if (control == arm64::ValueControl::kConditional &&
            arm64::ValueBranchTarget(insn) > insn.pc) {
          std::vector<std::pair<int, int>> moves;
          for (const auto& phi : plan.phis) {
            if (!plan.values[phi.value].live ||
                insns[plan.values[phi.value].materialize].pc != arm64::ValueBranchTarget(insn))
              continue;
            for (unsigned edge = 1; edge < phi.predecessors.size(); ++edge)
              if (phi.predecessors[edge].first == i)
                moves.emplace_back(phi.value, phi.predecessors[edge].second);
          }
          if (!moves.empty()) {
            const auto target = arm64::ValueBranchTarget(insn);
            auto* join = GetBranchTargetLabel(target, insn.pc);
            value_forward_pc_ = target;
            value_forward_label_ = as_.MakeLabel();
            edges.push_back({value_forward_label_, join, std::move(moves)});
          }
        }
        if (control == arm64::ValueControl::kJump) {
          CHECK(plan.loop);
          as_.B(*loop_edge);
          region_end_reached_ = true;
        } else {
          CHECK(Translate(insn.original_code, insn.pc));
        }
        value_backedge_label_ = nullptr;
        value_forward_label_ = nullptr;
        value_memory_.reset();
      } else if (insn.op == IntegerIROp::kMemory) {
        ValueMemoryBindings bindings;
        const auto& mem = insn.memory;
        if (!mem.absolute) {
          bindings.sources[mem.base] = plan.values[n.sources[0]].slot;
          if (n.sources[1] >= 0) bindings.sources[mem.index] = plan.values[n.sources[1]].slot;
        }
        if (n.sources[2] >= 0) bindings.sources[mem.reg] = plan.values[n.sources[2]].slot;
        bindings.destination = n.destination;
        if (n.result >= 0) bindings.result = plan.values[n.result].slot;
        value_memory_ = bindings;
        // The old address fact may refer to pre-definition registers.
        memory_address_.reset();
        CHECK(TranslateMemoryIR(mem, insn.pc));
        value_memory_.reset();
        memory_address_.reset();
      } else if (insn.op == IntegerIROp::kSimd) {
        ValueFpBindings bindings;
        if (n.sources[0] >= 0) bindings.sources[insn.simd.src] = plan.values[n.sources[0]].slot;
        if (n.sources[1] >= 0) bindings.sources[insn.simd.src2] = plan.values[n.sources[1]].slot;
        bindings.destination = insn.simd.dst;
        bindings.result = plan.values[n.result].slot;
        value_fp_ = bindings;
        CHECK(TranslateSimdIR(insn));
        value_fp_.reset();
      } else if (insn.op == IntegerIROp::kFp) {
        // The FP lowering owns vr0, invalidating any constant materialized there.
        simd_ir_constant_.reset();
        ValueFpBindings bindings;
        const auto& fp = n.fp;
        for (unsigned j = 0; j < n.sources.size(); ++j) {
          if (n.sources[j] < 0) continue;
          unsigned guest = j == 0 ? fp.rn : j == 1 ? fp.rm : fp.rd;
          bindings.sources[guest] = plan.values[n.sources[j]].slot;
        }
        bindings.destination = fp.rd;
        bindings.result = plan.values[n.result].slot;
        if (writeback_metrics_) writeback_metrics_->value_fp_preserves += n.fp_preserves.size();
        for (auto [gpr, vr] : n.fp_preserves)
          as_.Movgr2frD(kValueVRegisters[vr], kValueXRegisters[gpr]);
        value_fp_ = bindings;
        CHECK(TranslateMathFp(fp));
        for (auto [gpr, vr] : n.fp_preserves)
          as_.Movfr2grD(kValueXRegisters[gpr], kValueVRegisters[vr]);
        value_fp_.reset();
        if (writeback_metrics_) {
          ++writeback_metrics_->fp_ir_instructions;
          if (fp_span_current_ && arm64::DecodeFpSpan(insn.original_code).op != MathFpOp::kNone)
            ++writeback_metrics_->fp_span_instructions;
        }
      } else if (!n.invariant) {
        EmitIntegerValue(
            insn, xreg(n.sources[0]), xreg(n.sources[1]), xreg(n.result), xreg(n.sources[2]));
      }
      if (n.publish) {
        if (n.destination >= 32)
          StoreV(n.destination - 32, vreg(n.result));
        else
          StoreXOrSp(n.destination, xreg(n.result));
      }
    }
    CloseFpEnvironment();
    fp_span_current_ = false;
    allocated_fp_guards_ = false;
    if (plan.loop) {
      as_.B(*loop_done);
      as_.Bind(loop_edge);
      as_.LdBU(Assembler::t0,
               Assembler::s8,
               static_cast<int32_t>(offsetof(ThreadState, pending_signals_status)));
      as_.AddiD(Assembler::t1, Assembler::zero, kPendingSignalsPresent);
      as_.Beq(Assembler::t0, Assembler::t1, *AddRecoveryExit(insns[0].pc));
      for (bool vector : {false, true}) {
        std::vector<std::pair<int, int>> moves;
        for (auto [entry, source] : plan.loop_moves) {
          const auto& v = plan.values[entry];
          if (v.live && v.vector == vector && v.slot != plan.values[source].slot)
            moves.emplace_back(v.slot, plan.values[source].slot);
        }
        auto move = [&](int dst, int src) {
          if (vector) {
            const auto d = dst < 0 ? Assembler::vr0 : kValueVRegisters[dst];
            const auto s = src < 0 ? Assembler::vr0 : kValueVRegisters[src];
            as_.VorV(d, s, s);
          } else {
            as_.Move(dst < 0 ? Assembler::t0 : kValueXRegisters[dst],
                     src < 0 ? Assembler::t0 : kValueXRegisters[src]);
          }
        };
        while (!moves.empty()) {
          auto ready = std::find_if(moves.begin(), moves.end(), [&](const auto& m) {
            return std::none_of(moves.begin(), moves.end(), [&](const auto& other) {
              return other.second == m.first;
            });
          });
          if (ready != moves.end()) {
            move(ready->first, ready->second);
            moves.erase(ready);
          } else {
            const int saved = moves.front().first;
            move(-1, saved);
            for (auto& m : moves)
              if (m.second == saved) m.second = -1;
          }
        }
      }
      as_.B(*loop_head);
      as_.Bind(loop_done);
    }
    if (!edges.empty()) {
      auto* done = as_.MakeLabel();
      as_.B(*done);
      for (const auto& edge : edges) {
        as_.Bind(edge.stub);
        emit_moves(edge.moves);
        as_.B(*edge.join);
      }
      as_.Bind(done);
    }
    ResetIntegerIRTemporary();
    return outcome(OptimizationRejection::kNone);
  }

  void ResetIntegerIRTemporary() {
    simd_ir_constant_.reset();
    integer_ir_constant_.reset();
    memory_address_.reset();
  }

  GuestAddr block_start_pc() const { return block_start_pc_; }

  bool Translate(uint32_t insn, GuestAddr pc) {
    simd_ir_constant_.reset();
    integer_ir_constant_.reset();
    memory_address_.reset();
    if (auto result = TranslateSystemBoundary(insn, pc); result.has_value()) return *result;
    if ((insn & 0xaf3ffc00u) == 0x2e203800u) return TranslateUsqadd(insn);
    if (IsSaturatingLeftImmediate(insn)) return TranslateSaturatingLeftImmediate(insn);
    if ((insn & 0xbf20fc00u) == 0x2e205400u || (insn & 0xffe0fc00u) == 0x7ee05400u)
      return TranslateUrshl(insn);
    if (auto fp = arm64::DecodeMathFp(insn); fp.op != arm64::MathFpOp::kNone)
      return TranslateMathFp(fp);
    if (int op = DecodeGeekbenchInteger(insn); op >= 0) return TranslateGeekbenchInteger(insn, op);
    // Vector fixed-point FCVTZS/FCVTZU share the existing exact mantissa
    // conversion; S/D width comes from immh, not an Rm field.
    if ((insn & 0x9f80fc00u) == 0x0f00fc00u && ((insn >> 19) & 12)) {
      const unsigned width = (insn & (1u << 22)) ? 64 : 32;
      return TranslateVectorFcvtToInt(insn, false, 2 * width - ((insn >> 16) & 127));
    }
    if (auto result = TranslateMathInteger(insn); result.has_value()) return *result;
    if ((insn & 0x1f80'0000u) == 0x1280'0000u) {
      return TranslateMoveWide(insn);
    }
    if ((insn & 0x1f80'0000u) == 0x1100'0000u) {
      return TranslateAddSubImmediate(insn);
    }
    if ((insn & 0x1f20'0000u) == 0x0b00'0000u) {
      return TranslateAddSubShiftedRegister(insn);
    }
    if ((insn & 0x1fe0'0000u) == 0x0b20'0000u) {
      return TranslateAddSubExtendedRegister(insn);
    }
    if ((insn & 0x1f00'0000u) == 0x0a00'0000u) {
      return TranslateLogicalShiftedRegister(insn);
    }
    if ((insn & 0x1f80'0000u) == 0x1200'0000u &&
        (kLogicalImmediateOpcMask & (1u << ((insn >> 29) & 3))) != 0) {
      return TranslateLogicalImmediate(insn);
    }
    if ((insn & 0x1f80'0000u) == 0x1300'0000u) {
      return TranslateBitfieldExtract(insn);
    }
    if ((insn & 0x1f80'0000u) == 0x1380'0000u) {
      return TranslateExtract(insn);
    }
    if ((insn & 0x1f00'0000u) == 0x1000'0000u) {
      return TranslatePcRelativeAddress(insn, pc);
    }
    if ((insn & 0x3b00'0000u) == 0x1800'0000u) {
      if (!enable_guest_memory_) return false;
      return TranslateLoadLiteral(insn, pc);
    }
    // Armv8.5 MTE tag loads/stores. Android code uses these instructions even
    // when the host has no MTE backing. Keep their data and writeback effects
    // in Lite JIT so a tag operation does not split an otherwise translatable
    // memory-heavy region.
    if ((insn & 0xff20'0000u) == 0xd920'0000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateMteLoadStore(insn, pc);
    }
    if ((insn & 0x3b00'0000u) == 0x3900'0000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLoadStoreUnsignedImmediate(insn, pc);
    }
    if ((insn & 0x3b20'0000u) == 0x3800'0000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLoadStoreIndexed(insn, pc);
    }
    if ((insn & 0x3b20'0c00u) == 0x3820'0800u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLoadStoreRegisterOffset(insn, pc);
    }
    if ((insn & 0x3e00'0000u) == 0x2800'0000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLoadStorePair(insn, pc);
    }
    if ((insn & 0x3e00'0000u) == 0x2c00'0000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateSimdLoadStorePair(insn, pc);
    }
    // Armv8.1 LSE compare-and-swap.  A/R select acquire/release semantics;
    // byte through doubleword widths share the same LL/SC lowering.
    if ((insn & 0x3fa0'7c00u) == 0x08a0'7c00u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateAtomicMemory(insn, pc, AtomicMemoryOp::kCas);
    }
    // The current game profile is dominated by LDADD and SWP.  They differ
    // only in o3 (bit 15), so keep one audited LL/SC implementation for both.
    if ((insn & 0x3f20'7c00u) == 0x3820'0000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateAtomicMemory(
          insn, pc, (insn & 0x8000u) ? AtomicMemoryOp::kSwp : AtomicMemoryOp::kLdadd);
    }
    // LSE bitwise read/modify/write; A/R and B/H/W/D share the audited
    // fault/writeback paths of the existing atomic lowering.
    if ((insn & 0x3f20'cc00u) == 0x3820'0000u && ((insn >> 12) & 3)) {
      if (!enable_guest_memory_) return false;
      constexpr AtomicMemoryOp ops[] = {AtomicMemoryOp::kLdadd,
                                        AtomicMemoryOp::kLdclr,
                                        AtomicMemoryOp::kLdeor,
                                        AtomicMemoryOp::kLdset};
      return TranslateAtomicMemory(insn, pc, ops[(insn >> 12) & 3]);
    }
    // LDXR/LDAXR, including byte and halfword forms.  Preserve the guest
    // reservation in ThreadState so a following interpreted STXR can consume
    // it when the rest of the exclusive sequence is not yet translated.
    if ((insn & 0x3f7f'7c00u) == 0x085f'7c00u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLoadExclusive(insn, pc);
    }
    // LDXP/LDAXP.  A 32-bit register pair is one host doubleword; a 64-bit
    // pair uses the SCQ-capable 128-bit reservation model below.
    if ((insn & 0x3f7f'0000u) == 0x087f'0000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLoadExclusivePair(insn, pc);
    }
    // STLR[BH] uses Rs==31 in the exclusive/ordered load-store encoding.
    if ((insn & 0x3fff'fc00u) == 0x089f'fc00u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateStoreRelease(insn, pc);
    }
    // Rs==31 selects STLR rather than the store-exclusive family.  Leave it
    // to the interpreter until it has its own release-store lowering.
    if ((insn & 0x3f60'7c00u) == 0x0800'7c00u && ((insn >> 16) & 31) != 31) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateStoreExclusive(insn, pc);
    }
    if ((insn & 0x3f60'0000u) == 0x0820'0000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateStoreExclusivePair(insn, pc);
    }
    if (((insn & 0xbf20f000u) == 0x0c004000u || (insn & 0xbf20f000u) == 0x0c000000u)) {
      if (!enable_guest_memory_) return false;
      return TranslateStructureMultiple(insn, pc);
    }
    if ((insn & 0xbf400000u) == 0x0d400000u && ((insn >> 13) & 7) < 6) {
      if (!enable_guest_memory_) return false;
      return TranslateLoadLane(insn, pc);
    }
    // LD2 interleaves two vectors; Q=0,size=3 is unallocated.
    if ((insn & 0xbfff'f000u) == 0x0c40'8000u || (insn & 0xbfe0'f000u) == 0x0cc0'8000u) {
      if (!enable_guest_memory_ || (!(insn & (1u << 30)) && ((insn >> 10) & 3) == 3)) return false;
      return TranslateLd2Multiple(insn, pc);
    }
    if ((insn & 0xbfff'f000u) == 0x0c00'8000u || (insn & 0xbfe0'f000u) == 0x0c80'8000u) {
      if (!enable_guest_memory_ || (!(insn & (1u << 30)) && ((insn >> 10) & 3) == 3)) return false;
      return TranslateSt2Multiple(insn, pc);
    }
    // LD4 of four complete 4S vectors.  Handle this before the broader LD1
    // class below, whose decoder rejects interleaved structure opcodes.
    if ((insn & 0xffff'fc00u) == 0x4c40'0800u || (insn & 0xffe0'fc00u) == 0x4cc0'0800u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLd4Multiple4S(insn, pc);
    }
    // LD1/ST1 of one through four consecutive 64/128-bit vectors. Element
    // size changes the assembly spelling, not the transferred byte order.
    if ((insn & 0xbfbf'0000u) == 0x0c00'0000u || (insn & 0xbfa0'0000u) == 0x0c80'0000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLdSt1Multiple(insn, pc);
    }
    // LD1/ST1 of one 64-bit lane, with optional immediate/register
    // post-index writeback.  Q selects the destination/source lane.
    if ((insn & 0xbfff'fc00u) == 0x0d40'8400u || (insn & 0xbfff'fc00u) == 0x0d00'8400u ||
        (insn & 0xbfe0'fc00u) == 0x0dc0'8400u || (insn & 0xbfe0'fc00u) == 0x0d80'8400u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLdSt1D(insn, pc);
    }
    // LD1R/LD2R/LD3R/LD4R: all element widths, vector widths and post-index
    // forms. S is fixed at zero; opcode<0>:R selects the register count.
    if ((insn & 0xbfdf'd000u) == 0x0d40'c000u || (insn & 0xbfc0'd000u) == 0x0dc0'c000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLoadReplicate(insn, pc);
    }
    // LD1/ST1 of one 32-bit lane, with optional immediate/register
    // post-index writeback.  Q and S encode the lane.
    if ((insn & 0xbfff'ec00u) == 0x0d40'8000u || (insn & 0xbfff'ec00u) == 0x0d00'8000u ||
        (insn & 0xbfe0'ec00u) == 0x0dc0'8000u || (insn & 0xbfe0'ec00u) == 0x0d80'8000u) {
      if (!enable_guest_memory_) {
        return false;
      }
      return TranslateLdSt1S(insn, pc);
    }
    if ((insn & 0x0e00'0000u) == 0x0e00'0000u) {
      if (int op = DecodeCrypto(insn); op >= 0) {
        return op < 4 ? TranslateCryptoAes(insn, op) : TranslateCryptoSha(insn, op);
      }
      if (int op = DecodeSimdTail(insn); op >= 0) {
        return TranslateSimdTail(insn, op);
      }
      if (int op = DecodeSimdIntegerExtra(insn); op >= 0) {
        return TranslateSimdIntegerExtra(insn, op);
      }
      if (int op = DecodeIntegerVector(insn); op >= 0) {
        return TranslateIntegerVector(insn, op);
      }
    }
    if ((insn & 0xbfff'ec00u) == 0x0e21'6800u) return TranslateHalfConvert(insn);
    const uint32_t reduction = insn & 0xffff'fc00u;
    if (reduction == 0x6e30'f800u || reduction == 0x6eb0'f800u || reduction == 0x6e30'c800u ||
        reduction == 0x6eb0'c800u)
      return TranslateFpReduction(insn);
    // General SIMD integer operations used by software video decoders.
    if ((insn & 0xffe0'fc00u) == 0x4e00'1c00u) return TranslateInsGeneral(insn);
    if ((insn & 0xbf3f'fc00u) == 0x2e21'2800u) return TranslateVp9Narrow(insn, true);
    if ((insn & 0x9f3f'fc00u) == 0x0e21'4800u) return TranslateSaturatingNarrow(insn, true);
    if (((insn >> 19) & 15) && (insn & 0x9f80'f400u) == 0x0f00'9400u)
      return TranslateSaturatingNarrow(insn, false);
    const uint32_t narrow = insn & 0xbf80'fc00u;
    if (((insn >> 19) & 15) &&
        (narrow == 0x0f00'8400u || narrow == 0x0f00'8c00u || narrow == 0x2f00'8c00u))
      return TranslateVp9Narrow(insn, false);
    if (((insn >> 19) & 15) && (narrow == 0x0f00'2400u || narrow == 0x2f00'2400u ||
                                narrow == 0x0f00'3400u || narrow == 0x2f00'3400u))
      return TranslateRoundingShift(insn);
    const uint32_t same = insn & 0xbf20'fc00u;
    if (same == 0x0e20'0c00u || same == 0x2e20'0c00u || same == 0x0e20'2c00u ||
        same == 0x2e20'2c00u || same == 0x2e20'7400u || same == 0x2e20'6400u ||
        same == 0x2e20'1400u || same == 0x2e20'0400u || same == 0x2e20'3400u)
      return TranslateVp9ThreeSame(insn);
    if (same == 0x2e20'b400u) return TranslateSqrdmulh(insn, false);
    const uint32_t wide = insn & 0x9f20'fc00u;
    if (wide == 0x0e20'0000u || wide == 0x0e20'2000u || wide == 0x0e20'1000u ||
        wide == 0x0e20'3000u || wide == 0x0e20'8000u || wide == 0x0e20'a000u ||
        wide == 0x0e20'c000u)
      return TranslateVp9Wide(insn, false);
    const uint32_t indexed = insn & 0xbf00'f400u;
    if (indexed == 0x0f00'2000u || indexed == 0x0f00'6000u || indexed == 0x0f00'a000u ||
        indexed == 0x2f00'2000u || indexed == 0x2f00'6000u || indexed == 0x2f00'a000u)
      return TranslateVp9Wide(insn, true);
    if (indexed == 0x0f00'8000u) return TranslateMulIndexed(insn);
    if (indexed == 0x0f00'd000u) return TranslateSqrdmulh(insn, true);
    if ((insn & 0xbf3f'fc00u) == 0x2e20'2800u) return TranslateUaddlp(insn);
    if ((insn & 0xff80'fc00u) == 0x7f00'0400u && ((insn >> 22) & 1)) {
      const unsigned shift = 128 - ((insn >> 16) & 127);
      as_.LdD(Assembler::t0, Assembler::s8, VOffset((insn >> 5) & 31));
      if (shift == 64)
        as_.Move(Assembler::t0, Assembler::zero);
      else
        as_.SrliD(Assembler::t0, Assembler::t0, shift);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      StoreVectorResult(insn & ~(1u << 30), Assembler::vr0);
      return true;
    }
    if ((insn & 0xbf40'0000u) == 0x0d00'0000u) {
      if (!enable_guest_memory_) return false;
      return TranslateStLane(insn, pc);
    }
    if ((insn & 0xbf20'fc00u) == 0x2e20'4400u) return TranslateUshl(insn);
    if ((insn & 0xffe0'fc00u) == 0x7ee0'4400u) return TranslateUshl(insn);
    if ((insn & 0xbf20'fc00u) == 0x0e20'e000u) return TranslatePmull(insn);
    // Full scalar/vector DUP (MOV alias), including B/H/D lanes.
    if ((insn & 0xffe0'fc00u) == 0x5e00'0400u || (insn & 0xbfe0'fc00u) == 0x0e00'0400u ||
        (insn & 0xbfe0'fc00u) == 0x0e00'0c00u) {
      return TranslateFullDup(insn);
    }
    // ZIP/UZP/TRN across all legal element sizes, both vector widths.
    if ((insn & 0xbf20'8c00u) == 0x0e00'0800u) {
      return TranslateFullPermute(insn);
    }
    if ((insn & 0xbf80'fc00u) == 0x2f00'a400u && ((insn >> 19) & 15)) {
      const unsigned immh = (insn >> 19) & 15;
      if (!immh || (immh & 8)) return false;
      const unsigned size = 31 - __builtin_clz(immh);
      LoadV((insn >> 5) & 31, Assembler::vr1);
      if (insn & (1u << 30)) as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
      WidenUnsigned(Assembler::vr0, Assembler::vr1, size, ((insn >> 16) & 127) - (8u << size));
      StoreV(insn & 31, Assembler::vr0);
      return true;
    }
    if ((insn & 0xbf20'fc00u) == 0x2e20'1000u || (insn & 0xbf20'fc00u) == 0x2e20'3000u ||
        (insn & 0xbf20'fc00u) == 0x2e20'8000u || (insn & 0xbf20'fc00u) == 0x2e20'c000u) {
      return TranslateUnsignedWide(insn);
    }
    if ((insn & 0x9f20'fc00u) == 0x0e20'9400u || (insn & 0xbf20'fc00u) == 0x0e20'bc00u ||
        (insn & 0xbf3f'fc00u) == 0x2e20'b800u) {
      return TranslateIntegerMisc(insn);
    }
    if ((insn & 0xffe0'8400u) == 0x6e00'0400u) {
      return TranslateInsElement(insn);
    }
    // INS Vd.S[index], Wn (MOV alias).
    if ((insn & 0xffe0'fc00u) == 0x4e00'1c00u && (((insn >> 16) & 7) == 4)) {
      return TranslateInsSFromGeneral(insn);
    }
    if ((insn & 0xbfe0'fc00u) == 0x0e00'0400u) {
      return TranslateDupElement2S4S(insn);
    }
    // Scalar MOV Sd, Vn.S[index] is the scalar DUP (element) encoding.
    if ((insn & 0xffe0'fc00u) == 0x5e00'0400u && (((insn >> 16) & 7) == 4)) {
      return TranslateMovSFromElement(insn);
    }
    // DUP Vd.16B, Wn.  This is the hottest SIMD-copy form in the current
    // Unity workload.  Keep the initial LA64 implementation deliberately
    // narrow until the other lane widths have independent validation.
    if ((insn & 0xffff'fc00u) == 0x4e01'0c00u) {
      return TranslateDup16B(insn);
    }
    if ((insn & 0xbfff'fc00u) == 0x0e04'0c00u) {
      return TranslateDup2S4S(insn);
    }
    if ((insn & 0xbfe0'fc00u) == 0x0e00'3c00u) {
      return TranslateUmov(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x4e04'0400u) {
      return TranslateDup4SFromElement(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x4e08'0c00u) {
      return TranslateDup2D(insn);
    }
    if ((insn & 0xbfe0'8400u) == 0x2e00'0000u) {
      return TranslateExt(insn);
    }
    if ((insn & 0xbf3f'fc00u) == 0x0e20'0800u) {
      return TranslateVectorRev64(insn);
    }
    if ((insn & 0xbf3f'fc00u) == 0x2e20'0800u) {
      return TranslateVectorRev32(insn);
    }
    if ((insn & 0xbf20'fc00u) == 0x2e20'a400u) {
      return TranslateUmaxp(insn);
    }
    // TBL Vd.16B, {Vn.16B ... V(n+len).16B}, Vm.16B.  HEVC's NEON
    // deblocking filters use the four-register form in their innermost byte
    // permutation loop.  TBX and the 8-byte form remain in the interpreter.
    // Bit 21 distinguishes TBL from widening/narrowing arithmetic such as
    // ADDHN2. It is not part of Rm or the table length.
    if ((insn & 0xbfe0'8c00u) == 0x0e00'0000u) {
      return TranslateTbl16B(insn);
    }
    if ((insn & 0xbfe0'fc00u) == 0x0e60'1c00u) {
      return TranslateBicVector(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x2e60'1c00u) {
      return TranslateBsl8B(insn);
    }
    if ((insn & 0xbfe0'fc00u) == 0x0e20'1c00u) {
      return TranslateVectorLogical(insn, 0);
    }
    if ((insn & 0xbfe0'fc00u) == 0x0ea0'1c00u) {
      return TranslateVectorLogical(insn, 1);
    }
    // EOR Vd.{8B,16B}, Vn.{8B,16B}, Vm.{8B,16B}.  Resource verification in
    // UE4 uses the 8-byte form in a very hot loop.  Q=0 still clears the
    // destination's upper 64 bits, as required for every 64-bit AdvSIMD write.
    if ((insn & 0xbfe0'fc00u) == 0x2e20'1c00u) {
      return TranslateVectorLogical(insn, 2);
    }
    // BSL Vd.16B, Vn.16B, Vm.16B uses the old Vd as its bit mask.  Restrict
    // the first lowering to the full-width form observed in Unity.
    if ((insn & 0xffe0'fc00u) == 0x6e60'1c00u) {
      return TranslateBsl16B(insn);
    }
    // Concrete interpreter entries from the Unity loading profile.  Keep
    // the first lowering to audited 32-bit lanes and full-width FMAX.
    if ((insn & 0xbfe0'fc00u) == 0x0f20'5400u || (insn & 0xbfe0'fc00u) == 0x2f20'0400u) {
      return TranslateVectorShift32(insn);
    }
    if ((insn & 0xbfe0'fc00u) == 0x0ea0'8c00u) {
      return TranslateCmtst32(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x4e20'f400u) {
      return TranslateFmax4S(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x4ea0'8400u) {
      return TranslateVectorAddSub4S(insn, false);  // ADD
    }
    if ((insn & 0xffe0'fc00u) == 0x4ee0'8400u) {
      return TranslateVectorAdd2D(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x6ea0'8400u) {
      return TranslateVectorAddSub4S(insn, true);  // SUB
    }
    // NEG Vd.{2S,4S}, Vn.{2S,4S}.  The 2S form is another dominant UE4
    // resource-analysis fallback.  Lower it to a packed subtract from zero.
    if ((insn & 0xbfff'fc00u) == 0x2ea0'b800u) {
      return TranslateVectorNeg32(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x4ea0'9c00u) {
      return TranslateVectorMulAcc4S(insn, 0);  // MUL
    }
    if ((insn & 0xffe0'fc00u) == 0x4ea0'9400u) {
      return TranslateVectorMulAcc4S(insn, 1);  // MLA
    }
    if ((insn & 0xffe0'fc00u) == 0x6ea0'9400u) {
      return TranslateVectorMulAcc4S(insn, 2);  // MLS
    }
    // SSHLL/SSHLL2 Vd.4S, Vn.4H/8H, #shift.  These widening shifts are hot in
    // HEVC inverse transforms.  immh=001x selects the 16-to-32-bit form.
    if ((insn & 0xbf80'fc00u) == 0x0f00'a400u && (((insn >> 19) & 0xeu) == 0x2u)) {
      return TranslateSshll4S(insn);
    }
    // SSHLL/SSHLL2 Vd.8H, Vn.8B/16B, #shift.  Unity texture and resource
    // conversion uses the zero-shift form as a signed byte unpack.
    if ((insn & 0xbf80'fc00u) == 0x0f00'a400u && (((insn >> 19) & 0xfu) == 0x1u)) {
      return TranslateSshll8H(insn);
    }
    // USHLL Vd.4S, Vn.4H, #shift.  The unsigned LSX widening shift has the
    // same low-half source selection and zero-extension semantics.
    if ((insn & 0xff80'fc00u) == 0x2f00'a400u && (((insn >> 19) & 0xeu) == 0x2u)) {
      return TranslateUshll4S(insn);
    }
    if ((insn & 0xbf3f'fc00u) == 0x0e21'2800u && ((insn >> 22) & 3) != 3) {
      return TranslateXtn(insn);
    }
    // SQRSHRN/SQRSHRN2 Vd.4H/8H, Vn.4S, #shift.  LSX performs the same
    // rounding signed-saturating narrow; the Q form additionally preserves
    // Vd's low 64 bits and inserts the narrowed lanes into the high half.
    if ((insn & 0xbf80'fc00u) == 0x0f00'9c00u && (((insn >> 19) & 0xeu) == 0x2u)) {
      return TranslateSqrshrn4H(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x4ea0'f800u) {
      return TranslateFabs4S(insn);
    }
    if ((insn & 0xbfff'fc00u) == 0x2ea0'f800u) {
      return TranslateFneg2S4S(insn);
    }
    if ((insn & 0xbf3f'fc00u) == 0x2e30'3800u) {
      return TranslateUaddlv(insn);
    }
    if ((insn & 0xbf3f'fc00u) == 0x0e31'b800u) {
      return TranslateUaddlv(insn, true);
    }
    if ((insn & 0xbfff'fc00u) == 0x0e20'5800u) {
      return TranslateCnt8B16B(insn);
    }
    // 32-bit lane permutations.  These are common in Unity math and texture
    // conversion code.  The scalar implementation preserves all source lanes
    // before writing Vd, so register aliases have the architectural behavior.
    if ((insn & 0xffe0'fc00u) == 0x4e80'1800u) {
      return TranslatePermute4S(insn, 0);  // UZP1
    }
    if ((insn & 0xffe0'fc00u) == 0x4e80'7800u) {
      return TranslatePermute4S(insn, 1);  // ZIP2
    }
    if ((insn & 0xffe0'fc00u) == 0x4e80'2800u) {
      return TranslatePermute4S(insn, 2);  // TRN1
    }
    if ((insn & 0xffe0'fc00u) == 0x4e80'6800u) {
      return TranslatePermute4S(insn, 5);  // TRN2
    }
    if ((insn & 0xffe0'fc00u) == 0x4e80'5800u) {
      return TranslatePermute4S(insn, 3);  // UZP2
    }
    if ((insn & 0xffe0'fc00u) == 0x4e80'3800u) {
      return TranslatePermute4S(insn, 4);  // ZIP1
    }
    if ((insn & 0xffe0'fc00u) == 0x0e80'3800u) {
      return TranslateZip1_2S(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x0e80'7800u) {
      return TranslateZip2_2S(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x4ec0'7800u) {
      return TranslateZip2D(insn);
    }
    // FMOV Vd.2S/4S/2D, #imm uses ARM's compact VFP immediate expansion.
    // Cover the complete legal immediate space rather than enumerating the
    // constants seen in individual applications.
    if ((insn & 0xbff8'fc00u) == 0x0f00'f400u || (insn & 0xfff8'fc00u) == 0x6f00'f400u) {
      return TranslateVectorFmovImmediate(insn);
    }
    // Integer modified immediates (MOVI/MVNI). Odd cmodes below 12 encode
    // ORR/BIC, whose read-modify-write semantics are deliberately separate.
    if ((insn & 0x9ff8'0c00u) == 0x0f00'0400u) {
      return TranslateModifiedImmediate(insn);
    }
    // Bit 23 distinguishes FMLA (0) from FMLS (1). Bit 22 must be zero:
    // this lowering only handles 4S, while 2D uses the interpreter.
    if ((insn & 0xffe0'fc00u) == 0x4e20'cc00u || (insn & 0xffe0'fc00u) == 0x4ea0'cc00u) {
      return TranslateFmlaFmls4S(insn);
    }
    // Scalar FP arithmetic is pervasive in Unity startup code.  Use scalar
    // LA64 operations so inactive SIMD lanes cannot raise spurious FP flags.
    if ((insn & 0xff20'0c00u) == 0x1e20'0800u) {
      return TranslateScalarFpBinary(insn, pc);
    }
    if ((insn & 0xff00'0000u) == 0x1f00'0000u) {
      return TranslateScalarFmadd(insn);
    }
    if ((insn & 0xff20'0c00u) == 0x1e20'0c00u) {
      return TranslateScalarFcsel(insn);
    }
    if ((insn & 0xffbf'fc00u) == 0x1e21'c000u ||  // FSQRT S/D
        (insn & 0xffff'fc00u) == 0x1e62'4000u ||  // FCVT S,D
        (insn & 0xffff'fc00u) == 0x1e22'c000u ||  // FCVT D,S
        (insn & 0xbfff'fc00u) == 0x0e61'6800u ||  // FCVTN/2 S,D
        (insn & 0xbfff'fc00u) == 0x0e61'7800u) {  // FCVTL/2 D,S
      return TranslateUnaryFp(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x1e22'c000u) {
      return TranslateFcvtDS(insn);
    }
    if ((insn & 0x7fbe'0000u) == 0x1e18'0000u) {
      const unsigned fractional = 64 - ((insn >> 10) & 63);
      if (!(insn & (1u << 31)) && fractional > 32) return false;
      return TranslateVectorFcvtToInt(insn, true, fractional);
    }
    if ((insn & 0x7fbe'fc00u) == 0x1e38'0000u) {
      if (!(insn & 0x8040'0000u)) return TranslateScalarFcvtWS(insn);
      return TranslateVectorFcvtToInt(insn, true);
    }
    if ((insn & 0xffa0'fc07u) == 0x1e20'2000u) {
      return TranslateFpCompare(insn, false);
    }
    if ((insn & 0xffa0'0c00u) == 0x1e20'0400u) {
      return TranslateFpCompare(insn, true);
    }
    if ((insn & 0xffa0'1fe0u) == 0x1e20'1000u) {
      return TranslateFmovImmediate(insn);
    }
    if ((insn & 0x9fbf'fc00u) == 0x0ea1'b800u) {
      return TranslateVectorFcvtToInt(insn);
    }
    // FADDP shares the broad FADD opcode pattern, so recognize its 2S form
    // before the generic vector floating-point matcher.
    if ((insn & 0xffe0'fc00u) == 0x2e20'd400u) {
      return TranslateFaddp2S(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x2ea0'f400u) {
      return TranslateFminp2S(insn);
    }
    // AdvSIMD floating-point add/sub and mul/div.  Q and size select 2S/4S/2D;
    // half-precision encodings remain in the interpreter.
    if ((insn & 0xbfa0'fc00u) == 0x0e20'd400u) {
      return TranslateVectorFpBinary(insn, 2);  // FADD
    }
    if ((insn & 0xbfa0'fc00u) == 0x0ea0'd400u) {
      return TranslateVectorFpBinary(insn, 3);  // FSUB
    }
    if ((insn & 0xbfa0'fc00u) == 0x0ea0'f400u) {
      return TranslateVectorFmin(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x4ea0'd800u) {
      return TranslateFcmeq4SZero(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x4e20'e400u) {
      return TranslateFcmeq4S(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x7ea0'd400u) {
      return TranslateFabdS(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x6e20'e400u) {
      return TranslateFcmge4S(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x6ea0'e400u) {
      return TranslateFcmgt4S(insn);
    }
    if ((insn & 0xbf20'fc00u) == 0x2e20'8c00u || (insn & 0xbf3f'fc00u) == 0x0e20'9800u ||
        (insn & 0xffe0'fc00u) == 0x7ee0'8c00u || (insn & 0xffff'fc00u) == 0x5ee0'9800u) {
      return TranslateCmeq(insn);
    }
    if ((insn & 0xbf20'fc00u) == 0x2e20'3c00u) {
      return TranslateCmhs(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x4ea0'3400u) {
      return TranslateCmgt4S(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x0ea0'a400u || (insn & 0xffe0'fc00u) == 0x0ea0'ac00u) {
      return TranslateSignedMinMaxPair2S(insn);
    }
    if ((insn & 0xbfff'fc00u) == 0x0e21'd800u) {
      return TranslateScvtf2S4S(insn);
    }
    if ((insn & 0xffbf'fc00u) == 0x5e21'd800u) {
      return TranslateScvtfScalarVector(insn);
    }
    if ((insn & 0xffbf'fc00u) == 0x7e21'd800u) {
      return TranslateUcvtfScalarVector(insn);
    }
    if ((insn & 0x7fbf'fc00u) == 0x1e22'0000u) {
      return TranslateScvtfScalarGeneral(insn);
    }
    if ((insn & 0x7fbf'fc00u) == 0x1e23'0000u) {
      return TranslateUcvtfScalarGeneral(insn);
    }
    // Fixed-point SCVTF/UCVTF: S/D destinations, W/X sources. For W,
    // scale[5] must be set (fractional bits 1..32); X permits 1..64.
    if ((insn & 0x7fbe'0000u) == 0x1e02'0000u) {
      const unsigned fractional_bits = 64 - ((insn >> 10) & 63);
      if (!(insn & (1u << 31)) && fractional_bits > 32) return false;
      return (insn & (1u << 16)) ? TranslateUcvtfScalarGeneral(insn, fractional_bits)
                                 : TranslateScvtfScalarGeneral(insn, fractional_bits);
    }
    if ((insn & 0xbf20'fc00u) == 0x2e20'dc00u) {
      return TranslateVectorFpBinary(insn, 0);  // FMUL
    }
    if ((insn & 0xbf20'fc00u) == 0x2e20'fc00u) {
      return TranslateVectorFpBinary(insn, 1);  // FDIV
    }
    if ((insn & 0xffff'fc00u) == 0x6e21'd800u) {
      return TranslateUcvtf4S(insn);
    }
    if ((insn & 0xffc0'f400u) == 0x4f80'1000u) {
      return TranslateFmla4SByElement(insn);
    }
    if ((insn & 0xbfc0'f400u) == 0x0f80'9000u) {
      return TranslateFmul2S4SByElement(insn);
    }
    if ((insn & 0xffc0'f400u) == 0x5f80'9000u) {
      return TranslateFmulSByElement(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x1e21'4000u || (insn & 0xffff'fc00u) == 0x1e61'4000u ||
        (insn & 0xffff'fc00u) == 0x1e20'c000u || (insn & 0xffff'fc00u) == 0x1e60'c000u) {
      return TranslateScalarFabsFneg(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x1e20'4000u) {
      return TranslateFmovS(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x1e60'4000u) {
      return TranslateFmovD(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x1e27'0000u) {
      return TranslateFmovSFromW(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x9e67'0000u) {
      return TranslateFmovDFromX(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x1e26'0000u) {
      return TranslateFmovWFromS(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x9e66'0000u) {
      return TranslateFmovXFromD(insn);
    }
    if ((insn & 0xffff'fc00u) == 0x4e04'0c00u) {
      return TranslateDup4S(insn);
    }
    if ((insn & 0x1fe0'0800u) == 0x1a80'0000u) {
      return TranslateConditionalSelect(insn);
    }
    if ((insn & 0x1fe0'fc00u) == 0x1a00'0000u) {
      return TranslateAdc(insn);
    }
    if ((insn & 0x3fe0'0410u) == 0x3a40'0000u) {
      return TranslateConditionalCompare(insn);
    }
    if ((insn & 0x7fe0'0000u) == 0x1b00'0000u) {
      return TranslateMultiplyAddSub(insn);
    }
    if ((insn & 0xff60'0000u) == 0x9b20'0000u) {
      return TranslateMultiplyAddSubLong(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x9bc0'7c00u) {
      return TranslateUmulh(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x9b40'7c00u) {
      return TranslateSmulh(insn);
    }
    if ((insn & 0xffe0'fc00u) == 0x9ba0'7c00u) {
      return TranslateUmull(insn);
    }
    if ((insn & 0x7fff'0000u) == 0x5ac0'0000u) {
      return TranslateIntegerUnary(insn);
    }
    if ((insn & 0x7fe0'fc00u) == 0x1ac0'2000u || (insn & 0x7fe0'fc00u) == 0x1ac0'2400u ||
        (insn & 0x7fe0'fc00u) == 0x1ac0'2800u || (insn & 0x7fe0'fc00u) == 0x1ac0'2c00u ||
        (insn & 0x7fe0'fc00u) == 0x1ac0'0800u || (insn & 0x7fe0'fc00u) == 0x1ac0'0c00u) {
      return TranslateDataProcessingTwoSource(insn);
    }
    if ((insn & 0x7c00'0000u) == 0x1400'0000u) {
      TranslateBranchImmediate(insn, pc);
      region_end_reached_ = true;
      return true;
    }
    if ((insn & 0x7e00'0000u) == 0x3400'0000u) {
      TranslateCompareAndBranch(insn, pc);
      return true;
    }
    if ((insn & 0x7e00'0000u) == 0x3600'0000u) {
      TranslateTestAndBranch(insn, pc);
      return true;
    }
    if ((insn & 0xff00'0010u) == 0x5400'0000u) {
      TranslateConditionalBranch(insn, pc);
      return true;
    }
    if ((insn & 0xffff'fc1fu) == 0xd61f'0000u || (insn & 0xffff'fc1fu) == 0xd63f'0000u ||
        (insn & 0xffff'fc1fu) == 0xd65f'0000u) {
      TranslateBranchRegister(insn, pc);
      region_end_reached_ = true;
      return true;
    }
    // MRS Xt, TPIDR_EL0 reads the guest thread pointer, which Berberis keeps
    // explicitly in ThreadState instead of the host's architectural TP.
    if ((insn & 0xffff'ffe0u) == 0xd53b'd040u) {
      uint32_t rt = insn & 31;
      as_.LdD(Assembler::t0, Assembler::s8, kTlsOffset);
      StoreXOrDiscard(rt, Assembler::t0);
      return true;
    }
    // ARM barriers become LoongArch DBAR.  DMB options only narrow the shareability
    // domain; DBAR 0 is the conservative full-system ordering required here.
    if ((insn & 0xffff'f0ffu) == 0xd503'30bfu) {
      as_.Dbar(0);
      return true;
    }
    // Berberis models the guest exclusive monitor in ThreadState.  Generated
    // LDXR does not leave a host LL reservation live across guest instructions.
    if ((insn & 0xffff'f0ffu) == 0xd503'305fu) {
      as_.StD(Assembler::zero,
              Assembler::s8,
              offsetof(ThreadState, cpu) + offsetof(CPUState, reservation_address));
      return true;
    }
    // AArch64 HINT instructions are architectural no-ops for binary
    // translation.  This includes NOP, YIELD/WFE/WFI, PAC/AUT hints and BTI.
    if ((insn & 0xffff'f01fu) == 0xd503'201fu) {
      if (insn == 0xd503'201fu) PreserveLbtFlags();  // Audited NOP only.
      return true;
    }
    return false;
  }

  void BeginInstruction(GuestAddr pc) {
    // Expire by default. Only explicitly audited lowerings may carry the fact
    // onward; unknown effects, guest memory, helpers and control flow stop it.
    lbt_condition_flags_ = lbt_next_flags_;
    lbt_next_flags_ = LbtFlags::kNone;
    if (lbt_entry_plan_) {
      for (const auto& edge : lbt_entry_plan_->backedges) {
        if (edge.second == pc) lbt_condition_flags_ = LbtFlags::kNone;
      }
    }
    for (const auto& entry : forward_code_labels_) {
      if (entry.guest_pc == pc) {
        lbt_condition_flags_ = LbtFlags::kNone;
        ResetIntegerIRTemporary();
      }
    }
    if (x_register_usage_) x_register_usage_->instruction_pc = pc;
    if (pc == next_block_pc_) {
      block_start_pc_ = pc;
    }
    // Initial loads dominate every use in a straight-line block. Labels bind
    // after them, and loop-crossed loads have been hoisted before the target.
    // Regions with forward edges load all mapped GPRs at entry, including
    // write-first registers, so skipped definitions never leave a stale cache.
    EmitInitialXLoads(pc);
    Assembler::Label* label = nullptr;
    for (const auto& entry : forward_code_labels_) {
      if (entry.guest_pc == pc) label = entry.label;
    }
    if (!label) label = as_.MakeLabel();
    local_code_labels_.push_back({pc, label});
    as_.Bind(label);
  }

  void Exit(GuestAddr pc) {
    FlushDeferredWrites();
    SetGuestPc(pc);
    if (allow_dispatch_ && config::kLinkJumpsBetweenRegions) {
      Assembler::Label* pending_signal = as_.MakeLabel();
      as_.LdBU(Assembler::t0,
               Assembler::s8,
               static_cast<int32_t>(offsetof(ThreadState, pending_signals_status)));
      as_.AddiD(Assembler::t1, Assembler::zero, kPendingSignalsPresent);
      as_.Beq(Assembler::t0, Assembler::t1, *pending_signal);

      const uint32_t slot_load = as_.pc();
      const uint64_t slot = DispatchSlotAddress(pc);
      LiReference(Assembler::t0, slot, CodeReferenceKind::kDispatchSlot, pc - start_pc_);
      as_.LdD(Assembler::t0, Assembler::t0, 0);
      as_.Jirl(Assembler::zero, Assembler::t0, 0);
      if (!symbolic_references_) machine_code_->AddDispatchSlotLoad(slot_load, slot);

      as_.Bind(pending_signal);
    }
    ExitGeneratedCode();
  }

  void ExitGeneratedCode(GuestAddr pc) {
    SetGuestPc(pc);
    ExitGeneratedCode();
  }

  void ExitGeneratedCode() {
    LiHost(Assembler::t0, kEntryExitGeneratedCode);
    as_.Jirl(Assembler::zero, Assembler::t0, 0);
  }

  void EnableCompactDispatch(bool enabled) { compact_dispatch_ = enabled; }
  void EnableReturnCache(bool enabled) { return_cache_ = enabled; }

  void ExitIndirect(Register target, bool is_return = false) {
    if (target != Assembler::s7) {
      as_.Move(Assembler::s7, target);
    }
    if (!allow_dispatch_ || !config::kLinkJumpsBetweenRegions) {
      ExitGeneratedCode();
      return;
    }

    Assembler::Label* pending_signal = as_.MakeLabel();
    as_.LdBU(Assembler::t0,
             Assembler::s8,
             static_cast<int32_t>(offsetof(ThreadState, pending_signals_status)));
    as_.AddiD(Assembler::t1, Assembler::zero, kPendingSignalsPresent);
    as_.Beq(Assembler::t0, Assembler::t1, *pending_signal);

    const bool cache_return = is_return && return_cache_;
    constexpr size_t cache_offset = offsetof(ThreadState, return_cache);
    static_assert(cache_offset + sizeof(ThreadState::return_cache) <= 2048);
    Assembler::Label* return_miss = cache_return ? as_.MakeLabel() : nullptr;
    if (cache_return) {
      // Normalize only as the authoritative directory does. A region hit
      // reuses its allocated child table, not a target or executable address.
      as_.BstrpickD(Assembler::t4, Assembler::s7, 47, 24);
      as_.LdD(Assembler::t3, Assembler::s8, cache_offset);
      as_.LdD(Assembler::t2, Assembler::s8, cache_offset + 8);
      as_.Bne(Assembler::t3, Assembler::t4, *return_miss);
      as_.BstrpickD(Assembler::t1, Assembler::s7, 23, 0);
      as_.AlslD(Assembler::t1, Assembler::t1, Assembler::t2, 3);
      as_.LdD(Assembler::t0, Assembler::t1, 0);
      as_.Jirl(Assembler::zero, Assembler::t0, 0);
      as_.Bind(return_miss);
    }

    // TranslationCache is a two-level table indexed by the low 48 bits of
    // the guest PC: bits 47:24 select a child table and bits 23:0 select its
    // HostCodeAddr slot.  Masking both halves matches TableOfTables::SplitKey
    // and also ignores PAC/TBI bits carried by an indirect branch target.
    if (compact_dispatch_) {
      // BSTRPICK both strips pointer tags and extracts a table index. ALSL
      // combines the pointer scaling/addition, retaining both live table loads
      // so invalidation and concurrent publication keep exactly the old ABI.
      as_.BstrpickD(Assembler::t2, Assembler::s7, 47, 24);
      LiReference(Assembler::t3, DispatchTableAddress(), CodeReferenceKind::kDispatchTable, 0);
      as_.AlslD(Assembler::t2, Assembler::t2, Assembler::t3, 3);
      as_.LdD(Assembler::t2, Assembler::t2, 0);
      as_.BstrpickD(Assembler::t1, Assembler::s7, 23, 0);
      as_.AlslD(Assembler::t1, Assembler::t1, Assembler::t2, 3);
      as_.LdD(Assembler::t0, Assembler::t1, 0);
    } else {
      constexpr uint64_t kTableIndexMask = (uint64_t{1} << 24) - 1;
      as_.Li(Assembler::t1, kTableIndexMask);
      as_.SrliD(Assembler::t2, Assembler::s7, 24);
      as_.And(Assembler::t2, Assembler::t2, Assembler::t1);
      as_.SlliD(Assembler::t2, Assembler::t2, 3);
      LiReference(Assembler::t3, DispatchTableAddress(), CodeReferenceKind::kDispatchTable, 0);
      as_.AddD(Assembler::t2, Assembler::t2, Assembler::t3);
      as_.LdD(Assembler::t2, Assembler::t2, 0);

      as_.And(Assembler::t1, Assembler::s7, Assembler::t1);
      as_.SlliD(Assembler::t1, Assembler::t1, 3);
      as_.AddD(Assembler::t1, Assembler::t1, Assembler::t2);
      as_.LdD(Assembler::t0, Assembler::t1, 0);
    }
    if (cache_return) {
      Assembler::Label* dispatch = as_.MakeLabel();
      // A non-default entry proves this is an allocated child table. Child
      // tables live for the lifetime of TranslationCache; invalidation only
      // replaces their slot values. Never retain a shared default-table slot.
      LiHost(Assembler::t3, kEntryNotTranslated);
      as_.Beq(Assembler::t0, Assembler::t3, *dispatch);
      as_.StD(Assembler::t2, Assembler::s8, cache_offset + 8);
      as_.StD(Assembler::t4, Assembler::s8, cache_offset);
      as_.Bind(dispatch);
    }
    as_.Jirl(Assembler::zero, Assembler::t0, 0);

    as_.Bind(pending_signal);
    ExitGeneratedCode();
  }

  void EmitSelfProfiling(const LiteTranslateParams& params) {
    CHECK(params.counter_location);
    *params.counter_location = 0;
    profile_counter_location_ = params.counter_location;
    profile_counter_threshold_ = params.counter_threshold;
    profile_threshold_callback_ = params.counter_threshold_callback;
    profile_hot_exit_ = as_.MakeLabel();

    EmitSelfProfilingCounter(profile_hot_exit_);
  }

  void EmitSelfProfilingCounter(Assembler::Label* hot_exit) {
    LiReference(Assembler::t0,
                reinterpret_cast<uint64_t>(profile_counter_location_),
                CodeReferenceKind::kCounter,
                0);
    as_.LdWU(Assembler::t1, Assembler::t0, 0);
    as_.AddiD(Assembler::t1, Assembler::t1, 1);
    as_.StW(Assembler::t1, Assembler::t0, 0);
    as_.Li(Assembler::t2, profile_counter_threshold_);
    as_.Bltu(Assembler::t2, Assembler::t1, *hot_exit);
  }

  void Finalize() {
    CHECK_EQ(dirty_x_ | dirty_v_, 0u);
    CHECK(!defer_current_writes_);
    CHECK(!fp_environment_active_);
    CHECK_EQ(next_x_load_, pending_x_loads_.size());
    costs_.Area(CodeArea::kFpCold);
    // Keep NaN/FZ handling out of the sequential FP comparison hot path.
    for (const auto& entry : pending_fp_compares_) EmitFpCompareSpecial(entry);
    // Register-independent leaf bodies: t0 holds input/result and ra the
    // return address. Each site commits through its own cache-aware StoreX.
    std::array<Assembler::Label*, 2> scalar_fcvt_bodies{};
    for (const auto& entry : pending_scalar_fcvts_) {
      const unsigned uns = (entry.insn >> 16) & 1;
      auto*& body = scalar_fcvt_bodies[uns];
      if (!body) body = as_.MakeLabel();
      as_.Bind(entry.special);
      as_.LdWU(Assembler::t0, Assembler::s8, VOffset((entry.insn >> 5) & 31));
      as_.Bl(*body);
      StoreXOrDiscard(entry.insn & 31, Assembler::t0);
      as_.B(*entry.done);
    }
    for (unsigned uns = 0; uns < scalar_fcvt_bodies.size(); ++uns) {
      if (!scalar_fcvt_bodies[uns]) continue;
      as_.Bind(scalar_fcvt_bodies[uns]);
      TranslateVectorFcvtToInt(0x1e380000u | (uns << 16), true, 0, true);
      as_.Jirl(Assembler::zero, Assembler::ra, 0);
    }
    std::array<Assembler::Label*, 2> fp_resumes{};
    for (const auto& entry : pending_math_fp_) {
      value_fp_ = entry.value_bindings;
      as_.Bind(entry.special);
      if (entry.fp_span) {
        // This snapshot belongs to the failed instruction, not Finalize's
        // final compiler state. Never include its uncommitted result/causes.
        EmitWritebackSnapshot(entry.dirty_x, entry.dirty_v);
        EmitCloseFpEnvironment();
      }
      LoadMathFpInputs(entry.insn);
      if (entry.insn.indexed) {
        // Normalize only the slow-call operand. Preserve unselected lanes and
        // guest registers; the shared body reads the selected value at lane 0.
        if (entry.insn.element)
          as_.VbsrlV(Assembler::vr10, Assembler::vr10, entry.insn.element * (entry.insn.width / 8));
      }
      as_.Bl(*entry.body);
      if (entry.fp_span) {
        auto*& resume = fp_resumes[IsReusableSGuard(entry.insn)];
        if (!resume) resume = as_.MakeLabel();
        as_.Bl(*resume);
      } else {
        StoreV(entry.insn.rd, Assembler::vr12);
      }
      as_.B(*entry.done);
    }
    value_fp_.reset();
    for (unsigned guards = 0; guards < fp_resumes.size(); ++guards) {
      if (!fp_resumes[guards]) continue;
      as_.Bind(fp_resumes[guards]);
      // The slow body result must be copied before restoring guard constants.
      // Opening the environment clears a6, so unchanged NaNs are rechecked.
      EmitOpenFpEnvironment();
      as_.VorV(Assembler::vr0, Assembler::vr12, Assembler::vr12);
      if (guards) EmitSGuardConstants();
      as_.Jirl(Assembler::zero, Assembler::ra, 0);
    }
    // Register-independent leaf routines are shared within the region. They
    // neither call helpers nor exit generated code, and clobber only ordinary
    // temporaries. The generated-code entry saved the host return address on
    // its frame, so $ra is available for these local calls. Relative BL/JIRL
    // also remains valid after persistent-cache relocation.
    for (const auto& body : math_fp_bodies_) {
      as_.Bind(body.label);
      EmitMathFpLanes(body.insn);
      as_.Jirl(Assembler::zero, Assembler::ra, 0);
    }
    for (unsigned i = 0; i < half_slow_bodies_.size(); ++i) {
      if (!half_slow_bodies_[i]) continue;
      as_.Bind(half_slow_bodies_[i]);
      EmitHalfSlowBody(i);
      as_.Jirl(Assembler::zero, Assembler::ra, 0);
    }
    for (unsigned i = 0; i < reduction_slow_bodies_.size(); ++i) {
      if (!reduction_slow_bodies_[i]) continue;
      as_.Bind(reduction_slow_bodies_[i]);
      EmitReductionSlowBody(i);
      as_.Jirl(Assembler::zero, Assembler::ra, 0);
    }
    // Memory faults are exceptional.  Keep their recovery exits after the
    // normal region body so successful loads and stores neither branch over
    // cold code nor pull it into the hot I-cache footprint.
    costs_.Area(CodeArea::kRecovery);
    for (const PendingRecoveryExit& exit : pending_recovery_exits_) {
      as_.Bind(exit.label);
      EmitWritebackSnapshot(exit.dirty_x, exit.dirty_v);
      if (exit.fp_environment) EmitCloseFpEnvironment();
      ExitGeneratedCode(exit.guest_pc);
    }
    // A taken backward edge stays inside generated code.  Poll signals on
    // every backedge, and count loop iterations in first-tier regions so a
    // hot internal loop still triggers second-tier translation.
    costs_.Area(CodeArea::kControl);
    for (const PendingLocalBackedge& edge : pending_local_backedges_) {
      as_.Bind(edge.stub_label);
      Assembler::Label* backedge_hot_exit = nullptr;
      if (profile_hot_exit_) {
        backedge_hot_exit = as_.MakeLabel();
        EmitSelfProfilingCounter(backedge_hot_exit);
      }
      as_.LdBU(Assembler::t0,
               Assembler::s8,
               static_cast<int32_t>(offsetof(ThreadState, pending_signals_status)));
      as_.AddiD(Assembler::t1, Assembler::zero, kPendingSignalsPresent);
      as_.Beq(Assembler::t0, Assembler::t1, *GetStaticExitLabel(edge.target_pc));
      as_.B(*edge.target_label);
      if (backedge_hot_exit) {
        as_.Bind(backedge_hot_exit);
        SetGuestPc(edge.target_pc);
        as_.B(*profile_hot_exit_);
      }
    }
    // Keep taken conditional edges out of the sequentially executed body.
    // Besides improving I-cache density, one shared stub is enough when
    // several branches in a region target the same guest address.
    for (const PendingStaticExit& exit : pending_static_exits_) {
      as_.Bind(exit.label);
      Exit(exit.target);
    }
    if (profile_hot_exit_) {
      as_.Bind(profile_hot_exit_);
      LiHost(Assembler::t0, reinterpret_cast<uint64_t>(profile_threshold_callback_));
      as_.Jirl(Assembler::zero, Assembler::t0, 0);
    }
    as_.Finalize();
    costs_.Finish();
  }
  bool region_end_reached() const { return region_end_reached_; }

 private:
  bool RuntimeBoundary(GuestAddr pc, LiteRuntimeOperation operation) {
    // a1 already holds the operand; a2 describes the operation. Tail-enter a
    // static ABI stub, never call C++ with live guest register caches.
    SetGuestPc(pc);
    as_.LiOptimized(Assembler::a2, static_cast<uint64_t>(operation));
    auto* entry = allow_dispatch_ && config::kLinkJumpsBetweenRegions
                      ? berberis_entry_LiteRuntime
                      : berberis_entry_LiteRuntimeAndExit;
    LiHost(Assembler::t0, reinterpret_cast<uint64_t>(entry));
    as_.Jirl(Assembler::zero, Assembler::t0, 0);
    region_end_reached_ = true;
    return true;
  }

  std::optional<bool> TranslateSystemBoundary(uint32_t insn, GuestAddr pc) {
    if ((insn & 0xffe0001fu) == 0xd4000001u) {  // SVC #imm
      as_.Move(Assembler::a1, Assembler::zero);
      return RuntimeBoundary(pc, LiteRuntimeOperation::kSyscall);
    }
    if ((insn & 0xfffff0ffu) == 0xd50330dfu) {  // ISB; reserved options mean SY.
      // Guest-code invalidation is performed by IC IVAU at a region boundary.
      // Serialize the host instruction stream without entering the interpreter.
      as_.Ibar(0);
      PreserveLbtFlags();
      return true;
    }
    const unsigned rt = insn & 31;
    switch (insn & 0xffffffe0u) {
      case 0xd51b4400u:  // MSR FPCR
      case 0xd51b4420u:  // MSR FPSR
        // With lazy FPSR, host Flags hold bits that lazy exits fold. An FPSR
        // write replaces those raised before it (deferred ones too), and ones
        // already folded must not be folded again. Under a special FPCR they
        // are not guest state, so an FPCR change clears them as well; deferred
        // Flags raised under the old FPCR are settled under it first.
        if (deferred_fpsr_ && !(insn & 32)) {
          SettleHostFpFlags();
        } else if (lazy_fpsr_) {
          CloseFpEnvironment();
          as_.Movgr2fcsrStatus(Assembler::zero);
        }
        LoadXOrZero(rt, Assembler::t0);
        if (!(insn & 32)) {
          // EffectiveFpcr(): RES0 bits 31 and 30 hold an ignored FZ and DN,
          // never guest data.
          as_.BstrinsD(Assembler::t0, Assembler::zero, 31, 30);
          if (fz_ignore_) {
            as_.BstrpickD(Assembler::t1, Assembler::t0, 24, 24);
            as_.BstrinsD(Assembler::t0, Assembler::zero, 24, 24);
            as_.BstrinsD(Assembler::t0, Assembler::t1, 31, 31);
          }
          if (fast_nan_) {
            as_.BstrpickD(Assembler::t1, Assembler::t0, 25, 25);
            as_.BstrinsD(Assembler::t0, Assembler::zero, 25, 25);
            as_.BstrinsD(Assembler::t0, Assembler::t1, 30, 30);
          }
        }
        as_.StW(Assembler::t0,
                Assembler::s8,
                (insn & 32) ? offsetof(ThreadState, cpu.emulated_fpsr)
                            : offsetof(ThreadState, cpu.cached_fpcr));
        // FPCR-aware lowerings consume ThreadState and save/restore host FCSR.
        return true;
      case 0xd53be000u:  // MRS CNTFRQ_EL0
        as_.LiOptimized(Assembler::t0, 19200000);
        StoreXOrDiscard(rt, Assembler::t0);
        return true;
      case 0xd53be020u:  // MRS CNTPCT_EL0
      case 0xd53be040u:  // MRS CNTVCT_EL0
        as_.LiOptimized(Assembler::a1, rt);
        return RuntimeBoundary(pc, LiteRuntimeOperation::kReadCounter);
      case 0xd50b7520u:             // IC IVAU
        if (rt == 31) return true;  // Match the interpreter's XZR contract.
        LoadXOrZero(rt, Assembler::a1);
        return RuntimeBoundary(pc, LiteRuntimeOperation::kInvalidateInstructionLine);
      case 0xd50b7b20u:  // DC CVAU
      case 0xd50b7e20u:  // DC CIVAC
        // Guest data is shared coherent host memory. Complete preceding data
        // accesses; guest instruction translations are invalidated by IC IVAU.
        as_.Dbar(0);
        PreserveLbtFlags();
        return true;
      default:
        return std::nullopt;
    }
  }

  uint64_t DispatchSlotAddress(GuestAddr pc) const {
    if (symbolic_references_) return 0;
    return reinterpret_cast<uint64_t>(TranslationCache::GetInstance()->GetHostCodePtr(pc));
  }

  uint64_t DispatchTableAddress() const {
    if (symbolic_references_) return 0;
    return reinterpret_cast<uint64_t>(TranslationCache::GetInstance()->main_table_ptr());
  }

  void LiReference(Register reg, uint64_t address, CodeReferenceKind kind, uint64_t value) {
    machine_code_->AddCodeReference(as_.pc(), kind, value);
    if (symbolic_references_) {
      // AOT fixes these two instructions before publication. Emit their final
      // width now, so branch labels, recovery PCs and references need no shift.
      as_.Pcalau12i(reg, 0);
      as_.LdD(reg, reg, 0);
    } else {
      as_.Li(reg, address);
    }
  }

  void LiHost(Register reg, uint64_t address) {
    LiReference(reg, address, CodeReferenceKind::kHostAddress, address);
  }

  void LiGuest(Register reg, GuestAddr address, bool optimized = false) {
    if (optimized && !machine_code_->recording_code_references()) {
      as_.LiOptimized(reg, address);
    } else {
      LiReference(reg, address, CodeReferenceKind::kGuestPc, address - start_pc_);
    }
  }

  void PreserveLbtFlags() {
    if (lbt_flag_spans_) lbt_next_flags_ = lbt_condition_flags_;
  }

  enum class AtomicMemoryOp { kCas, kSwp, kLdadd, kLdclr, kLdeor, kLdset };

  void EmitInitialXLoads(GuestAddr pc) {
    while (next_x_load_ < pending_x_loads_.size() && pending_x_loads_[next_x_load_].first == pc) {
      uint32_t reg = pending_x_loads_[next_x_load_++].second;
      as_.LdD(kCachedXHostRegisters[cached_x_registers_[reg]],
              Assembler::s8,
              reg == 31 ? kSpOffset : XOffset(reg));
    }
  }

  struct PendingStaticExit {
    GuestAddr target;
    Assembler::Label* label;
  };

  struct PendingFpCompare {
    uint32_t insn;
    bool conditional;
    Assembler::Label *special, *equal, *less, *greater, *store;
  };
  struct PendingMathFp {
    arm64::MathFpInsn insn;
    Assembler::Label* special;
    Assembler::Label* done;
    Assembler::Label* body;
    bool fp_span = false;
    uint32_t dirty_x = 0, dirty_v = 0;
    std::optional<ValueFpBindings> value_bindings = std::nullopt;
  };
  struct MathFpBody {
    arm64::MathFpInsn insn;
    Assembler::Label* label;
  };
  struct PendingScalarFcvt {
    uint32_t insn;
    Assembler::Label *special, *done;
  };
  struct PendingRecoveryExit {
    GuestAddr guest_pc;
    Assembler::Label* label;
    uint32_t dirty_x;
    uint32_t dirty_v;
    bool fp_environment;
  };

  struct LocalCodeLabel {
    GuestAddr guest_pc;
    Assembler::Label* label;
  };

  struct PendingLocalBackedge {
    GuestAddr target_pc;
    Assembler::Label* target_label;
    Assembler::Label* stub_label;
  };

  Assembler::Label* AddRecoveryExit(GuestAddr guest_pc) {
    Assembler::Label* label = as_.MakeLabel();
    pending_recovery_exits_.push_back(
        {guest_pc, label, dirty_x_, dirty_v_, fp_environment_active_});
    if (writeback_metrics_ && (dirty_x_ || dirty_v_)) ++writeback_metrics_->recovery_snapshots;
    return label;
  }

  Assembler::Label* GetStaticExitLabel(GuestAddr target) {
    for (const PendingStaticExit& exit : pending_static_exits_) {
      if (exit.target == target) {
        return exit.label;
      }
    }
    Assembler::Label* label = as_.MakeLabel();
    pending_static_exits_.push_back({target, label});
    return label;
  }

  Assembler::Label* GetLocalBackedgeLabel(GuestAddr target, GuestAddr current_pc) {
    if (config::kLinkJumpsWithinRegion && target >= start_pc_ && target <= current_pc) {
      Assembler::Label* target_label = nullptr;
      for (const LocalCodeLabel& entry : local_code_labels_) {
        if (entry.guest_pc == target) {
          target_label = entry.label;
          break;
        }
      }
      if (target_label != nullptr) {
        if (x_register_usage_ != nullptr) {
          x_register_usage_->backedges.emplace_back(current_pc, target);
        }
        for (const PendingLocalBackedge& edge : pending_local_backedges_) {
          if (edge.target_pc == target) {
            return edge.stub_label;
          }
        }
        Assembler::Label* stub_label = as_.MakeLabel();
        pending_local_backedges_.push_back({target, target_label, stub_label});
        return stub_label;
      }
    }
    return nullptr;
  }

  Assembler::Label* GetBranchTargetLabel(GuestAddr target, GuestAddr current_pc) {
    next_block_pc_ = current_pc + sizeof(uint32_t);
    if (value_forward_label_ && target == value_forward_pc_) return value_forward_label_;
    if (value_backedge_label_ && target == value_backedge_pc_) return value_backedge_label_;
    if (Assembler::Label* local = GetLocalBackedgeLabel(target, current_pc)) {
      return local;
    }
    if (forward_links_ && target > current_pc) {
      if (x_register_usage_ && target < x_register_usage_->forward_limit)
        x_register_usage_->forward_edges.emplace_back(current_pc, target);
      for (const auto& entry : forward_code_labels_) {
        if (entry.guest_pc == target) return entry.label;
      }
    }
    return GetStaticExitLabel(target);
  }

  static constexpr int32_t XOffset(uint32_t reg) {
    return offsetof(ThreadState, cpu) + offsetof(CPUState, x) + reg * sizeof(uint64_t);
  }

  static constexpr int32_t VOffset(uint32_t reg) {
    return offsetof(ThreadState, cpu) + offsetof(CPUState, v) + reg * sizeof(__uint128_t);
  }

  void SetGuestPc(GuestAddr pc) {
    // s7 still contains the region entry PC until an exit is taken.  Most
    // Lite regions and their side exits are within ADDI.D's signed 12-bit
    // range, so update it relative to the entry instead of materializing a
    // 48-bit guest address with several instructions.
    int64_t delta = static_cast<int64_t>(pc) - static_cast<int64_t>(start_pc_);
    if (delta >= -2048 && delta <= 2047) {
      as_.AddiD(Assembler::s7, Assembler::s7, static_cast<int32_t>(delta));
    } else {
      LiGuest(Assembler::s7, pc);
    }
  }

  static constexpr std::array<Register, 7> kCachedXHostRegisters = {
      Assembler::s0,
      Assembler::s1,
      Assembler::s2,
      Assembler::s3,
      Assembler::s4,
      Assembler::s5,
      Assembler::s6,
  };

  static constexpr std::array<SimdRegister, 5> kCachedVHostRegisters = {
      Assembler::vr4,
      Assembler::vr5,
      Assembler::vr6,
      Assembler::vr7,
      Assembler::vr8,
  };

  int FindCachedXRegister(uint32_t guest_reg) const { return cached_x_registers_[guest_reg]; }

  int FindCachedVRegister(uint32_t guest_reg) const { return cached_v_registers_[guest_reg]; }

  void LoadV(uint32_t reg, SimdRegister dst) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    if (value_fp_ && value_fp_->sources[reg] >= 0) {
      const auto src = kValueVRegisters[value_fp_->sources[reg]];
      if (dst != src) as_.VorV(dst, src, src);
      return;
    }
    int slot = FindCachedVRegister(reg);
    if (slot < 0) {
      as_.Vld(dst, Assembler::s8, VOffset(reg));
    } else if (dst != kCachedVHostRegisters[slot]) {
      as_.VorV(dst, kCachedVHostRegisters[slot], kCachedVHostRegisters[slot]);
    }
  }

  // Read-only users may consume a cache register directly. Any lowering that
  // modifies an input must continue to use LoadV into its own temporary.
  SimdRegister ReadV(uint32_t reg, SimdRegister scratch) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    if (value_fp_ && value_fp_->sources[reg] >= 0) return kValueVRegisters[value_fp_->sources[reg]];
    int slot = FindCachedVRegister(reg);
    if (slot >= 0) return kCachedVHostRegisters[slot];
    as_.Vld(scratch, Assembler::s8, VOffset(reg));
    return scratch;
  }

  void StoreV(uint32_t reg, SimdRegister src) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    if (value_fp_) {
      CHECK_EQ(reg, value_fp_->destination);
      const auto dst = kValueVRegisters[value_fp_->result];
      fp_s_guard_known_ &= ~(1u << value_fp_->result);
      if (fp_environment_active_ && fp_guard_reuse_)
        as_.Andi(Assembler::a6, Assembler::a6, 127 ^ (1u << value_fp_->result));
      if (dst != src) as_.VorV(dst, src, src);
      return;
    }
    if (!allocated_fp_guards_ && fp_environment_active_ &&
        (fp_guard_reuse_ || fp_span_width_ == 64) && cached_v_registers_[reg] >= 0)
      as_.Andi(Assembler::a6, Assembler::a6, 31 ^ (1u << cached_v_registers_[reg]));
    int slot = FindCachedVRegister(reg);
    if (slot >= 0) fp_s_guard_known_ &= ~(1u << slot);
    if (defer_current_writes_ && slot >= 0) {
      dirty_v_ |= uint32_t{1} << reg;
      if (writeback_metrics_) ++writeback_metrics_->deferred_writes;
    } else {
      as_.Vst(src, Assembler::s8, VOffset(reg));
      dirty_v_ &= ~(uint32_t{1} << reg);
    }
    if (slot >= 0 && src != kCachedVHostRegisters[slot]) {
      as_.VorV(kCachedVHostRegisters[slot], src, src);
    }
  }

  // The returned register is a read-only operand. Cached registers must only
  // be updated through StoreXOrDiscard/StoreXOrSp to track dirty state exactly.
  Register ReadXOrZero(uint32_t reg, Register scratch) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    if (reg == 31) {
      return Assembler::zero;
    }
    if (x_register_usage_ != nullptr) {
      x_register_usage_->RecordRead(reg, block_start_pc_);
    }
    if (value_memory_ && value_memory_->sources[reg] >= 0)
      return kValueXRegisters[value_memory_->sources[reg]];
    int slot = FindCachedXRegister(reg);
    if (slot >= 0) {
      return kCachedXHostRegisters[slot];
    }
    as_.LdD(scratch, Assembler::s8, XOffset(reg));
    return scratch;
  }

  void LoadXOrZero(uint32_t reg, Register dst) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    Register src = ReadXOrZero(reg, dst);
    if (src != dst) {
      as_.Move(dst, src);
    }
  }

  void StoreXOrDiscard(uint32_t reg, Register src) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    if (reg != 31 && value_memory_) {
      CHECK_EQ(static_cast<int>(reg), value_memory_->destination);
      const auto dst = kValueXRegisters[value_memory_->result];
      if (dst != src) as_.Move(dst, src);
      return;
    }
    if (reg != 31) {
      if (x_register_usage_ != nullptr) {
        x_register_usage_->RecordWrite(reg);
      }
      int slot = FindCachedXRegister(reg);
      if (defer_current_writes_ && slot >= 0) {
        dirty_x_ |= uint32_t{1} << reg;
        if (writeback_metrics_) ++writeback_metrics_->deferred_writes;
      } else {
        as_.StD(src, Assembler::s8, XOffset(reg));
        dirty_x_ &= ~(uint32_t{1} << reg);
      }
      if (slot >= 0 && src != kCachedXHostRegisters[slot]) {
        as_.Move(kCachedXHostRegisters[slot], src);
      }
    }
  }

  Register ReadXOrSp(uint32_t reg, Register scratch) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    if (x_register_usage_ != nullptr) {
      x_register_usage_->RecordRead(reg, block_start_pc_);
    }
    if (value_memory_ && value_memory_->sources[reg] >= 0)
      return kValueXRegisters[value_memory_->sources[reg]];
    int slot = FindCachedXRegister(reg);
    if (slot >= 0) {
      return kCachedXHostRegisters[slot];
    }
    as_.LdD(scratch, Assembler::s8, reg == 31 ? kSpOffset : XOffset(reg));
    return scratch;
  }

  void LoadXOrSp(uint32_t reg, Register dst) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    Register src = ReadXOrSp(reg, dst);
    if (dst != src) {
      as_.Move(dst, src);
    }
  }

  void LoadXOrSpWithOffset(uint32_t reg, Register dst, int64_t offset, Register scratch) {
    // Form the address in a temporary without modifying its cached base.
    AddImmediate(dst, ReadXOrSp(reg, dst), offset, scratch);
  }

  void StoreXOrSp(uint32_t reg, Register src) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    if (x_register_usage_ != nullptr) {
      x_register_usage_->RecordWrite(reg);
    }
    int slot = FindCachedXRegister(reg);
    if (defer_current_writes_ && slot >= 0) {
      dirty_x_ |= uint32_t{1} << reg;
      if (writeback_metrics_) ++writeback_metrics_->deferred_writes;
    } else {
      as_.StD(src, Assembler::s8, reg == 31 ? kSpOffset : XOffset(reg));
      dirty_x_ &= ~(uint32_t{1} << reg);
    }
    if (slot >= 0 && src != kCachedXHostRegisters[slot]) {
      as_.Move(kCachedXHostRegisters[slot], src);
    }
  }

  void ZeroExtend32(Register reg) { as_.BstrpickD(reg, reg, 31, 0); }

  void SignExtend32(Register reg) { as_.AddiW(reg, reg, 0); }

  // Android enables top-byte-ignore for userspace pointers.  Guest pointers
  // may therefore carry an allocation tag in bits 63:56, while the host
  // address used by generated memory instructions must not.  Keep the tagged
  // value in guest registers (including writeback results) and strip it only
  // from the temporary effective address used for the actual access.
  void ApplyTbi(Register reg) { as_.BstrpickD(reg, reg, 55, 0); }

  bool ShiftOperand(Register reg,
                    uint32_t shift_kind,
                    uint32_t amount,
                    bool is_64_bit,
                    bool allow_rotate = false) {
    if ((shift_kind == 3 && !allow_rotate) || (!is_64_bit && amount >= 32)) {
      return false;
    }
    if (!is_64_bit) {
      if (shift_kind == 2) {
        SignExtend32(reg);
      } else {
        ZeroExtend32(reg);
      }
    }
    // Keep the width normalization above, including for a zero shift.
    if (amount == 0) {
      return true;
    }
    switch (shift_kind) {
      case 0:
        as_.SlliD(reg, reg, amount);
        break;
      case 1:
        as_.SrliD(reg, reg, amount);
        break;
      case 2:
        as_.SraiD(reg, reg, amount);
        break;
      case 3:
        as_.LiOptimized(Assembler::t2, amount);
        is_64_bit ? as_.RotrD(reg, reg, Assembler::t2) : as_.RotrW(reg, reg, Assembler::t2);
        break;
    }
    return true;
  }

  void AddImmediate(Register dst, Register src, int64_t offset, Register scratch) {
    if (offset == 0) {
      if (dst != src) {
        as_.Move(dst, src);
      }
    } else if (offset >= -2048 && offset <= 2047) {
      as_.AddiD(dst, src, offset);
    } else {
      CHECK(scratch != src);
      as_.LiOptimized(scratch, static_cast<uint64_t>(offset));
      as_.AddD(dst, src, scratch);
    }
  }

  bool TranslateMoveWide(uint32_t insn) {
    auto decoded = arm64::DecodeMoveWide(insn);
    if (!decoded) return false;
    PreserveLbtFlags();
    const bool is_64_bit = decoded->is_64bit;
    const uint32_t opc = decoded->opcode;
    const uint32_t rd = decoded->dst;
    const uint64_t shift = decoded->shift;
    const uint64_t imm = decoded->imm;

    uint64_t width_mask = is_64_bit ? UINT64_MAX : UINT32_MAX;
    if (opc == 3) {  // MOVK
      LoadXOrZero(rd, Assembler::t0);
      uint64_t keep_mask = ~(uint64_t{0xffff} << shift) & width_mask;
      as_.LiOptimized(Assembler::t1, keep_mask);
      as_.And(Assembler::t0, Assembler::t0, Assembler::t1);
      as_.LiOptimized(Assembler::t1, imm << shift);
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
    } else {
      uint64_t value = imm << shift;
      if (opc == 0) {  // MOVN
        value = ~value;
      }
      as_.LiOptimized(Assembler::t0, value & width_mask);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateAddSubImmediate(uint32_t insn) {
    auto decoded = arm64::DecodeAddSubImmediate(insn);
    if (!decoded) return false;
    const bool is_64_bit = decoded->is_64bit;
    const bool is_sub = decoded->is_sub;
    const bool set_flags = decoded->set_flags;
    if (!set_flags) PreserveLbtFlags();
    const uint32_t rn = decoded->src;
    const uint32_t rd = decoded->dst;
    const uint64_t imm = decoded->imm;
    const int64_t delta = is_sub ? -static_cast<int64_t>(imm) : static_cast<int64_t>(imm);
    if (set_flags) {
      Register lhs = ReadXOrSp(rn, Assembler::t4);
      if (delta >= -2048 && delta <= 2047) {
        as_.AddiD(Assembler::t0, lhs, delta);
      } else {
        as_.LiOptimized(Assembler::t1, imm);
        if (is_sub) {
          as_.SubD(Assembler::t0, lhs, Assembler::t1);
        } else {
          as_.AddD(Assembler::t0, lhs, Assembler::t1);
        }
      }
      if (imm != 0 && HasLbtFlags(is_64_bit ? 64 : 32)) {
        // ADDI may not have needed the constant register. LBT computes only
        // flags, independently of the already-issued numeric result.
        if (delta >= -2048 && delta <= 2047) {
          as_.LiOptimized(Assembler::t1, imm);
        }
        ComputeLbtFlags(lhs, Assembler::t1, is_64_bit ? 64 : 32, is_sub);
        if (!is_64_bit) ZeroExtend32(Assembler::t0);
        StoreXOrDiscard(rd, Assembler::t0);
        return true;
      }
      if (!is_64_bit) {
        // Low-word arithmetic can consume the raw source. Normalize the old
        // operand independently after issuing the operation, rather than
        // putting an extra extension on the result's dependency chain.
        as_.BstrpickD(Assembler::t4, lhs, 31, 0);
        lhs = Assembler::t4;
        ZeroExtend32(Assembler::t0);
      }
      const uint32_t width = is_64_bit ? 64 : 32;
      as_.SrliD(Assembler::t3, Assembler::t0, width - 1);
      as_.SlliD(Assembler::t3, Assembler::t3, 3);
      // This encoding's unsigned immediate is at most 0xfff << 12, so
      // its sign is zero in both widths. For a nonzero subtraction, no
      // borrow is equivalent to result < lhs; addition uses the same
      // comparison for carry. Normalize W inputs before either comparison.
      if (imm != 0) {
        if (is_sub) {
          as_.Andn(Assembler::t5, lhs, Assembler::t0);
        } else {
          as_.Andn(Assembler::t5, Assembler::t0, lhs);
        }
        as_.SrliD(Assembler::t5, Assembler::t5, width - 1);
        as_.Or(Assembler::t3, Assembler::t3, Assembler::t5);
        if (is_sub) {
          Assembler::Label* no_carry = as_.MakeLabel();
          // Nonzero imm is smaller than either modulus, so result != lhs.
          as_.Bltu(lhs, Assembler::t0, *no_carry);
          as_.AddiD(Assembler::t3, Assembler::t3, 2);
          as_.Bind(no_carry);
        } else {
          as_.Sltu(Assembler::t5, Assembler::t0, lhs);
          as_.BstrinsD(Assembler::t3, Assembler::t5, 1, 1);
        }
      } else if (is_sub) {
        as_.Ori(Assembler::t3, Assembler::t3, 2);
      }
      if (is_sub) {
        // Keep short carry/zero branches for subtraction, including loop
        // counters. Serial bit insertions lengthened the dependent flag path.
        Assembler::Label* nonzero = as_.MakeLabel();
        as_.Bnez(Assembler::t0, *nonzero);
        as_.AddiD(Assembler::t3, Assembler::t3, 4);
        as_.Bind(nonzero);
      } else {
        as_.Sltui(Assembler::t5, Assembler::t0, 1);
        as_.BstrinsD(Assembler::t3, Assembler::t5, 2, 2);
      }
      as_.StW(Assembler::t3, Assembler::s8, kFlagsOffset);
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }
    if (rn == 31) {
      // Consume cached SP without copying it, but keep the result in a
      // temporary until StoreXOrSp has committed architectural state.
      AddImmediate(Assembler::t0, ReadXOrSp(rn, Assembler::t0), delta, Assembler::t1);
    } else {
      LoadXOrSp(rn, Assembler::t0);
      AddImmediate(Assembler::t0, Assembler::t0, delta, Assembler::t1);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    StoreXOrSp(rd, Assembler::t0);
    return true;
  }

  bool HasLbtFlags(uint32_t width) const { return width == 32 ? lbt_arm_ : lbt_x86_; }

  void ComputeLbtFlags(Register lhs, Register rhs, uint32_t width, bool is_sub) {
    if (width == 32) {
      if (is_sub)
        as_.ArmSubW(lhs, rhs, 14);  // AL; never depend on stale hardware flags.
      else
        as_.ArmAddW(lhs, rhs, 14);
    } else {
      if (is_sub)
        as_.X86SubD(lhs, rhs);
      else
        as_.X86AddD(lhs, rhs);
    }
    // ARM and x86 flag operations share LBT state. Export NZCV through the
    // ARM view; mask bits select SF/ZF/CF/OF, not packed NZCV positions.
    as_.ArmMfFlag(Assembler::t3, 0x39);
    // ARMMFFLAG sign-extends its 32-bit result when N=1.
    as_.BstrpickD(Assembler::t3, Assembler::t3, 31, 28);
    if (is_sub) as_.Xori(Assembler::t3, Assembler::t3, CPUState::kFlagCarry);
    as_.StW(Assembler::t3, Assembler::s8, kFlagsOffset);
    // Keep the hardware carry convention explicit. Audited consumers may reuse
    // it only along flag-preserving single-entry paths; ThreadState is authoritative.
    if (lbt_entry_plan_) lbt_next_flags_ = is_sub ? LbtFlags::kBorrow : LbtFlags::kArm;
  }

  // Register subtraction retains its short carry/zero branches: replacing
  // them with bit insertion regressed compare-and-branch throughput. Form N
  // directly, saving the zero initialization and OR, and still commit NZCV.
  void ComputeSubFlags(Register lhs, Register rhs, Register result, uint32_t width) {
    if (HasLbtFlags(width)) {
      ComputeLbtFlags(lhs, rhs, width, true);
      return;
    }
    as_.SrliD(Assembler::t3, result, width - 1);
    as_.SlliD(Assembler::t3, Assembler::t3, 3);

    // V = sign((lhs ^ rhs) & (lhs ^ result)) for subtraction.
    as_.Xor(Assembler::t5, lhs, rhs);
    as_.Xor(Assembler::t6, lhs, result);
    as_.And(Assembler::t5, Assembler::t5, Assembler::t6);
    as_.SrliD(Assembler::t5, Assembler::t5, width - 1);
    as_.Or(Assembler::t3, Assembler::t3, Assembler::t5);

    Assembler::Label* no_carry = as_.MakeLabel();
    as_.Bltu(lhs, rhs, *no_carry);
    as_.AddiD(Assembler::t3, Assembler::t3, 2);
    as_.Bind(no_carry);

    Assembler::Label* nonzero = as_.MakeLabel();
    as_.Bnez(result, *nonzero);
    as_.AddiD(Assembler::t3, Assembler::t3, 4);
    as_.Bind(nonzero);
    as_.StW(Assembler::t3, Assembler::s8, kFlagsOffset);
  }

  void ComputeAddFlags(Register lhs, Register rhs, Register result, uint32_t width) {
    if (HasLbtFlags(width)) {
      ComputeLbtFlags(lhs, rhs, width, false);
      return;
    }
    as_.SrliD(Assembler::t3, result, width - 1);
    as_.SlliD(Assembler::t3, Assembler::t3, 3);

    // V = sign((lhs ^ result) & ~(lhs ^ rhs)) for addition.
    as_.Xor(Assembler::t5, lhs, rhs);
    as_.Xor(Assembler::t6, lhs, result);
    as_.Andn(Assembler::t5, Assembler::t6, Assembler::t5);
    as_.SrliD(Assembler::t5, Assembler::t5, width - 1);
    as_.Or(Assembler::t3, Assembler::t3, Assembler::t5);

    // Carry is an unsigned wrap: result < lhs.
    as_.Sltu(Assembler::t5, result, lhs);
    as_.BstrinsD(Assembler::t3, Assembler::t5, 1, 1);
    as_.Sltui(Assembler::t5, result, 1);
    as_.BstrinsD(Assembler::t3, Assembler::t5, 2, 2);
    as_.StW(Assembler::t3, Assembler::s8, kFlagsOffset);
  }

  bool TranslateAddSubShiftedRegister(uint32_t insn) {
    auto decoded = arm64::DecodeShiftedRegister(insn, false);
    if (!decoded) return false;
    const auto [rd, rn, rm, shift_kind, amount, is_64_bit, opc, set_flags, invert] = *decoded;
    if (!set_flags) PreserveLbtFlags();
    const bool is_sub = opc != 0;
    if (set_flags && rd == 31 && shift_kind == 0 && amount == 0 &&
        HasLbtFlags(is_64_bit ? 64 : 32)) {
      const Register lhs = ReadXOrZero(rn, Assembler::t0);
      const Register rhs = ReadXOrZero(rm, Assembler::t1);
      ComputeLbtFlags(lhs, rhs, is_64_bit ? 64 : 32, is_sub);
      return true;
    }
    if (!set_flags && shift_kind < 3 && amount == 0) {
      Register lhs = ReadXOrZero(rn, Assembler::t0);
      Register rhs = ReadXOrZero(rm, Assembler::t1);
      if (is_sub) {
        as_.SubD(Assembler::t0, lhs, rhs);
      } else {
        as_.AddD(Assembler::t0, lhs, rhs);
      }
      if (!is_64_bit) {
        ZeroExtend32(Assembler::t0);
      }
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }
    LoadXOrZero(rn, Assembler::t0);
    LoadXOrZero(rm, Assembler::t1);
    if (!ShiftOperand(Assembler::t1, shift_kind, amount, is_64_bit)) {
      return false;
    }
    if (set_flags) {
      as_.Move(Assembler::t4, Assembler::t0);
      if (!is_64_bit) {
        ZeroExtend32(Assembler::t4);
        // LSL may spill above bit 31, and ASR leaves a sign-extended value.
        // In particular, SUBS carry must compare 32-bit unsigned operands.
        if (shift_kind == 2 || (shift_kind == 0 && amount != 0)) {
          ZeroExtend32(Assembler::t1);
        }
      }
    }
    if (is_sub) {
      as_.SubD(Assembler::t0, Assembler::t0, Assembler::t1);
    } else {
      as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    if (set_flags) {
      if (is_sub) {
        ComputeSubFlags(Assembler::t4, Assembler::t1, Assembler::t0, is_64_bit ? 64 : 32);
      } else {
        ComputeAddFlags(Assembler::t4, Assembler::t1, Assembler::t0, is_64_bit ? 64 : 32);
      }
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateAddSubExtendedRegister(uint32_t insn) {
    bool is_64_bit = (insn >> 31) != 0;
    bool is_sub = ((insn >> 30) & 1) != 0;
    bool set_flags = ((insn >> 29) & 1) != 0;
    uint32_t rm = (insn >> 16) & 31;
    uint32_t option = (insn >> 13) & 7;
    uint32_t amount = (insn >> 10) & 7;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    if (amount > 4) {
      return false;
    }

    LoadXOrSp(rn, Assembler::t0);
    LoadXOrZero(rm, Assembler::t1);
    uint32_t source_width = 8u << (option & 3);
    if (source_width < 64) {
      uint32_t shift = 64 - source_width;
      as_.SlliD(Assembler::t1, Assembler::t1, shift);
      if ((option & 4) != 0) {
        as_.SraiD(Assembler::t1, Assembler::t1, shift);
      } else {
        as_.SrliD(Assembler::t1, Assembler::t1, shift);
      }
    }
    if (amount != 0) {
      as_.SlliD(Assembler::t1, Assembler::t1, amount);
    }
    if (set_flags) {
      as_.Move(Assembler::t4, Assembler::t0);
      if (!is_64_bit) {
        ZeroExtend32(Assembler::t4);
      }
    }
    if (is_sub) {
      as_.SubD(Assembler::t0, Assembler::t0, Assembler::t1);
    } else {
      as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
      ZeroExtend32(Assembler::t1);
    }
    if (set_flags) {
      if (is_sub) {
        ComputeSubFlags(Assembler::t4, Assembler::t1, Assembler::t0, is_64_bit ? 64 : 32);
      } else {
        ComputeAddFlags(Assembler::t4, Assembler::t1, Assembler::t0, is_64_bit ? 64 : 32);
      }
    }
    if (set_flags) {
      StoreXOrDiscard(rd, Assembler::t0);
    } else {
      StoreXOrSp(rd, Assembler::t0);
    }
    return true;
  }

  bool TranslateLogicalShiftedRegister(uint32_t insn) {
    auto decoded = arm64::DecodeShiftedRegister(insn, true);
    if (!decoded) return false;
    const auto [rd, rn, rm, shift_kind, amount, is_64_bit, opc, set_flags, invert] = *decoded;
    if (!set_flags) PreserveLbtFlags();
    // Zero-shift logical operations consume read-only cached sources. W
    // results only require normalization after the operation. Keep inversion
    // and flag updates on the existing scratch-register path.
    if (amount == 0 && !invert && opc != 3) {
      Register lhs = ReadXOrZero(rn, Assembler::t0);
      Register rhs = ReadXOrZero(rm, Assembler::t1);
      switch (opc) {
        case 0:
          as_.And(Assembler::t0, lhs, rhs);
          break;
        case 1:
          as_.Or(Assembler::t0, lhs, rhs);
          break;
        case 2:
          as_.Xor(Assembler::t0, lhs, rhs);
          break;
      }
      if (!is_64_bit) {
        ZeroExtend32(Assembler::t0);
      }
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }
    LoadXOrZero(rn, Assembler::t0);
    LoadXOrZero(rm, Assembler::t1);
    if (!ShiftOperand(Assembler::t1, shift_kind, amount, is_64_bit, true)) {
      return false;
    }
    if (invert) {
      as_.LiOptimized(Assembler::t2, UINT64_MAX);
      as_.Xor(Assembler::t1, Assembler::t1, Assembler::t2);
    }
    switch (opc) {
      case 0:
      case 3:
        as_.And(Assembler::t0, Assembler::t0, Assembler::t1);
        break;
      case 1:
        as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
        break;
      case 2:
        as_.Xor(Assembler::t0, Assembler::t0, Assembler::t1);
        break;
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    if (opc == 3) {
      ComputeLogicalFlags(Assembler::t0, is_64_bit ? 64 : 32);
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateLogicalImmediate(uint32_t insn) {
    bool is_64_bit = (insn >> 31) != 0;
    uint32_t opc = (insn >> 29) & 3;
    uint32_t n = (insn >> 22) & 1;
    uint32_t immr = (insn >> 16) & 0x3f;
    uint32_t imms = (insn >> 10) & 0x3f;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    uint64_t immediate;
    if ((!is_64_bit && n != 0) ||
        !DecodeLogicalImmediate(n, immr, imms, is_64_bit ? 64 : 32, &immediate)) {
      return false;
    }

    LoadXOrZero(rn, Assembler::t0);
    as_.LiOptimized(Assembler::t1, immediate);
    switch (opc) {
      case 0:
      case 3:
        as_.And(Assembler::t0, Assembler::t0, Assembler::t1);
        break;
      case 1:
        as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
        break;
      case 2:
        as_.Xor(Assembler::t0, Assembler::t0, Assembler::t1);
        break;
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    if (opc == 3) {
      ComputeLogicalFlags(Assembler::t0, is_64_bit ? 64 : 32);
    }
    // Unlike logical shifted-register instructions, non-flag-setting logical
    // immediate instructions use register 31 as SP/WSP for the destination.
    // ANDS still uses XZR/WZR and discards the result.
    if (opc == 3) {
      StoreXOrDiscard(rd, Assembler::t0);
    } else {
      StoreXOrSp(rd, Assembler::t0);
    }
    return true;
  }

  bool TranslateBitfieldExtract(uint32_t insn) {
    auto decoded = arm64::DecodeBitfield(insn);
    if (!decoded) return false;
    PreserveLbtFlags();
    const auto [rd, rn, immr, imms, opc, is_64_bit] = *decoded;
    const uint32_t data_size = is_64_bit ? 64 : 32;

    if (opc == 1) {  // BFM / BFI / BFXIL
      uint32_t field_width;
      uint32_t destination_lsb;
      if (immr > imms) {
        field_width = imms + 1;
        destination_lsb = data_size - immr;
      } else {
        field_width = imms - immr + 1;
        destination_lsb = 0;
      }
      const uint64_t field_mask = field_width == 64 ? UINT64_MAX : (uint64_t{1} << field_width) - 1;
      const uint64_t destination_mask = field_mask << destination_lsb;

      LoadXOrZero(rd, Assembler::t0);
      LoadXOrZero(rn, Assembler::t1);
      if (immr > imms) {
        as_.LiOptimized(Assembler::t2, field_mask);
        as_.And(Assembler::t1, Assembler::t1, Assembler::t2);
        as_.SlliD(Assembler::t1, Assembler::t1, destination_lsb);
      } else {
        if (immr != 0) {
          as_.SrliD(Assembler::t1, Assembler::t1, immr);
        }
        as_.LiOptimized(Assembler::t2, field_mask);
        as_.And(Assembler::t1, Assembler::t1, Assembler::t2);
      }
      as_.LiOptimized(Assembler::t2, ~destination_mask);
      as_.And(Assembler::t0, Assembler::t0, Assembler::t2);
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
      if (!is_64_bit) {
        ZeroExtend32(Assembler::t0);
      }
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }

    if (immr > imms) {
      // SBFIZ/UBFIZ are the wrapping SBFM/UBFM forms.  Extract the low
      // imms+1 source bits, extend them according to the opcode, then insert
      // at data_size-immr.  LSL is simply the UBFIZ case where those two
      // widths consume the full destination.
      uint32_t field_width = imms + 1;
      uint32_t destination_lsb = data_size - immr;
      uint64_t mask = field_width == 64 ? UINT64_MAX : (uint64_t{1} << field_width) - 1;
      LoadXOrZero(rn, Assembler::t0);
      as_.LiOptimized(Assembler::t1, mask);
      as_.And(Assembler::t0, Assembler::t0, Assembler::t1);
      if (opc == 0) {
        as_.SlliD(Assembler::t0, Assembler::t0, 64 - field_width);
        as_.SraiD(Assembler::t0, Assembler::t0, 64 - field_width);
      }
      as_.SlliD(Assembler::t0, Assembler::t0, destination_lsb);
      if (!is_64_bit) {
        ZeroExtend32(Assembler::t0);
      }
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }

    uint32_t field_width = imms - immr + 1;
    LoadXOrZero(rn, Assembler::t0);
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    if (immr != 0) {
      as_.SrliD(Assembler::t0, Assembler::t0, immr);
    }

    if (opc == 0) {  // SBFM / SBFX / SXT[BHW]
      as_.SlliD(Assembler::t0, Assembler::t0, 64 - field_width);
      as_.SraiD(Assembler::t0, Assembler::t0, 64 - field_width);
    } else {  // UBFM / UBFX / UXT[BH]
      uint64_t mask = field_width == 64 ? UINT64_MAX : (uint64_t{1} << field_width) - 1;
      as_.LiOptimized(Assembler::t1, mask);
      as_.And(Assembler::t0, Assembler::t0, Assembler::t1);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateExtract(uint32_t insn) {
    bool is_64_bit = (insn >> 31) != 0;
    bool n = ((insn >> 22) & 1) != 0;
    uint32_t rm = (insn >> 16) & 31;
    uint32_t lsb = (insn >> 10) & 0x3f;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    uint32_t width = is_64_bit ? 64 : 32;
    if (n != is_64_bit || lsb >= width) {
      return false;
    }

    LoadXOrZero(rm, Assembler::t0);
    if (rn == rm && lsb != 0) {
      as_.LiOptimized(Assembler::t1, lsb);
      if (is_64_bit) {
        as_.RotrD(Assembler::t0, Assembler::t0, Assembler::t1);
      } else {
        as_.RotrW(Assembler::t0, Assembler::t0, Assembler::t1);
      }
    } else if (lsb != 0) {
      LoadXOrZero(rn, Assembler::t1);
      if (is_64_bit) {
        as_.SrliD(Assembler::t0, Assembler::t0, lsb);
        as_.SlliD(Assembler::t1, Assembler::t1, width - lsb);
      } else {
        ZeroExtend32(Assembler::t0);
        ZeroExtend32(Assembler::t1);
        as_.SrliD(Assembler::t0, Assembler::t0, lsb);
        as_.SlliD(Assembler::t1, Assembler::t1, width - lsb);
      }
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateDataProcessingTwoSource(uint32_t insn) {
    bool is_64_bit = (insn >> 31) != 0;
    uint32_t opcode = insn & 0x7fe0'fc00u;
    uint32_t rm = (insn >> 16) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;

    LoadXOrZero(rn, Assembler::t0);
    LoadXOrZero(rm, Assembler::t1);
    switch (opcode) {
      case 0x1ac0'2000u:  // LSLV
        if (is_64_bit) {
          as_.SllD(Assembler::t0, Assembler::t0, Assembler::t1);
        } else {
          as_.SllW(Assembler::t0, Assembler::t0, Assembler::t1);
        }
        break;
      case 0x1ac0'2400u:  // LSRV
        if (is_64_bit) {
          as_.SrlD(Assembler::t0, Assembler::t0, Assembler::t1);
        } else {
          as_.SrlW(Assembler::t0, Assembler::t0, Assembler::t1);
        }
        break;
      case 0x1ac0'2800u:  // ASRV
        if (is_64_bit) {
          as_.SraD(Assembler::t0, Assembler::t0, Assembler::t1);
        } else {
          as_.SraW(Assembler::t0, Assembler::t0, Assembler::t1);
        }
        break;
      case 0x1ac0'2c00u:  // RORV
        if (is_64_bit) {
          as_.RotrD(Assembler::t0, Assembler::t0, Assembler::t1);
        } else {
          as_.RotrW(Assembler::t0, Assembler::t0, Assembler::t1);
        }
        break;
      case 0x1ac0'0800u: {  // UDIV
        Assembler::Label* divisor_zero = as_.MakeLabel();
        Assembler::Label* done = as_.MakeLabel();
        if (!is_64_bit) {
          ZeroExtend32(Assembler::t0);
          ZeroExtend32(Assembler::t1);
        }
        as_.Beqz(Assembler::t1, *divisor_zero);
        as_.DivDU(Assembler::t0, Assembler::t0, Assembler::t1);
        as_.B(*done);
        as_.Bind(divisor_zero);
        as_.Move(Assembler::t0, Assembler::zero);
        as_.Bind(done);
        break;
      }
      case 0x1ac0'0c00u: {  // SDIV
        Assembler::Label* divisor_zero = as_.MakeLabel();
        Assembler::Label* do_divide = as_.MakeLabel();
        Assembler::Label* done = as_.MakeLabel();
        if (!is_64_bit) {
          SignExtend32(Assembler::t0);
          SignExtend32(Assembler::t1);
        }
        as_.Beqz(Assembler::t1, *divisor_zero);
        if (is_64_bit) {
          as_.LiOptimized(Assembler::t2, uint64_t{1} << 63);
          as_.Bne(Assembler::t0, Assembler::t2, *do_divide);
          as_.LiOptimized(Assembler::t2, UINT64_MAX);
          as_.Beq(Assembler::t1, Assembler::t2, *done);
          as_.Bind(do_divide);
        }
        as_.DivD(Assembler::t0, Assembler::t0, Assembler::t1);
        as_.B(*done);
        as_.Bind(divisor_zero);
        as_.Move(Assembler::t0, Assembler::zero);
        as_.Bind(done);
        break;
      }
      default:
        return false;
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateMultiplyAddSub(uint32_t insn) {
    PreserveLbtFlags();
    const bool is_64_bit = (insn >> 31) != 0;
    const bool subtract = ((insn >> 15) & 1) != 0;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t ra = (insn >> 10) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;

    Register lhs = ReadXOrZero(rn, Assembler::t0);
    Register rhs = ReadXOrZero(rm, Assembler::t1);
    as_.MulD(Assembler::t0, lhs, rhs);
    Register accumulator = ReadXOrZero(ra, Assembler::t2);
    if (subtract) {
      as_.SubD(Assembler::t0, accumulator, Assembler::t0);
    } else if (ra != 31) {
      as_.AddD(Assembler::t0, Assembler::t0, accumulator);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateMultiplyAddSubLong(uint32_t insn) {
    const bool is_unsigned = ((insn >> 23) & 1) != 0;
    const bool subtract = ((insn >> 15) & 1) != 0;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t ra = (insn >> 10) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;

    LoadXOrZero(rn, Assembler::t0);
    LoadXOrZero(rm, Assembler::t1);
    if (is_unsigned) {
      ZeroExtend32(Assembler::t0);
      ZeroExtend32(Assembler::t1);
    } else {
      SignExtend32(Assembler::t0);
      SignExtend32(Assembler::t1);
    }
    as_.MulD(Assembler::t0, Assembler::t0, Assembler::t1);
    LoadXOrZero(ra, Assembler::t2);
    if (subtract) {
      as_.SubD(Assembler::t0, Assembler::t2, Assembler::t0);
    } else {
      as_.AddD(Assembler::t0, Assembler::t0, Assembler::t2);
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateUmulh(uint32_t insn) {
    uint32_t rm = (insn >> 16) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    LoadXOrZero(rm, Assembler::t1);
    as_.MulhDU(Assembler::t0, Assembler::t0, Assembler::t1);
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateSmulh(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    LoadXOrZero(rm, Assembler::t1);
    as_.MulhD(Assembler::t0, Assembler::t0, Assembler::t1);
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateAdc(uint32_t insn) {
    const bool is_64_bit = (insn >> 31) != 0;
    const bool subtract = insn & (1u << 30);
    const bool set_flags = insn & (1u << 29);
    if (!set_flags) PreserveLbtFlags();
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    LoadXOrZero(rm, Assembler::t1);
    if (subtract) {
      as_.AddiD(Assembler::t3, Assembler::zero, -1);
      as_.Xor(Assembler::t1, Assembler::t1, Assembler::t3);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
      ZeroExtend32(Assembler::t1);
    }
    as_.LdWU(Assembler::t2, Assembler::s8, kFlagsOffset);
    as_.SrliD(Assembler::t2, Assembler::t2, 1);
    as_.AddiD(Assembler::t3, Assembler::zero, 1);
    as_.And(Assembler::t2, Assembler::t2, Assembler::t3);
    // SBC is lhs + NOT(rhs) + C. ARM's C is carry/no-borrow for both
    // operations, including the carry produced by the second addition.
    as_.AddD(Assembler::t4, Assembler::t0, Assembler::t1);
    if (!is_64_bit) ZeroExtend32(Assembler::t4);
    as_.AddD(Assembler::t6, Assembler::t4, Assembler::t2);
    if (!is_64_bit) ZeroExtend32(Assembler::t6);
    if (set_flags) {
      as_.Sltu(Assembler::t3, Assembler::t4, Assembler::t0);
      as_.Sltu(Assembler::t5, Assembler::t6, Assembler::t4);
      as_.Or(Assembler::t3, Assembler::t3, Assembler::t5);
      as_.SlliD(Assembler::t3, Assembler::t3, 1);
      as_.Sltui(Assembler::t5, Assembler::t6, 1);
      as_.SlliD(Assembler::t5, Assembler::t5, 2);
      as_.Or(Assembler::t3, Assembler::t3, Assembler::t5);
      as_.SrliD(Assembler::t5, Assembler::t6, is_64_bit ? 63 : 31);
      as_.SlliD(Assembler::t5, Assembler::t5, 3);
      as_.Or(Assembler::t3, Assembler::t3, Assembler::t5);
      as_.Xor(Assembler::t5, Assembler::t0, Assembler::t1);
      as_.Xor(Assembler::t4, Assembler::t0, Assembler::t6);
      as_.Andn(Assembler::t5, Assembler::t4, Assembler::t5);
      as_.SrliD(Assembler::t5, Assembler::t5, is_64_bit ? 63 : 31);
      as_.Andi(Assembler::t5, Assembler::t5, 1);
      as_.Or(Assembler::t3, Assembler::t3, Assembler::t5);
      as_.StW(Assembler::t3, Assembler::s8, kFlagsOffset);
    }
    StoreXOrDiscard(rd, Assembler::t6);
    return true;
  }

  bool TranslateLoadLiteral(uint32_t insn, GuestAddr pc) {
    const unsigned opc = insn >> 30, rt = insn & 31;
    const bool simd = insn & (1u << 26);
    if (opc == 3) return !simd;  // PRFM is a hint; SIMD opc=3 is reserved.
    const int64_t offset = static_cast<int32_t>(insn << 8) >> 13;
    LiGuest(Assembler::t0, pc + offset * 4, true);
    ApplyTbi(Assembler::t0);
    if (simd) {
      if (opc == 0) EmitSimd32LoadStore(false, rt, pc);
      if (opc == 1) EmitSimd64LoadStore(false, rt, pc);
      if (opc == 2) EmitSimd128LoadStore(false, rt, pc);
    } else {
      EmitLoadStore(opc == 1 ? 3 : 2, opc == 2 ? 2 : 1, rt, pc);
    }
    return true;
  }

  bool TranslateUmull(uint32_t insn) {
    uint32_t rm = (insn >> 16) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    LoadXOrZero(rm, Assembler::t1);
    ZeroExtend32(Assembler::t0);
    ZeroExtend32(Assembler::t1);
    as_.MulD(Assembler::t0, Assembler::t0, Assembler::t1);
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateIntegerUnary(uint32_t insn) {
    const bool wide = insn >> 31;
    const unsigned op = (insn >> 10) & 63;
    if (op > 5 || (op == 3 && !wide)) return false;
    LoadXOrZero((insn >> 5) & 31, Assembler::t0);
    switch (op) {
      case 0:
        if (wide)
          as_.BitrevD(Assembler::t0, Assembler::t0);
        else
          as_.BitrevW(Assembler::t0, Assembler::t0);
        break;
      case 1:
        as_.Revb4H(Assembler::t0, Assembler::t0);
        break;
      case 2:
        as_.Revb2W(Assembler::t0, Assembler::t0);
        break;
      case 3:
        as_.RevbD(Assembler::t0, Assembler::t0);
        break;
      case 5:  // CLS = CLZ(x XOR sign_mask) - 1.
        if (wide) {
          as_.SraiD(Assembler::t1, Assembler::t0, 63);
        } else {
          as_.SlliD(Assembler::t1, Assembler::t0, 32);
          as_.SraiD(Assembler::t1, Assembler::t1, 63);
        }
        as_.Xor(Assembler::t0, Assembler::t0, Assembler::t1);
        [[fallthrough]];
      case 4:
        if (wide)
          as_.ClzD(Assembler::t0, Assembler::t0);
        else
          as_.ClzW(Assembler::t0, Assembler::t0);
        if (op == 5) as_.AddiD(Assembler::t0, Assembler::t0, -1);
        break;
    }
    if (!wide) ZeroExtend32(Assembler::t0);
    StoreXOrDiscard(insn & 31, Assembler::t0);
    return true;
  }

  void VectorShift(SimdRegister dst, SimdRegister src, unsigned size, unsigned shift, unsigned op) {
    using Shift = void (Assembler::*)(SimdRegister, SimdRegister, uint32_t);
    constexpr Shift ops[3][4] = {
        {&Assembler::VslliB, &Assembler::VslliH, &Assembler::VslliW, &Assembler::VslliD},
        {&Assembler::VsrliB, &Assembler::VsrliH, &Assembler::VsrliW, &Assembler::VsrliD},
        {&Assembler::VsraiB, &Assembler::VsraiH, &Assembler::VsraiW, &Assembler::VsraiD}};
    (as_.*ops[op][size])(dst, src, shift);
  }

  bool TranslateIntegerVector(uint32_t insn, unsigned op) {
    unsigned size = (insn >> 22) & 3;
    LoadV((insn >> 5) & 31, Assembler::vr0);
    using Binary = void (Assembler::*)(SimdRegister, SimdRegister, SimdRegister);
    constexpr Binary add[4] = {
        &Assembler::VaddB, &Assembler::VaddH, &Assembler::VaddW, &Assembler::VaddD};
    if (op < 3) {
      LoadV((insn >> 16) & 31, Assembler::vr1);
      constexpr Binary sub[4] = {
          &Assembler::VsubB, &Assembler::VsubH, &Assembler::VsubW, &Assembler::VsubD};
      constexpr Binary mul[3] = {&Assembler::VmulB, &Assembler::VmulH, &Assembler::VmulW};
      (as_.*(op == 0   ? add[size]
             : op == 1 ? sub[size]
                       : mul[size]))(Assembler::vr0, Assembler::vr0, Assembler::vr1);
    } else if (op <= 5) {
      const unsigned imm = (insn >> 16) & 127;
      size = 0;
      while ((16u << size) <= imm) ++size;
      const unsigned width = 8u << size;
      unsigned shift = op == 3 ? imm - width : 2 * width - imm;
      if (op == 4 && shift == width) {
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
      } else {
        if (shift == width) --shift;  // SSHR #width replicates the sign bit.
        VectorShift(Assembler::vr0, Assembler::vr0, size, shift, op - 3);
      }
    } else if (op == 6) {
      as_.VnorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    } else if (op == 7) {
      as_.Movfr2grD(Assembler::t0, Assembler::vr0);
      as_.VbsrlV(Assembler::vr1, Assembler::vr0, 8);
      as_.Movfr2grD(Assembler::t1, Assembler::vr1);
      as_.Bitrev8B(Assembler::t0, Assembler::t0);
      as_.Bitrev8B(Assembler::t1, Assembler::t1);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      as_.Movgr2frD(Assembler::vr1, Assembler::t1);
      as_.VilvlD(Assembler::vr0, Assembler::vr1, Assembler::vr0);
    } else if (op <= 9) {
      if (op == 9) {
        VectorShift(Assembler::vr1, Assembler::vr0, size, (8u << size) - 1, 2);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      }
      using Unary = void (Assembler::*)(SimdRegister, SimdRegister);
      constexpr Unary clz[3] = {&Assembler::VclzB, &Assembler::VclzH, &Assembler::VclzW};
      (as_.*clz[size])(Assembler::vr0, Assembler::vr0);
      if (op == 9) {
        as_.VxorV(Assembler::vr1, Assembler::vr1, Assembler::vr1);
        as_.VnorV(Assembler::vr1, Assembler::vr1, Assembler::vr1);
        (as_.*add[size])(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      }
    } else {
      LoadV((insn >> 16) & 31, Assembler::vr1);
      if (op == 10) {
        as_.VnorV(Assembler::vr1, Assembler::vr1, Assembler::vr1);
        as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      } else {
        LoadV(insn & 31, Assembler::vr2);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr2);
        if (op == 12) as_.VnorV(Assembler::vr1, Assembler::vr1, Assembler::vr1);
        as_.VandV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr2);
      }
    }
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  void ComputeLogicalFlags(Register result, uint32_t width) {
    as_.SrliD(Assembler::t3, result, width - 1);
    as_.SlliD(Assembler::t3, Assembler::t3, 3);
    as_.Sltui(Assembler::t5, result, 1);
    as_.BstrinsD(Assembler::t3, Assembler::t5, 2, 2);
    as_.StW(Assembler::t3, Assembler::s8, kFlagsOffset);
  }

  bool TranslatePcRelativeAddress(uint32_t insn, GuestAddr pc) {
    bool page_relative = (insn >> 31) != 0;
    uint32_t rd = insn & 31;
    uint64_t encoded_imm = ((insn >> 5) & 0x7ffff) << 2 | ((insn >> 29) & 3);
    int64_t immediate = SignExtend(encoded_imm, 21);
    GuestAddr value;
    if (page_relative) {
      value = (pc & ~GuestAddr{0xfff}) + immediate * 4096;
    } else {
      value = pc + immediate;
    }
    LiGuest(Assembler::t0, value, true);
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateMemoryIR(const arm64::MemoryAccess& mem, GuestAddr pc) {
    if (!enable_guest_memory_) return false;
    bool reuse = false;
    if (address_folding_ && memory_address_) {
      const auto& old = *memory_address_;
      reuse = mem.absolute == old.absolute &&
              (mem.absolute ? mem.address == old.address
                            : mem.base == old.base && mem.offset == old.offset &&
                                  mem.register_offset == old.register_offset &&
                                  (!mem.register_offset ||
                                   (mem.index == old.index && mem.extend == old.extend &&
                                    mem.shift == old.shift)));
    }
    if (!reuse) {
      if (mem.absolute) {
        as_.LiOptimized(Assembler::t0, mem.address & UINT64_C(0x00ffffffffffffff));
      } else if (mem.register_offset) {
        FormRegisterOffsetAddress(mem.base, mem.index, mem.extend, mem.shift);
      } else {
        LoadXOrSpWithOffset(
            mem.base, Assembler::t0, static_cast<int64_t>(mem.offset), Assembler::t1);
        ApplyTbi(Assembler::t0);
      }
    }
    // EmitLoadStore preserves t0; every access retains its own recovery PC.
    EmitLoadStore(mem.size, mem.opc, mem.reg, pc, mem.store_value);
    memory_address_ = mem;
    if (!mem.absolute && mem.opc && mem.reg != 31 &&
        (mem.reg == mem.base || (mem.register_offset && mem.reg == mem.index))) {
      memory_address_.reset();
    }
    return true;
  }

  bool TranslateLoadStoreUnsignedImmediate(uint32_t insn, GuestAddr pc) {
    if ((insn & 0x0400'0000u) != 0) {
      uint32_t size = insn >> 30;
      uint32_t opc = (insn >> 22) & 3;
      bool is_simd8 = size == 0 && opc <= 1;
      bool is_simd16 = size == 1 && opc <= 1;
      bool is_simd32 = size == 2 && opc <= 1;
      bool is_simd64 = size == 3 && opc <= 1;
      bool is_simd128 = size == 0 && (opc == 2 || opc == 3);
      if (!is_simd8 && !is_simd16 && !is_simd32 && !is_simd64 && !is_simd128) {
        return false;
      }
      uint32_t imm12 = (insn >> 10) & 0xfff;
      uint32_t rn = (insn >> 5) & 31;
      uint32_t rt = insn & 31;
      uint32_t scale = is_simd8 ? 0 : is_simd16 ? 1 : (is_simd32 ? 2 : (is_simd64 ? 3 : 4));
      LoadXOrSpWithOffset(rn, Assembler::t0, static_cast<uint64_t>(imm12) << scale, Assembler::t1);
      ApplyTbi(Assembler::t0);
      if (is_simd8) {
        EmitSimd8LoadStore(opc == 0, rt, pc);
      } else if (is_simd16) {
        EmitSimd16LoadStore(opc == 0, rt, pc);
      } else if (is_simd32) {
        EmitSimd32LoadStore(opc == 0, rt, pc);
      } else if (is_simd64) {
        EmitSimd64LoadStore(opc == 0, rt, pc);
      } else {
        EmitSimd128LoadStore(opc == 2, rt, pc);
      }
      return true;
    }
    uint32_t size = insn >> 30;
    uint32_t opc = (insn >> 22) & 3;
    uint32_t imm12 = (insn >> 10) & 0xfff;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rt = insn & 31;
    if (size == 3 && opc == 2) {
      return true;
    }
    const bool signed_load = opc > 1 && size <= 2;
    if (opc > 1 && !signed_load) {
      return false;
    }

    LoadXOrSpWithOffset(rn, Assembler::t0, static_cast<uint64_t>(imm12) << size, Assembler::t1);
    ApplyTbi(Assembler::t0);
    EmitLoadStore(size, opc, rt, pc);
    return true;
  }

  bool TranslateMteLoadStore(uint32_t insn, GuestAddr pc) {
    const uint32_t opc = (insn >> 22) & 3;
    const int64_t offset = SignExtend((insn >> 12) & 0x1ff, 9) * 16;
    const uint32_t mode = (insn >> 10) & 3;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;
    const bool writeback = mode == 1 || mode == 3;

    // Preserve the tagged architectural base. Post-index accesses the old
    // base; offset and pre-index forms access base + immediate.
    LoadXOrSp(rn, Assembler::t0);
    as_.Move(Assembler::t1, Assembler::t0);
    if (mode != 1) {
      AddImmediate(Assembler::t1, Assembler::t1, offset, Assembler::t2);
    }

    const bool is_ldg = opc == 1 && mode == 0;
    const bool is_stzg = opc == 1 && mode != 0;
    const bool is_stz2g = opc == 3 && mode != 0;
    const bool is_ldgm = opc == 3 && mode == 0;

    if (is_ldg) {
      // No MTE backing means the loaded allocation tag is zero. LDG only
      // replaces Rt[59:56], preserving every other bit of Rt.
      if (rt != 31) {
        LoadXOrZero(rt, Assembler::t2);
        as_.LiOptimized(Assembler::t3, ~UINT64_C(0x0f00'0000'0000'0000));
        as_.And(Assembler::t2, Assembler::t2, Assembler::t3);
        StoreXOrDiscard(rt, Assembler::t2);
      }
    } else if (is_ldgm) {
      // All packed tags read as zero without MTE backing.
      StoreXOrDiscard(rt, Assembler::zero);
    } else if (is_stzg || is_stz2g) {
      // Tag-and-zero forms retain their data side effect. Align to the tag
      // granule, strip TBI only from the effective host address, and attach a
      // recovery entry to every store. Architectural writeback happens only
      // after all stores succeed.
      const uint64_t alignment_mask = ~UINT64_C(0x0f);
      as_.LiOptimized(Assembler::t2, alignment_mask);
      as_.And(Assembler::t1, Assembler::t1, Assembler::t2);
      ApplyTbi(Assembler::t1);

      Assembler::Label* recovery = AddRecoveryExit(pc);
      const uint32_t byte_count = is_stz2g ? 32 : 16;
      for (uint32_t byte_offset = 0; byte_offset < byte_count; byte_offset += 8) {
        as_.SetRecoveryPoint(recovery);
        as_.StD(Assembler::zero, Assembler::t1, byte_offset);
      }
      if (writeback) {
        AddImmediate(Assembler::t0, Assembler::t0, offset, Assembler::t2);
        StoreXOrSp(rn, Assembler::t0);
      }
      return true;
    }
    // STG/ST2G/STGM/STZGM are tag-only operations and become NOPs without
    // MTE backing. Their pre/post-index forms still update the base register.

    if (writeback) {
      AddImmediate(Assembler::t0, Assembler::t0, offset, Assembler::t2);
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateLoadStoreIndexed(uint32_t insn, GuestAddr pc) {
    if ((insn & 0x0400'0000u) != 0) {
      uint32_t size = insn >> 30;
      uint32_t opc = (insn >> 22) & 3;
      int64_t offset = SignExtend((insn >> 12) & 0x1ff, 9);
      uint32_t mode = (insn >> 10) & 3;
      uint32_t rn = (insn >> 5) & 31;
      uint32_t rt = insn & 31;
      bool writeback = mode == 1 || mode == 3;
      bool is_simd8 = size == 0 && opc <= 1;
      bool is_simd16 = size == 1 && opc <= 1;
      bool is_simd32 = size == 2 && opc <= 1;
      bool is_simd64 = size == 3 && opc <= 1;
      bool is_simd128 = size == 0 && (opc == 2 || opc == 3);
      if ((!is_simd8 && !is_simd16 && !is_simd32 && !is_simd64 && !is_simd128) || mode == 2) {
        return false;
      }

      LoadXOrSpWithOffset(rn, Assembler::t0, mode != 0 && mode != 3 ? 0 : offset, Assembler::t1);
      ApplyTbi(Assembler::t0);
      if (is_simd8) {
        EmitSimd8LoadStore(opc == 0, rt, pc);
      } else if (is_simd16) {
        EmitSimd16LoadStore(opc == 0, rt, pc);
      } else if (is_simd32) {
        EmitSimd32LoadStore(opc == 0, rt, pc);
      } else if (is_simd64) {
        EmitSimd64LoadStore(opc == 0, rt, pc);
      } else {
        EmitSimd128LoadStore(opc == 2, rt, pc);
      }
      if (writeback) {
        LoadXOrSpWithOffset(rn, Assembler::t0, offset, Assembler::t1);
        StoreXOrSp(rn, Assembler::t0);
      }
      return true;
    }
    uint32_t size = insn >> 30;
    uint32_t opc = (insn >> 22) & 3;
    int64_t offset = SignExtend((insn >> 12) & 0x1ff, 9);
    uint32_t mode = (insn >> 10) & 3;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rt = insn & 31;
    bool writeback = mode == 1 || mode == 3;
    if (size == 3 && opc == 2) {
      return mode == 0;
    }
    const bool signed_load = opc > 1 && size <= 2;
    if ((opc > 1 && !signed_load) || mode == 2 || (writeback && rn != 31 && rn == rt)) {
      return false;
    }

    LoadXOrSpWithOffset(rn, Assembler::t0, mode != 0 && mode != 3 ? 0 : offset, Assembler::t1);
    ApplyTbi(Assembler::t0);
    EmitLoadStore(size, opc, rt, pc);
    if (writeback) {
      LoadXOrSpWithOffset(rn, Assembler::t0, offset, Assembler::t1);
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  // Form the effective address in t0 without modifying cached guest sources.
  // Keep TBI after the full addition, and leave recovery points on the access.
  void FormRegisterOffsetAddress(uint32_t rn, uint32_t rm, uint32_t option, uint32_t shift) {
    Register base = ReadXOrSp(rn, Assembler::t0);
    Register index = ReadXOrZero(rm, Assembler::t1);
    if (option == 2) {
      as_.BstrpickD(Assembler::t1, index, 31, 0);
      index = Assembler::t1;
    } else if (option == 6) {
      as_.AddiW(Assembler::t1, index, 0);
      index = Assembler::t1;
    }
    if (shift != 0) {
      as_.AlslD(Assembler::t0, index, base, shift);
    } else {
      as_.AddD(Assembler::t0, base, index);
    }
    ApplyTbi(Assembler::t0);
  }

  bool TranslateLoadStoreRegisterOffset(uint32_t insn, GuestAddr pc) {
    if ((insn & 0x0400'0000u) != 0) {
      uint32_t size = insn >> 30;
      uint32_t opc = (insn >> 22) & 3;
      uint32_t rm = (insn >> 16) & 31;
      uint32_t option = (insn >> 13) & 7;
      bool scaled = ((insn >> 12) & 1) != 0;
      uint32_t rn = (insn >> 5) & 31;
      uint32_t rt = insn & 31;
      bool is_simd8 = size == 0 && opc <= 1;
      bool is_simd16 = size == 1 && opc <= 1;
      bool is_simd32 = size == 2 && opc <= 1;
      bool is_simd64 = size == 3 && opc <= 1;
      bool is_simd128 = size == 0 && (opc == 2 || opc == 3);
      if ((!is_simd8 && !is_simd16 && !is_simd32 && !is_simd64 && !is_simd128) ||
          (option != 2 && option != 3 && option != 6 && option != 7)) {
        return false;
      }

      FormRegisterOffsetAddress(rn,
                                rm,
                                option,
                                scaled ? (is_simd8    ? 0
                                          : is_simd16 ? 1
                                          : is_simd32 ? 2
                                                      : (is_simd64 ? 3 : 4))
                                       : 0);
      if (is_simd8) {
        EmitSimd8LoadStore(opc == 0, rt, pc);
      } else if (is_simd16) {
        EmitSimd16LoadStore(opc == 0, rt, pc);
      } else if (is_simd32) {
        EmitSimd32LoadStore(opc == 0, rt, pc);
      } else if (is_simd64) {
        EmitSimd64LoadStore(opc == 0, rt, pc);
      } else {
        EmitSimd128LoadStore(opc == 2, rt, pc);
      }
      return true;
    }
    uint32_t size = insn >> 30;
    uint32_t opc = (insn >> 22) & 3;
    uint32_t rm = (insn >> 16) & 31;
    uint32_t option = (insn >> 13) & 7;
    bool scaled = ((insn >> 12) & 1) != 0;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rt = insn & 31;
    if (size == 3 && opc == 2) {
      return true;
    }
    // The integer register-offset form accepts UXTW, UXTX/LSL, SXTW and
    // SXTX.  Other option encodings are reserved for this instruction class.
    const bool signed_load = opc > 1 && size <= 2;
    if ((opc > 1 && !signed_load) || (option != 2 && option != 3 && option != 6 && option != 7)) {
      return false;
    }

    FormRegisterOffsetAddress(rn, rm, option, scaled ? size : 0);
    EmitLoadStore(size, opc, rt, pc);
    return true;
  }

  bool TranslateLoadStorePair(uint32_t insn, GuestAddr pc) {
    uint32_t opc = insn >> 30;
    uint32_t mode = (insn >> 23) & 3;
    bool load = ((insn >> 22) & 1) != 0;
    int64_t imm7 = SignExtend((insn >> 15) & 0x7f, 7);
    uint32_t rt2 = (insn >> 10) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rt = insn & 31;
    if ((opc != 0 && opc != 2 && !(opc == 1 && load)) || mode == 0 || (load && rt == rt2) ||
        (mode != 2 && rn != 31 && (rn == rt || rn == rt2))) {
      return false;
    }
    uint32_t size = opc == 2 ? 3 : 2;
    int64_t offset = imm7 * (int64_t{1} << size);

    LoadXOrSpWithOffset(rn, Assembler::t0, mode == 1 ? 0 : offset, Assembler::t1);
    ApplyTbi(Assembler::t0);
    Assembler::Label* recovery = AddRecoveryExit(pc);
    if (load) {
      as_.SetRecoveryPoint(recovery);
      if (size == 3) {
        as_.LdD(Assembler::t1, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        as_.LdD(Assembler::t2, Assembler::t0, 8);
      } else {
        if (opc == 1)
          as_.LdW(Assembler::t1, Assembler::t0, 0);
        else
          as_.LdWU(Assembler::t1, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        if (opc == 1)
          as_.LdW(Assembler::t2, Assembler::t0, 4);
        else
          as_.LdWU(Assembler::t2, Assembler::t0, 4);
      }
      StoreXOrDiscard(rt, Assembler::t1);
      StoreXOrDiscard(rt2, Assembler::t2);
    } else {
      LoadXOrZero(rt, Assembler::t1);
      LoadXOrZero(rt2, Assembler::t2);
      as_.SetRecoveryPoint(recovery);
      if (size == 3) {
        as_.StD(Assembler::t1, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        as_.StD(Assembler::t2, Assembler::t0, 8);
      } else {
        as_.StW(Assembler::t1, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        as_.StW(Assembler::t2, Assembler::t0, 4);
      }
    }
    if (mode == 1 || mode == 3) {
      LoadXOrSpWithOffset(rn, Assembler::t0, offset, Assembler::t1);
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateLoadExclusive(uint32_t insn, GuestAddr pc) {
    const uint32_t size = insn >> 30;
    const bool acquire = ((insn >> 15) & 1) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;

    LoadXOrSp(rn, Assembler::t0);
    as_.Move(Assembler::t3, Assembler::t0);
    ApplyTbi(Assembler::t0);

    Assembler::Label* recovery = AddRecoveryExit(pc);
    as_.SetRecoveryPoint(recovery);
    switch (size) {
      case 0:
        as_.LdBU(Assembler::t1, Assembler::t0, 0);
        break;
      case 1:
        as_.LdHU(Assembler::t1, Assembler::t0, 0);
        break;
      case 2:
        as_.LdWU(Assembler::t1, Assembler::t0, 0);
        break;
      case 3:
        as_.LdD(Assembler::t1, Assembler::t0, 0);
        break;
    }
    if (acquire) {
      as_.Dbar(0x14);
    }
    as_.StD(Assembler::t3,
            Assembler::s8,
            offsetof(ThreadState, cpu) + offsetof(CPUState, reservation_address));
    as_.StD(Assembler::t1,
            Assembler::s8,
            offsetof(ThreadState, cpu) + offsetof(CPUState, reservation_value));
    StoreXOrDiscard(rt, Assembler::t1);
    return true;
  }

  bool TranslateStoreRelease(uint32_t insn, GuestAddr pc) {
    const uint32_t size = insn >> 30;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;

    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    LoadXOrZero(rt, Assembler::t1);

    Assembler::Label* recovery = AddRecoveryExit(pc);
    as_.SetRecoveryPoint(recovery);
    switch (size) {
      case 0:
        as_.StB(Assembler::t1, Assembler::t0, 0);
        break;
      case 1:
        as_.StH(Assembler::t1, Assembler::t0, 0);
        break;
      case 2:
        as_.StW(Assembler::t1, Assembler::t0, 0);
        break;
      case 3:
        as_.StD(Assembler::t1, Assembler::t0, 0);
        break;
    }
    // LoongArch's release barrier hint is emitted after the store, matching
    // the platform's established atomic lowering (for example Go's loong64
    // runtime).  It is lighter than a full DBAR 0 in this very hot path.
    as_.Dbar(0x12);
    return true;
  }

  bool TranslateStoreExclusive(uint32_t insn, GuestAddr pc) {
    const uint32_t size = insn >> 30;
    const bool release = ((insn >> 15) & 1) != 0;
    const uint32_t rs = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;
    constexpr int32_t kReservationAddressOffset =
        offsetof(ThreadState, cpu) + offsetof(CPUState, reservation_address);
    constexpr int32_t kReservationValueOffset =
        offsetof(ThreadState, cpu) + offsetof(CPUState, reservation_value);

    if (size < 2) {
      Assembler::Label* fail = as_.MakeLabel();
      Assembler::Label* success = as_.MakeLabel();
      Assembler::Label* recovery = AddRecoveryExit(pc);
      Assembler::Label* done = as_.MakeLabel();

      // LAM_BH provides native byte/halfword compare-and-exchange.  Combine
      // it with Berberis' software exclusive monitor: the reservation address
      // must still match, and AMCAS must observe the value saved by LDXR.
      LoadXOrSp(rn, Assembler::t0);
      as_.LdD(Assembler::t1, Assembler::s8, kReservationAddressOffset);
      as_.Bne(Assembler::t0, Assembler::t1, *fail);
      ApplyTbi(Assembler::t0);
      as_.LdD(Assembler::t1, Assembler::s8, kReservationValueOffset);
      LoadXOrZero(rt, Assembler::t2);
      as_.LiOptimized(Assembler::t7, size == 0 ? 0xffu : 0xffffu);
      as_.And(Assembler::t1, Assembler::t1, Assembler::t7);
      as_.And(Assembler::t2, Assembler::t2, Assembler::t7);
      as_.Move(Assembler::t4, Assembler::t1);
      as_.SetRecoveryPoint(recovery);
      if (size == 0) {
        release ? as_.AmcasDbB(Assembler::t1, Assembler::t2, Assembler::t0)
                : as_.AmcasB(Assembler::t1, Assembler::t2, Assembler::t0);
      } else {
        release ? as_.AmcasDbH(Assembler::t1, Assembler::t2, Assembler::t0)
                : as_.AmcasH(Assembler::t1, Assembler::t2, Assembler::t0);
      }
      as_.And(Assembler::t1, Assembler::t1, Assembler::t7);
      as_.Bne(Assembler::t1, Assembler::t4, *fail);
      as_.B(*success);

      as_.Bind(fail);
      as_.StD(Assembler::zero, Assembler::s8, kReservationAddressOffset);
      as_.AddiD(Assembler::t0, Assembler::zero, 1);
      StoreXOrDiscard(rs, Assembler::t0);
      as_.B(*done);

      as_.Bind(success);
      as_.StD(Assembler::zero, Assembler::s8, kReservationAddressOffset);
      StoreXOrDiscard(rs, Assembler::zero);
      as_.Bind(done);
      return true;
    }

    Assembler::Label* retry = as_.MakeLabel();
    Assembler::Label* fail = as_.MakeLabel();
    Assembler::Label* success = as_.MakeLabel();
    Assembler::Label* recovery = AddRecoveryExit(pc);
    Assembler::Label* done = as_.MakeLabel();

    // Check the architectural reservation before touching memory.  Keep it
    // intact until the potentially faulting LL/SC completes, so recovery can
    // re-enter the interpreter at this instruction without swallowing a fault.
    LoadXOrSp(rn, Assembler::t0);
    as_.LdD(Assembler::t1, Assembler::s8, kReservationAddressOffset);
    as_.Bne(Assembler::t0, Assembler::t1, *fail);
    ApplyTbi(Assembler::t0);
    as_.LdD(Assembler::t1, Assembler::s8, kReservationValueOffset);
    LoadXOrZero(rt, Assembler::t2);
    if (size == 2) {
      ZeroExtend32(Assembler::t1);
      ZeroExtend32(Assembler::t2);
    }

    as_.Bind(retry);
    as_.SetRecoveryPoint(recovery);
    if (size == 2) {
      as_.LlW(Assembler::t4, Assembler::t0);
      ZeroExtend32(Assembler::t4);
    } else {
      as_.LlD(Assembler::t4, Assembler::t0);
    }
    as_.Bne(Assembler::t4, Assembler::t1, *fail);
    as_.Move(Assembler::t3, Assembler::t2);
    as_.SetRecoveryPoint(recovery);
    if (size == 2) {
      as_.ScW(Assembler::t3, Assembler::t0);
    } else {
      as_.ScD(Assembler::t3, Assembler::t0);
    }
    as_.Beqz(Assembler::t3, *retry);
    as_.B(*success);

    as_.Bind(fail);
    as_.StD(Assembler::zero, Assembler::s8, kReservationAddressOffset);
    as_.AddiD(Assembler::t0, Assembler::zero, 1);
    StoreXOrDiscard(rs, Assembler::t0);
    as_.B(*done);

    as_.Bind(success);
    if (release) {
      as_.Dbar(0x12);
    }
    as_.StD(Assembler::zero, Assembler::s8, kReservationAddressOffset);
    StoreXOrDiscard(rs, Assembler::zero);
    as_.Bind(done);
    return true;
  }

  bool TranslateLoadExclusivePair(uint32_t insn, GuestAddr pc) {
    const uint32_t size = insn >> 30;
    const bool acquire = ((insn >> 15) & 1) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;
    const uint32_t rt2 = (insn >> 10) & 31;
    if ((size != 2 && size != 3) || rt == rt2) {
      return false;
    }
    constexpr int32_t kReservationAddressOffset =
        offsetof(ThreadState, cpu) + offsetof(CPUState, reservation_address);
    constexpr int32_t kReservationValueOffset =
        offsetof(ThreadState, cpu) + offsetof(CPUState, reservation_value);

    LoadXOrSp(rn, Assembler::t0);
    as_.Move(Assembler::t3, Assembler::t0);
    ApplyTbi(Assembler::t0);
    Assembler::Label* recovery = AddRecoveryExit(pc);
    as_.SetRecoveryPoint(recovery);
    as_.LlD(Assembler::t1, Assembler::t0);
    if (size == 2) {
      as_.Move(Assembler::t2, Assembler::t1);
      if (acquire) {
        as_.Dbar(0x14);
      }
      as_.StD(Assembler::t3, Assembler::s8, kReservationAddressOffset);
      as_.StD(Assembler::t1, Assembler::s8, kReservationValueOffset);
      as_.StD(Assembler::zero, Assembler::s8, kReservationValueOffset + 8);
      ZeroExtend32(Assembler::t1);
      as_.SrliD(Assembler::t2, Assembler::t2, 32);
    } else {
      as_.SetRecoveryPoint(recovery);
      as_.LdD(Assembler::t2, Assembler::t0, 8);
      if (acquire) {
        as_.Dbar(0x14);
      }
      as_.StD(Assembler::t3, Assembler::s8, kReservationAddressOffset);
      as_.StD(Assembler::t1, Assembler::s8, kReservationValueOffset);
      as_.StD(Assembler::t2, Assembler::s8, kReservationValueOffset + 8);
    }
    StoreXOrDiscard(rt, Assembler::t1);
    StoreXOrDiscard(rt2, Assembler::t2);
    return true;
  }

  bool TranslateStoreExclusivePair(uint32_t insn, GuestAddr pc) {
    const uint32_t size = insn >> 30;
    const bool release = ((insn >> 15) & 1) != 0;
    const uint32_t rs = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;
    const uint32_t rt2 = (insn >> 10) & 31;
    if ((size != 2 && size != 3)) {
      return false;
    }
    constexpr int32_t kReservationAddressOffset =
        offsetof(ThreadState, cpu) + offsetof(CPUState, reservation_address);
    constexpr int32_t kReservationValueOffset =
        offsetof(ThreadState, cpu) + offsetof(CPUState, reservation_value);

    Assembler::Label* retry = as_.MakeLabel();
    Assembler::Label* fail = as_.MakeLabel();
    Assembler::Label* success = as_.MakeLabel();
    Assembler::Label* recovery = AddRecoveryExit(pc);
    Assembler::Label* done = as_.MakeLabel();

    LoadXOrSp(rn, Assembler::t0);
    as_.LdD(Assembler::t1, Assembler::s8, kReservationAddressOffset);
    as_.Bne(Assembler::t0, Assembler::t1, *fail);
    ApplyTbi(Assembler::t0);

    if (size == 2) {
      as_.LdD(Assembler::t1, Assembler::s8, kReservationValueOffset);
      LoadXOrZero(rt, Assembler::t2);
      LoadXOrZero(rt2, Assembler::t3);
      ZeroExtend32(Assembler::t2);
      ZeroExtend32(Assembler::t3);
      as_.SlliD(Assembler::t3, Assembler::t3, 32);
      as_.Or(Assembler::t2, Assembler::t2, Assembler::t3);

      as_.Bind(retry);
      as_.SetRecoveryPoint(recovery);
      as_.LlD(Assembler::t4, Assembler::t0);
      as_.Bne(Assembler::t4, Assembler::t1, *fail);
      as_.Move(Assembler::t5, Assembler::t2);
      as_.SetRecoveryPoint(recovery);
      as_.ScD(Assembler::t5, Assembler::t0);
      as_.Beqz(Assembler::t5, *retry);
    } else {
      as_.LdD(Assembler::t1, Assembler::s8, kReservationValueOffset);
      as_.LdD(Assembler::t2, Assembler::s8, kReservationValueOffset + 8);
      LoadXOrZero(rt, Assembler::t3);
      LoadXOrZero(rt2, Assembler::t4);

      as_.Bind(retry);
      as_.SetRecoveryPoint(recovery);
      as_.LlD(Assembler::t5, Assembler::t0);
      as_.SetRecoveryPoint(recovery);
      as_.LdD(Assembler::t6, Assembler::t0, 8);
      as_.Bne(Assembler::t5, Assembler::t1, *fail);
      as_.Bne(Assembler::t6, Assembler::t2, *fail);
      as_.Move(Assembler::t7, Assembler::t3);
      as_.SetRecoveryPoint(recovery);
      as_.ScQ(Assembler::t7, Assembler::t4, Assembler::t0);
      as_.Beqz(Assembler::t7, *retry);
    }
    as_.B(*success);

    as_.Bind(fail);
    as_.StD(Assembler::zero, Assembler::s8, kReservationAddressOffset);
    as_.AddiD(Assembler::t0, Assembler::zero, 1);
    StoreXOrDiscard(rs, Assembler::t0);
    as_.B(*done);

    as_.Bind(success);
    if (release) {
      as_.Dbar(0x12);
    }
    as_.StD(Assembler::zero, Assembler::s8, kReservationAddressOffset);
    StoreXOrDiscard(rs, Assembler::zero);
    as_.Bind(done);
    return true;
  }

  bool TranslateAtomicMemory(uint32_t insn, GuestAddr pc, AtomicMemoryOp operation) {
    const uint32_t size = insn >> 30;
    const bool acquire =
        operation == AtomicMemoryOp::kCas ? ((insn >> 22) & 1) != 0 : ((insn >> 23) & 1) != 0;
    const bool release =
        operation == AtomicMemoryOp::kCas ? ((insn >> 15) & 1) != 0 : ((insn >> 22) & 1) != 0;
    const uint32_t rs = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;

    Assembler::Label* retry = as_.MakeLabel();
    Assembler::Label* compare_failed = as_.MakeLabel();
    Assembler::Label* success = as_.MakeLabel();
    Assembler::Label* recovery = AddRecoveryExit(pc);
    Assembler::Label* done = as_.MakeLabel();

    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    if (size && (operation == AtomicMemoryOp::kLdclr || operation == AtomicMemoryOp::kLdeor ||
                 operation == AtomicMemoryOp::kLdset)) {
      // Do not silently turn an unaligned guest atomic into a containing-word
      // operation. Leave its alignment/signal handling to the runtime fallback.
      as_.Andi(Assembler::t3, Assembler::t0, (1u << size) - 1);
      as_.Bnez(Assembler::t3, *recovery);
    }
    LoadXOrZero(rs, Assembler::t1);
    if (operation == AtomicMemoryOp::kCas && size >= 2) {
      LoadXOrZero(rt, Assembler::t2);
    }

    // LA64 has native full-barrier atomic exchange/add for W/D.  Besides
    // avoiding an LL/SC retry loop, these instructions provide the ordering
    // used by Clang's own __atomic lowering and are essential for pthread and
    // libc++ synchronization.  B/H still require a containing-word LL/SC.
    if (size >= 2 && operation != AtomicMemoryOp::kCas) {
      Assembler::Label* recovery = AddRecoveryExit(pc);
      // LDCLR inverts only the operand; full-width atomic AND preserves
      // every unselected memory bit. DB supplies stronger-than-required
      // ordering for every acquire/release variant.
      if (operation == AtomicMemoryOp::kLdclr) {
        as_.LiOptimized(Assembler::t3, UINT64_MAX);
        as_.Xor(Assembler::t1, Assembler::t1, Assembler::t3);
      }
      as_.SetRecoveryPoint(recovery);
      if (operation == AtomicMemoryOp::kLdclr) {
        size == 2 ? as_.AmandDbW(Assembler::t5, Assembler::t1, Assembler::t0)
                  : as_.AmandDbD(Assembler::t5, Assembler::t1, Assembler::t0);
      } else if (operation == AtomicMemoryOp::kLdeor) {
        size == 2 ? as_.AmxorDbW(Assembler::t5, Assembler::t1, Assembler::t0)
                  : as_.AmxorDbD(Assembler::t5, Assembler::t1, Assembler::t0);
      } else if (operation == AtomicMemoryOp::kLdset) {
        size == 2 ? as_.AmorDbW(Assembler::t5, Assembler::t1, Assembler::t0)
                  : as_.AmorDbD(Assembler::t5, Assembler::t1, Assembler::t0);
      } else if (operation == AtomicMemoryOp::kSwp) {
        size == 2 ? as_.AmswapDbW(Assembler::t5, Assembler::t1, Assembler::t0)
                  : as_.AmswapDbD(Assembler::t5, Assembler::t1, Assembler::t0);
      } else {
        size == 2 ? as_.AmaddDbW(Assembler::t5, Assembler::t1, Assembler::t0)
                  : as_.AmaddDbD(Assembler::t5, Assembler::t1, Assembler::t0);
      }
      if (size == 2) {
        ZeroExtend32(Assembler::t5);
      }
      StoreXOrDiscard(rt, Assembler::t5);
      return true;
    }

    if (release && (operation == AtomicMemoryOp::kLdclr || operation == AtomicMemoryOp::kLdeor ||
                    operation == AtomicMemoryOp::kLdset)) {
      as_.Dbar(0x12);  // Publish preceding accesses before a successful SC.
    }
    if (size < 2) {
      // LA64 LL/SC operates on W/D values.  For B/H atomics reserve the
      // naturally containing word, then extract and merge only the selected
      // field.  Architecturally valid LSE atomics are naturally aligned, so a
      // halfword never crosses that containing word.
      as_.LiOptimized(Assembler::t7, size == 0 ? 0xffu : 0xffffu);
      as_.And(Assembler::t1, Assembler::t1, Assembler::t7);
      as_.LiOptimized(Assembler::t3, 3);
      as_.And(Assembler::t8, Assembler::t0, Assembler::t3);
      as_.SlliD(Assembler::t8, Assembler::t8, 3);
      as_.LiOptimized(Assembler::t3, UINT64_MAX - 3);
      as_.And(Assembler::t0, Assembler::t0, Assembler::t3);

      as_.Bind(retry);
      as_.SetRecoveryPoint(recovery);
      as_.LlW(Assembler::t4, Assembler::t0);
      ZeroExtend32(Assembler::t4);
      as_.SrlW(Assembler::t5, Assembler::t4, Assembler::t8);
      as_.And(Assembler::t5, Assembler::t5, Assembler::t7);
      if (operation == AtomicMemoryOp::kCas) {
        as_.Bne(Assembler::t5, Assembler::t1, *compare_failed);
        // Mask construction below consumes t2, and SC failure branches back
        // here.  Reload the architectural desired value on every attempt so
        // an ABA-style retry cannot store the former mask temporary.
        LoadXOrZero(rt, Assembler::t6);
        as_.And(Assembler::t6, Assembler::t6, Assembler::t7);
      } else if (operation == AtomicMemoryOp::kSwp) {
        as_.Move(Assembler::t6, Assembler::t1);
      } else {
        if (operation == AtomicMemoryOp::kLdclr)
          as_.Andn(Assembler::t6, Assembler::t5, Assembler::t1);
        else if (operation == AtomicMemoryOp::kLdeor)
          as_.Xor(Assembler::t6, Assembler::t5, Assembler::t1);
        else if (operation == AtomicMemoryOp::kLdset)
          as_.Or(Assembler::t6, Assembler::t5, Assembler::t1);
        else
          as_.AddD(Assembler::t6, Assembler::t5, Assembler::t1);
        as_.And(Assembler::t6, Assembler::t6, Assembler::t7);
      }

      as_.SllW(Assembler::t6, Assembler::t6, Assembler::t8);
      as_.SllW(Assembler::t3, Assembler::t7, Assembler::t8);
      as_.LiOptimized(Assembler::t2, UINT64_MAX);
      as_.Xor(Assembler::t3, Assembler::t3, Assembler::t2);
      as_.And(Assembler::t3, Assembler::t4, Assembler::t3);
      as_.Or(Assembler::t3, Assembler::t3, Assembler::t6);
      as_.SetRecoveryPoint(recovery);
      as_.ScW(Assembler::t3, Assembler::t0);
      as_.Beqz(Assembler::t3, *retry);
    } else {
      if (size == 2) {
        ZeroExtend32(Assembler::t1);
        if (operation == AtomicMemoryOp::kCas) {
          ZeroExtend32(Assembler::t2);
        }
      }
      as_.Bind(retry);
      as_.SetRecoveryPoint(recovery);
      if (size == 2) {
        as_.LlW(Assembler::t4, Assembler::t0);
        ZeroExtend32(Assembler::t4);
      } else {
        as_.LlD(Assembler::t4, Assembler::t0);
      }
      as_.Move(Assembler::t5, Assembler::t4);
      if (operation == AtomicMemoryOp::kCas) {
        as_.Bne(Assembler::t5, Assembler::t1, *compare_failed);
        as_.Move(Assembler::t3, Assembler::t2);
      } else if (operation == AtomicMemoryOp::kSwp) {
        as_.Move(Assembler::t3, Assembler::t1);
      } else {
        as_.AddD(Assembler::t3, Assembler::t5, Assembler::t1);
      }
      as_.SetRecoveryPoint(recovery);
      if (size == 2) {
        as_.ScW(Assembler::t3, Assembler::t0);
      } else {
        as_.ScD(Assembler::t3, Assembler::t0);
      }
      as_.Beqz(Assembler::t3, *retry);
    }

    as_.B(*success);
    as_.Bind(compare_failed);
    if (acquire) {
      as_.Dbar(0x14);
    }
    StoreXOrDiscard(rs, Assembler::t5);
    as_.B(*done);

    as_.Bind(success);
    if (release) {
      as_.Dbar(0x12);
    }
    if (acquire) {
      as_.Dbar(0x14);
    }
    StoreXOrDiscard(operation == AtomicMemoryOp::kCas ? rs : rt, Assembler::t5);
    as_.Bind(done);
    return true;
  }

  bool TranslateSimdLoadStorePair(uint32_t insn, GuestAddr pc) {
    uint32_t opc = insn >> 30;
    uint32_t mode = (insn >> 23) & 3;
    bool load = ((insn >> 22) & 1) != 0;
    int64_t imm7 = SignExtend((insn >> 15) & 0x7f, 7);
    uint32_t rt2 = (insn >> 10) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rt = insn & 31;
    if (opc > 2 || (load && rt == rt2)) {
      return false;
    }
    uint32_t element_size = 4u << opc;
    int64_t offset = imm7 * element_size;

    LoadXOrSp(rn, Assembler::t0);
    if (mode != 1) {
      AddImmediate(Assembler::t0, Assembler::t0, offset, Assembler::t1);
    }
    ApplyTbi(Assembler::t0);
    Assembler::Label* recovery = AddRecoveryExit(pc);
    if (load) {
      if (element_size == 16) {
        // Load into scratch vectors: a fault in either access must leave
        // both architectural destinations at their preceding versions.
        as_.SetRecoveryPoint(recovery);
        as_.Vld(Assembler::vr0, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        as_.Vld(Assembler::vr1, Assembler::t0, 16);
        StoreV(rt, Assembler::vr0);
        StoreV(rt2, Assembler::vr1);
      } else if (element_size == 8) {
        as_.SetRecoveryPoint(recovery);
        as_.LdD(Assembler::t1, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        as_.LdD(Assembler::t2, Assembler::t0, 8);
        as_.StD(Assembler::t1, Assembler::s8, VOffset(rt));
        as_.StD(Assembler::zero, Assembler::s8, VOffset(rt) + 8);
        as_.StD(Assembler::t2, Assembler::s8, VOffset(rt2));
        as_.StD(Assembler::zero, Assembler::s8, VOffset(rt2) + 8);
      } else {
        as_.SetRecoveryPoint(recovery);
        as_.LdWU(Assembler::t1, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        as_.LdWU(Assembler::t2, Assembler::t0, 4);
        as_.StW(Assembler::t1, Assembler::s8, VOffset(rt));
        as_.StW(Assembler::zero, Assembler::s8, VOffset(rt) + 4);
        as_.StD(Assembler::zero, Assembler::s8, VOffset(rt) + 8);
        as_.StW(Assembler::t2, Assembler::s8, VOffset(rt2));
        as_.StW(Assembler::zero, Assembler::s8, VOffset(rt2) + 4);
        as_.StD(Assembler::zero, Assembler::s8, VOffset(rt2) + 8);
      }
    } else {
      if (element_size == 16) {
        ReadVectorHalves(rt, Assembler::t1, Assembler::t2);
        ReadVectorHalves(rt2, Assembler::t3, Assembler::t4);
        as_.SetRecoveryPoint(recovery);
        as_.StD(Assembler::t1, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        as_.StD(Assembler::t2, Assembler::t0, 8);
        as_.SetRecoveryPoint(recovery);
        as_.StD(Assembler::t3, Assembler::t0, 16);
        as_.SetRecoveryPoint(recovery);
        as_.StD(Assembler::t4, Assembler::t0, 24);
      } else if (element_size == 8) {
        as_.LdD(Assembler::t1, Assembler::s8, VOffset(rt));
        as_.LdD(Assembler::t2, Assembler::s8, VOffset(rt2));
        as_.SetRecoveryPoint(recovery);
        as_.StD(Assembler::t1, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        as_.StD(Assembler::t2, Assembler::t0, 8);
      } else {
        as_.LdWU(Assembler::t1, Assembler::s8, VOffset(rt));
        as_.LdWU(Assembler::t2, Assembler::s8, VOffset(rt2));
        as_.SetRecoveryPoint(recovery);
        as_.StW(Assembler::t1, Assembler::t0, 0);
        as_.SetRecoveryPoint(recovery);
        as_.StW(Assembler::t2, Assembler::t0, 4);
      }
    }
    if (mode == 1 || mode == 3) {
      LoadXOrSp(rn, Assembler::t0);
      AddImmediate(Assembler::t0, Assembler::t0, offset, Assembler::t1);
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateLdSt1Multiple(uint32_t insn, GuestAddr pc) {
    const bool load = ((insn >> 22) & 1) != 0;
    const bool post_index = ((insn >> 23) & 1) != 0;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t opcode = (insn >> 12) & 15;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;
    uint32_t register_count;
    switch (opcode) {
      case 7:
        register_count = 1;
        break;
      case 10:
        register_count = 2;
        break;
      case 6:
        register_count = 3;
        break;
      case 2:
        register_count = 4;
        break;
      default:
        // Interleaved LD2/LD3/LD4 encodings share this instruction class but
        // require lane deinterleaving and are intentionally handled later.
        return false;
    }

    constexpr std::array<Register, 8> kValues = {Assembler::t1,
                                                 Assembler::t2,
                                                 Assembler::t3,
                                                 Assembler::t4,
                                                 Assembler::t5,
                                                 Assembler::t6,
                                                 Assembler::t7,
                                                 Assembler::t8};
    const uint32_t words_per_register = (insn & (1u << 30)) ? 2 : 1;
    const uint32_t value_count = register_count * words_per_register;
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    Assembler::Label* recovery = AddRecoveryExit(pc);

    if (load) {
      // Delay every architectural V-register write until all potentially
      // faulting loads succeed.  Recovery can therefore re-enter the
      // interpreter at the original instruction without partial register
      // updates.
      for (uint32_t value = 0; value < value_count; ++value) {
        as_.SetRecoveryPoint(recovery);
        as_.LdD(kValues[value], Assembler::t0, value * 8);
      }
      for (uint32_t reg = 0; reg < register_count; ++reg) {
        const uint32_t destination = (rt + reg) & 31;
        as_.StD(kValues[reg * words_per_register], Assembler::s8, VOffset(destination));
        as_.StD(words_per_register == 2 ? kValues[reg * 2 + 1] : Assembler::zero,
                Assembler::s8,
                VOffset(destination) + 8);
      }
    } else {
      // Snapshot all vector sources before touching guest memory.  This also
      // handles lists that wrap from V31 to V0.
      for (uint32_t reg = 0; reg < register_count; ++reg) {
        const uint32_t source = (rt + reg) & 31;
        as_.LdD(kValues[reg * words_per_register], Assembler::s8, VOffset(source));
        if (words_per_register == 2)
          as_.LdD(kValues[reg * 2 + 1], Assembler::s8, VOffset(source) + 8);
      }
      for (uint32_t value = 0; value < value_count; ++value) {
        as_.SetRecoveryPoint(recovery);
        as_.StD(kValues[value], Assembler::t0, value * 8);
      }
    }
    if (post_index) {
      LoadXOrSp(rn, Assembler::t0);
      if (rm == 31) {
        as_.AddiD(Assembler::t0, Assembler::t0, value_count * 8);
      } else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateLd2Multiple(uint32_t insn, GuestAddr pc) {
    const bool wide = insn & (1u << 30), post_index = insn & (1u << 23);
    const unsigned size = (insn >> 10) & 3, rm = (insn >> 16) & 31;
    const unsigned rn = (insn >> 5) & 31, rt = insn & 31;
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    auto* recovery = AddRecoveryExit(pc);
    // Read every byte before committing either vector or base writeback.
    as_.SetRecoveryPoint(recovery);
    as_.Vld(Assembler::vr0, Assembler::t0, 0);
    if (wide) {
      as_.SetRecoveryPoint(recovery);
      as_.Vld(Assembler::vr1, Assembler::t0, 16);
    } else {
      as_.VxorV(Assembler::vr1, Assembler::vr1, Assembler::vr1);
    }
    switch (size) {
      case 0:
        as_.VpickevB(Assembler::vr2, Assembler::vr1, Assembler::vr0);
        as_.VpickodB(Assembler::vr3, Assembler::vr1, Assembler::vr0);
        break;
      case 1:
        as_.VpickevH(Assembler::vr2, Assembler::vr1, Assembler::vr0);
        as_.VpickodH(Assembler::vr3, Assembler::vr1, Assembler::vr0);
        break;
      case 2:
        as_.VpickevW(Assembler::vr2, Assembler::vr1, Assembler::vr0);
        as_.VpickodW(Assembler::vr3, Assembler::vr1, Assembler::vr0);
        break;
      case 3:
        as_.VpickevD(Assembler::vr2, Assembler::vr1, Assembler::vr0);
        as_.VpickodD(Assembler::vr3, Assembler::vr1, Assembler::vr0);
        break;
    }
    StoreV(rt, Assembler::vr2);
    StoreV((rt + 1) & 31, Assembler::vr3);
    if (post_index) {
      LoadXOrSp(rn, Assembler::t0);
      if (rm == 31) {
        as_.AddiD(Assembler::t0, Assembler::t0, wide ? 32 : 16);
      } else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateLd4Multiple4S(uint32_t insn, GuestAddr pc) {
    const bool post_index = ((insn >> 23) & 1) != 0;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    Assembler::Label* recovery = AddRecoveryExit(pc);

    // Memory holds four interleaved 4S vectors as four 16-byte rows.  Keep
    // every row in scratch LSX registers until all accesses have succeeded,
    // then transpose the 4x4 matrix and commit the architectural registers.
    as_.SetRecoveryPoint(recovery);
    as_.Vld(Assembler::vr0, Assembler::t0, 0);
    as_.SetRecoveryPoint(recovery);
    as_.Vld(Assembler::vr1, Assembler::t0, 16);
    as_.SetRecoveryPoint(recovery);
    as_.Vld(Assembler::vr2, Assembler::t0, 32);
    as_.SetRecoveryPoint(recovery);
    as_.Vld(Assembler::vr3, Assembler::t0, 48);

    as_.VilvlW(Assembler::vr9, Assembler::vr1, Assembler::vr0);
    as_.VilvhW(Assembler::vr10, Assembler::vr1, Assembler::vr0);
    as_.VilvlW(Assembler::vr11, Assembler::vr3, Assembler::vr2);
    as_.VilvhW(Assembler::vr12, Assembler::vr3, Assembler::vr2);
    as_.VilvlD(Assembler::vr0, Assembler::vr11, Assembler::vr9);
    as_.VilvhD(Assembler::vr1, Assembler::vr11, Assembler::vr9);
    as_.VilvlD(Assembler::vr2, Assembler::vr12, Assembler::vr10);
    as_.VilvhD(Assembler::vr3, Assembler::vr12, Assembler::vr10);
    StoreV(rt, Assembler::vr0);
    StoreV((rt + 1) & 31, Assembler::vr1);
    StoreV((rt + 2) & 31, Assembler::vr2);
    StoreV((rt + 3) & 31, Assembler::vr3);
    if (post_index) {
      LoadXOrSp(rn, Assembler::t0);
      if (rm == 31) {
        as_.AddiD(Assembler::t0, Assembler::t0, 64);
      } else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateLdSt1D(uint32_t insn, GuestAddr pc) {
    const bool load = (insn & (1u << 22)) != 0;
    const bool post_index = (insn & (1u << 23)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;
    const uint32_t rm = (insn >> 16) & 31;
    const int32_t lane_offset = ((insn >> 30) & 1) * 8;
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    Assembler::Label* recovery = AddRecoveryExit(pc);
    if (load) {
      // Preserve the destination until the potentially faulting load has
      // completed so interpreter recovery can restart the instruction.
      as_.SetRecoveryPoint(recovery);
      as_.LdD(Assembler::t1, Assembler::t0, 0);
      as_.StD(Assembler::t1, Assembler::s8, VOffset(rt) + lane_offset);
    } else {
      as_.LdD(Assembler::t1, Assembler::s8, VOffset(rt) + lane_offset);
      as_.SetRecoveryPoint(recovery);
      as_.StD(Assembler::t1, Assembler::t0, 0);
    }
    if (post_index) {
      // Reload the untagged architectural value rather than writing the TBI
      // memory address back to the guest register.
      LoadXOrSp(rn, Assembler::t0);
      if (rm == 31) {
        as_.AddiD(Assembler::t0, Assembler::t0, 8);
      } else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateLoadReplicate(uint32_t insn, GuestAddr pc) {
    const unsigned size = (insn >> 10) & 3;
    const unsigned count = 1 + ((insn >> 21) & 1) + 2 * ((insn >> 13) & 1);
    const bool post_index = (insn & (1u << 23)) != 0;
    const uint32_t rn = (insn >> 5) & 31, rm = (insn >> 16) & 31, rt = insn & 31;
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    Assembler::Label* recovery = AddRecoveryExit(pc);
    constexpr SimdRegister values[] = {
        Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3};
    // Complete every potentially faulting read before changing any guest
    // vector or the base. This permits a precise restart on every lane.
    for (unsigned i = 0; i < count; ++i) {
      as_.SetRecoveryPoint(recovery);
      switch (size) {
        case 0:
          as_.LdBU(Assembler::t1, Assembler::t0, i);
          as_.Vreplgr2vrB(values[i], Assembler::t1);
          break;
        case 1:
          as_.LdHU(Assembler::t1, Assembler::t0, i * 2);
          as_.Vreplgr2vrH(values[i], Assembler::t1);
          break;
        case 2:
          as_.LdWU(Assembler::t1, Assembler::t0, i * 4);
          as_.Vreplgr2vrW(values[i], Assembler::t1);
          break;
        case 3:
          as_.LdD(Assembler::t1, Assembler::t0, i * 8);
          as_.Vreplgr2vrD(values[i], Assembler::t1);
          break;
      }
    }
    for (unsigned i = 0; i < count; ++i) {
      // StoreVectorResult uses vr3 as scratch, which still holds the fourth
      // pending load here. Normalize in place instead.
      if (!(insn & (1u << 30))) {
        as_.VbsllV(values[i], values[i], 8);
        as_.VbsrlV(values[i], values[i], 8);
      }
      StoreV((rt + i) & 31, values[i]);
    }
    if (post_index) {
      // Architectural writeback retains the tag and reads the original Rm,
      // including Rm == Rn. Rt lists wrap from v31 to v0.
      LoadXOrSp(rn, Assembler::t0);
      if (rm == 31) {
        as_.AddiD(Assembler::t0, Assembler::t0, count << size);
      } else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateLdSt1S(uint32_t insn, GuestAddr pc) {
    const bool load = (insn & (1u << 22)) != 0;
    const bool post_index = (insn & (1u << 23)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rt = insn & 31;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t lane = (((insn >> 30) & 1) << 1) | ((insn >> 12) & 1);
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    Assembler::Label* recovery = AddRecoveryExit(pc);
    if (load) {
      // Do not modify the destination until the potentially faulting access
      // succeeds, so interpreter recovery can restart the instruction.
      as_.SetRecoveryPoint(recovery);
      as_.LdWU(Assembler::t1, Assembler::t0, 0);
      as_.StW(Assembler::t1, Assembler::s8, VOffset(rt) + lane * 4);
    } else {
      as_.LdWU(Assembler::t1, Assembler::s8, VOffset(rt) + lane * 4);
      as_.SetRecoveryPoint(recovery);
      as_.StW(Assembler::t1, Assembler::t0, 0);
    }
    if (post_index) {
      // Reload the architectural base so a tagged pointer retains its top
      // byte on writeback; the TBI-stripped temporary is for memory only.
      LoadXOrSp(rn, Assembler::t0);
      if (rm == 31) {
        as_.AddiD(Assembler::t0, Assembler::t0, 4);
      } else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  using VectorImmediateOp = void (Assembler::*)(SimdRegister, SimdRegister, uint32_t);
  using VectorBinary = void (Assembler::*)(SimdRegister, SimdRegister, SimdRegister);
  static constexpr VectorBinary kInterleaveLow[4] = {&Assembler::VilvlB,
                                                     &Assembler::VilvlH,
                                                     &Assembler::VilvlW,
                                                     &Assembler::VilvlD};
  static constexpr VectorBinary kInterleaveHigh[4] = {&Assembler::VilvhB,
                                                      &Assembler::VilvhH,
                                                      &Assembler::VilvhW,
                                                      &Assembler::VilvhD};
  static constexpr VectorBinary kPickEven[4] = {&Assembler::VpickevB,
                                                &Assembler::VpickevH,
                                                &Assembler::VpickevW,
                                                &Assembler::VpickevD};
  static constexpr VectorBinary kPickOdd[4] = {&Assembler::VpickodB,
                                               &Assembler::VpickodH,
                                               &Assembler::VpickodW,
                                               &Assembler::VpickodD};
  static constexpr VectorBinary kVectorAdd[4] = {&Assembler::VaddB,
                                                 &Assembler::VaddH,
                                                 &Assembler::VaddW,
                                                 &Assembler::VaddD};
  static constexpr VectorBinary kVectorSub[4] = {&Assembler::VsubB,
                                                 &Assembler::VsubH,
                                                 &Assembler::VsubW,
                                                 &Assembler::VsubD};

  void WidenUnsigned(SimdRegister dst, SimdRegister src, unsigned size, unsigned shift = 0) {
    if (size == 0) as_.VsllwilHuBu(dst, src, shift);
    if (size == 1) as_.VsllwilWuHu(dst, src, shift);
    if (size == 2) as_.VsllwilDuWu(dst, src, shift);
  }

  using MathFpOp = arm64::MathFpOp;
  using MathFpInsn = arm64::MathFpInsn;

  static bool MathFpCompare(MathFpOp op) {
    return op == MathFpOp::kEq || op == MathFpOp::kGt || op == MathFpOp::kGe ||
           op == MathFpOp::kLt || op == MathFpOp::kLe;
  }
  void MathFpFlushInput(Register value, unsigned width) {
    auto* done = as_.MakeLabel();
    as_.BstrpickD(Assembler::t3, Assembler::t6, 24, 24);
    as_.Beqz(Assembler::t3, *done);
    as_.BstrpickD(Assembler::t3, value, width - 2, 0);
    as_.Beqz(Assembler::t3, *done);
    as_.LiOptimized(Assembler::t4, uint64_t{1} << (width == 64 ? 52 : 23));
    as_.Bgeu(Assembler::t3, Assembler::t4, *done);
    as_.Ori(Assembler::t7, Assembler::t7, 0x80);
    as_.SrliD(value, value, width - 1);
    as_.SlliD(value, value, width - 1);
    as_.Bind(done);
  }
  void EmitMathFpLane(const MathFpInsn& x) {
    PreciseFpLane(as_, [&](Register r, uint64_t address) { LiHost(r, address); }).Emit(x);
  }
  // Common S-vector arithmetic stays in LSX. Guard exceptional inputs and
  // before-rounding underflow boundaries before committing guest state.
  // The slow path below handles NaNs, denormals and fused special cases.
  // a3..a6 are caller-saved and unused by the audited FP lowerings/leaf
  // routines. End the environment before any other instruction, guest access,
  // helper, branch or generated-code exit; no runtime frame/ABI change.
  void EmitOpenFpEnvironment() {
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    as_.LdWU(Assembler::t6, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
    MathFpEnterHostMode();
    as_.Move(Assembler::a3, Assembler::t8);
    as_.Move(Assembler::a4, Assembler::t6);
    as_.LdWU(Assembler::a5, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.Move(Assembler::a6, Assembler::zero);
  }
  // DeferredFpsrFlags(): fold the host Flags that earlier (unified) regions
  // left pending into guest FPSR, or drop them under a special FPCR, and clear
  // them; see the unified backend's SettleHostFpFlags. With the FP environment
  // closed, host FCSR holds exactly those Flags (closing restores it). t0/t1.
  void SettleHostFpFlags() {
    CloseFpEnvironment();
    auto* done = as_.MakeLabel();
    auto* clear = as_.MakeLabel();
    as_.Movfcsr2gr(Assembler::t0);
    as_.BstrpickD(Assembler::t1, Assembler::t0, 20, 16);
    as_.Beqz(Assembler::t1, *done);
    as_.LdWU(Assembler::t1, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
    as_.RotriW(Assembler::t1, Assembler::t1, 24);
    as_.Andi(Assembler::t1, Assembler::t1, FpFlagsDropMask(native_fz_));
    as_.Bnez(Assembler::t1, *clear);
    as_.BitrevW(Assembler::t0, Assembler::t0);
    as_.BstrpickD(Assembler::t0, Assembler::t0, 15, 11);
    as_.LdWU(Assembler::t1, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.Or(Assembler::t1, Assembler::t1, Assembler::t0);
    as_.StW(Assembler::t1, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.Bind(clear);
    as_.Movgr2fcsrStatus(Assembler::zero);
    as_.Bind(done);
  }
  void EmitCloseFpEnvironment() {
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    as_.StW(Assembler::a5, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    // FCSR writes serialize the FP pipeline. Ordinary mixed loops often
    // already have the saved control/flags/cause after the last operation.
    // Only rounding mode and enables matter to later code; sticky Flags and
    // Cause are not guest state, so ignore differences confined to them.
    // Lazy FPSR folds host Flags into guest FPSR, so restore them exactly.
    auto* restored = as_.MakeLabel();
    as_.Movfcsr2gr(Assembler::t0);
    as_.Xor(Assembler::t0, Assembler::t0, Assembler::a3);
    if (!lazy_fpsr_) as_.Andi(Assembler::t0, Assembler::t0, 0x31f);
    as_.Beqz(Assembler::t0, *restored);
    as_.Movgr2fcsr(Assembler::a3);
    as_.Bind(restored);
  }
  void CloseFpEnvironment() {
    ResetSGuardKnowledge();
    if (!fp_environment_active_) return;
    EmitCloseFpEnvironment();
    fp_environment_active_ = false;
  }
  void LoadMathFpControl() {
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    if (fp_environment_active_)
      as_.Move(Assembler::t6, Assembler::a4);
    else
      as_.LdWU(Assembler::t6, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
  }
  void CommitMathFpCauses() {
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    if (fp_environment_active_) {
      as_.Or(Assembler::a5, Assembler::a5, Assembler::t2);
    } else {
      as_.LdWU(Assembler::t0, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t2);
      as_.StW(Assembler::t0, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    }
  }
  void MathFpEnterHostMode(unsigned rounding = 5) {
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    if (fp_environment_active_) {
      CHECK_EQ(rounding, 5u);
      return;
    }
    as_.Movfcsr2gr(Assembler::t8);
    if (rounding < 4) {
      constexpr unsigned host_rounding[] = {0, 2, 3, 1};
      as_.LiOptimized(Assembler::t1, host_rounding[rounding] << 8);
    } else {
      as_.BstrpickD(Assembler::t0, Assembler::t6, 23, 22);
      as_.SlliD(Assembler::t0, Assembler::t0, 1);
      as_.LiOptimized(Assembler::t1, 0x78);
      as_.SrlD(Assembler::t1, Assembler::t1, Assembler::t0);
      as_.Andi(Assembler::t1, Assembler::t1, 3);
      as_.SlliD(Assembler::t1, Assembler::t1, 8);
    }
    // Native Cause bits describe each operation independently of sticky
    // Flags. Avoid a serializing write when rounding and enables already fit.
    auto* ready = as_.MakeLabel();
    as_.Andi(Assembler::t0, Assembler::t8, 0x31f);
    as_.Beq(Assembler::t0, Assembler::t1, *ready);
    as_.Movgr2fcsr(Assembler::t1);
    as_.Bind(ready);
  }
  void MathFpLeaveHostMode(Register observed = Assembler::t0) {
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    if (fp_environment_active_) return;
    auto* done = as_.MakeLabel();
    if (observed == Assembler::t0) as_.Movfcsr2gr(observed);
    as_.Beq(observed, Assembler::t8, *done);
    as_.Movgr2fcsr(Assembler::t8);
    as_.Bind(done);
  }
  void VectorConstant(SimdRegister dst, unsigned width, uint64_t value) {
    as_.LiOptimized(Assembler::t0, value);
    width == 64 ? as_.Vreplgr2vrD(dst, Assembler::t0) : as_.Vreplgr2vrW(dst, Assembler::t0);
  }

  void VectorAny(SimdRegister value,
                 unsigned bytes,
                 Assembler::Label& target,
                 bool nonzero = true) {
    as_.Movfr2grD(Assembler::t0, value);
    if (bytes > 8) {
      as_.VbsrlV(Assembler::vr15, value, 8);
      as_.Movfr2grD(Assembler::t1, Assembler::vr15);
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
    } else if (bytes == 4) {
      ZeroExtend32(Assembler::t0);
    }
    nonzero ? as_.Bnez(Assembler::t0, target) : as_.Beqz(Assembler::t0, target);
  }

  void VectorKeepBytes(SimdRegister value, unsigned bytes) {
    if (bytes < 16) {
      as_.VbsllV(value, value, 16 - bytes);
      as_.VbsrlV(value, value, 16 - bytes);
    }
  }

  // Guard all active lanes without depending on host FP control or touching
  // FPSR. Both signed zeros are admitted; denormals, infinities and NaNs use
  // the complete ARM path. Scratch: vr9..vr15, t0/t1.
  void MathFpGuardNormal(SimdRegister value,
                         unsigned width,
                         unsigned bytes,
                         Assembler::Label& slow) {
    const uint64_t low = width == 64 ? 0x0020000000000000ULL : 0x01000000;
    const uint64_t span = width == 64 ? 0xffc0000000000000ULL : 0xfe000000;
    VectorConstant(Assembler::vr12, width, low);
    VectorConstant(Assembler::vr13, width, span);
    as_.VxorV(Assembler::vr14, Assembler::vr14, Assembler::vr14);
    width == 64 ? as_.VslliD(Assembler::vr9, value, 1) : as_.VslliW(Assembler::vr9, value, 1);
    width == 64 ? as_.VseqD(Assembler::vr10, Assembler::vr9, Assembler::vr14)
                : as_.VseqW(Assembler::vr10, Assembler::vr9, Assembler::vr14);
    width == 64 ? as_.VsubD(Assembler::vr9, Assembler::vr9, Assembler::vr12)
                : as_.VsubW(Assembler::vr9, Assembler::vr9, Assembler::vr12);
    width == 64 ? as_.VsleDu(Assembler::vr9, Assembler::vr13, Assembler::vr9)
                : as_.VsleWu(Assembler::vr9, Assembler::vr13, Assembler::vr9);
    as_.VxorV(Assembler::vr9, Assembler::vr9, Assembler::vr10);
    VectorAny(Assembler::vr9, bytes, slow);
  }

  // Inputs contain no NaNs or denormals. Integer order keys give ARM's
  // signed-zero min/max ordering without changing host FCSR or guest FPSR.
  void MathFpOrderedVector(unsigned width, MathFpOp op) {
    const bool compare = MathFpCompare(op);
    if (compare) {
      as_.VxorV(Assembler::vr12, Assembler::vr12, Assembler::vr12);
      for (auto value : {Assembler::vr1, Assembler::vr2}) {
        width == 64 ? as_.VslliD(Assembler::vr9, value, 1) : as_.VslliW(Assembler::vr9, value, 1);
        width == 64 ? as_.VseqD(Assembler::vr9, Assembler::vr9, Assembler::vr12)
                    : as_.VseqW(Assembler::vr9, Assembler::vr9, Assembler::vr12);
        as_.VnorV(Assembler::vr9, Assembler::vr9, Assembler::vr9);
        as_.VandV(value, value, Assembler::vr9);
      }
    }
    VectorConstant(Assembler::vr12, width, uint64_t{1} << (width - 1));
    width == 64 ? as_.VsraiD(Assembler::vr9, Assembler::vr1, 63)
                : as_.VsraiW(Assembler::vr9, Assembler::vr1, 31);
    width == 64 ? as_.VsraiD(Assembler::vr10, Assembler::vr2, 63)
                : as_.VsraiW(Assembler::vr10, Assembler::vr2, 31);
    as_.VorV(Assembler::vr9, Assembler::vr9, Assembler::vr12);
    as_.VorV(Assembler::vr10, Assembler::vr10, Assembler::vr12);
    as_.VxorV(Assembler::vr9, Assembler::vr9, Assembler::vr1);
    as_.VxorV(Assembler::vr10, Assembler::vr10, Assembler::vr2);
    const auto less = width == 64 ? &Assembler::VsltDu : &Assembler::VsltWu;
    const auto le = width == 64 ? &Assembler::VsleDu : &Assembler::VsleWu;
    if (compare) {
      switch (op) {
        case MathFpOp::kEq:
          width == 64 ? as_.VseqD(Assembler::vr0, Assembler::vr9, Assembler::vr10)
                      : as_.VseqW(Assembler::vr0, Assembler::vr9, Assembler::vr10);
          break;
        case MathFpOp::kGt:
          (as_.*less)(Assembler::vr0, Assembler::vr10, Assembler::vr9);
          break;
        case MathFpOp::kGe:
          (as_.*le)(Assembler::vr0, Assembler::vr10, Assembler::vr9);
          break;
        case MathFpOp::kLt:
          (as_.*less)(Assembler::vr0, Assembler::vr9, Assembler::vr10);
          break;
        default:
          (as_.*le)(Assembler::vr0, Assembler::vr9, Assembler::vr10);
          break;
      }
    } else {
      const bool minimum = op == MathFpOp::kMin || op == MathFpOp::kMinNum;
      (as_.*less)(Assembler::vr9,
                  minimum ? Assembler::vr10 : Assembler::vr9,
                  minimum ? Assembler::vr9 : Assembler::vr10);
      as_.VbitselV(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr9);
    }
  }

  // Vector FRINTA: truncate, inspect the exact fractional remainder, and add
  // signed one only at |fraction| >= 0.5. All arithmetic is exact here, even
  // under directed host rounding. Inputs must be finite normal values/zero.
  // vr1 remains the original input, vr0 is the rounded result.
  void MathFpRoundAway(unsigned width) {
    width == 64 ? as_.VfrintrzD(Assembler::vr0, Assembler::vr1)
                : as_.VfrintrzS(Assembler::vr0, Assembler::vr1);
    width == 64 ? as_.VfsubD(Assembler::vr9, Assembler::vr1, Assembler::vr0)
                : as_.VfsubS(Assembler::vr9, Assembler::vr1, Assembler::vr0);
    VectorConstant(Assembler::vr10, width, (uint64_t{1} << (width - 1)) - 1);
    as_.VandV(Assembler::vr9, Assembler::vr9, Assembler::vr10);
    VectorConstant(Assembler::vr10, width, width == 64 ? 0x3fe0000000000000ULL : 0x3f000000);
    width == 64 ? as_.VsleDu(Assembler::vr9, Assembler::vr10, Assembler::vr9)
                : as_.VsleWu(Assembler::vr9, Assembler::vr10, Assembler::vr9);
    VectorConstant(Assembler::vr10, width, uint64_t{1} << (width - 1));
    as_.VandV(Assembler::vr10, Assembler::vr1, Assembler::vr10);
    VectorConstant(Assembler::vr11, width, width == 64 ? 0x3ff0000000000000ULL : 0x3f800000);
    as_.VorV(Assembler::vr10, Assembler::vr10, Assembler::vr11);
    width == 64 ? as_.VfaddD(Assembler::vr10, Assembler::vr0, Assembler::vr10)
                : as_.VfaddS(Assembler::vr10, Assembler::vr0, Assembler::vr10);
    as_.VbitselV(Assembler::vr0, Assembler::vr0, Assembler::vr10, Assembler::vr9);
  }

  void MathFpGuardInput(SimdRegister value,
                        unsigned reg,
                        unsigned width,
                        unsigned bytes,
                        bool complete,
                        Assembler::Label& slow) {
    const int slot = value_fp_ ? value_fp_->sources[reg] : cached_v_registers_[reg];
    if (!fp_environment_active_ || !fp_guard_reuse_ || !complete || slot < 0) {
      MathFpGuardNormal(value, width, bytes, slow);
      return;
    }
    // Runtime validity, not a compile-time assumption: an earlier slow path
    // can return with unchanged NaN inputs. Every slow return resets a6, and
    // every destination write clears its slot. Width changes close the span.
    auto* checked = as_.MakeLabel();
    as_.Andi(Assembler::t0, Assembler::a6, 1u << slot);
    as_.Bnez(Assembler::t0, *checked);
    MathFpGuardNormal(value, width, bytes, slow);
    as_.Ori(Assembler::a6, Assembler::a6, 1u << slot);
    as_.Bind(checked);
    if (writeback_metrics_) ++writeback_metrics_->fp_guard_reuse_sites;
  }

  void MathFpFastExtended(const MathFpInsn& x, Assembler::Label& slow) {
    const unsigned width = x.width, bytes = width / 8 * x.lanes;
    const bool from_int = x.op == MathFpOp::kFromInt, to_int = x.op == MathFpOp::kToInt;
    const bool round = x.op == MathFpOp::kRound;
    const bool fused = x.op == MathFpOp::kFma || x.op == MathFpOp::kFms;
    const bool ordered = MathFpCompare(x.op) || x.op == MathFpOp::kMin || x.op == MathFpOp::kMax ||
                         x.op == MathFpOp::kMinNum || x.op == MathFpOp::kMaxNum;
    const bool unary = MathFpUnary(x.op);
    LoadV(x.rn, Assembler::vr1);
    if (!unary && !x.zero)
      LoadV(x.rm, Assembler::vr2);
    else
      as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
    if (x.indexed) {
      if (width == 32)
        as_.Vshuf4iW(Assembler::vr2, Assembler::vr2, x.element * 0x55);
      else if (x.element)
        as_.VpickodD(Assembler::vr2, Assembler::vr2, Assembler::vr2);
      else
        as_.VpickevD(Assembler::vr2, Assembler::vr2, Assembler::vr2);
    }
    if (x.pair) {
      if (width == 32) {
        if (x.lanes == 2) as_.VilvlD(Assembler::vr1, Assembler::vr2, Assembler::vr1);
        if (x.lanes < 4) as_.VorV(Assembler::vr2, Assembler::vr1, Assembler::vr1);
        as_.VpickodW(Assembler::vr3, Assembler::vr2, Assembler::vr1);
        as_.VpickevW(Assembler::vr1, Assembler::vr2, Assembler::vr1);
      } else {
        if (x.lanes == 1) as_.VorV(Assembler::vr2, Assembler::vr1, Assembler::vr1);
        as_.VpickodD(Assembler::vr3, Assembler::vr2, Assembler::vr1);
        as_.VpickevD(Assembler::vr1, Assembler::vr2, Assembler::vr1);
      }
      as_.VorV(Assembler::vr2, Assembler::vr3, Assembler::vr3);
    }
    if (x.absolute) {
      VectorConstant(Assembler::vr9, width, (uint64_t{1} << (width - 1)) - 1);
      as_.VandV(Assembler::vr1, Assembler::vr1, Assembler::vr9);
      as_.VandV(Assembler::vr2, Assembler::vr2, Assembler::vr9);
    }
    VectorKeepBytes(Assembler::vr1, bytes);
    VectorKeepBytes(Assembler::vr2, bytes);
    if (fused) {
      LoadV(x.rd, Assembler::vr3);
      VectorKeepBytes(Assembler::vr3, bytes);
    }
    if (!from_int) {
      MathFpGuardInput(Assembler::vr1, x.rn, width, bytes, !x.pair, slow);
      if (!unary)
        MathFpGuardInput(
            Assembler::vr2, x.rm, width, bytes, !x.pair && !x.indexed && !x.zero, slow);
      if (fused) MathFpGuardInput(Assembler::vr3, x.rd, width, bytes, true, slow);
    }
    if (ordered) {
      MathFpOrderedVector(width, x.op);
    } else {
      LoadMathFpControl();
      if (x.op == MathFpOp::kFms) {
        VectorConstant(Assembler::vr9, width, uint64_t{1} << (width - 1));
        as_.VxorV(Assembler::vr1, Assembler::vr1, Assembler::vr9);
      }
      if (to_int && x.fractional) {
        // Keep fixed-point scaling finite and safely inside the integer
        // range. Boundary/clamping cases retain the exact scalar algorithm.
        const unsigned bias = width == 64 ? 1023 : 127, frac = width == 64 ? 52 : 23;
        VectorConstant(Assembler::vr10, width, (uint64_t{1} << (width - 1)) - 1);
        as_.VandV(Assembler::vr9, Assembler::vr1, Assembler::vr10);
        VectorConstant(Assembler::vr10, width, uint64_t{bias + width - 1 - x.fractional} << frac);
        width == 64 ? as_.VsleDu(Assembler::vr9, Assembler::vr10, Assembler::vr9)
                    : as_.VsleWu(Assembler::vr9, Assembler::vr10, Assembler::vr9);
        VectorAny(Assembler::vr9, bytes, slow);
      }
      MathFpEnterHostMode((round || to_int) ? (x.rounding == 4 ? 3 : x.rounding) : 5);
      if (to_int && x.fractional) {
        VectorConstant(
            Assembler::vr9,
            width,
            uint64_t{(width == 64 ? 1023u : 127u) + x.fractional} << (width == 64 ? 52 : 23));
        width == 64 ? as_.VfmulD(Assembler::vr1, Assembler::vr1, Assembler::vr9)
                    : as_.VfmulS(Assembler::vr1, Assembler::vr1, Assembler::vr9);
      }
      if ((round || to_int) && x.rounding == 4) {
        MathFpRoundAway(width);
        if (to_int) {
          // The final conversion sees integral input. Record inexact from
          // the original value separately before replacing vr1.
          width == 64 ? as_.VseqD(Assembler::vr16, Assembler::vr0, Assembler::vr1)
                      : as_.VseqW(Assembler::vr16, Assembler::vr0, Assembler::vr1);
          as_.VnorV(Assembler::vr16, Assembler::vr16, Assembler::vr16);
          as_.VorV(Assembler::vr1, Assembler::vr0, Assembler::vr0);
        }
      }
      if (from_int) {
        if (width == 64)
          x.uns ? as_.VffintDLu(Assembler::vr0, Assembler::vr1)
                : as_.VffintDL(Assembler::vr0, Assembler::vr1);
        else
          x.uns ? as_.VffintSWu(Assembler::vr0, Assembler::vr1)
                : as_.VffintSW(Assembler::vr0, Assembler::vr1);
      } else if (to_int) {
        if (width == 64)
          x.uns ? as_.VftintLuD(Assembler::vr0, Assembler::vr1)
                : as_.VftintLD(Assembler::vr0, Assembler::vr1);
        else
          x.uns ? as_.VftintWuS(Assembler::vr0, Assembler::vr1)
                : as_.VftintWS(Assembler::vr0, Assembler::vr1);
      } else if (round) {
        if (x.rounding != 4)
          width == 64 ? as_.VfrintD(Assembler::vr0, Assembler::vr1)
                      : as_.VfrintS(Assembler::vr0, Assembler::vr1);
      } else if (x.op == MathFpOp::kSqrt) {
        width == 64 ? as_.VfsqrtD(Assembler::vr0, Assembler::vr1)
                    : as_.VfsqrtS(Assembler::vr0, Assembler::vr1);
      } else if (x.op == MathFpOp::kAbsDiff) {
        width == 64 ? as_.VfsubD(Assembler::vr0, Assembler::vr1, Assembler::vr2)
                    : as_.VfsubS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      } else if (x.op == MathFpOp::kAdd) {
        width == 64 ? as_.VfaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2)
                    : as_.VfaddS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      } else if (x.op == MathFpOp::kMul) {
        width == 64 ? as_.VfmulD(Assembler::vr0, Assembler::vr1, Assembler::vr2)
                    : as_.VfmulS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      } else {
        CHECK(fused);
        width == 64 ? as_.VfmaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3)
                    : as_.VfmaddS(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
      }
      as_.Movfcsr2gr(Assembler::t2);
      if (from_int && x.fractional) {
        VectorConstant(
            Assembler::vr9,
            width,
            uint64_t{(width == 64 ? 1023u : 127u) - x.fractional} << (width == 64 ? 52 : 23));
        width == 64 ? as_.VfmulD(Assembler::vr0, Assembler::vr0, Assembler::vr9)
                    : as_.VfmulS(Assembler::vr0, Assembler::vr0, Assembler::vr9);
      }
      MathFpLeaveHostMode();
      // A failed fast operation has not committed registers or FPSR. Restore
      // host FCSR before every exceptional exit and recompute with ARM rules.
      as_.BstrpickD(Assembler::t0, Assembler::t2, 28, 28);
      as_.Bnez(Assembler::t0, slow);
      if (!round && !to_int && !from_int) {
        auto* not_tiny = as_.MakeLabel();
        // A zero result without an underflow Cause is exact (normal/zero
        // inputs were checked above). Do not deopt it merely because FZ is
        // enabled. Rounded-to-zero underflow must still use ARM's full rules.
        as_.BstrpickD(Assembler::t0, Assembler::t2, 24, 24);
        as_.BstrpickD(Assembler::t1, Assembler::t6, 24, 24);
        as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
        as_.Beqz(Assembler::t0, *not_tiny);
        VectorConstant(Assembler::vr9, width, (uint64_t{1} << (width - 1)) - 1);
        as_.VandV(Assembler::vr9, Assembler::vr0, Assembler::vr9);
        VectorConstant(Assembler::vr10, width, uint64_t{1} << (width == 64 ? 52 : 23));
        width == 64 ? as_.VsleDu(Assembler::vr9, Assembler::vr9, Assembler::vr10)
                    : as_.VsleWu(Assembler::vr9, Assembler::vr9, Assembler::vr10);
        VectorAny(Assembler::vr9, bytes, *not_tiny, false);
        // Keep the all-normal path as short as before. Only a possibly tiny
        // lane needs the additional exact-zero proof.
        as_.BstrpickD(Assembler::t0, Assembler::t2, 25, 25);
        as_.Bnez(Assembler::t0, slow);
        VectorConstant(Assembler::vr9, width, (uint64_t{1} << (width - 1)) - 1);
        as_.VandV(Assembler::vr9, Assembler::vr0, Assembler::vr9);
        // Unsigned (abs(result) - 1) < min_normal excludes signed zeros
        // while retaining all subnormals and the before-rounding boundary.
        VectorConstant(Assembler::vr10, width, 1);
        width == 64 ? as_.VsubD(Assembler::vr9, Assembler::vr9, Assembler::vr10)
                    : as_.VsubW(Assembler::vr9, Assembler::vr9, Assembler::vr10);
        VectorConstant(Assembler::vr10, width, uint64_t{1} << (width == 64 ? 52 : 23));
        width == 64 ? as_.VsltDu(Assembler::vr9, Assembler::vr9, Assembler::vr10)
                    : as_.VsltWu(Assembler::vr9, Assembler::vr9, Assembler::vr10);
        VectorAny(Assembler::vr9, bytes, slow);
        as_.Bind(not_tiny);
      }
      if (!round || x.exact) {
        as_.BitrevW(Assembler::t2, Assembler::t2);
        as_.BstrpickD(Assembler::t2, Assembler::t2, 7, 3);
        if (to_int && x.rounding == 4) {
          as_.Movfr2grD(Assembler::t0, Assembler::vr16);
          if (bytes > 8) {
            as_.VbsrlV(Assembler::vr16, Assembler::vr16, 8);
            as_.Movfr2grD(Assembler::t1, Assembler::vr16);
            as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
          }
          as_.Sltu(Assembler::t0, Assembler::zero, Assembler::t0);
          as_.SlliD(Assembler::t0, Assembler::t0, 4);
          as_.Or(Assembler::t2, Assembler::t2, Assembler::t0);
        }
        CommitMathFpCauses();
      }
      if (x.op == MathFpOp::kAbsDiff) {
        VectorConstant(Assembler::vr9, width, (uint64_t{1} << (width - 1)) - 1);
        as_.VandV(Assembler::vr0, Assembler::vr0, Assembler::vr9);
      }
    }
    VectorKeepBytes(Assembler::vr0, bytes);
    if (!fp_span_current_) StoreV(x.rd, Assembler::vr0);
  }

  static bool IsReusableSGuard(const MathFpInsn& x) {
    return x.width == 32 && x.lanes == 4 && !x.absolute && !x.zero &&
           (x.op == MathFpOp::kFma || x.op == MathFpOp::kFms ||
            (x.op == MathFpOp::kMul && x.indexed));
  }

  void ResetSGuardKnowledge() {
    fp_s_guard_constants_ = false;
    fp_s_guard_known_ = 0;
  }

  void EmitSGuardConstants() {
    as_.VxorV(Assembler::vr14, Assembler::vr14, Assembler::vr14);
    as_.LiOptimized(Assembler::t0, 0x01000000u);
    as_.Vreplgr2vrW(Assembler::vr12, Assembler::t0);
    as_.LiOptimized(Assembler::t0, 0xfe000000u);
    as_.Vreplgr2vrW(Assembler::vr13, Assembler::t0);
  }

  void MathFpFastVector(const MathFpInsn& x, Assembler::Label& slow) {
    const bool step = x.op == MathFpOp::kRecps || x.op == MathFpOp::kRsqrts;
    const bool fused = step || x.op == MathFpOp::kFma || x.op == MathFpOp::kFms;
    const bool multiply = x.op == MathFpOp::kMul;
    const bool compare = MathFpCompare(x.op);
    const bool minimum = x.op == MathFpOp::kMin || x.op == MathFpOp::kMinNum;
    const bool copy_n = x.absolute || x.lanes == 2 || compare || step || x.op == MathFpOp::kFms;
    const bool copy_m = x.absolute || x.lanes == 2 || compare || x.indexed;
    SimdRegister vn = Assembler::vr1, vm = Assembler::vr2, va = Assembler::vr3;
    if (copy_n)
      LoadV(x.rn, vn);
    else
      vn = ReadV(x.rn, vn);
    if (x.zero)
      as_.VxorV(vm, vm, vm);
    else if (copy_m)
      LoadV(x.rm, vm);
    else
      vm = ReadV(x.rm, vm);
    if (x.absolute) {
      as_.LiOptimized(Assembler::t0, 0x7fffffffu);
      as_.Vreplgr2vrW(Assembler::vr3, Assembler::t0);
      as_.VandV(vn, vn, Assembler::vr3);
      as_.VandV(vm, vm, Assembler::vr3);
    }
    if (x.indexed) as_.Vshuf4iW(vm, vm, x.element * 0x55);
    if (step) {
      as_.LiOptimized(Assembler::t0, x.op == MathFpOp::kRsqrts ? 0x3fc00000 : 0x40000000);
      as_.Vreplgr2vrW(Assembler::vr3, Assembler::t0);
    } else if (fused) {
      if (x.lanes == 2)
        LoadV(x.rd, va);
      else
        va = ReadV(x.rd, va);
    }
    LoadMathFpControl();
    auto any = [&](SimdRegister v, Assembler::Label& target, bool nonzero = true) {
      as_.Movfr2grD(Assembler::t0, v);
      if (x.lanes == 4) {
        as_.VbsrlV(Assembler::vr11, v, 8);
        as_.Movfr2grD(Assembler::t1, Assembler::vr11);
        as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      nonzero ? as_.Bnez(Assembler::t0, target) : as_.Beqz(Assembler::t0, target);
    };
    if (fused || multiply) {
      const SimdRegister operands[] = {vn, vm, va};
      const unsigned operand_count = fused ? 3 : 2;
      {
        ScopedEmissionCost guard_cost(costs_, CodeCost::kFpInputGuard);
        as_.VxorV(Assembler::vr10, Assembler::vr10, Assembler::vr10);
        const bool reuse = fp_environment_active_ && fp_s_guard_reuse_ && IsReusableSGuard(x);
        if (!reuse || !fp_s_guard_constants_) EmitSGuardConstants();
        fp_s_guard_constants_ = reuse;
        unsigned checked_slots = 0;
        const unsigned guest_operands[] = {x.rn, x.rm, x.rd};
        // For a = bits << 1, normal finite values satisfy
        // uint32_t(a - 0x01000000) < 0xfe000000. Zero fails this
        // range test too; XOR its mask to admit both signed zeros while
        // continuing to reject every subnormal, infinity and NaN.
        for (unsigned i = 0; i < operand_count; ++i) {
          // Alias operands have the same classification. Indexed operands only
          // validate a selected lane, so do not treat them as a full-vector proof.
          if (i == 1 && !x.zero && !x.indexed && x.rm == x.rn) continue;
          if (i == 2 && !step && (x.rd == x.rn || (!x.zero && !x.indexed && x.rd == x.rm)))
            continue;
          const unsigned guest = guest_operands[i];
          const int slot = value_fp_ ? value_fp_->sources[guest] : FindCachedVRegister(guest);
          // Only unchanged, previously checked full vectors get a runtime test.
          // New operands use the original batched guard without bit-test overhead.
          // Indexed rm proves one lane only, so never records a full-vector fact.
          const unsigned bit = reuse && slot >= 0 && !(i == 1 && x.indexed) ? 1u << slot : 0;
          auto* checked = bit && (fp_s_guard_known_ & bit) ? as_.MakeLabel() : nullptr;
          if (checked) {
            as_.Andi(Assembler::t0, Assembler::a6, bit);
            as_.Bnez(Assembler::t0, *checked);
            if (writeback_metrics_) ++writeback_metrics_->fp_guard_reuse_sites;
          }
          auto reg = operands[i];
          as_.VslliW(Assembler::vr9, reg, 1);
          as_.VseqW(Assembler::vr11, Assembler::vr9, Assembler::vr14);
          as_.VsubW(Assembler::vr9, Assembler::vr9, Assembler::vr12);
          as_.VsleWu(Assembler::vr9, Assembler::vr13, Assembler::vr9);
          as_.VxorV(Assembler::vr9, Assembler::vr9, Assembler::vr11);
          as_.VorV(Assembler::vr10, Assembler::vr10, Assembler::vr9);
          if (checked) as_.Bind(checked);
          checked_slots |= bit;
        }
        any(Assembler::vr10, slow);
        if (checked_slots) {
          as_.Ori(Assembler::a6, Assembler::a6, checked_slots);
          fp_s_guard_known_ |= checked_slots;
        }
      }
      if (x.op == MathFpOp::kRsqrts) {
        // A normal multiplicand with exponent > 1 can be halved exactly.
        // Other lanes use the complete fused-step path, including 0*infinity.
        as_.VslliW(Assembler::vr9, vn, 1);
        as_.VsrliW(Assembler::vr9, Assembler::vr9, 24);
        as_.LiOptimized(Assembler::t0, 1);
        as_.Vreplgr2vrW(Assembler::vr12, Assembler::t0);
        as_.VsleWu(Assembler::vr9, Assembler::vr9, Assembler::vr12);
        any(Assembler::vr9, slow);
        as_.LiOptimized(Assembler::t0, 0x00800000);
        as_.Vreplgr2vrW(Assembler::vr12, Assembler::t0);
        as_.VsubW(vn, vn, Assembler::vr12);
      }
      if (x.lanes == 2)
        for (unsigned i = 0; i < operand_count; ++i) {
          auto reg = operands[i];
          as_.VbsllV(reg, reg, 8);
          as_.VbsrlV(reg, reg, 8);
        }
      if (step || x.op == MathFpOp::kFms) {
        as_.LiOptimized(Assembler::t0, 0x80000000u);
        as_.Vreplgr2vrW(Assembler::vr9, Assembler::t0);
        as_.VxorV(vn, vn, Assembler::vr9);
      }
      MathFpEnterHostMode();
      {
        ScopedEmissionCost arithmetic_cost(costs_, CodeCost::kFpArithmetic);
        if (multiply)
          as_.VfmulS(Assembler::vr0, vn, vm);
        else
          as_.VfmaddS(Assembler::vr0, vn, vm, va);
      }
      as_.Movfcsr2gr(Assembler::t2);
      MathFpLeaveHostMode(Assembler::t2);
      {
        ScopedEmissionCost result_cost(costs_, CodeCost::kFpResultGuard);
        // Restoring host FCSR precedes every branch to the slow path.
        auto* not_tiny = as_.MakeLabel();
        // Exact zeros need no FZ repair. Underflowed zeros and tiny nonzero
        // results retain the complete path, including tininess before rounding.
        as_.BstrpickD(Assembler::t0, Assembler::t2, 24, 24);
        as_.BstrpickD(Assembler::t1, Assembler::t6, 24, 24);
        as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
        as_.Beqz(Assembler::t0, *not_tiny);
        as_.LiOptimized(Assembler::t0, 0x7fffffffu);
        as_.Vreplgr2vrW(Assembler::vr9, Assembler::t0);
        as_.VandV(Assembler::vr9, Assembler::vr9, Assembler::vr0);
        as_.LiOptimized(Assembler::t0, 0x00800000);
        as_.Vreplgr2vrW(Assembler::vr10, Assembler::t0);
        as_.VsleWu(Assembler::vr9, Assembler::vr9, Assembler::vr10);
        any(Assembler::vr9, *not_tiny, false);
        as_.BstrpickD(Assembler::t0, Assembler::t2, 25, 25);
        as_.Bnez(Assembler::t0, slow);
        as_.LiOptimized(Assembler::t0, 0x7fffffffu);
        as_.Vreplgr2vrW(Assembler::vr9, Assembler::t0);
        as_.VandV(Assembler::vr9, Assembler::vr9, Assembler::vr0);
        as_.LiOptimized(Assembler::t0, 1);
        as_.Vreplgr2vrW(Assembler::vr10, Assembler::t0);
        as_.VsubW(Assembler::vr9, Assembler::vr9, Assembler::vr10);
        as_.LiOptimized(Assembler::t0, 0x00800000);
        as_.Vreplgr2vrW(Assembler::vr10, Assembler::t0);
        as_.VsltWu(Assembler::vr9, Assembler::vr9, Assembler::vr10);
        any(Assembler::vr9, slow);
        as_.Bind(not_tiny);
      }
      as_.BitrevW(Assembler::t2, Assembler::t2);
      as_.BstrpickD(Assembler::t2, Assembler::t2, 7, 3);
      CommitMathFpCauses();
    } else {
      as_.BstrpickD(Assembler::t0, Assembler::t6, 24, 24);
      as_.Bnez(Assembler::t0, slow);
      as_.LiOptimized(Assembler::t0, 0x7fffffffu);
      as_.Vreplgr2vrW(Assembler::vr3, Assembler::t0);
      as_.VandV(Assembler::vr9, vn, Assembler::vr3);
      as_.VandV(Assembler::vr10, vm, Assembler::vr3);
      as_.LiOptimized(Assembler::t0, 0x7f800000u);
      as_.Vreplgr2vrW(Assembler::vr3, Assembler::t0);
      as_.VsltWu(Assembler::vr9, Assembler::vr3, Assembler::vr9);
      as_.VsltWu(Assembler::vr10, Assembler::vr3, Assembler::vr10);
      as_.VorV(Assembler::vr9, Assembler::vr9, Assembler::vr10);
      any(Assembler::vr9, slow);
      if (x.lanes == 2)
        for (auto reg : {vn, vm}) {
          as_.VbsllV(reg, reg, 8);
          as_.VbsrlV(reg, reg, 8);
        }
      if (compare)
        for (auto reg : {vn, vm}) {
          as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
          as_.VslliW(Assembler::vr9, reg, 1);
          as_.VseqW(Assembler::vr9, Assembler::vr9, Assembler::vr3);
          as_.VnorV(Assembler::vr9, Assembler::vr9, Assembler::vr9);
          as_.VandV(reg, reg, Assembler::vr9);
        }
      // Monotonic unsigned keys retain the ARM signed-zero ordering and
      // avoid touching host FCSR for a comparison without NaN operands.
      as_.LiOptimized(Assembler::t0, 0x80000000u);
      as_.Vreplgr2vrW(Assembler::vr3, Assembler::t0);
      as_.VsraiW(Assembler::vr9, vn, 31);
      as_.VorV(Assembler::vr9, Assembler::vr9, Assembler::vr3);
      as_.VxorV(Assembler::vr9, Assembler::vr9, vn);
      as_.VsraiW(Assembler::vr10, vm, 31);
      as_.VorV(Assembler::vr10, Assembler::vr10, Assembler::vr3);
      as_.VxorV(Assembler::vr10, Assembler::vr10, vm);
      if (compare) {
        switch (x.op) {
          case MathFpOp::kEq:
            as_.VseqW(Assembler::vr0, Assembler::vr9, Assembler::vr10);
            break;
          case MathFpOp::kGt:
            as_.VsltWu(Assembler::vr0, Assembler::vr10, Assembler::vr9);
            break;
          case MathFpOp::kGe:
            as_.VsleWu(Assembler::vr0, Assembler::vr10, Assembler::vr9);
            break;
          case MathFpOp::kLt:
            as_.VsltWu(Assembler::vr0, Assembler::vr9, Assembler::vr10);
            break;
          default:
            as_.VsleWu(Assembler::vr0, Assembler::vr9, Assembler::vr10);
            break;
        }
      } else {
        as_.VsltWu(Assembler::vr9,
                   minimum ? Assembler::vr10 : Assembler::vr9,
                   minimum ? Assembler::vr9 : Assembler::vr10);
        as_.VxorV(Assembler::vr0, vn, vm);
        as_.VandV(Assembler::vr0, Assembler::vr0, Assembler::vr9);
        as_.VxorV(Assembler::vr0, Assembler::vr0, vn);
      }
    }
    if (x.lanes == 2) {
      as_.VbsllV(Assembler::vr0, Assembler::vr0, 8);
      as_.VbsrlV(Assembler::vr0, Assembler::vr0, 8);
    }
    if (!fp_span_current_) StoreV(x.rd, Assembler::vr0);
  }
  // FP16 conversion is integer-only: FPCR.FZ16 is ignored for these
  // conversions, while FZ applies to single inputs and AHP changes exponent 31.
  void HalfWidenLane() { PreciseFpLane(as_, {}).HalfWidenLane(32); }
  void HalfNarrowLane() { PreciseFpLane(as_, {}).HalfNarrowLane(32); }

  // These leaf bodies own arithmetic only. The caller supplies original
  // vr9 inputs, FPCR/FPSR in t6/t7 and commits its destination afterwards.
  void EmitHalfSlowBody(bool widen) {
    as_.VxorV(Assembler::vr12, Assembler::vr12, Assembler::vr12);
    for (unsigned lane = 0; lane < 4; ++lane) {
      as_.VbsrlV(Assembler::vr0, Assembler::vr9, lane * (widen ? 2 : 4));
      as_.Movfr2grD(Assembler::t0, Assembler::vr0);
      as_.BstrpickD(Assembler::t0, Assembler::t0, widen ? 15 : 31, 0);
      if (widen)
        HalfWidenLane();
      else
        HalfNarrowLane();
      InsertIntegerLane(Assembler::vr12, Assembler::t0, widen ? 2 : 1, lane);
    }
  }

  bool TranslateHalfConvert(uint32_t insn) {
    const bool widen = insn & (1u << 12), high = insn & (1u << 30);
    const unsigned rd = insn & 31;
    LoadV((insn >> 5) & 31, Assembler::vr9);
    if (widen && high) as_.VbsrlV(Assembler::vr9, Assembler::vr9, 8);
    as_.VxorV(Assembler::vr12, Assembler::vr12, Assembler::vr12);
    as_.LdWU(Assembler::t6, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
    as_.LdWU(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    auto* converted = as_.MakeLabel();
    // Keep the existing shorter exact-value path ahead of general rounding.
    // Inexact normals benefit from the extended path without penalizing
    // already-exact conversions.
    if (!widen) {
      // Exact normal half values need neither rounding nor exception handling.
      // This integer SIMD path is independent of every FPCR control, including
      // AHP/FZ16, and leaves the host FCSR and guest FPSR untouched.
      auto* slow = as_.MakeLabel();
      auto constant = [&](SimdRegister reg, uint32_t value) {
        as_.LiOptimized(Assembler::t0, value);
        as_.Vreplgr2vrW(reg, Assembler::t0);
      };
      constant(Assembler::vr2, 0x7fffffff);
      as_.VandV(Assembler::vr1, Assembler::vr9, Assembler::vr2);
      constant(Assembler::vr2, 0x38800000);
      as_.VsltWu(Assembler::vr3, Assembler::vr1, Assembler::vr2);
      constant(Assembler::vr2, 0x477fe000);
      as_.VsltWu(Assembler::vr10, Assembler::vr2, Assembler::vr1);
      as_.VorV(Assembler::vr3, Assembler::vr3, Assembler::vr10);
      constant(Assembler::vr2, 0x1fff);
      as_.VandV(Assembler::vr10, Assembler::vr1, Assembler::vr2);
      as_.VorV(Assembler::vr3, Assembler::vr3, Assembler::vr10);
      as_.Movfr2grD(Assembler::t0, Assembler::vr3);
      as_.VbsrlV(Assembler::vr0, Assembler::vr3, 8);
      as_.Movfr2grD(Assembler::t1, Assembler::vr0);
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
      as_.Bnez(Assembler::t0, *slow);
      constant(Assembler::vr2, 112u << 23);
      as_.VsubW(Assembler::vr1, Assembler::vr1, Assembler::vr2);
      as_.VsrliW(Assembler::vr1, Assembler::vr1, 13);
      as_.VsrliW(Assembler::vr2, Assembler::vr9, 16);
      constant(Assembler::vr3, 0x8000);
      as_.VandV(Assembler::vr2, Assembler::vr2, Assembler::vr3);
      as_.VorV(Assembler::vr1, Assembler::vr1, Assembler::vr2);
      as_.VsrlniHW(Assembler::vr12, Assembler::vr1, 0);
      as_.B(*converted);
      as_.Bind(slow);
    }
    auto* slow = as_.MakeLabel();
    if (widen) {
      as_.VsllwilWuHu(Assembler::vr1, Assembler::vr9, 0);
      VectorConstant(Assembler::vr2, 32, 0x7fff);
      as_.VandV(Assembler::vr2, Assembler::vr1, Assembler::vr2);
      // Exponents 1..30 and signed zero have an exact integer expansion,
      // independent of FZ16/AHP/DN. Other encodings retain HalfWidenLane.
      VectorConstant(Assembler::vr3, 32, 0x400);
      as_.VsubW(Assembler::vr10, Assembler::vr2, Assembler::vr3);
      VectorConstant(Assembler::vr3, 32, 0x7800);
      as_.VsleWu(Assembler::vr10, Assembler::vr3, Assembler::vr10);
      as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
      as_.VseqW(Assembler::vr11, Assembler::vr2, Assembler::vr3);
      as_.VxorV(Assembler::vr10, Assembler::vr10, Assembler::vr11);
      VectorAny(Assembler::vr10, 16, *slow);
      as_.VslliW(Assembler::vr12, Assembler::vr2, 13);
      VectorConstant(Assembler::vr3, 32, 112u << 23);
      as_.VaddW(Assembler::vr12, Assembler::vr12, Assembler::vr3);
      as_.VnorV(Assembler::vr11, Assembler::vr11, Assembler::vr11);
      as_.VandV(Assembler::vr12, Assembler::vr12, Assembler::vr11);
      VectorConstant(Assembler::vr3, 32, 0x8000);
      as_.VandV(Assembler::vr1, Assembler::vr1, Assembler::vr3);
      as_.VslliW(Assembler::vr1, Assembler::vr1, 16);
      as_.VorV(Assembler::vr12, Assembler::vr12, Assembler::vr1);
      as_.B(*converted);
    } else {
      // Normal half results: vectorize rounding as well as exact narrowing.
      // Underflow, overflow and all special inputs keep the precise path.
      VectorConstant(Assembler::vr2, 32, 0x7fffffff);
      as_.VandV(Assembler::vr1, Assembler::vr9, Assembler::vr2);
      VectorConstant(Assembler::vr2, 32, 0x38800000);
      as_.VsubW(Assembler::vr3, Assembler::vr1, Assembler::vr2);
      VectorConstant(Assembler::vr2, 32, 0x0f000000);
      as_.VsleWu(Assembler::vr3, Assembler::vr2, Assembler::vr3);
      VectorAny(Assembler::vr3, 16, *slow);
      VectorConstant(Assembler::vr2, 32, 0x1fff);
      as_.VandV(Assembler::vr10, Assembler::vr1, Assembler::vr2);
      VectorConstant(Assembler::vr2, 32, 112u << 23);
      as_.VsubW(Assembler::vr1, Assembler::vr1, Assembler::vr2);
      as_.VsrliW(Assembler::vr1, Assembler::vr1, 13);
      as_.VxorV(Assembler::vr13, Assembler::vr13, Assembler::vr13);
      as_.VseqW(Assembler::vr11, Assembler::vr10, Assembler::vr13);
      as_.VnorV(Assembler::vr11, Assembler::vr11, Assembler::vr11);
      auto* nearest = as_.MakeLabel();
      auto* directed = as_.MakeLabel();
      auto* rounded = as_.MakeLabel();
      as_.BstrpickD(Assembler::t0, Assembler::t6, 23, 22);
      as_.Beqz(Assembler::t0, *nearest);
      as_.LiOptimized(Assembler::t1, 3);
      as_.Bne(Assembler::t0, Assembler::t1, *directed);
      as_.B(*rounded);
      as_.Bind(directed);
      as_.VsraiW(Assembler::vr13, Assembler::vr9, 31);
      as_.LiOptimized(Assembler::t1, 2);
      auto* sign_ready = as_.MakeLabel();
      as_.Beq(Assembler::t0, Assembler::t1, *sign_ready);
      as_.VnorV(Assembler::vr13, Assembler::vr13, Assembler::vr13);
      as_.Bind(sign_ready);
      as_.VandV(Assembler::vr13, Assembler::vr13, Assembler::vr11);
      as_.B(*rounded);
      as_.Bind(nearest);
      VectorConstant(Assembler::vr2, 32, 0x1000);
      as_.VsltWu(Assembler::vr13, Assembler::vr2, Assembler::vr10);
      as_.VseqW(Assembler::vr3, Assembler::vr2, Assembler::vr10);
      as_.VslliW(Assembler::vr2, Assembler::vr1, 31);
      as_.VsraiW(Assembler::vr2, Assembler::vr2, 31);
      as_.VandV(Assembler::vr3, Assembler::vr3, Assembler::vr2);
      as_.VorV(Assembler::vr13, Assembler::vr13, Assembler::vr3);
      as_.Bind(rounded);
      // Increment masks are all ones: subtracting them adds one.
      as_.VsubW(Assembler::vr1, Assembler::vr1, Assembler::vr13);
      VectorConstant(Assembler::vr2, 32, 0x7c00);
      as_.VsleWu(Assembler::vr3, Assembler::vr2, Assembler::vr1);
      VectorAny(Assembler::vr3, 16, *slow);
      as_.VsrliW(Assembler::vr2, Assembler::vr9, 16);
      VectorConstant(Assembler::vr3, 32, 0x8000);
      as_.VandV(Assembler::vr2, Assembler::vr2, Assembler::vr3);
      as_.VorV(Assembler::vr1, Assembler::vr1, Assembler::vr2);
      as_.VsrlniHW(Assembler::vr12, Assembler::vr1, 0);
      // Only now are we past all slow exits. Preserve sticky guest flags.
      as_.Movfr2grD(Assembler::t0, Assembler::vr11);
      as_.VbsrlV(Assembler::vr11, Assembler::vr11, 8);
      as_.Movfr2grD(Assembler::t1, Assembler::vr11);
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
      as_.Sltu(Assembler::t0, Assembler::zero, Assembler::t0);
      as_.SlliD(Assembler::t0, Assembler::t0, 4);
      as_.Or(Assembler::t7, Assembler::t7, Assembler::t0);
      as_.B(*converted);
    }
    as_.Bind(slow);
    auto*& half_body = half_slow_bodies_[widen];
    if (!half_body) half_body = as_.MakeLabel();
    as_.Bl(*half_body);
    as_.Bind(converted);
    if (!widen && high) {
      LoadV(rd, Assembler::vr0);
      as_.VpickevD(Assembler::vr12, Assembler::vr12, Assembler::vr0);
    }
    StoreV(rd, Assembler::vr12);
    as_.StW(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    return true;
  }

  void EmitReductionSlowBody(unsigned key) {
    MathFpInsn x;
    constexpr MathFpOp ops[] = {
        MathFpOp::kMax, MathFpOp::kMin, MathFpOp::kMaxNum, MathFpOp::kMinNum};
    x.op = ops[key];
    for (unsigned pair = 0; pair < 2; ++pair) {
      as_.Vpickve2grW(Assembler::t0, Assembler::vr9, pair * 2);
      as_.Vpickve2grW(Assembler::t1, Assembler::vr9, pair * 2 + 1);
      ZeroExtend32(Assembler::t0);
      ZeroExtend32(Assembler::t1);
      EmitMathFpLane(x);
      as_.Vinsgr2vrW(Assembler::vr12, Assembler::t0, pair);
    }
    as_.Vpickve2grW(Assembler::t0, Assembler::vr12, 0);
    as_.Vpickve2grW(Assembler::t1, Assembler::vr12, 1);
    ZeroExtend32(Assembler::t0);
    ZeroExtend32(Assembler::t1);
    EmitMathFpLane(x);
    as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    as_.Vinsgr2vrW(Assembler::vr0, Assembler::t0, 0);
  }

  bool TranslateFpReduction(uint32_t insn) {
    MathFpInsn x;
    x.op = (insn & (1u << 23)) ? ((insn & (1u << 12)) ? MathFpOp::kMin : MathFpOp::kMinNum)
                               : ((insn & (1u << 12)) ? MathFpOp::kMax : MathFpOp::kMaxNum);
    auto* slow = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    LoadV((insn >> 5) & 31, Assembler::vr1);
    MathFpGuardNormal(Assembler::vr1, 32, 16, *slow);
    as_.VpickodW(Assembler::vr2, Assembler::vr1, Assembler::vr1);
    as_.VpickevW(Assembler::vr1, Assembler::vr1, Assembler::vr1);
    MathFpOrderedVector(32, x.op);
    as_.Vshuf4iW(Assembler::vr2, Assembler::vr0, 0x55);
    as_.VorV(Assembler::vr1, Assembler::vr0, Assembler::vr0);
    MathFpOrderedVector(32, x.op);
    VectorKeepBytes(Assembler::vr0, 4);
    StoreV(insn & 31, Assembler::vr0);
    as_.B(*done);
    as_.Bind(slow);
    LoadV((insn >> 5) & 31, Assembler::vr9);
    as_.LdWU(Assembler::t6, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
    as_.LdWU(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    const unsigned key = (x.op == MathFpOp::kMin || x.op == MathFpOp::kMinNum ? 1 : 0) |
                         (x.op == MathFpOp::kMaxNum || x.op == MathFpOp::kMinNum ? 2 : 0);
    auto*& body = reduction_slow_bodies_[key];
    if (!body) body = as_.MakeLabel();
    as_.Bl(*body);
    StoreV(insn & 31, Assembler::vr0);
    as_.StW(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.Bind(done);
    return true;
  }

  bool TranslateMathFp(const MathFpInsn& x) {
    if (x.op == MathFpOp::kToInt && x.general && x.width == 32 && x.int_width == 32 &&
        x.rounding == 3 && !x.fractional)
      return TranslateScalarFcvtWS(0x1e380000u | (x.uns ? 1u << 16 : 0) | (x.rn << 5) | x.rd);
    const auto op = x.op;
    const unsigned width = x.width;
    if (op == MathFpOp::kAbs || op == MathFpOp::kNeg) {
      LoadV(x.rn, Assembler::vr0);
      as_.LiOptimized(
          Assembler::t0,
          op == MathFpOp::kNeg ? uint64_t{1} << (width - 1) : ~(uint64_t{1} << (width - 1)));
      if (width == 64)
        as_.Vreplgr2vrD(Assembler::vr1, Assembler::t0);
      else
        as_.Vreplgr2vrW(Assembler::vr1, Assembler::t0);
      if (op == MathFpOp::kNeg)
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      else
        as_.VandV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      if (x.lanes * width < 128) {
        as_.Movfr2grD(Assembler::t0, Assembler::vr0);
        if (x.lanes * width == 32) ZeroExtend32(Assembler::t0);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
        as_.Vinsgr2vrD(Assembler::vr0, Assembler::t0, 0);
      }
      StoreV(x.rd, Assembler::vr0);
      return true;
    }
    auto* complete = as_.MakeLabel();
    if (fp_span_current_) {
      CHECK(defer_current_writes_);
      if (!fp_environment_active_) {
        EmitOpenFpEnvironment();
        fp_environment_active_ = true;
        if (writeback_metrics_) ++writeback_metrics_->fp_environment_entries;
      }
      auto* slow = as_.MakeLabel();
      const uint32_t entry_x = dirty_x_, entry_v = dirty_v_;
      if (width == 32 &&
          (op == MathFpOp::kFma || op == MathFpOp::kFms || (op == MathFpOp::kMul && x.indexed) ||
           MathFpCompare(op) || op == MathFpOp::kMin || op == MathFpOp::kMax ||
           op == MathFpOp::kMinNum || op == MathFpOp::kMaxNum))
        MathFpFastVector(x, *slow);
      else
        MathFpFastExtended(x, *slow);
      // The result stays temporary until every check passed. Both paths join
      // before committing the destination cache and its dirty/guard masks.
      as_.Bind(complete);
      StoreV(x.rd, Assembler::vr0);
      pending_math_fp_.push_back(
          {x, slow, complete, MathFpSlowBody(x), true, entry_x, entry_v, value_fp_});
      return true;
    }
    if (width == 32 && x.lanes >= 2 && !x.pair &&
        (MathFpCompare(op) || op == MathFpOp::kRecps || op == MathFpOp::kRsqrts ||
         op == MathFpOp::kFma || op == MathFpOp::kFms || (op == MathFpOp::kMul && x.indexed) ||
         op == MathFpOp::kMax || op == MathFpOp::kMin || op == MathFpOp::kMaxNum ||
         op == MathFpOp::kMinNum)) {
      auto* slow = as_.MakeLabel();
      MathFpFastVector(x, *slow);
      as_.Bind(complete);
      pending_math_fp_.push_back({x, slow, complete, MathFpSlowBody(x), false, 0, 0, value_fp_});
      return true;
    }
    if (!x.general && (x.lanes >= 2 || x.pair) &&
        (MathFpCompare(op) || op == MathFpOp::kMin || op == MathFpOp::kMax ||
         op == MathFpOp::kMinNum || op == MathFpOp::kMaxNum || op == MathFpOp::kAdd ||
         op == MathFpOp::kFma || op == MathFpOp::kFms || op == MathFpOp::kMul ||
         op == MathFpOp::kAbsDiff || op == MathFpOp::kSqrt || op == MathFpOp::kRound ||
         op == MathFpOp::kFromInt || op == MathFpOp::kToInt)) {
      auto* slow = as_.MakeLabel();
      MathFpFastExtended(x, *slow);
      as_.Bind(complete);
      pending_math_fp_.push_back({x, slow, complete, MathFpSlowBody(x), false, 0, 0, value_fp_});
      return true;
    }
    LoadMathFpInputs(x);
    EmitMathFpLanes(x);
    if (!x.general) StoreV(x.rd, Assembler::vr12);
    as_.Bind(complete);
    return true;
  }

  static bool MathFpUnary(MathFpOp op) {
    return op == MathFpOp::kAbs || op == MathFpOp::kNeg || op == MathFpOp::kRound ||
           op == MathFpOp::kRsqrte || op == MathFpOp::kRecpe || op == MathFpOp::kSqrt ||
           op == MathFpOp::kToInt || op == MathFpOp::kFromInt;
  }

  Assembler::Label* MathFpSlowBody(const MathFpInsn& x) {
    // Bodies share arithmetic only; callers own operands and continuations.
    CHECK(!x.general);
    auto key = [](const MathFpInsn& insn) {
      return std::tuple(insn.op,
                        insn.width,
                        insn.lanes,
                        insn.element,
                        insn.rounding,
                        insn.int_width,
                        insn.fractional,
                        insn.absolute,
                        insn.zero,
                        insn.indexed,
                        insn.pair,
                        insn.general,
                        insn.uns,
                        insn.exact);
    };
    auto canonical = x;
    if (canonical.indexed) canonical.element = 0;
    for (const auto& body : math_fp_bodies_)
      if (key(body.insn) == key(canonical)) return body.label;
    auto* label = as_.MakeLabel();
    math_fp_bodies_.push_back({canonical, label});
    return label;
  }

  void LoadMathFpInputs(const MathFpInsn& x) {
    const auto op = x.op;
    const bool unary = MathFpUnary(op);
    LoadV(x.rn, Assembler::vr9);
    if (!unary && !x.zero) LoadV(x.rm, Assembler::vr10);
    if (op == MathFpOp::kFma || op == MathFpOp::kFms) LoadV(x.rd, Assembler::vr11);
  }

  // Inputs vr9/vr10/vr11 and output vr12; no guest vector register numbers
  // are used by the shared vector forms. No helper calls, guest memory accesses
  // or generated-code exits: the local caller owns $ra and commits with StoreV.
  void EmitMathFpLanes(const MathFpInsn& x) {
    const auto op = x.op;
    const unsigned width = x.width, size = width == 64 ? 3 : 2;
    const bool unary = MathFpUnary(op);
    const bool native = !MathFpCompare(op) && op != MathFpOp::kAbs && op != MathFpOp::kNeg &&
                        op != MathFpOp::kRound && op != MathFpOp::kToInt &&
                        op != MathFpOp::kRsqrte && op != MathFpOp::kRecpe && op != MathFpOp::kMax &&
                        op != MathFpOp::kMin && op != MathFpOp::kMaxNum && op != MathFpOp::kMinNum;
    as_.VxorV(Assembler::vr12, Assembler::vr12, Assembler::vr12);
    as_.LdWU(Assembler::t6, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
    as_.LdWU(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    if (native) {
      MathFpEnterHostMode();
    }
    auto lane = [&](SimdRegister source, unsigned index, Register dest) {
      if (index)
        as_.VbsrlV(Assembler::vr0, source, index << size);
      else
        as_.VorV(Assembler::vr0, source, source);
      as_.Movfr2grD(dest, Assembler::vr0);
      if (width == 32) ZeroExtend32(dest);
    };
    for (unsigned i = 0; i < x.lanes; ++i) {
      if (x.pair) {
        const unsigned pairs = x.lanes == 1 ? 1 : x.lanes / 2;
        const auto source = i < pairs ? Assembler::vr9 : Assembler::vr10;
        lane(source, 2 * (i % pairs), Assembler::t0);
        lane(source, 2 * (i % pairs) + 1, Assembler::t1);
      } else {
        lane(Assembler::vr9, i, Assembler::t0);
        if (!unary && !x.zero)
          lane(Assembler::vr10, x.indexed ? x.element : i, Assembler::t1);
        else
          as_.Move(Assembler::t1, Assembler::zero);
      }
      if (op == MathFpOp::kFma || op == MathFpOp::kFms)
        lane(Assembler::vr11, i, Assembler::t2);
      else
        as_.Move(Assembler::t2, Assembler::zero);
      EmitMathFpLane(x);
      if (x.general)
        StoreXOrDiscard(x.rd, Assembler::t0);
      else
        InsertIntegerLane(Assembler::vr12, Assembler::t0, size, i);
    }
    if (native) MathFpLeaveHostMode();
    as_.StW(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
  }

  void InsertIntegerLane(SimdRegister dst, Register value, unsigned size, unsigned lane) {
    if (size == 0) as_.Vinsgr2vrB(dst, value, lane);
    if (size == 1) as_.Vinsgr2vrH(dst, value, lane);
    if (size == 2) as_.Vinsgr2vrW(dst, value, lane);
    if (size == 3) as_.Vinsgr2vrD(dst, value, lane);
  }

  // A recognized encoding returns an explicit success/failure. Unrecognized
  // encodings continue through the older lowering table without emitting code.
  std::optional<bool> TranslateMathInteger(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3, width = 8u << size;
    const unsigned rn = (insn >> 5) & 31, rm = (insn >> 16) & 31, rd = insn & 31;
    const bool q = insn & (1u << 30), scalar = insn & (1u << 28);
    const uint32_t three = insn & 0xbf20fc00u, two = insn & 0xbf3ffc00u;
    constexpr VectorBinary less[] = {
        &Assembler::VsltB, &Assembler::VsltH, &Assembler::VsltW, &Assembler::VsltD};
    constexpr VectorBinary le[] = {
        &Assembler::VsleB, &Assembler::VsleH, &Assembler::VsleW, &Assembler::VsleD};
    constexpr VectorBinary min_s[] = {&Assembler::VminB, &Assembler::VminH, &Assembler::VminW};
    constexpr VectorBinary max_s[] = {&Assembler::VmaxB, &Assembler::VmaxH, &Assembler::VmaxW};
    constexpr VectorBinary min_u[] = {&Assembler::VminBu, &Assembler::VminHu, &Assembler::VminWu};
    constexpr VectorBinary max_u[] = {&Assembler::VmaxBu, &Assembler::VmaxHu, &Assembler::VmaxWu};
    switch (insn & 0xffffffe0u) {
      case 0xd53b4400u:  // MRS FPCR
        as_.LdWU(Assembler::t0, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
        // ArchitecturalFpcr(): an ignored FZ in bit 31 reads as FZ, an
        // ignored DN in bit 30 as DN.
        as_.BstrpickD(Assembler::t1, Assembler::t0, 31, 31);
        as_.SlliD(Assembler::t1, Assembler::t1, 24);
        as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
        as_.BstrpickD(Assembler::t1, Assembler::t0, 30, 30);
        as_.SlliD(Assembler::t1, Assembler::t1, 25);
        as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
        as_.BstrinsD(Assembler::t0, Assembler::zero, 31, 30);
        StoreXOrDiscard(rd, Assembler::t0);
        return true;
      case 0xd53b4420u:  // MRS FPSR; guest flags exclude ambient host exceptions.
        if (deferred_fpsr_) SettleHostFpFlags();
        as_.LdWU(Assembler::t0, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
        StoreXOrDiscard(rd, Assembler::t0);
        return true;
      case 0xd53b00e0u:
        as_.LiOptimized(Assembler::t0, 0x10);
        break;  // DCZID_EL0
      case 0xd53b0020u:
        as_.LiOptimized(Assembler::t0, 0x8444c004ULL);
        break;  // CTR_EL0
      case 0xd5380000u:
        as_.LiOptimized(Assembler::t0, 0x410fd034);
        break;  // MIDR_EL1
      default:
        goto other_math_integer;
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  other_math_integer:
    if ((insn & 0xfffff0ffu) == 0xd503309fu) {
      as_.Dbar(0);
      return true;
    }  // DSB
    if ((insn & 0xffffffe0u) == 0xd53b4200u) {  // MRS NZCV
      as_.LdWU(Assembler::t0, Assembler::s8, kFlagsOffset);
      as_.Andi(Assembler::t0, Assembler::t0, 15);
      as_.SlliD(Assembler::t0, Assembler::t0, 28);
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }
    if ((insn & 0xffffffe0u) == 0xd51b4200u) {  // MSR NZCV
      LoadXOrZero(rd, Assembler::t0);
      as_.BstrpickD(Assembler::t0, Assembler::t0, 31, 28);
      as_.StW(Assembler::t0, Assembler::s8, kFlagsOffset);
      lbt_next_flags_ = LbtFlags::kNone;
      return true;
    }
    if ((insn & 0x7fe0e000u) == 0x1ac04000u) {  // CRC32/CRC32C
      const unsigned bytes = 1u << ((insn >> 10) & 3);
      if (bool(insn >> 31) != (bytes == 8)) return false;
      LoadXOrZero(rn, Assembler::t0);
      LoadXOrZero(rm, Assembler::t1);
      ZeroExtend32(Assembler::t0);
      as_.LiOptimized(Assembler::t4, insn & 0x1000 ? 0x82f63b78u : 0xedb88320u);
      for (unsigned i = 0; i < bytes * 8; ++i) {
        as_.Xor(Assembler::t2, Assembler::t0, Assembler::t1);
        as_.Andi(Assembler::t2, Assembler::t2, 1);
        as_.SubD(Assembler::t2, Assembler::zero, Assembler::t2);
        as_.And(Assembler::t2, Assembler::t2, Assembler::t4);
        as_.SrliD(Assembler::t0, Assembler::t0, 1);
        as_.Xor(Assembler::t0, Assembler::t0, Assembler::t2);
        as_.SrliD(Assembler::t1, Assembler::t1, 1);
      }
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }
    if ((insn & 0xfffffc00u) == 0x9eae0000u) {
      as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn) + 8);
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }
    if ((insn & 0xfffffc00u) == 0x9eaf0000u) {
      LoadXOrZero(rn, Assembler::t0);
      as_.StD(Assembler::t0, Assembler::s8, VOffset(rd) + 8);
      return true;
    }
    if ((insn & 0xbfe0fc00u) == 0x0e002c00u) {  // SMOV W/X, lane
      const unsigned imm5 = (insn >> 16) & 31;
      if (!imm5) return false;
      const unsigned element = __builtin_ctz(imm5);
      if (element > (q ? 2u : 1u)) return false;
      ReadIntegerLane(rn, imm5 >> (element + 1), element, true, Assembler::t0);
      if (!q) ZeroExtend32(Assembler::t0);
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }
    if ((insn & 0xfffffc00u) == 0x5ef1b800u) {  // ADDP D,V.2D
      ReadIntegerLane(rn, 0, 3, false, Assembler::t0);
      ReadIntegerLane(rn, 1, 3, false, Assembler::t1);
      as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      StoreVectorResult(insn & ~(1u << 30), Assembler::vr0);
      return true;
    }
    if ((insn & 0xff80fc00u) == 0x5f005400u && ((insn >> 22) & 1)) {
      ReadIntegerLane(rn, 0, 3, false, Assembler::t0);
      as_.SlliD(Assembler::t0, Assembler::t0, ((insn >> 16) & 127) - 64);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      StoreVectorResult(insn & ~(1u << 30), Assembler::vr0);
      return true;
    }
    if ((insn & 0xbf80fc00u) == 0x0f00a400u && ((insn >> 19) & 15)) {
      const unsigned immh = (insn >> 19) & 15;
      if (immh & 8) return false;
      const unsigned element = 31 - __builtin_clz(immh);
      LoadV(rn, Assembler::vr1);
      if (q) as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
      WidenSigned(Assembler::vr0, Assembler::vr1, element);
      constexpr VectorImmediateOp shift[] = {
          &Assembler::VslliH, &Assembler::VslliW, &Assembler::VslliD};
      (as_.*shift[element])(Assembler::vr0, Assembler::vr0, ((insn >> 16) & 127) - (8u << element));
      StoreV(rd, Assembler::vr0);
      return true;
    }
    if (two == 0x2e213800u) {  // SHLL/SHLL2
      if (size == 3) return false;
      LoadV(rn, Assembler::vr1);
      if (q) as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
      WidenUnsigned(Assembler::vr0, Assembler::vr1, size);
      constexpr VectorImmediateOp shifts[] = {
          &Assembler::VslliH, &Assembler::VslliW, &Assembler::VslliD};
      (as_.*shifts[size])(Assembler::vr0, Assembler::vr0, width);
      StoreV(rd, Assembler::vr0);
      return true;
    }
    if (three == 0x0e204000u || three == 0x0e206000u || three == 0x2e204000u ||
        three == 0x2e206000u) {  // [R]ADDHN/[R]SUBHN[2]
      if (size == 3) return false;
      LoadV(rn, Assembler::vr1);
      LoadV(rm, Assembler::vr2);
      (as_.*(insn & 0x2000 ? kVectorSub[size + 1] : kVectorAdd[size + 1]))(
          Assembler::vr1, Assembler::vr1, Assembler::vr2);
      as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
      constexpr VectorImmediateOp trunc[] = {
          &Assembler::VsrlniBH, &Assembler::VsrlniHW, &Assembler::VsrlniWD};
      if (insn & (1u << 29)) {
        // Rounding addition wraps in the wide element before narrowing.
        as_.LiOptimized(Assembler::t0, uint64_t{1} << (width - 1));
        if (size == 0) as_.Vreplgr2vrH(Assembler::vr2, Assembler::t0);
        if (size == 1) as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
        if (size == 2) as_.Vreplgr2vrD(Assembler::vr2, Assembler::t0);
        (as_.*kVectorAdd[size + 1])(Assembler::vr1, Assembler::vr1, Assembler::vr2);
      }
      (as_.*trunc[size])(Assembler::vr0, Assembler::vr1, width);
      if (q) {
        LoadV(rd, Assembler::vr2);
        as_.VpickevD(Assembler::vr0, Assembler::vr0, Assembler::vr2);
      }
      StoreV(rd, Assembler::vr0);
      return true;
    }
    if (two == 0x2e206800u) {  // UADALP
      if (size == 3) return false;
      LoadV(rn, Assembler::vr1);
      if (!q) {
        as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
        as_.VpickevD(Assembler::vr1, Assembler::vr2, Assembler::vr1);
      }
      constexpr VectorBinary pair[] = {
          &Assembler::VhaddwHuBu, &Assembler::VhaddwWuHu, &Assembler::VhaddwDuWu};
      (as_.*pair[size])(Assembler::vr0, Assembler::vr1, Assembler::vr1);
      LoadV(rd, Assembler::vr2);
      (as_.*kVectorAdd[size + 1])(Assembler::vr0, Assembler::vr0, Assembler::vr2);
      StoreVectorResult(insn, Assembler::vr0);
      return true;
    }
    const uint32_t indexed = insn & 0xbf00f400u;
    if (indexed == 0x2f000000u || indexed == 0x2f004000u) {  // MLA/MLS by element
      if (size != 1 && size != 2) return false;
      const unsigned elem = size == 1 ? (((insn >> 11) & 1) << 2) | ((insn >> 20) & 3)
                                      : (((insn >> 11) & 1) << 1) | ((insn >> 21) & 1);
      ReadIntegerLane(size == 1 ? rm & 15 : rm, elem, size, false, Assembler::t0);
      if (size == 1)
        as_.Vreplgr2vrH(Assembler::vr2, Assembler::t0);
      else
        as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
      LoadV(rn, Assembler::vr1);
      LoadV(rd, Assembler::vr3);
      (as_.*(size == 1 ? &Assembler::VmulH : &Assembler::VmulW))(
          Assembler::vr0, Assembler::vr1, Assembler::vr2);
      (as_.*(insn & 0x4000 ? kVectorSub[size] : kVectorAdd[size]))(
          Assembler::vr0, Assembler::vr3, Assembler::vr0);
      StoreVectorResult(insn, Assembler::vr0);
      return true;
    }
    if (indexed == 0x0f00c000u || three == 0x0e20b400u)
      return TranslateSqrdmulh(insn, indexed == 0x0f00c000u, false);
    // Signed/unsigned min/max, pairwise and across-vector reductions.
    const bool minmax = (three & ~0x20000800u) == 0x0e206400u;
    const bool pair = (three & ~0x20000800u) == 0x0e20a400u;
    const bool reduce = (two & ~0x20010000u) == 0x0e30a800u;
    if (minmax || pair || reduce) {
      if (size == 3 || (reduce && size == 2 && !q)) return false;
      const bool uns = insn & (1u << 29), minimum = insn & (reduce ? 0x10000 : 0x800);
      const auto fn = (uns ? (minimum ? min_u : max_u) : (minimum ? min_s : max_s))[size];
      LoadV(rn, Assembler::vr1);
      if (reduce) {
        for (unsigned step = (q ? 16u : 8u) / 2; step >= (1u << size); step /= 2) {
          as_.VbsrlV(Assembler::vr2, Assembler::vr1, step);
          (as_.*fn)(Assembler::vr1, Assembler::vr1, Assembler::vr2);
        }
        as_.Movfr2grD(Assembler::t0, Assembler::vr1);
        as_.BstrpickD(Assembler::t0, Assembler::t0, width - 1, 0);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
        InsertIntegerLane(Assembler::vr0, Assembler::t0, size, 0);
        StoreV(rd, Assembler::vr0);
      } else {
        LoadV(rm, Assembler::vr2);
        if (pair) {
          (as_.*kPickEven[size])(Assembler::vr0, Assembler::vr2, Assembler::vr1);
          (as_.*kPickOdd[size])(Assembler::vr3, Assembler::vr2, Assembler::vr1);
          (as_.*fn)(Assembler::vr0, Assembler::vr0, Assembler::vr3);
          if (!q) as_.VpickevW(Assembler::vr0, Assembler::vr0, Assembler::vr0);
        } else
          (as_.*fn)(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        StoreVectorResult(insn, Assembler::vr0);
      }
      return true;
    }
    if (scalar && !q) return std::nullopt;  // Scalar FP is not AdvSIMD scalar.
    const uint32_t cmp3 = insn & 0xaf20fc00u, cmp2 = insn & 0xaf3ffc00u;
    const bool cmp_zero =
        cmp2 == 0x0e208800u || cmp2 == 0x2e208800u || cmp2 == 0x0e20a800u || cmp2 == 0x2e209800u;
    const bool cmp_reg = cmp3 == 0x0e203400u || cmp3 == 0x0e203c00u;
    const bool abs = cmp2 == 0x0e20b800u, tst = cmp3 == 0x0e208c00u;
    if (cmp_zero || cmp_reg || abs || tst) {
      if ((scalar && size != 3) || (!scalar && size == 3 && !q)) return false;
      LoadV(rn, Assembler::vr1);
      as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
      if (cmp_reg || tst) LoadV(rm, Assembler::vr2);
      if (abs) {
        (as_.*less[size])(Assembler::vr3, Assembler::vr1, Assembler::vr2);
        as_.VxorV(Assembler::vr0, Assembler::vr1, Assembler::vr3);
        (as_.*kVectorSub[size])(Assembler::vr0, Assembler::vr0, Assembler::vr3);
      } else if (tst) {
        as_.VandV(Assembler::vr1, Assembler::vr1, Assembler::vr2);
        as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
        constexpr VectorBinary eq[] = {
            &Assembler::VseqB, &Assembler::VseqH, &Assembler::VseqW, &Assembler::VseqD};
        (as_.*eq[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        as_.VnorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
      } else {
        const bool inclusive = cmp3 == 0x0e203c00u || cmp2 == 0x2e208800u || cmp2 == 0x2e209800u;
        const bool reverse = cmp_reg || cmp2 == 0x0e208800u || cmp2 == 0x2e208800u;
        (as_.*(inclusive ? le[size] : less[size]))(Assembler::vr0,
                                                   reverse ? Assembler::vr2 : Assembler::vr1,
                                                   reverse ? Assembler::vr1 : Assembler::vr2);
      }
      StoreVectorResult(scalar ? insn & ~(1u << 30) : insn, Assembler::vr0);
      return true;
    }
    if ((insn & 0xaf20fc00u) == 0x0e204400u || (insn & 0xaf20fc00u) == 0x0e204c00u ||
        (insn & 0xaf20fc00u) == 0x2e204c00u)
      return TranslateVariableIntegerShift(insn);
    return std::nullopt;
  }

  bool TranslateVariableIntegerShift(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3, width = 8u << size;
    const bool scalar = insn & (1u << 28), q = insn & (1u << 30), sat = insn & 0x800,
               uns = insn & (1u << 29);
    if ((!scalar && size == 3 && !q) || (scalar && !sat && size != 3)) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    constexpr VectorImmediateOp left_i[] = {
        &Assembler::VslliB, &Assembler::VslliH, &Assembler::VslliW, &Assembler::VslliD};
    constexpr VectorImmediateOp arithmetic_i[] = {
        &Assembler::VsraiB, &Assembler::VsraiH, &Assembler::VsraiW, &Assembler::VsraiD};
    constexpr VectorBinary left[] = {
        &Assembler::VsllB, &Assembler::VsllH, &Assembler::VsllW, &Assembler::VsllD};
    constexpr VectorBinary logical[] = {
        &Assembler::VsrlB, &Assembler::VsrlH, &Assembler::VsrlW, &Assembler::VsrlD};
    constexpr VectorBinary arithmetic[] = {
        &Assembler::VsraB, &Assembler::VsraH, &Assembler::VsraW, &Assembler::VsraD};
    constexpr VectorBinary less[] = {
        &Assembler::VsltBu, &Assembler::VsltHu, &Assembler::VsltWu, &Assembler::VsltDu};
    constexpr VectorBinary minimum[] = {
        &Assembler::VminBu, &Assembler::VminHu, &Assembler::VminWu, &Assembler::VminDu};
    constexpr VectorBinary equal[] = {
        &Assembler::VseqB, &Assembler::VseqH, &Assembler::VseqW, &Assembler::VseqD};
    // ARM takes a signed byte from each count; LSX masks the count modulo
    // the lane width, so handle direction and oversized shifts explicitly.
    if (size) {
      (as_.*left_i[size])(Assembler::vr2, Assembler::vr2, width - 8);
      (as_.*arithmetic_i[size])(Assembler::vr2, Assembler::vr2, width - 8);
    }
    (as_.*arithmetic_i[size])(Assembler::vr11, Assembler::vr2, width - 1);
    as_.LiOptimized(Assembler::t0, width);
    ReplicateIntegerLane(Assembler::vr9, Assembler::t0, size);
    (as_.*left[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    (as_.*less[size])(Assembler::vr10, Assembler::vr2, Assembler::vr9);
    as_.VandV(Assembler::vr0, Assembler::vr0, Assembler::vr10);
    if (sat) {
      // Reverse the masked left shift to detect every discarded significant
      // bit. For counts >= width, nonzero inputs saturate; zero never does.
      (as_.*(uns ? logical[size] : arithmetic[size]))(
          Assembler::vr3, Assembler::vr0, Assembler::vr2);
      (as_.*equal[size])(Assembler::vr3, Assembler::vr3, Assembler::vr1);
      as_.VorV(Assembler::vr3, Assembler::vr3, Assembler::vr11);
      as_.VnorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
      as_.LiOptimized(Assembler::t0, uns ? UINT64_MAX : (uint64_t{1} << (width - 1)) - 1);
      ReplicateIntegerLane(Assembler::vr12, Assembler::t0, size);
      if (!uns) {
        (as_.*arithmetic_i[size])(Assembler::vr10, Assembler::vr1, width - 1);
        as_.VxorV(Assembler::vr12, Assembler::vr12, Assembler::vr10);
      }
      as_.VbitselV(Assembler::vr0, Assembler::vr0, Assembler::vr12, Assembler::vr3);
      KeepActiveIntegerLanes(insn, size, Assembler::vr3);
      RecordVectorSaturation(Assembler::vr3, !scalar && q);
    }
    as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
    (as_.*kVectorSub[size])(Assembler::vr2, Assembler::vr3, Assembler::vr2);
    if (uns) {
      (as_.*logical[size])(Assembler::vr10, Assembler::vr1, Assembler::vr2);
      (as_.*less[size])(Assembler::vr12, Assembler::vr2, Assembler::vr9);
      as_.VandV(Assembler::vr10, Assembler::vr10, Assembler::vr12);
    } else {
      as_.LiOptimized(Assembler::t0, width - 1);
      ReplicateIntegerLane(Assembler::vr9, Assembler::t0, size);
      (as_.*minimum[size])(Assembler::vr2, Assembler::vr2, Assembler::vr9);
      (as_.*arithmetic[size])(Assembler::vr10, Assembler::vr1, Assembler::vr2);
    }
    as_.VbitselV(Assembler::vr0, Assembler::vr0, Assembler::vr10, Assembler::vr11);
    KeepActiveIntegerLanes(insn, size, Assembler::vr0);
    StoreV(insn & 31, Assembler::vr0);
    return true;
  }

  // Commit QC independently of the host's FP state. t6 is a boolean OR of
  // saturation events; NZCV and pre-existing FPSR bits must survive.
  void CommitQc() {
    as_.LdWU(Assembler::t0, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.SlliD(Assembler::t6, Assembler::t6, 27);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t6);
    as_.StW(Assembler::t0, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
  }

  void ReadIntegerLane(unsigned reg, unsigned lane, unsigned size, bool sign, Register dst) {
    const auto offset = VOffset(reg) + (lane << size);
    if (size == 0) as_.LdBU(dst, Assembler::s8, offset);
    if (size == 1) as_.LdHU(dst, Assembler::s8, offset);
    if (size < 2 && sign) {
      as_.SlliD(dst, dst, 64 - (8u << size));
      as_.SraiD(dst, dst, 64 - (8u << size));
    }
    if (size == 2)
      sign ? as_.LdW(dst, Assembler::s8, offset) : as_.LdWU(dst, Assembler::s8, offset);
    if (size == 3) as_.LdD(dst, Assembler::s8, offset);
  }

  void RecordVectorSaturation(SimdRegister difference, bool full_width) {
    as_.Movfr2grD(Assembler::t6, difference);
    if (full_width) {
      as_.VbsrlV(difference, difference, 8);
      as_.Movfr2grD(Assembler::t0, difference);
      as_.Or(Assembler::t6, Assembler::t6, Assembler::t0);
    }
    as_.Sltu(Assembler::t6, Assembler::zero, Assembler::t6);
    CommitQc();
  }

  void ReplicateIntegerLane(SimdRegister dst, Register src, unsigned size) {
    if (size == 0) as_.Vreplgr2vrB(dst, src);
    if (size == 1) as_.Vreplgr2vrH(dst, src);
    if (size == 2) as_.Vreplgr2vrW(dst, src);
    if (size == 3) as_.Vreplgr2vrD(dst, src);
  }

  void KeepActiveIntegerLanes(uint32_t insn, unsigned size, SimdRegister value) {
    const unsigned bytes = (insn & (1u << 28)) ? 1u << size : (insn & (1u << 30)) ? 16 : 8;
    if (bytes < 16) {
      as_.VbsllV(value, value, 16 - bytes);
      as_.VbsrlV(value, value, 16 - bytes);
    }
  }

  bool TranslateUsqadd(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3, width = 8u << size;
    if (!(insn & (1u << 30)) && ((insn & (1u << 28)) || size == 3)) return false;
    LoadV(insn & 31, Assembler::vr1);
    LoadV((insn >> 5) & 31, Assembler::vr2);
    // The accumulator is unsigned and the source signed. Select saturated
    // unsigned add for nonnegative sources, or saturated unsigned subtraction
    // of the magnitude for negative sources. This also handles INT64_MIN.
    constexpr VectorBinary add[] = {
        &Assembler::VsaddBu, &Assembler::VsaddHu, &Assembler::VsaddWu, &Assembler::VsaddDu};
    constexpr VectorBinary sub[] = {
        &Assembler::VssubBu, &Assembler::VssubHu, &Assembler::VssubWu, &Assembler::VssubDu};
    constexpr VectorImmediateOp sign[] = {
        &Assembler::VsraiB, &Assembler::VsraiH, &Assembler::VsraiW, &Assembler::VsraiD};
    (as_.*add[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
    (as_.*kVectorSub[size])(Assembler::vr9, Assembler::vr3, Assembler::vr2);
    (as_.*sub[size])(Assembler::vr9, Assembler::vr1, Assembler::vr9);
    (as_.*sign[size])(Assembler::vr3, Assembler::vr2, width - 1);
    as_.VbitselV(Assembler::vr0, Assembler::vr0, Assembler::vr9, Assembler::vr3);
    (as_.*kVectorAdd[size])(Assembler::vr9, Assembler::vr1, Assembler::vr2);
    as_.VxorV(Assembler::vr9, Assembler::vr9, Assembler::vr0);
    KeepActiveIntegerLanes(insn, size, Assembler::vr9);
    RecordVectorSaturation(Assembler::vr9, true);
    KeepActiveIntegerLanes(insn, size, Assembler::vr0);
    StoreV(insn & 31, Assembler::vr0);
    return true;
  }

  bool TranslateSaturatingLeftImmediate(uint32_t insn) {
    const unsigned size = 31 - __builtin_clz((insn >> 19) & 15);
    const unsigned width = 8u << size, shift = ((insn >> 16) & 127) - width;
    const bool unsign = insn & (1u << 29);
    if (!(insn & (1u << 30)) && ((insn & (1u << 28)) || size == 3)) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    constexpr VectorImmediateOp left[] = {
        &Assembler::VslliB, &Assembler::VslliH, &Assembler::VslliW, &Assembler::VslliD};
    constexpr VectorImmediateOp logical[] = {
        &Assembler::VsrliB, &Assembler::VsrliH, &Assembler::VsrliW, &Assembler::VsrliD};
    constexpr VectorImmediateOp arithmetic[] = {
        &Assembler::VsraiB, &Assembler::VsraiH, &Assembler::VsraiW, &Assembler::VsraiD};
    constexpr VectorBinary equal[] = {
        &Assembler::VseqB, &Assembler::VseqH, &Assembler::VseqW, &Assembler::VseqD};
    (as_.*left[size])(Assembler::vr0, Assembler::vr1, shift);
    (as_.*(unsign ? logical[size] : arithmetic[size]))(Assembler::vr2, Assembler::vr0, shift);
    (as_.*equal[size])(Assembler::vr3, Assembler::vr1, Assembler::vr2);
    as_.VnorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);  // Saturated lanes.
    if (unsign) {
      as_.VseqB(Assembler::vr9, Assembler::vr1, Assembler::vr1);
    } else {
      (as_.*arithmetic[size])(Assembler::vr9, Assembler::vr1, width - 1);
      as_.LiOptimized(Assembler::t0, (uint64_t{1} << (width - 1)) - 1);
      ReplicateIntegerLane(Assembler::vr2, Assembler::t0, size);
      as_.VxorV(Assembler::vr9, Assembler::vr9, Assembler::vr2);
    }
    as_.VandV(Assembler::vr9, Assembler::vr9, Assembler::vr3);
    as_.VnorV(Assembler::vr2, Assembler::vr3, Assembler::vr3);
    as_.VandV(Assembler::vr0, Assembler::vr0, Assembler::vr2);
    as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr9);
    KeepActiveIntegerLanes(insn, size, Assembler::vr3);
    RecordVectorSaturation(Assembler::vr3, true);
    KeepActiveIntegerLanes(insn, size, Assembler::vr0);
    StoreV(insn & 31, Assembler::vr0);
    return true;
  }

  bool TranslateUrshl(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3, width = 8u << size;
    if (!(insn & (1u << 30)) && ((insn & (1u << 28)) || size == 3)) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    constexpr VectorImmediateOp left_i[] = {
        &Assembler::VslliB, &Assembler::VslliH, &Assembler::VslliW, &Assembler::VslliD};
    constexpr VectorImmediateOp arithmetic[] = {
        &Assembler::VsraiB, &Assembler::VsraiH, &Assembler::VsraiW, &Assembler::VsraiD};
    constexpr VectorImmediateOp logical[] = {
        &Assembler::VsrliB, &Assembler::VsrliH, &Assembler::VsrliW, &Assembler::VsrliD};
    constexpr VectorBinary left[] = {
        &Assembler::VsllB, &Assembler::VsllH, &Assembler::VsllW, &Assembler::VsllD};
    constexpr VectorBinary right[] = {
        &Assembler::VsrlrB, &Assembler::VsrlrH, &Assembler::VsrlrW, &Assembler::VsrlrD};
    constexpr VectorBinary less[] = {
        &Assembler::VsltBu, &Assembler::VsltHu, &Assembler::VsltWu, &Assembler::VsltDu};
    constexpr VectorBinary equal[] = {
        &Assembler::VseqB, &Assembler::VseqH, &Assembler::VseqW, &Assembler::VseqD};
    // Only the signed low byte of each shift lane is significant.
    if (size) {
      (as_.*left_i[size])(Assembler::vr2, Assembler::vr2, width - 8);
      (as_.*arithmetic[size])(Assembler::vr2, Assembler::vr2, width - 8);
    }
    as_.LiOptimized(Assembler::t0, width);
    ReplicateIntegerLane(Assembler::vr9, Assembler::t0, size);
    (as_.*left[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    (as_.*less[size])(Assembler::vr10, Assembler::vr2, Assembler::vr9);
    as_.VandV(Assembler::vr0, Assembler::vr0, Assembler::vr10);
    as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
    (as_.*kVectorSub[size])(Assembler::vr2, Assembler::vr3, Assembler::vr2);
    (as_.*right[size])(Assembler::vr11, Assembler::vr1, Assembler::vr2);
    (as_.*less[size])(Assembler::vr10, Assembler::vr2, Assembler::vr9);
    as_.VandV(Assembler::vr11, Assembler::vr11, Assembler::vr10);
    // Unlike SRSHL, unsigned rounding right by exactly width returns the
    // source's top bit. Larger magnitudes produce zero, never modulo-width.
    (as_.*equal[size])(Assembler::vr10, Assembler::vr2, Assembler::vr9);
    (as_.*logical[size])(Assembler::vr3, Assembler::vr1, width - 1);
    as_.VandV(Assembler::vr3, Assembler::vr3, Assembler::vr10);
    as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr11);
    as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr3);
    KeepActiveIntegerLanes(insn, size, Assembler::vr0);
    StoreV(insn & 31, Assembler::vr0);
    return true;
  }

  bool TranslateInsGeneral(uint32_t insn) {
    const unsigned imm5 = (insn >> 16) & 31;
    if (!imm5) return false;
    const unsigned size = __builtin_ctz(imm5);
    if (size > 3) return false;
    LoadXOrZero((insn >> 5) & 31, Assembler::t0);
    const unsigned offset = VOffset(insn & 31) + ((imm5 >> (size + 1)) << size);
    // Partial destination remains excluded from the vector register cache.
    if (size == 0) as_.StB(Assembler::t0, Assembler::s8, offset);
    if (size == 1) as_.StH(Assembler::t0, Assembler::s8, offset);
    if (size == 2) as_.StW(Assembler::t0, Assembler::s8, offset);
    if (size == 3) as_.StD(Assembler::t0, Assembler::s8, offset);
    return true;
  }

  bool TranslateSaturatingNarrow(uint32_t insn, bool extract) {
    const unsigned immh = (insn >> 19) & 15;
    if (!extract && (!immh || (immh & 8))) return false;
    const unsigned size = extract ? (insn >> 22) & 3 : 31 - __builtin_clz(immh);
    if (size == 3) return false;
    const unsigned width = 8u << size;
    const unsigned shift = extract ? 0 : 2 * width - ((insn >> 16) & 127);
    const bool uns = insn & (1u << 29), round = !extract && (insn & (1u << 11));
    const unsigned rd = insn & 31;
    const bool scalar = insn & (1u << 28);
    LoadV((insn >> 5) & 31, Assembler::vr1);
    if (scalar) {
      as_.VbsllV(Assembler::vr1, Assembler::vr1, 16 - (2u << size));
      as_.VbsrlV(Assembler::vr1, Assembler::vr1, 16 - (2u << size));
    }
    using Shift = void (Assembler::*)(SimdRegister, SimdRegister, uint32_t);
    constexpr Shift logical[] = {&Assembler::VsrliH, &Assembler::VsrliW, &Assembler::VsrliD};
    constexpr Shift arithmetic[] = {&Assembler::VsraiH, &Assembler::VsraiW, &Assembler::VsraiD};
    constexpr Shift logical_round[] = {
        &Assembler::VsrlriH, &Assembler::VsrlriW, &Assembler::VsrlriD};
    constexpr Shift arithmetic_round[] = {
        &Assembler::VsrariH, &Assembler::VsrariW, &Assembler::VsrariD};
    if (shift)
      (as_.*(uns ? (round ? logical_round[size] : logical[size])
                 : (round ? arithmetic_round[size] : arithmetic[size])))(
          Assembler::vr1, Assembler::vr1, shift);
    as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    if (uns) {
      as_.LiOptimized(Assembler::t0, (uint64_t{1} << width) - 1);
      if (size == 0) as_.Vreplgr2vrH(Assembler::vr2, Assembler::t0);
      if (size == 1) as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
      if (size == 2) as_.Vreplgr2vrD(Assembler::vr2, Assembler::t0);
      constexpr VectorBinary min[] = {&Assembler::VminHu, &Assembler::VminWu, &Assembler::VminDu};
      (as_.*min[size])(Assembler::vr2, Assembler::vr1, Assembler::vr2);
      constexpr Shift narrow[] = {&Assembler::VsrlniBH, &Assembler::VsrlniHW, &Assembler::VsrlniWD};
      (as_.*narrow[size])(Assembler::vr0, Assembler::vr2, 0);
      WidenUnsigned(Assembler::vr2, Assembler::vr0, size);
    } else {
      constexpr Shift narrow[] = {
          &Assembler::VssraniBH, &Assembler::VssraniHW, &Assembler::VssraniWD};
      (as_.*narrow[size])(Assembler::vr0, Assembler::vr1, 0);
      WidenSigned(Assembler::vr2, Assembler::vr0, size);
    }
    as_.VxorV(Assembler::vr3, Assembler::vr1, Assembler::vr2);
    RecordVectorSaturation(Assembler::vr3, true);
    if (scalar) {
      as_.VbsllV(Assembler::vr0, Assembler::vr0, 16 - (1u << size));
      as_.VbsrlV(Assembler::vr0, Assembler::vr0, 16 - (1u << size));
    } else if (insn & (1u << 30)) {
      LoadV(rd, Assembler::vr2);
      as_.VpickevD(Assembler::vr0, Assembler::vr0, Assembler::vr2);
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateVp9Narrow(uint32_t insn, bool xtun) {
    const unsigned immh = (insn >> 19) & 15;
    if (!xtun && (!immh || (immh & 8))) return false;
    const unsigned size = xtun ? (insn >> 22) & 3 : 31 - __builtin_clz(immh);
    if (size == 3) return false;
    const unsigned width = 8u << size;
    const unsigned shift = xtun ? 0 : 2 * width - ((insn >> 16) & 127);
    const bool sat = xtun || (insn & (1u << 29));
    const bool rounding = !xtun && (insn & (1u << 11));
    const unsigned rn = (insn >> 5) & 31, rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    using Shift = void (Assembler::*)(SimdRegister, SimdRegister, uint32_t);
    constexpr Shift plain[] = {&Assembler::VsrlniBH, &Assembler::VsrlniHW, &Assembler::VsrlniWD};
    constexpr Shift round[] = {&Assembler::VsrlrniBH, &Assembler::VsrlrniHW, &Assembler::VsrlrniWD};
    constexpr Shift sat_plain[] = {
        &Assembler::VssraniBuH, &Assembler::VssraniHuW, &Assembler::VssraniWuD};
    constexpr Shift sat_round[] = {
        &Assembler::VssrarniBuH, &Assembler::VssrarniHuW, &Assembler::VssrarniWuD};
    (as_.*(sat ? (rounding ? sat_round[size] : sat_plain[size])
               : (rounding ? round[size] : plain[size])))(Assembler::vr0, Assembler::vr1, shift);
    if (sat) {
      // Reconstruct the narrowed unsigned lanes and compare with the exact
      // signed, rounded shift. Any difference means ARM's cumulative QC bit
      // must be set. Both halves of Vn are active even for the Q=0 narrow.
      WidenUnsigned(Assembler::vr2, Assembler::vr0, size);
      constexpr Shift right[] = {&Assembler::VsraiH, &Assembler::VsraiW, &Assembler::VsraiD};
      constexpr Shift right_round[] = {
          &Assembler::VsrariH, &Assembler::VsrariW, &Assembler::VsrariD};
      (as_.*(rounding ? right_round[size] : right[size]))(Assembler::vr3, Assembler::vr1, shift);
      as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr2);
      RecordVectorSaturation(Assembler::vr3, true);
    }
    if (insn & (1u << 30)) {
      LoadV(rd, Assembler::vr2);
      as_.VpickevD(Assembler::vr0, Assembler::vr0, Assembler::vr2);
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateRoundingShift(uint32_t insn) {
    const unsigned immh = (insn >> 19) & 15;
    if (!immh || ((immh & 8) && !(insn & (1u << 30)))) return false;
    const unsigned size = 31 - __builtin_clz(immh), width = 8u << size;
    const unsigned shift = 2 * width - ((insn >> 16) & 127);
    const bool unsign = insn & (1u << 29), accumulate = insn & (1u << 12);
    LoadV((insn >> 5) & 31, Assembler::vr1);
    if (shift == width) {
      if (unsign) {
        using Shift = void (Assembler::*)(SimdRegister, SimdRegister, uint32_t);
        constexpr Shift right[] = {
            &Assembler::VsrliB, &Assembler::VsrliH, &Assembler::VsrliW, &Assembler::VsrliD};
        (as_.*right[size])(Assembler::vr0, Assembler::vr1, width - 1);
      } else {
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
      }
    } else {
      using Shift = void (Assembler::*)(SimdRegister, SimdRegister, uint32_t);
      constexpr Shift logical[] = {
          &Assembler::VsrlriB, &Assembler::VsrlriH, &Assembler::VsrlriW, &Assembler::VsrlriD};
      constexpr Shift arithmetic[] = {
          &Assembler::VsrariB, &Assembler::VsrariH, &Assembler::VsrariW, &Assembler::VsrariD};
      (as_.*(unsign ? logical[size] : arithmetic[size]))(Assembler::vr0, Assembler::vr1, shift);
    }
    if (accumulate) {
      LoadV(insn & 31, Assembler::vr1);
      (as_.*kVectorAdd[size])(Assembler::vr0, Assembler::vr0, Assembler::vr1);
    }
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateVp9ThreeSame(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3, op = (insn >> 11) & 31;
    const bool unsign = insn & (1u << 29), q = insn & (1u << 30);
    const bool sat = op == 1 || op == 5;
    if (size == 3 && (!q || (!sat && op != 6))) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    if (sat) {
      constexpr VectorBinary add_s[] = {
          &Assembler::VsaddB, &Assembler::VsaddH, &Assembler::VsaddW, &Assembler::VsaddD};
      constexpr VectorBinary add_u[] = {
          &Assembler::VsaddBu, &Assembler::VsaddHu, &Assembler::VsaddWu, &Assembler::VsaddDu};
      constexpr VectorBinary sub_s[] = {
          &Assembler::VssubB, &Assembler::VssubH, &Assembler::VssubW, &Assembler::VssubD};
      constexpr VectorBinary sub_u[] = {
          &Assembler::VssubBu, &Assembler::VssubHu, &Assembler::VssubWu, &Assembler::VssubDu};
      (as_.*
       (op == 1 ? (unsign ? add_u[size] : add_s[size]) : (unsign ? sub_u[size] : sub_s[size])))(
          Assembler::vr0, Assembler::vr1, Assembler::vr2);
      (as_.*(op == 1 ? kVectorAdd[size] : kVectorSub[size]))(
          Assembler::vr3, Assembler::vr1, Assembler::vr2);
      as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr0);
      RecordVectorSaturation(Assembler::vr3, q);
    } else {
      constexpr VectorBinary abd[] = {
          &Assembler::VabsdBu, &Assembler::VabsdHu, &Assembler::VabsdWu};
      constexpr VectorBinary max[] = {&Assembler::VmaxBu, &Assembler::VmaxHu, &Assembler::VmaxWu};
      constexpr VectorBinary avg[] = {&Assembler::VavgBu, &Assembler::VavgHu, &Assembler::VavgWu};
      constexpr VectorBinary avgr[] = {
          &Assembler::VavgrBu, &Assembler::VavgrHu, &Assembler::VavgrWu};
      constexpr VectorBinary lt[] = {
          &Assembler::VsltBu, &Assembler::VsltHu, &Assembler::VsltWu, &Assembler::VsltDu};
      if (op == 6)
        (as_.*lt[size])(Assembler::vr0, Assembler::vr2, Assembler::vr1);
      else
        (as_.*(op == 14   ? abd[size]
               : op == 12 ? max[size]
               : op == 2  ? avgr[size]
                          : avg[size]))(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    }
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  void WidenSigned(SimdRegister dst, SimdRegister src, unsigned size) {
    if (size == 0) as_.VsllwilHB(dst, src, 0);
    if (size == 1) as_.VsllwilWH(dst, src, 0);
    if (size == 2) as_.VsllwilDW(dst, src, 0);
  }

  bool TranslateVp9Wide(uint32_t insn, bool indexed) {
    const unsigned size = (insn >> 22) & 3, op = (insn >> 12) & 15;
    if (size == 3 || (indexed && !size)) return false;
    const bool unsign = insn & (1u << 29), high = insn & (1u << 30);
    const bool multiply = indexed || op >= 8, wide_n = !indexed && (op == 1 || op == 3);
    LoadV((insn >> 5) & 31, Assembler::vr1);
    if (indexed) {
      const unsigned rm = (insn >> 16) & (size == 1 ? 15 : 31);
      const unsigned lane = size == 1 ? (((insn >> 11) & 1) << 2) | ((insn >> 20) & 3)
                                      : (((insn >> 11) & 1) << 1) | ((insn >> 21) & 1);
      ReadIntegerLane(rm, lane, size, !unsign, Assembler::t0);
      if (size == 1)
        as_.Vreplgr2vrH(Assembler::vr2, Assembler::t0);
      else
        as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
    } else {
      LoadV((insn >> 16) & 31, Assembler::vr2);
      if (high) as_.VbsrlV(Assembler::vr2, Assembler::vr2, 8);
    }
    if (high && !wide_n) as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
    if (!wide_n)
      unsign ? WidenUnsigned(Assembler::vr1, Assembler::vr1, size)
             : WidenSigned(Assembler::vr1, Assembler::vr1, size);
    unsign ? WidenUnsigned(Assembler::vr2, Assembler::vr2, size)
           : WidenSigned(Assembler::vr2, Assembler::vr2, size);
    if (multiply) {
      constexpr VectorBinary mul[] = {&Assembler::VmulH, &Assembler::VmulW, &Assembler::VmulD};
      (as_.*mul[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      const bool accumulate = indexed ? (op == 2 || op == 6) : (op == 8 || op == 10);
      if (accumulate) {
        LoadV(insn & 31, Assembler::vr1);
        (as_.*((indexed ? op == 6 : op == 10) ? kVectorSub[size + 1] : kVectorAdd[size + 1]))(
            Assembler::vr0, Assembler::vr1, Assembler::vr0);
      }
    } else {
      (as_.*(op >= 2 ? kVectorSub[size + 1] : kVectorAdd[size + 1]))(
          Assembler::vr0, Assembler::vr1, Assembler::vr2);
    }
    StoreV(insn & 31, Assembler::vr0);
    return true;
  }

  bool TranslateMulIndexed(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3;
    if (size != 1 && size != 2) return false;
    const unsigned rm = (insn >> 16) & (size == 1 ? 15 : 31);
    const unsigned lane = size == 1 ? (((insn >> 11) & 1) << 2) | ((insn >> 20) & 3)
                                    : (((insn >> 11) & 1) << 1) | ((insn >> 21) & 1);
    ReadIntegerLane(rm, lane, size, false, Assembler::t0);
    if (size == 1)
      as_.Vreplgr2vrH(Assembler::vr2, Assembler::t0);
    else
      as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
    LoadV((insn >> 5) & 31, Assembler::vr1);
    (as_.*(size == 1 ? &Assembler::VmulH : &Assembler::VmulW))(
        Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateSqrdmulh(uint32_t insn, bool indexed, bool round = true) {
    const unsigned size = (insn >> 22) & 3, width = 8u << size;
    if (size != 1 && size != 2) return false;
    const unsigned rn = (insn >> 5) & 31, rd = insn & 31;
    const bool q = insn & (1u << 30);
    const unsigned rm = (insn >> 16) & (indexed && size == 1 ? 15 : 31);
    LoadV(rn, Assembler::vr10);
    if (indexed) {
      const unsigned index = size == 1 ? (((insn >> 11) & 1) << 2) | ((insn >> 20) & 3)
                                       : (((insn >> 11) & 1) << 1) | ((insn >> 21) & 1);
      ReadIntegerLane(rm, index, size, false, Assembler::t0);
      if (size == 1)
        as_.Vreplgr2vrH(Assembler::vr11, Assembler::t0);
      else
        as_.Vreplgr2vrW(Assembler::vr11, Assembler::t0);
    } else {
      LoadV(rm, Assembler::vr11);
    }
    // min * min is the only product that saturates after doubling/rounding.
    // Detect it in the active source lanes before overwriting any source.
    as_.LiOptimized(Assembler::t0, uint64_t{1} << (width - 1));
    if (size == 1)
      as_.Vreplgr2vrH(Assembler::vr0, Assembler::t0);
    else
      as_.Vreplgr2vrW(Assembler::vr0, Assembler::t0);
    const auto equal = size == 1 ? &Assembler::VseqH : &Assembler::VseqW;
    (as_.*equal)(Assembler::vr1, Assembler::vr10, Assembler::vr0);
    (as_.*equal)(Assembler::vr2, Assembler::vr11, Assembler::vr0);
    as_.VandV(Assembler::vr3, Assembler::vr1, Assembler::vr2);
    RecordVectorSaturation(Assembler::vr3, q);
    for (unsigned half = 0; half < (q ? 2u : 1u); ++half) {
      if (half) {
        as_.VorV(Assembler::vr9, Assembler::vr0, Assembler::vr0);
        as_.VbsrlV(Assembler::vr10, Assembler::vr10, 8);
        as_.VbsrlV(Assembler::vr11, Assembler::vr11, 8);
      }
      WidenSigned(Assembler::vr1, Assembler::vr10, size);
      WidenSigned(Assembler::vr2, Assembler::vr11, size);
      (as_.*(size == 1 ? &Assembler::VmulW : &Assembler::VmulD))(
          Assembler::vr1, Assembler::vr1, Assembler::vr2);
      as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
      (as_.*(round ? (size == 1 ? &Assembler::VssrarniHW : &Assembler::VssrarniWD)
                   : (size == 1 ? &Assembler::VssraniHW : &Assembler::VssraniWD)))(
          Assembler::vr0, Assembler::vr1, width - 1);
      if (half) as_.VpickevD(Assembler::vr0, Assembler::vr0, Assembler::vr9);
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateUaddlp(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3;
    if (size == 3) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    constexpr VectorBinary add[] = {
        &Assembler::VhaddwHuBu, &Assembler::VhaddwWuHu, &Assembler::VhaddwDuWu};
    (as_.*add[size])(Assembler::vr0, Assembler::vr1, Assembler::vr1);
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateStLane(uint32_t insn, GuestAddr pc) {
    const unsigned opcode = (insn >> 13) & 7, encoded_size = (insn >> 10) & 3;
    const unsigned scale = opcode >> 1;
    const bool s = insn & (1u << 12), q = insn & (1u << 30), post = insn & (1u << 23);
    const unsigned rm = (insn >> 16) & 31;
    if (scale == 3 || (!post && rm) || (scale == 1 && (encoded_size & 1)) ||
        (scale == 2 && ((encoded_size & 2) || ((encoded_size & 1) && s))))
      return false;
    const unsigned size = scale == 2 && (encoded_size & 1) ? 3 : scale;
    const unsigned lane = ((unsigned(q) << 3) | (unsigned(s) << 2) | encoded_size) >> size;
    const unsigned count = 1 + ((opcode & 1) << 1) + ((insn >> 21) & 1);
    const unsigned rn = (insn >> 5) & 31, rt = insn & 31;
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    auto* recovery = AddRecoveryExit(pc);
    for (unsigned i = 0; i < count; ++i) {
      ReadIntegerLane((rt + i) & 31, lane, size, false, Assembler::t1);
      as_.SetRecoveryPoint(recovery);
      if (size == 0) as_.StB(Assembler::t1, Assembler::t0, i << size);
      if (size == 1) as_.StH(Assembler::t1, Assembler::t0, i << size);
      if (size == 2) as_.StW(Assembler::t1, Assembler::t0, i << size);
      if (size == 3) as_.StD(Assembler::t1, Assembler::t0, i << size);
    }
    if (post) {
      LoadXOrSp(rn, Assembler::t0);
      if (rm == 31)
        as_.AddiD(Assembler::t0, Assembler::t0, count << size);
      else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateUshl(uint32_t insn) { return TranslateVariableIntegerShift(insn); }

  bool TranslatePmull(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3;
    if (size != 0 && size != 3) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    if (insn & (1u << 30)) {
      as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
      as_.VbsrlV(Assembler::vr2, Assembler::vr2, 8);
    }
    if (size == 0) {
      WidenUnsigned(Assembler::vr1, Assembler::vr1, 0);
      WidenUnsigned(Assembler::vr2, Assembler::vr2, 0);
      as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
      for (unsigned bit = 0; bit < 8; ++bit) {
        as_.VandiB(Assembler::vr3, Assembler::vr2, 1);
        as_.VmulH(Assembler::vr3, Assembler::vr1, Assembler::vr3);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr3);
        if (bit != 7) {
          as_.VslliH(Assembler::vr1, Assembler::vr1, 1);
          as_.VsrliH(Assembler::vr2, Assembler::vr2, 1);
        }
      }
    } else {
      // Carryless 64x64 product. Fixed iteration count and no operand-indexed
      // loads/branches: guest cryptographic inputs do not select host paths.
      as_.Movfr2grD(Assembler::t2, Assembler::vr1);
      as_.Movfr2grD(Assembler::t4, Assembler::vr2);
      as_.Move(Assembler::t0, Assembler::zero);
      as_.Move(Assembler::t1, Assembler::zero);
      as_.Move(Assembler::t3, Assembler::zero);
      as_.LiOptimized(Assembler::t5, 64);
      auto* loop = as_.MakeLabel();
      as_.Bind(loop);
      as_.Andi(Assembler::t6, Assembler::t4, 1);
      as_.SubD(Assembler::t6, Assembler::zero, Assembler::t6);
      as_.And(Assembler::t7, Assembler::t2, Assembler::t6);
      as_.Xor(Assembler::t0, Assembler::t0, Assembler::t7);
      as_.And(Assembler::t7, Assembler::t3, Assembler::t6);
      as_.Xor(Assembler::t1, Assembler::t1, Assembler::t7);
      as_.SrliD(Assembler::t7, Assembler::t2, 63);
      as_.SlliD(Assembler::t3, Assembler::t3, 1);
      as_.Or(Assembler::t3, Assembler::t3, Assembler::t7);
      as_.SlliD(Assembler::t2, Assembler::t2, 1);
      as_.SrliD(Assembler::t4, Assembler::t4, 1);
      as_.AddiD(Assembler::t5, Assembler::t5, -1);
      as_.Bnez(Assembler::t5, *loop);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      as_.Movgr2frD(Assembler::vr1, Assembler::t1);
      as_.VilvlD(Assembler::vr0, Assembler::vr1, Assembler::vr0);
    }
    StoreV(insn & 31, Assembler::vr0);
    return true;
  }

  bool TranslateFullDup(uint32_t insn) {
    const unsigned imm5 = (insn >> 16) & 31;
    if (!imm5) return false;
    const unsigned size = __builtin_ctz(imm5);
    const bool scalar = insn & (1u << 28), general = insn & (1u << 11);
    if (size > 3 || (!scalar && !(insn & (1u << 30)) && size == 3) ||
        (general && imm5 != (1u << size)))
      return false;
    const unsigned rn = (insn >> 5) & 31;
    if (general) {
      LoadXOrZero(rn, Assembler::t0);
    } else {
      const unsigned offset = VOffset(rn) + ((imm5 >> (size + 1)) << size);
      if (size == 0) as_.LdBU(Assembler::t0, Assembler::s8, offset);
      if (size == 1) as_.LdHU(Assembler::t0, Assembler::s8, offset);
      if (size == 2) as_.LdWU(Assembler::t0, Assembler::s8, offset);
      if (size == 3) as_.LdD(Assembler::t0, Assembler::s8, offset);
    }
    if (scalar) {
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      as_.VxorV(Assembler::vr1, Assembler::vr1, Assembler::vr1);
      as_.VpickevD(Assembler::vr0, Assembler::vr1, Assembler::vr0);
      StoreV(insn & 31, Assembler::vr0);
    } else {
      if (size == 0) as_.Vreplgr2vrB(Assembler::vr0, Assembler::t0);
      if (size == 1) as_.Vreplgr2vrH(Assembler::vr0, Assembler::t0);
      if (size == 2) as_.Vreplgr2vrW(Assembler::vr0, Assembler::t0);
      if (size == 3) as_.Vreplgr2vrD(Assembler::vr0, Assembler::t0);
      StoreVectorResult(insn, Assembler::vr0);
    }
    return true;
  }

  bool TranslateFullPermute(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3, op = (insn >> 12) & 3;
    const bool q = insn & (1u << 30), high = insn & (1u << 14);
    if (!op || (size == 3 && !q)) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    if (op == 3) {  // ZIP
      if (high && !q) {
        as_.VbsrlV(Assembler::vr1, Assembler::vr1, 4);
        as_.VbsrlV(Assembler::vr2, Assembler::vr2, 4);
      }
      (as_.*(high && q ? kInterleaveHigh[size] : kInterleaveLow[size]))(
          Assembler::vr0, Assembler::vr2, Assembler::vr1);
    } else if (op == 1) {  // UZP
      (as_.*(high ? kPickOdd[size] : kPickEven[size]))(
          Assembler::vr0, Assembler::vr2, Assembler::vr1);
      if (!q) as_.VpickevW(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    } else {  // TRN
      auto pick = high ? kPickOdd[size] : kPickEven[size];
      (as_.*pick)(Assembler::vr1, Assembler::vr1, Assembler::vr1);
      (as_.*pick)(Assembler::vr2, Assembler::vr2, Assembler::vr2);
      (as_.*kInterleaveLow[size])(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    }
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateUnsignedWide(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3, op = (insn >> 12) & 15;
    if (size == 3) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    if (insn & (1u << 30)) {
      if (op >= 8) as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
      as_.VbsrlV(Assembler::vr2, Assembler::vr2, 8);
    }
    WidenUnsigned(Assembler::vr2, Assembler::vr2, size);
    if (op >= 8) {
      WidenUnsigned(Assembler::vr1, Assembler::vr1, size);
      if (size < 2) {
        (as_.*(size == 0 ? &Assembler::VmulH : &Assembler::VmulW))(
            Assembler::vr0, Assembler::vr1, Assembler::vr2);
      } else {
        // LSX vmul.d is not needed elsewhere: multiply widened lanes with
        // native scalar MUL.D, preserving both sources before the write.
        as_.Movfr2grD(Assembler::t0, Assembler::vr1);
        as_.Movfr2grD(Assembler::t1, Assembler::vr2);
        as_.MulD(Assembler::t0, Assembler::t0, Assembler::t1);
        as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
        as_.VbsrlV(Assembler::vr2, Assembler::vr2, 8);
        as_.Movfr2grD(Assembler::t1, Assembler::vr1);
        as_.Movfr2grD(Assembler::t2, Assembler::vr2);
        as_.MulD(Assembler::t1, Assembler::t1, Assembler::t2);
        as_.Movgr2frD(Assembler::vr0, Assembler::t0);
        as_.Movgr2frD(Assembler::vr1, Assembler::t1);
        as_.VilvlD(Assembler::vr0, Assembler::vr1, Assembler::vr0);
      }
      if (op == 8) {
        LoadV(insn & 31, Assembler::vr1);
        (as_.*kVectorAdd[size + 1])(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      }
    } else {
      (as_.*(op == 1 ? kVectorAdd[size + 1] : kVectorSub[size + 1]))(
          Assembler::vr0, Assembler::vr1, Assembler::vr2);
    }
    StoreV(insn & 31, Assembler::vr0);
    return true;
  }

  bool TranslateIntegerMisc(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3;
    const bool neg = (insn & 0xbf3f'fc00u) == 0x2e20'b800u;
    const bool pair = (insn & 0xbf20'fc00u) == 0x0e20'bc00u;
    if (size == 3 && (!(insn & (1u << 30)) || (!neg && !pair))) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    if (neg) {
      as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
      (as_.*kVectorSub[size])(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    } else {
      LoadV((insn >> 16) & 31, Assembler::vr2);
      if (pair) {
        (as_.*kPickEven[size])(Assembler::vr0, Assembler::vr2, Assembler::vr1);
        (as_.*kPickOdd[size])(Assembler::vr3, Assembler::vr2, Assembler::vr1);
        (as_.*kVectorAdd[size])(Assembler::vr0, Assembler::vr0, Assembler::vr3);
        if (!(insn & (1u << 30))) as_.VpickevW(Assembler::vr0, Assembler::vr0, Assembler::vr0);
      } else {
        constexpr VectorBinary mul[] = {&Assembler::VmulB, &Assembler::VmulH, &Assembler::VmulW};
        (as_.*mul[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        LoadV(insn & 31, Assembler::vr1);
        (as_.*(insn & (1u << 29) ? kVectorSub[size] : kVectorAdd[size]))(
            Assembler::vr0, Assembler::vr1, Assembler::vr0);
      }
    }
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateSt2Multiple(uint32_t insn, GuestAddr pc) {
    const bool wide = insn & (1u << 30), post = insn & (1u << 23);
    const unsigned size = (insn >> 10) & 3, rn = (insn >> 5) & 31, rt = insn & 31;
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    LoadV(rt, Assembler::vr1);
    LoadV((rt + 1) & 31, Assembler::vr2);
    (as_.*kInterleaveLow[size])(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    auto* recovery = AddRecoveryExit(pc);
    as_.SetRecoveryPoint(recovery);
    as_.Vst(Assembler::vr0, Assembler::t0, 0);
    if (wide) {
      (as_.*kInterleaveHigh[size])(Assembler::vr0, Assembler::vr2, Assembler::vr1);
      as_.SetRecoveryPoint(recovery);
      as_.Vst(Assembler::vr0, Assembler::t0, 16);
    }
    if (post) {
      LoadXOrSp(rn, Assembler::t0);
      const unsigned rm = (insn >> 16) & 31;
      if (rm == 31)
        as_.AddiD(Assembler::t0, Assembler::t0, wide ? 32 : 16);
      else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateMovSFromElement(uint32_t insn) {
    const uint32_t index = ((insn >> 16) & 31) >> 3;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VreplveiW(Assembler::vr0, Assembler::vr1, index);
    as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
    as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateInsSFromGeneral(uint32_t insn) {
    const uint32_t lane = ((insn >> 16) & 31) >> 3;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    as_.StW(Assembler::t0, Assembler::s8, VOffset(rd) + lane * 4);
    return true;
  }

  bool TranslateDup16B(uint32_t insn) {
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    as_.Vreplgr2vrB(Assembler::vr0, Assembler::t0);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateMovi2DZero(uint32_t insn) {
    uint32_t rd = insn & 31;
    as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateDup4SFromElement(uint32_t insn) {
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VreplveiW(Assembler::vr0, Assembler::vr1, 0);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateInsElement(uint32_t insn) {
    const uint32_t imm5 = (insn >> 16) & 31;
    const uint32_t imm4 = (insn >> 11) & 15;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    // The lowest set bit selects the element width; higher bits are the
    // destination lane. Testing bit 2/3 alone also matches byte/halfword
    // lanes, overwriting adjacent elements (for example MOV V0.B[2], V6.B[3]).
    uint32_t size;
    if (imm5 & 1) {
      size = 0;
    } else if (imm5 & 2) {
      size = 1;
    } else if (imm5 & 4) {
      size = 2;
    } else if (imm5 & 8) {
      size = 3;
    } else {
      return false;
    }
    const uint32_t dst_offset = (imm5 >> (size + 1)) << size;
    const uint32_t src_offset = (imm4 >> size) << size;
    // Read before writing for aliases. Partial destinations are excluded
    // from the SIMD cache, so preserve all other bytes in ThreadState.
    switch (size) {
      case 0:
        as_.LdBU(Assembler::t0, Assembler::s8, VOffset(rn) + src_offset);
        as_.StB(Assembler::t0, Assembler::s8, VOffset(rd) + dst_offset);
        break;
      case 1:
        as_.LdHU(Assembler::t0, Assembler::s8, VOffset(rn) + src_offset);
        as_.StH(Assembler::t0, Assembler::s8, VOffset(rd) + dst_offset);
        break;
      case 2:
        as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn) + src_offset);
        as_.StW(Assembler::t0, Assembler::s8, VOffset(rd) + dst_offset);
        break;
      case 3:
        as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn) + src_offset);
        as_.StD(Assembler::t0, Assembler::s8, VOffset(rd) + dst_offset);
        break;
    }
    return true;
  }

  bool TranslateDupElement2S4S(uint32_t insn) {
    const uint32_t imm5 = (insn >> 16) & 31;
    if ((imm5 & 7) != 4) {
      return false;
    }
    const uint32_t index = imm5 >> 3;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VreplveiW(Assembler::vr0, Assembler::vr1, index);
    StoreV(rd, Assembler::vr0);
    if ((insn & (1u << 30)) == 0) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateDup2S4S(uint32_t insn) {
    const bool is_128_bit = (insn & (1u << 30)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    as_.Vreplgr2vrW(Assembler::vr0, Assembler::t0);
    StoreV(rd, Assembler::vr0);
    if (!is_128_bit) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateUmov(uint32_t insn) {
    const unsigned imm5 = (insn >> 16) & 31;
    if (!imm5) return false;
    const unsigned size = __builtin_ctz(imm5);
    const bool to_x = insn & (1u << 30);
    if (size > 3 || to_x != (size == 3)) return false;
    const unsigned offset = (imm5 >> (size + 1)) << size;
    const unsigned rn = (insn >> 5) & 31;
    switch (size) {
      case 0:
        as_.LdBU(Assembler::t0, Assembler::s8, VOffset(rn) + offset);
        break;
      case 1:
        as_.LdHU(Assembler::t0, Assembler::s8, VOffset(rn) + offset);
        break;
      case 2:
        as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn) + offset);
        break;
      case 3:
        as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn) + offset);
        break;
    }
    StoreXOrDiscard(insn & 31, Assembler::t0);
    return true;
  }

  bool TranslateUcvtf4S(uint32_t insn) {
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VffintSWu(Assembler::vr0, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateDup2D(uint32_t insn) {
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    as_.Vreplgr2vrD(Assembler::vr0, Assembler::t0);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateExt(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    const uint32_t byte_offset = (insn >> 11) & 15;
    const bool is_128_bit = (insn & 0x4000'0000u) != 0;
    if (!is_128_bit && byte_offset >= 8) {
      return false;
    }

    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    if (is_128_bit) {
      if (byte_offset == 0) {
        as_.VorV(Assembler::vr0, Assembler::vr1, Assembler::vr1);
      } else {
        as_.VbsrlV(Assembler::vr0, Assembler::vr1, byte_offset);
        as_.VbsllV(Assembler::vr3, Assembler::vr2, 16 - byte_offset);
        as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr3);
      }
    } else {
      // The 8-byte form concatenates only the low 64-bit lanes.  VPICKEV.D
      // creates [Vn.low64, Vm.low64], then a final pick clears the upper half.
      as_.VpickevD(Assembler::vr0, Assembler::vr2, Assembler::vr1);
      if (byte_offset != 0) {
        as_.VbsrlV(Assembler::vr0, Assembler::vr0, byte_offset);
      }
      as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
      as_.VpickevD(Assembler::vr0, Assembler::vr3, Assembler::vr0);
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateVectorRev64(uint32_t insn) {
    const uint32_t size = (insn >> 22) & 3;
    const bool is_128_bit = (insn & 0x4000'0000u) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    if (size == 3) {
      return false;
    }

    LoadV(rn, Assembler::vr1);
    switch (size) {
      case 0:
        // Reverse bytes in each word, then swap each pair of words.  Together
        // these reverse the bytes independently in both 64-bit lanes.
        as_.Vshuf4iB(Assembler::vr0, Assembler::vr1, 0x1b);
        as_.Vshuf4iW(Assembler::vr0, Assembler::vr0, 0xb1);
        break;
      case 1:
        as_.Vshuf4iH(Assembler::vr0, Assembler::vr1, 0x1b);
        break;
      case 2:
        as_.Vshuf4iW(Assembler::vr0, Assembler::vr1, 0xb1);
        break;
    }
    StoreV(rd, Assembler::vr0);
    if (!is_128_bit) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateVectorRev32(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3;
    if (size > 1) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    if (size == 0)
      as_.Vshuf4iB(Assembler::vr0, Assembler::vr1, 0x1b);
    else
      as_.Vshuf4iH(Assembler::vr0, Assembler::vr1, 0xb1);
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateUmaxp(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3;
    if (size == 3) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    switch (size) {
      case 0:
        as_.VpickevB(Assembler::vr0, Assembler::vr2, Assembler::vr1);
        as_.VpickodB(Assembler::vr3, Assembler::vr2, Assembler::vr1);
        as_.VmaxBu(Assembler::vr0, Assembler::vr0, Assembler::vr3);
        break;
      case 1:
        as_.VpickevH(Assembler::vr0, Assembler::vr2, Assembler::vr1);
        as_.VpickodH(Assembler::vr3, Assembler::vr2, Assembler::vr1);
        as_.VmaxHu(Assembler::vr0, Assembler::vr0, Assembler::vr3);
        break;
      case 2:
        as_.VpickevW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
        as_.VpickodW(Assembler::vr3, Assembler::vr2, Assembler::vr1);
        as_.VmaxWu(Assembler::vr0, Assembler::vr0, Assembler::vr3);
        break;
    }
    // Q=0 needs the first 32 result bits from each input vector.
    if (!(insn & (1u << 30))) as_.VpickevW(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateTbl16B(uint32_t insn) {
    const unsigned rd = insn & 31, rn = (insn >> 5) & 31, rm = (insn >> 16) & 31;
    const unsigned count = ((insn >> 13) & 3) + 1;
    LoadV(rm, Assembler::vr3);
    LoadV(rn, Assembler::vr1);
    if (count > 1)
      LoadV((rn + 1) & 31, Assembler::vr2);
    else
      as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
    as_.VshufB(Assembler::vr0, Assembler::vr2, Assembler::vr1, Assembler::vr3);
    if (count > 2) {
      LoadV((rn + 2) & 31, Assembler::vr1);
      if (count > 3)
        LoadV((rn + 3) & 31, Assembler::vr2);
      else
        as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
      as_.VshufB(Assembler::vr9, Assembler::vr2, Assembler::vr1, Assembler::vr3);
      as_.LiOptimized(Assembler::t0, 32);
      as_.Vreplgr2vrB(Assembler::vr1, Assembler::t0);
      as_.VsleBu(Assembler::vr1, Assembler::vr1, Assembler::vr3);
      as_.VbitselV(Assembler::vr0, Assembler::vr0, Assembler::vr9, Assembler::vr1);
    }
    // VSHUF masks indices to five bits. TBL instead zeros out-of-range
    // bytes, while TBX preserves the corresponding original destination.
    as_.LiOptimized(Assembler::t0, count * 16);
    as_.Vreplgr2vrB(Assembler::vr1, Assembler::t0);
    as_.VsltBu(Assembler::vr1, Assembler::vr3, Assembler::vr1);
    if (insn & (1u << 12)) {
      LoadV(rd, Assembler::vr2);
      as_.VbitselV(Assembler::vr0, Assembler::vr2, Assembler::vr0, Assembler::vr1);
    } else
      as_.VandV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
    KeepActiveIntegerLanes(insn, 0, Assembler::vr0);
    // Commit only after every source/table read, including V31 wraparound.
    StoreV(rd, Assembler::vr0);
    return true;
  }

  // All crypto operations stay in generated code, use caller-saved scratch
  // registers only, and commit one complete vector through StoreV. vr9 is
  // scratch here; vr4..vr8 remain exclusively owned by the register cache.
  void AesXtime(SimdRegister value, SimdRegister scratch) {
    as_.VsraiB(scratch, value, 7);
    as_.VandiB(scratch, scratch, 0x1b);
    as_.VaddB(value, value, value);
    as_.VxorV(value, value, scratch);
  }

  bool TranslateCryptoAes(uint32_t insn, unsigned op) {
    LoadV((insn >> 5) & 31, Assembler::vr0);
    if (op < 2) {
      LoadV(insn & 31, Assembler::vr1);
      as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      as_.VsrliB(Assembler::vr9, Assembler::vr0, 4);
      as_.VandiB(Assembler::vr0, Assembler::vr0, 15);
      as_.VxorV(Assembler::vr1, Assembler::vr1, Assembler::vr1);
      LiHost(Assembler::t0, reinterpret_cast<uintptr_t>(kAesTables[op].data()));
      for (unsigned row = 0; row < 16; ++row) {
        as_.Vld(Assembler::vr2, Assembler::t0, row * 16);
        as_.VshufB(Assembler::vr2, Assembler::vr2, Assembler::vr2, Assembler::vr0);
        as_.VseqiB(Assembler::vr3, Assembler::vr9, row);
        as_.VandV(Assembler::vr2, Assembler::vr2, Assembler::vr3);
        as_.VorV(Assembler::vr1, Assembler::vr1, Assembler::vr2);
      }
      LiHost(Assembler::t0, reinterpret_cast<uintptr_t>(kAesRows[op]));
      as_.Vld(Assembler::vr0, Assembler::t0, 0);
      as_.VshufB(Assembler::vr0, Assembler::vr1, Assembler::vr1, Assembler::vr0);
    } else {
      if (op == 3) {
        // InvMixColumns = MixColumns(a ^ 4*(a ^ rotate_bytes(a, 2))).
        as_.Vshuf4iB(Assembler::vr1, Assembler::vr0, 0x4e);
        as_.VxorV(Assembler::vr1, Assembler::vr1, Assembler::vr0);
        AesXtime(Assembler::vr1, Assembler::vr3);
        AesXtime(Assembler::vr1, Assembler::vr3);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      }
      as_.Vshuf4iB(Assembler::vr1, Assembler::vr0, 0x39);
      as_.Vshuf4iB(Assembler::vr2, Assembler::vr0, 0x4e);
      as_.Vshuf4iB(Assembler::vr3, Assembler::vr0, 0x93);
      as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr3);
      as_.VxorV(Assembler::vr1, Assembler::vr1, Assembler::vr0);
      as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr1);
      AesXtime(Assembler::vr1, Assembler::vr3);
      as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr2);
      as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
    }
    StoreV(insn & 31, Assembler::vr0);
    return true;
  }

  void ShaSigma(Register dst, Register src, unsigned a, unsigned b, unsigned c, bool small) {
    // src and dst may alias, but neither may be t4/t5.
    as_.RotriW(Assembler::t4, src, a);
    as_.RotriW(Assembler::t5, src, b);
    if (small) {
      as_.BstrpickD(dst, src, 31, c);
    } else {
      as_.RotriW(dst, src, c);
    }
    as_.Xor(dst, dst, Assembler::t4);
    as_.Xor(dst, dst, Assembler::t5);
  }

  bool TranslateCryptoSha(uint32_t insn, unsigned op) {
    const unsigned rd = insn & 31, rn = (insn >> 5) & 31, rm = (insn >> 16) & 31;
    if (op == 11) {  // SHA1H: scalar destination clears all other lanes.
      LoadV(rn, Assembler::vr1);
      as_.Vpickve2grW(Assembler::t0, Assembler::vr1, 0);
      as_.RotriW(Assembler::t0, Assembler::t0, 2);
      as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
      as_.Vinsgr2vrW(Assembler::vr0, Assembler::t0, 0);
    } else {
      LoadV(rd, Assembler::vr0);
      LoadV(rn, Assembler::vr1);
      if (op < 11) LoadV(rm, Assembler::vr2);
      if (op == 7) {  // SHA1SU0: concatenate d.high and n.low.
        as_.VbsrlV(Assembler::vr3, Assembler::vr0, 8);
        as_.VilvlD(Assembler::vr3, Assembler::vr1, Assembler::vr3);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr2);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr3);
      } else if (op == 12) {  // SHA1SU1, including the new lane-0 dependency.
        as_.VbsrlV(Assembler::vr1, Assembler::vr1, 4);
        as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
        as_.VslliW(Assembler::vr1, Assembler::vr0, 1);
        as_.VsrliW(Assembler::vr0, Assembler::vr0, 31);
        as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
        as_.Vpickve2grW(Assembler::t0, Assembler::vr0, 0);
        as_.Vpickve2grW(Assembler::t1, Assembler::vr0, 3);
        as_.RotriW(Assembler::t0, Assembler::t0, 31);
        as_.Xor(Assembler::t0, Assembler::t0, Assembler::t1);
        as_.Vinsgr2vrW(Assembler::vr0, Assembler::t0, 3);
      } else if (op == 13 || op == 10) {  // SHA256SU0 / SHA256SU1.
        as_.VorV(Assembler::vr3, Assembler::vr0, Assembler::vr0);
        for (unsigned lane = 0; lane < 4; ++lane) {
          if (op == 13) {
            as_.Vpickve2grW(Assembler::t0,
                            lane == 3 ? Assembler::vr1 : Assembler::vr3,
                            lane == 3 ? 0 : lane + 1);
            ShaSigma(Assembler::t0, Assembler::t0, 7, 18, 3, true);
          } else {
            as_.Vpickve2grW(Assembler::t0,
                            lane < 2 ? Assembler::vr2 : Assembler::vr0,
                            lane < 2 ? lane + 2 : lane - 2);
            ShaSigma(Assembler::t0, Assembler::t0, 17, 19, 10, true);
            as_.Vpickve2grW(Assembler::t1,
                            lane == 3 ? Assembler::vr2 : Assembler::vr1,
                            lane == 3 ? 0 : lane + 1);
            as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
          }
          as_.Vpickve2grW(Assembler::t1, Assembler::vr3, lane);
          as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
          as_.Vinsgr2vrW(Assembler::vr0, Assembler::t0, lane);
        }
      } else if (op == 8 || op == 9) {  // SHA256H / H2, four full rounds.
        if (op == 9) {
          as_.VorV(Assembler::vr3, Assembler::vr0, Assembler::vr0);
          as_.VorV(Assembler::vr0, Assembler::vr1, Assembler::vr1);
          as_.VorV(Assembler::vr1, Assembler::vr3, Assembler::vr3);
        }
        for (unsigned lane = 0; lane < 4; ++lane) {
          as_.Vpickve2grW(Assembler::t0, Assembler::vr1, 0);  // E
          as_.Vpickve2grW(Assembler::t1, Assembler::vr1, 1);  // F
          as_.Vpickve2grW(Assembler::t2, Assembler::vr1, 2);  // G
          as_.Xor(Assembler::t1, Assembler::t1, Assembler::t2);
          as_.And(Assembler::t1, Assembler::t1, Assembler::t0);
          as_.Xor(Assembler::t1, Assembler::t1, Assembler::t2);  // Ch
          ShaSigma(Assembler::t0, Assembler::t0, 6, 11, 25, false);
          as_.AddD(Assembler::t3, Assembler::t0, Assembler::t1);
          as_.Vpickve2grW(Assembler::t0, Assembler::vr1, 3);
          as_.AddD(Assembler::t3, Assembler::t3, Assembler::t0);
          as_.Vpickve2grW(Assembler::t0, Assembler::vr2, lane);
          as_.AddD(Assembler::t3, Assembler::t3, Assembler::t0);  // T1
          as_.Vpickve2grW(Assembler::t0, Assembler::vr0, 3);
          as_.AddD(Assembler::t6, Assembler::t3, Assembler::t0);  // new E
          as_.Vpickve2grW(Assembler::t0, Assembler::vr0, 0);      // A
          as_.Vpickve2grW(Assembler::t1, Assembler::vr0, 1);      // B
          as_.Vpickve2grW(Assembler::t2, Assembler::vr0, 2);      // C
          as_.Xor(Assembler::t4, Assembler::t1, Assembler::t2);
          as_.And(Assembler::t4, Assembler::t4, Assembler::t0);
          as_.And(Assembler::t1, Assembler::t1, Assembler::t2);
          as_.Xor(Assembler::t1, Assembler::t1, Assembler::t4);  // Maj
          ShaSigma(Assembler::t0, Assembler::t0, 2, 13, 22, false);
          as_.AddD(Assembler::t3, Assembler::t3, Assembler::t1);
          as_.AddD(Assembler::t3, Assembler::t3, Assembler::t0);  // new A
          as_.VbsllV(Assembler::vr0, Assembler::vr0, 4);
          as_.VbsllV(Assembler::vr1, Assembler::vr1, 4);
          as_.Vinsgr2vrW(Assembler::vr0, Assembler::t3, 0);
          as_.Vinsgr2vrW(Assembler::vr1, Assembler::t6, 0);
        }
        if (op == 9) as_.VorV(Assembler::vr0, Assembler::vr1, Assembler::vr1);
      } else {  // SHA1C / SHA1P / SHA1M.
        as_.Vpickve2grW(Assembler::t0, Assembler::vr0, 0);
        as_.Vpickve2grW(Assembler::t1, Assembler::vr0, 1);
        as_.Vpickve2grW(Assembler::t2, Assembler::vr0, 2);
        as_.Vpickve2grW(Assembler::t3, Assembler::vr0, 3);
        as_.Vpickve2grW(Assembler::t4, Assembler::vr1, 0);
        for (unsigned lane = 0; lane < 4; ++lane) {
          if (op == 4) {  // Ch(B,C,D)
            as_.And(Assembler::t5, Assembler::t1, Assembler::t2);
            as_.Andn(Assembler::t6, Assembler::t3, Assembler::t1);
            as_.Or(Assembler::t6, Assembler::t6, Assembler::t5);
          } else if (op == 5) {
            as_.Xor(Assembler::t6, Assembler::t1, Assembler::t2);
            as_.Xor(Assembler::t6, Assembler::t6, Assembler::t3);
          } else {
            as_.Xor(Assembler::t5, Assembler::t2, Assembler::t3);
            as_.And(Assembler::t5, Assembler::t5, Assembler::t1);
            as_.And(Assembler::t6, Assembler::t2, Assembler::t3);
            as_.Xor(Assembler::t6, Assembler::t6, Assembler::t5);
          }
          as_.RotriW(Assembler::t5, Assembler::t0, 27);
          as_.AddD(Assembler::t5, Assembler::t5, Assembler::t6);
          as_.AddD(Assembler::t5, Assembler::t5, Assembler::t4);
          as_.Vpickve2grW(Assembler::t6, Assembler::vr2, lane);
          as_.AddD(Assembler::t5, Assembler::t5, Assembler::t6);
          as_.Move(Assembler::t4, Assembler::t3);
          as_.Move(Assembler::t3, Assembler::t2);
          as_.RotriW(Assembler::t2, Assembler::t1, 2);
          as_.Move(Assembler::t1, Assembler::t0);
          as_.Move(Assembler::t0, Assembler::t5);
        }
        as_.Vinsgr2vrW(Assembler::vr0, Assembler::t0, 0);
        as_.Vinsgr2vrW(Assembler::vr0, Assembler::t1, 1);
        as_.Vinsgr2vrW(Assembler::vr0, Assembler::t2, 2);
        as_.Vinsgr2vrW(Assembler::vr0, Assembler::t3, 3);
      }
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateVectorLogical(uint32_t insn, uint32_t operation) {
    const bool is_128_bit = (insn & 0x4000'0000u) != 0;
    uint32_t rm = (insn >> 16) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    if (operation == 0) {
      as_.VandV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    } else if (operation == 1) {
      as_.VorV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    } else {
      as_.VxorV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    }
    // Clear inactive lanes before publishing to either allocated values or
    // the architectural cache. A later home-only clear leaves a stale value.
    if (!is_128_bit) as_.Vinsgr2vrD(Assembler::vr0, Assembler::zero, 1);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateBsl16B(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    // Snapshot every input before overwriting Vd.  This preserves all alias
    // combinations, including Vd == Vn and Vd == Vm.
    LoadV(rd, Assembler::vr0);
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    // LSX VBITSEL computes (Va & Vk) | (~Va & Vj), where Va is the mask.
    as_.VbitselV(Assembler::vr0, Assembler::vr2, Assembler::vr1, Assembler::vr0);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  void StoreVectorResult(uint32_t insn, SimdRegister value) {
    if ((insn & (1u << 30)) == 0) {
      // Normalize before StoreV so both ThreadState and a cached destination
      // contain the architectural Q=0 value at the next instruction boundary.
      as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
      as_.VpickevD(value, Assembler::vr3, value);
    }
    StoreV(insn & 31, value);
  }

  bool TranslateBicVector(uint32_t insn) {
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    as_.VnorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
    as_.VandV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateBsl8B(uint32_t insn) {
    LoadV(insn & 31, Assembler::vr0);
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    as_.VbitselV(Assembler::vr0, Assembler::vr2, Assembler::vr1, Assembler::vr0);
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateUmovS(uint32_t insn) {
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t lane = (insn >> 19) & 3;
    const int slot = FindCachedVRegister(rn);
    if (slot < 0) {
      as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn) + lane * sizeof(uint32_t));
    } else {
      as_.Vshuf4iW(Assembler::vr0, kCachedVHostRegisters[slot], lane);
      as_.Movfr2grS(Assembler::t0, Assembler::vr0);
      ZeroExtend32(Assembler::t0);
    }
    StoreXOrDiscard(insn & 31, Assembler::t0);
    return true;
  }

  bool TranslateVectorShift32(uint32_t insn) {
    const bool right = (insn & (1u << 29)) != 0;
    const uint32_t immediate = (insn >> 16) & 31;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    if (!right) {
      as_.VslliW(Assembler::vr0, Assembler::vr1, immediate);
    } else if (immediate == 0) {
      // ARM permits USHR #32.  LSX immediates stop at 31; never wrap it to 0.
      as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    } else {
      as_.VsrliW(Assembler::vr0, Assembler::vr1, 32 - immediate);
    }
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateGeekbenchInteger(uint32_t insn, int op) {
    if (op == 9) return TranslateSaturatingNarrow(insn, true);
    if (op == 6) return TranslateSimdIntegerExtra(insn, 4, true);
    const unsigned size = (insn >> 22) & 3, width = 8u << size;
    const bool scalar = insn & (1u << 28), q = insn & (1u << 30);
    LoadV((insn >> 5) & 31, Assembler::vr1);
    if (op == 0 || (op >= 2 && op <= 5)) LoadV((insn >> 16) & 31, Assembler::vr2);
    if (op == 0) {
      constexpr VectorBinary abd[] = {&Assembler::VabsdB, &Assembler::VabsdH, &Assembler::VabsdW};
      (as_.*abd[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    } else if (op == 1) {
      constexpr VectorBinary pair[] = {
          &Assembler::VhaddwHB, &Assembler::VhaddwWH, &Assembler::VhaddwDW};
      (as_.*pair[size])(Assembler::vr0, Assembler::vr1, Assembler::vr1);
      LoadV(insn & 31, Assembler::vr2);
      (as_.*kVectorAdd[size + 1])(Assembler::vr0, Assembler::vr0, Assembler::vr2);
    } else if (op <= 5) {
      constexpr VectorImmediateOp ar[] = {
          &Assembler::VsraiB, &Assembler::VsraiH, &Assembler::VsraiW};
      constexpr VectorImmediateOp lr[] = {
          &Assembler::VsrliB, &Assembler::VsrliH, &Assembler::VsrliW};
      // Halve before adding/subtracting to retain the carry/sign bit.
      // floor((a-b)/2) = (a>>1)-(b>>1)-((~a & b)&1).
      // floor/ceil((a+b)/2) uses (a&b)&1 / (a|b)&1.
      if (op == 3 || op == 4) {
        as_.VnorV(Assembler::vr3, Assembler::vr1, Assembler::vr1);
        as_.VandV(Assembler::vr3, Assembler::vr3, Assembler::vr2);
      } else if (op == 5) {
        as_.VorV(Assembler::vr3, Assembler::vr1, Assembler::vr2);
      } else {
        as_.VandV(Assembler::vr3, Assembler::vr1, Assembler::vr2);
      }
      as_.LiOptimized(Assembler::t0, 1);
      if (size == 0) as_.Vreplgr2vrB(Assembler::vr9, Assembler::t0);
      if (size == 1) as_.Vreplgr2vrH(Assembler::vr9, Assembler::t0);
      if (size == 2) as_.Vreplgr2vrW(Assembler::vr9, Assembler::t0);
      as_.VandV(Assembler::vr3, Assembler::vr3, Assembler::vr9);
      (as_.*(op == 4 ? lr[size] : ar[size]))(Assembler::vr1, Assembler::vr1, 1);
      (as_.*(op == 4 ? lr[size] : ar[size]))(Assembler::vr2, Assembler::vr2, 1);
      const auto operation = (op == 3 || op == 4) ? kVectorSub[size] : kVectorAdd[size];
      (as_.*operation)(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      (as_.*operation)(Assembler::vr0, Assembler::vr0, Assembler::vr3);
    } else {
      if (scalar) {
        as_.VbsllV(Assembler::vr1, Assembler::vr1, 16 - (1u << size));
        as_.VbsrlV(Assembler::vr1, Assembler::vr1, 16 - (1u << size));
      }
      constexpr VectorBinary neg[] = {
          &Assembler::VssubB, &Assembler::VssubH, &Assembler::VssubW, &Assembler::VssubD};
      constexpr VectorBinary maximum[] = {
          &Assembler::VmaxB, &Assembler::VmaxH, &Assembler::VmaxW, &Assembler::VmaxD};
      constexpr VectorBinary eq[] = {
          &Assembler::VseqB, &Assembler::VseqH, &Assembler::VseqW, &Assembler::VseqD};
      as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
      (as_.*neg[size])(Assembler::vr0, Assembler::vr2, Assembler::vr1);
      if (op == 7) (as_.*maximum[size])(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      as_.LiOptimized(Assembler::t0, uint64_t{1} << (width - 1));
      if (size == 0) as_.Vreplgr2vrB(Assembler::vr2, Assembler::t0);
      if (size == 1) as_.Vreplgr2vrH(Assembler::vr2, Assembler::t0);
      if (size == 2) as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
      if (size == 3) as_.Vreplgr2vrD(Assembler::vr2, Assembler::t0);
      (as_.*eq[size])(Assembler::vr3, Assembler::vr1, Assembler::vr2);
      RecordVectorSaturation(Assembler::vr3, !scalar && q);
      if (scalar) {
        as_.VbsllV(Assembler::vr0, Assembler::vr0, 16 - (1u << size));
        as_.VbsrlV(Assembler::vr0, Assembler::vr0, 16 - (1u << size));
      }
    }
    StoreVectorResult(scalar ? insn & ~(1u << 30) : insn, Assembler::vr0);
    return true;
  }

  bool TranslateSimdIntegerExtra(uint32_t insn, int op, bool accumulate = false) {
    const unsigned size = (insn >> 22) & 3, width = 8u << size;
    const unsigned rd = insn & 31, rn = (insn >> 5) & 31, rm = (insn >> 16) & 31;
    const bool q = insn & (1u << 30);
    LoadV(rn, Assembler::vr1);
    if (op == 0 || op >= 3) LoadV(rm, Assembler::vr2);
    if (op == 0) {
      as_.VaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    } else if (op == 1 || op == 2) {
      constexpr VectorBinary pair[] = {
          &Assembler::VhaddwHB, &Assembler::VhaddwWH, &Assembler::VhaddwDW};
      if (op == 1) {
        (as_.*pair[size])(Assembler::vr0, Assembler::vr1, Assembler::vr1);
      } else {
        if (!q) {
          as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
          as_.VpickevD(Assembler::vr1, Assembler::vr3, Assembler::vr1);
        }
        // Widen at each signed stage, then retain only the scalar result's
        // H/S/D bits; a negative sum must not sign-extend into inactive bits.
        for (unsigned stage = size; stage < 3; ++stage)
          (as_.*pair[stage])(Assembler::vr1, Assembler::vr1, Assembler::vr1);
        as_.VbsrlV(Assembler::vr2, Assembler::vr1, 8);
        as_.VaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        const unsigned bytes = 2u << size;
        as_.VbsllV(Assembler::vr0, Assembler::vr0, 16 - bytes);
        as_.VbsrlV(Assembler::vr0, Assembler::vr0, 16 - bytes);
      }
    } else if (op == 3) {
      constexpr VectorImmediateOp left_i[] = {
          &Assembler::VslliB, &Assembler::VslliH, &Assembler::VslliW, &Assembler::VslliD};
      constexpr VectorImmediateOp right_i[] = {
          &Assembler::VsraiB, &Assembler::VsraiH, &Assembler::VsraiW, &Assembler::VsraiD};
      constexpr VectorBinary left[] = {
          &Assembler::VsllB, &Assembler::VsllH, &Assembler::VsllW, &Assembler::VsllD};
      constexpr VectorBinary right_round[] = {
          &Assembler::VsrarB, &Assembler::VsrarH, &Assembler::VsrarW, &Assembler::VsrarD};
      constexpr VectorBinary less[] = {
          &Assembler::VsltBu, &Assembler::VsltHu, &Assembler::VsltWu, &Assembler::VsltDu};
      // ARM takes only each shift lane's signed low byte. LSX masks the shift
      // count, so explicitly suppress counts outside [0,width) in each
      // direction. Signed rounding right by width or more yields zero.
      if (size) {
        (as_.*left_i[size])(Assembler::vr2, Assembler::vr2, width - 8);
        (as_.*right_i[size])(Assembler::vr2, Assembler::vr2, width - 8);
      }
      as_.LiOptimized(Assembler::t0, width);
      if (size == 0) as_.Vreplgr2vrB(Assembler::vr9, Assembler::t0);
      if (size == 1) as_.Vreplgr2vrH(Assembler::vr9, Assembler::t0);
      if (size == 2) as_.Vreplgr2vrW(Assembler::vr9, Assembler::t0);
      if (size == 3) as_.Vreplgr2vrD(Assembler::vr9, Assembler::t0);
      (as_.*left[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      (as_.*less[size])(Assembler::vr10, Assembler::vr2, Assembler::vr9);
      as_.VandV(Assembler::vr0, Assembler::vr0, Assembler::vr10);
      as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
      (as_.*kVectorSub[size])(Assembler::vr2, Assembler::vr3, Assembler::vr2);
      (as_.*right_round[size])(Assembler::vr1, Assembler::vr1, Assembler::vr2);
      (as_.*less[size])(Assembler::vr10, Assembler::vr2, Assembler::vr9);
      as_.VandV(Assembler::vr1, Assembler::vr1, Assembler::vr10);
      // At zero both sides equal Vn; OR also handles that case without a branch.
      as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
    } else if (op == 4) {
      if (q) {
        as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
        as_.VbsrlV(Assembler::vr2, Assembler::vr2, 8);
      }
      WidenUnsigned(Assembler::vr1, Assembler::vr1, size);
      WidenUnsigned(Assembler::vr2, Assembler::vr2, size);
      // Zero-extended inputs fit the signed widened lane, even at uint32 max.
      constexpr VectorBinary abd[] = {&Assembler::VabsdH, &Assembler::VabsdW};
      // The 64-bit difference uses unsigned min/max instead of a new opcode.
      if (size == 2) {
        as_.VmaxDu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        as_.VminDu(Assembler::vr3, Assembler::vr1, Assembler::vr2);
        as_.VsubD(Assembler::vr0, Assembler::vr0, Assembler::vr3);
      } else {
        (as_.*abd[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      }
    } else {
      constexpr VectorBinary abd[] = {&Assembler::VabsdB, &Assembler::VabsdH, &Assembler::VabsdW};
      (as_.*abd[size])(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      LoadV(rd, Assembler::vr2);
      (as_.*kVectorAdd[size])(Assembler::vr0, Assembler::vr0, Assembler::vr2);
    }
    if (accumulate) {
      LoadV(rd, Assembler::vr2);
      (as_.*kVectorAdd[size + 1])(Assembler::vr0, Assembler::vr0, Assembler::vr2);
    }
    if (op == 4)
      StoreV(rd, Assembler::vr0);  // Widening always writes 128 bits.
    else
      StoreVectorResult((op == 0 || op == 2 || (insn & (1u << 28))) ? insn & ~(1u << 30) : insn,
                        Assembler::vr0);
    return true;
  }

  bool TranslateSimdTail(uint32_t insn, int op) {
    const unsigned rd = insn & 31, rn = (insn >> 5) & 31;
    // Snapshot every input before writing an aliased destination or its cache.
    LoadV(rn, Assembler::vr1);
    if (op == 4) {
      as_.VslliH(Assembler::vr0, Assembler::vr1, 8);
      as_.VsrliH(Assembler::vr2, Assembler::vr1, 8);
      as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr2);
    } else if (op == 3) {
      LoadV((insn >> 16) & 31, Assembler::vr2);
      if (insn & (1u << 24)) {
        const unsigned lane = ((insn >> 21) & 1) | (((insn >> 11) & 1) << 1);
        as_.VreplveiW(Assembler::vr2, Assembler::vr2, lane);
      }
      LoadV(rd, Assembler::vr0);
      const bool unsign = insn & (1u << 29);
      // Extract corresponding bytes in each word, sign/zero extend to 32 bits,
      // then accumulate modulo 2^32. Summing signed products in 16-bit lanes
      // would overflow for four (-128)*(-128) terms; no saturation or QC here.
      for (unsigned byte = 0; byte < 4; ++byte) {
        as_.VslliW(Assembler::vr3, Assembler::vr1, 24 - 8 * byte);
        as_.VslliW(Assembler::vr9, Assembler::vr2, 24 - 8 * byte);
        if (unsign) {
          as_.VsrliW(Assembler::vr3, Assembler::vr3, 24);
          as_.VsrliW(Assembler::vr9, Assembler::vr9, 24);
        } else {
          as_.VsraiW(Assembler::vr3, Assembler::vr3, 24);
          as_.VsraiW(Assembler::vr9, Assembler::vr9, 24);
        }
        as_.VmaddW(Assembler::vr0, Assembler::vr3, Assembler::vr9);
      }
    } else {
      const unsigned size = 31 - __builtin_clz((insn >> 19) & 15);
      const unsigned width = 8u << size, immediate = (insn >> 16) & 127;
      using Shift = void (Assembler::*)(SimdRegister, SimdRegister, uint32_t);
      constexpr Shift left[] = {
          &Assembler::VslliB, &Assembler::VslliH, &Assembler::VslliW, &Assembler::VslliD};
      constexpr Shift logical[] = {
          &Assembler::VsrliB, &Assembler::VsrliH, &Assembler::VsrliW, &Assembler::VsrliD};
      constexpr Shift arithmetic[] = {
          &Assembler::VsraiB, &Assembler::VsraiH, &Assembler::VsraiW, &Assembler::VsraiD};
      LoadV(rd, Assembler::vr0);
      if (op == 2) {
        const unsigned shift = immediate - width;
        if (!shift) {
          as_.VorV(Assembler::vr0, Assembler::vr1, Assembler::vr1);
        } else {
          // Retain exactly the low 'shift' destination bits in each lane.
          (as_.*left[size])(Assembler::vr0, Assembler::vr0, width - shift);
          (as_.*logical[size])(Assembler::vr0, Assembler::vr0, width - shift);
          (as_.*left[size])(Assembler::vr1, Assembler::vr1, shift);
          as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
        }
      } else if (op == 5) {
        const unsigned shift = 2 * width - immediate;
        // SRI #width preserves every active destination bit. Avoid wrapping
        // the full-width shift in LSX's immediate field.
        if (shift < width) {
          (as_.*logical[size])(Assembler::vr0, Assembler::vr0, width - shift);
          (as_.*left[size])(Assembler::vr0, Assembler::vr0, width - shift);
          (as_.*logical[size])(Assembler::vr1, Assembler::vr1, shift);
          as_.VorV(Assembler::vr0, Assembler::vr0, Assembler::vr1);
        }
      } else {
        const unsigned shift = 2 * width - immediate;
        if (op == 0 || shift < width) {
          // A signed full-width shift yields the sign mask, not zero.
          (as_.*(op == 0 ? arithmetic[size] : logical[size]))(
              Assembler::vr1, Assembler::vr1, shift == width ? width - 1 : shift);
          (as_.*kVectorAdd[size])(Assembler::vr0, Assembler::vr0, Assembler::vr1);
        }
      }
    }
    // Scalar D and Q=0 writes clear the high half before write-through/cache
    // update. The scalar encoding has Q=1, so normalize it explicitly.
    StoreVectorResult(insn & (1u << 28) ? insn & ~(1u << 30) : insn, Assembler::vr0);
    return true;
  }

  bool TranslateCmtst32(uint32_t insn) {
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    as_.VandV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
    as_.VseqW(Assembler::vr0, Assembler::vr0, Assembler::vr3);
    as_.VnorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateFmax4S(uint32_t insn) {
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    as_.VfmaxS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    // Like the existing FMIN lowering, compensate LSX max-number behavior:
    // the interpreter produces a default NaN if either source is NaN.
    as_.VfcmpCunS(Assembler::vr3, Assembler::vr1, Assembler::vr2);
    as_.LiOptimized(Assembler::t0, 0x7fc0'0000u);
    as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
    as_.VbitselV(Assembler::vr0, Assembler::vr0, Assembler::vr2, Assembler::vr3);
    StoreV(insn & 31, Assembler::vr0);
    return true;
  }

  bool TranslateVectorNeg32(uint32_t insn) {
    const bool is_128_bit = (insn & 0x4000'0000u) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
    as_.VsubW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    if (!is_128_bit) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateVectorMulAcc4S(uint32_t insn, uint32_t operation) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    if (operation == 0) {
      as_.VmulW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    } else {
      LoadV(rd, Assembler::vr0);
      if (operation == 1) {
        as_.VmaddW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      } else {
        as_.VmsubW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      }
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateVectorAddSub4S(uint32_t insn, bool subtract) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    if (subtract) {
      as_.VsubW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    } else {
      as_.VaddW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateVectorAdd2D(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.VaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFaddp2S(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;

    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    // Interleave the active pairs as [n0, m0, n1, m1], then split them into
    // [n0, m0, 0, 0] and [n1, m1, 0, 0].  This preserves FADDP's two active
    // additions without letting inactive source lanes raise FP exceptions.
    as_.VilvlW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    as_.VbsrlV(Assembler::vr3, Assembler::vr0, 8);
    as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
    as_.VpickevD(Assembler::vr0, Assembler::vr2, Assembler::vr0);
    as_.VfaddS(Assembler::vr0, Assembler::vr0, Assembler::vr3);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFminp2S(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.Vshuf4iW(Assembler::vr3, Assembler::vr1, 0xb1);
    as_.FminS(Assembler::vr1, Assembler::vr1, Assembler::vr3);
    as_.Vshuf4iW(Assembler::vr3, Assembler::vr2, 0xb1);
    as_.FminS(Assembler::vr2, Assembler::vr2, Assembler::vr3);
    as_.VilvlW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateVectorFmin(uint32_t insn) {
    const bool is_128_bit = (insn & (1u << 30)) != 0;
    const bool is_double = (insn & (1u << 22)) != 0;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    is_double ? as_.VfminD(Assembler::vr0, Assembler::vr1, Assembler::vr2)
              : as_.VfminS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    // LoongArch VFMIN has min-number NaN behavior, while ARM FMIN requires a
    // default NaN whenever either input lane is NaN.  Select the architectural
    // default NaN under an unordered-comparison mask.
    is_double ? as_.VfcmpCunD(Assembler::vr3, Assembler::vr1, Assembler::vr2)
              : as_.VfcmpCunS(Assembler::vr3, Assembler::vr1, Assembler::vr2);
    if (is_double) {
      as_.LiOptimized(Assembler::t0, 0x7ff8'0000'0000'0000ULL);
      as_.Vreplgr2vrD(Assembler::vr2, Assembler::t0);
    } else {
      as_.LiOptimized(Assembler::t0, 0x7fc0'0000u);
      as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
    }
    as_.VbitselV(Assembler::vr0, Assembler::vr0, Assembler::vr2, Assembler::vr3);
    StoreV(rd, Assembler::vr0);
    if (!is_128_bit) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateFcmeq4SZero(uint32_t insn) {
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
    as_.VfcmpCeqS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFcmeq4S(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.VfcmpCeqS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFabdS(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.FsubS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    as_.Movfr2grS(Assembler::t0, Assembler::vr0);
    as_.LiOptimized(Assembler::t1, 0x7fff'ffffu);
    as_.And(Assembler::t0, Assembler::t0, Assembler::t1);
    as_.StW(Assembler::t0, Assembler::s8, VOffset(rd));
    as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateFcmge4S(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    // ARM Vn >= Vm is the ordered comparison Vm <= Vn.
    as_.VfcmpSleS(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFcmgt4S(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    // ARM Vn > Vm is the ordered comparison Vm < Vn.
    as_.VfcmpCltS(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateCmeq(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3;
    const bool scalar = insn & (1u << 28);
    const bool zero = !(insn & (1u << 29));
    if (!scalar && size == 3 && !(insn & (1u << 30))) return false;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    LoadV(rn, Assembler::vr1);
    if (zero)
      as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
    else
      LoadV(rm, Assembler::vr2);
    switch (size) {
      case 0:
        as_.VseqB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        break;
      case 1:
        as_.VseqH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        break;
      case 2:
        as_.VseqW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        break;
      case 3:
        as_.VseqD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        break;
    }
    StoreVectorResult(scalar ? (insn & ~(1u << 30)) : insn, Assembler::vr0);
    return true;
  }

  bool TranslateCmhs(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3;
    if (size == 3 && !(insn & (1u << 30))) return false;
    LoadV((insn >> 5) & 31, Assembler::vr1);
    LoadV((insn >> 16) & 31, Assembler::vr2);
    // ARM Vn >= Vm is the unsigned LSX comparison Vm <= Vn.
    switch (size) {
      case 0:
        as_.VsleBu(Assembler::vr0, Assembler::vr2, Assembler::vr1);
        break;
      case 1:
        as_.VsleHu(Assembler::vr0, Assembler::vr2, Assembler::vr1);
        break;
      case 2:
        as_.VsleWu(Assembler::vr0, Assembler::vr2, Assembler::vr1);
        break;
      case 3:
        as_.VsleDu(Assembler::vr0, Assembler::vr2, Assembler::vr1);
        break;
    }
    StoreVectorResult(insn, Assembler::vr0);
    return true;
  }

  bool TranslateCmgt4S(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    // ARM Vn > Vm is the signed comparison Vm < Vn.
    as_.VsltW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateScvtf2S4S(uint32_t insn) {
    const bool is_128_bit = (insn & (1u << 30)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VffintSW(Assembler::vr0, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    if (!is_128_bit) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateSignedMinMaxPair2S(uint32_t insn) {
    const bool is_min = (insn & (1u << 11)) != 0;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.Vshuf4iW(Assembler::vr3, Assembler::vr1, 0xb1);
    is_min ? as_.VminW(Assembler::vr1, Assembler::vr1, Assembler::vr3)
           : as_.VmaxW(Assembler::vr1, Assembler::vr1, Assembler::vr3);
    as_.Vshuf4iW(Assembler::vr3, Assembler::vr2, 0xb1);
    is_min ? as_.VminW(Assembler::vr2, Assembler::vr2, Assembler::vr3)
           : as_.VmaxW(Assembler::vr2, Assembler::vr2, Assembler::vr3);
    as_.VilvlW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateScvtfScalarVector(uint32_t insn) {
    const bool is_double = (insn & (1u << 22)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    if (is_double) {
      as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn));
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      as_.FfintDL(Assembler::vr0, Assembler::vr0);
    } else {
      as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn));
      as_.Movgr2frW(Assembler::vr0, Assembler::t0);
      as_.FfintSW(Assembler::vr0, Assembler::vr0);
    }
    as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
    if (!is_double) {
      as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    }
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateUcvtfScalarVector(uint32_t insn) {
    const bool is_double = (insn & (1u << 22)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    Assembler::Label* convert = as_.MakeLabel();
    Assembler::Label* done = as_.MakeLabel();

    if (!is_double) {
      as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn));
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      as_.FfintSL(Assembler::vr0, Assembler::vr0);
    } else {
      as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn));
      as_.SrliD(Assembler::t1, Assembler::t0, 63);
      as_.Beqz(Assembler::t1, *convert);
      as_.LiOptimized(Assembler::t1, 1);
      as_.And(Assembler::t1, Assembler::t0, Assembler::t1);
      as_.SrliD(Assembler::t0, Assembler::t0, 1);
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      as_.FfintDL(Assembler::vr0, Assembler::vr0);
      as_.LiOptimized(Assembler::t1, 0x4000'0000'0000'0000ULL);
      as_.Movgr2frD(Assembler::vr1, Assembler::t1);
      as_.FmulD(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      as_.B(*done);

      as_.Bind(convert);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      as_.FfintDL(Assembler::vr0, Assembler::vr0);
      as_.Bind(done);
    }

    as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
    if (!is_double) {
      as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    }
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateScvtfScalarGeneral(uint32_t insn, unsigned fractional_bits = 0) {
    const bool source_64 = (insn & (1u << 31)) != 0;
    const bool destination_double = (insn & (1u << 22)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    if (source_64) {
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      if (destination_double) {
        as_.FfintDL(Assembler::vr0, Assembler::vr0);
      } else {
        as_.FfintSL(Assembler::vr0, Assembler::vr0);
      }
    } else {
      SignExtend32(Assembler::t0);
      as_.Movgr2frW(Assembler::vr0, Assembler::t0);
      if (destination_double) {
        as_.FfintDW(Assembler::vr0, Assembler::vr0);
      } else {
        as_.FfintSW(Assembler::vr0, Assembler::vr0);
      }
    }
    ScaleFixedConversion(destination_double, fractional_bits);
    if (destination_double) {
      as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    } else {
      as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
      as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateUcvtfScalarGeneral(uint32_t insn, unsigned fractional_bits = 0) {
    const bool source_64 = (insn & (1u << 31)) != 0;
    const bool destination_double = (insn & (1u << 22)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    Assembler::Label* convert = as_.MakeLabel();
    Assembler::Label* done = as_.MakeLabel();

    LoadXOrZero(rn, Assembler::t0);
    if (!source_64) {
      // A zero-extended uint32_t always fits in a signed 64-bit input.
      ZeroExtend32(Assembler::t0);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      destination_double ? as_.FfintDL(Assembler::vr0, Assembler::vr0)
                         : as_.FfintSL(Assembler::vr0, Assembler::vr0);
    } else {
      as_.SrliD(Assembler::t1, Assembler::t0, 63);
      as_.Beqz(Assembler::t1, *convert);
      // For values with bit 63 set, convert ((x >> 1) | (x & 1)) as a positive signed
      // integer and multiply by two.  At this magnitude the discarded odd
      // bit is below both the binary32 and binary64 precision, so this has the
      // same correctly rounded result as a direct uint64 conversion.
      as_.LiOptimized(Assembler::t1, 1);
      as_.And(Assembler::t1, Assembler::t0, Assembler::t1);
      as_.SrliD(Assembler::t0, Assembler::t0, 1);
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      if (destination_double) {
        as_.FfintDL(Assembler::vr0, Assembler::vr0);
        as_.LiOptimized(Assembler::t1, 0x4000'0000'0000'0000ULL);  // 2.0
        as_.Movgr2frD(Assembler::vr1, Assembler::t1);
        as_.FmulD(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      } else {
        as_.FfintSL(Assembler::vr0, Assembler::vr0);
        as_.LiOptimized(Assembler::t1, 0x4000'0000u);  // 2.0f
        as_.Movgr2frW(Assembler::vr1, Assembler::t1);
        as_.FmulS(Assembler::vr0, Assembler::vr0, Assembler::vr1);
      }
      as_.B(*done);

      as_.Bind(convert);
      as_.Movgr2frD(Assembler::vr0, Assembler::t0);
      destination_double ? as_.FfintDL(Assembler::vr0, Assembler::vr0)
                         : as_.FfintSL(Assembler::vr0, Assembler::vr0);
      as_.Bind(done);
    }

    ScaleFixedConversion(destination_double, fractional_bits);
    as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
    if (destination_double) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    } else {
      as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  void ScaleFixedConversion(bool is_double, unsigned fractional_bits) {
    if (!fractional_bits) return;
    // All nonzero results lie in [2^-64, 2^64]. Scaling by this normal
    // power of two is exact and introduces no additional FP exceptions.
    if (is_double) {
      as_.LiOptimized(Assembler::t1, uint64_t{1023 - fractional_bits} << 52);
      as_.Movgr2frD(Assembler::vr1, Assembler::t1);
      as_.FmulD(Assembler::vr0, Assembler::vr0, Assembler::vr1);
    } else {
      as_.LiOptimized(Assembler::t1, uint32_t{127 - fractional_bits} << 23);
      as_.Movgr2frW(Assembler::vr1, Assembler::t1);
      as_.FmulS(Assembler::vr0, Assembler::vr0, Assembler::vr1);
    }
  }

  bool TranslateSshll4S(uint32_t insn) {
    const uint32_t immh_immb = (insn >> 16) & 0x7f;
    const uint32_t shift = immh_immb - 16;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    if ((insn & 0x4000'0000u) != 0) {
      // SSHLL2 widens Vn's upper four halfwords.  Move that 64-bit half down
      // before LSX widens the low four signed halfwords.
      as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
    }
    as_.VsllwilWH(Assembler::vr0, Assembler::vr1, shift);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateSshll8H(uint32_t insn) {
    const uint32_t immh_immb = (insn >> 16) & 0x7f;
    const uint32_t shift = immh_immb - 8;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    if ((insn & 0x4000'0000u) != 0) {
      as_.VbsrlV(Assembler::vr1, Assembler::vr1, 8);
    }
    as_.VsllwilHB(Assembler::vr0, Assembler::vr1, shift);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateUshll4S(uint32_t insn) {
    const uint32_t immh_immb = (insn >> 16) & 0x7f;
    const uint32_t shift = immh_immb - 16;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VsllwilWuHu(Assembler::vr0, Assembler::vr1, shift);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateXtn(uint32_t insn) {
    const unsigned size = (insn >> 22) & 3;
    const unsigned rn = (insn >> 5) & 31, rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VxorV(Assembler::vr2, Assembler::vr2, Assembler::vr2);
    if (size == 0) as_.VpickevB(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    if (size == 1) as_.VpickevH(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    if (size == 2) as_.VpickevW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    if (insn & (1u << 30)) {
      LoadV(rd, Assembler::vr2);
      as_.VpickevD(Assembler::vr0, Assembler::vr0, Assembler::vr2);
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateSqrshrn4H(uint32_t insn) {
    const uint32_t immh_immb = (insn >> 16) & 0x7f;
    const uint32_t shift = 32 - immh_immb;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VxorV(Assembler::vr0, Assembler::vr0, Assembler::vr0);
    as_.VssrarniHW(Assembler::vr0, Assembler::vr1, shift);
    if ((insn & 0x4000'0000u) != 0) {
      // vpickev.d places its third operand's low 64 bits below its second
      // operand's low 64 bits: {narrowed, old_vd.low64} in ARM lane order.
      LoadV(rd, Assembler::vr2);
      as_.VpickevD(Assembler::vr0, Assembler::vr0, Assembler::vr2);
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFabs4S(uint32_t insn) {
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.LiOptimized(Assembler::t0, 0x7fff'ffffu);
    as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
    as_.VandV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFneg2S4S(uint32_t insn) {
    const bool is_128_bit = (insn & (1u << 30)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    // FNEG is a pure sign-bit operation.  XOR preserves NaN payloads and
    // signed-zero behavior without raising host floating-point exceptions.
    as_.LiOptimized(Assembler::t0, 0x8000'0000u);
    as_.Vreplgr2vrW(Assembler::vr2, Assembler::t0);
    as_.VxorV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreV(rd, Assembler::vr0);
    if (!is_128_bit) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateUaddlv(uint32_t insn, bool narrow = false) {
    const uint32_t size = (insn >> 22) & 3;
    const bool q = (insn & (1u << 30)) != 0;
    if (size == 3 || (size == 2 && !q)) return false;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    if (!q) {
      as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
      as_.VpickevD(Assembler::vr1, Assembler::vr3, Assembler::vr1);
    }
    // Each stage adds adjacent unsigned lanes with widening, so no intermediate
    // wraps. The remaining two doublewords contain disjoint partial sums.
    if (size == 0) as_.VhaddwHuBu(Assembler::vr1, Assembler::vr1, Assembler::vr1);
    if (size <= 1) as_.VhaddwWuHu(Assembler::vr1, Assembler::vr1, Assembler::vr1);
    as_.VhaddwDuWu(Assembler::vr1, Assembler::vr1, Assembler::vr1);
    as_.VbsrlV(Assembler::vr2, Assembler::vr1, 8);
    as_.VaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    // Every sum fits the architectural H/S/D destination. Clear all upper
    // bits before write-through, also refreshing any cached destination.
    as_.VxorV(Assembler::vr3, Assembler::vr3, Assembler::vr3);
    as_.VpickevD(Assembler::vr0, Assembler::vr3, Assembler::vr0);
    if (narrow) {
      // ADDV keeps the sum modulo its original lane width, and clears every
      // other bit of the scalar destination.
      as_.VbsllV(Assembler::vr0, Assembler::vr0, 16 - (1u << size));
      as_.VbsrlV(Assembler::vr0, Assembler::vr0, 16 - (1u << size));
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateScalarFabsFneg(uint32_t insn) {
    const bool is_double = (insn & (1u << 22)) != 0;
    const bool negate = (insn & (1u << 16)) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    if (is_double) {
      as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn));
      as_.LiOptimized(Assembler::t1, negate ? 0x8000'0000'0000'0000ULL : 0x7fff'ffff'ffff'ffffULL);
      if (negate) {
        as_.Xor(Assembler::t0, Assembler::t0, Assembler::t1);
      } else {
        as_.And(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      as_.StD(Assembler::t0, Assembler::s8, VOffset(rd));
    } else {
      as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn));
      as_.LiOptimized(Assembler::t1, negate ? 0x8000'0000u : 0x7fff'ffffu);
      if (negate) {
        as_.Xor(Assembler::t0, Assembler::t0, Assembler::t1);
      } else {
        as_.And(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      as_.StW(Assembler::t0, Assembler::s8, VOffset(rd));
      as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    }
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateCnt8B16B(uint32_t insn) {
    const bool is_128_bit = (insn & 0x4000'0000u) != 0;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.VpcntB(Assembler::vr0, Assembler::vr1);
    if (is_128_bit) {
      StoreV(rd, Assembler::vr0);
    } else {
      as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslatePermute4S(uint32_t insn, uint32_t operation) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    // LSX binary lane-selection instructions place Vk lanes before Vj lanes,
    // so pass (Vm, Vn) to preserve ARM's Vn-then-Vm result ordering.
    if (operation == 0) {  // UZP1: n[0], n[2], m[0], m[2]
      as_.VpickevW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    } else if (operation == 1) {  // ZIP2: n[2], m[2], n[3], m[3]
      as_.VilvhW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    } else if (operation == 2) {  // TRN1: n[0], m[0], n[2], m[2]
      as_.VpickevW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
      as_.Vshuf4iW(Assembler::vr0, Assembler::vr0, 0xd8);
    } else if (operation == 3) {  // UZP2: n[1], n[3], m[1], m[3]
      as_.VpickodW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    } else if (operation == 4) {  // ZIP1: n[0], m[0], n[1], m[1]
      as_.VilvlW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    } else {  // TRN2: n[1], m[1], n[3], m[3]
      as_.VpickodW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
      as_.Vshuf4iW(Assembler::vr0, Assembler::vr0, 0xd8);
    }
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateZip1_2S(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.VilvlW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateZip2_2S(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    // Move lane 1 of each 2S source into lane 0, then interleave the low
    // words.  Only the low two result lanes are architecturally active.
    as_.VbsrlV(Assembler::vr1, Assembler::vr1, 4);
    as_.VbsrlV(Assembler::vr2, Assembler::vr2, 4);
    as_.VilvlW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateZip2D(uint32_t insn) {
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    // LSX takes Vk's high doubleword before Vj's high doubleword.
    as_.VilvhD(Assembler::vr0, Assembler::vr2, Assembler::vr1);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateMovi16BOne(uint32_t insn) {
    uint32_t rd = insn & 31;
    as_.LiOptimized(Assembler::t0, 1);
    as_.Vreplgr2vrB(Assembler::vr0, Assembler::t0);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateVectorFmovImmediate(uint32_t insn) {
    const bool is_double = (insn & (1u << 29)) != 0;
    const bool is_128_bit = (insn & (1u << 30)) != 0;
    const uint8_t imm8 = static_cast<uint8_t>((((insn >> 16) & 7) << 5) | ((insn >> 5) & 0x1f));
    uint64_t low;
    uint64_t high;
    if (is_double) {
      low = ExpandFpImmediate64(imm8);
      high = low;
    } else {
      const uint64_t word = ExpandFpImmediate32(imm8);
      low = word | (word << 32);
      high = is_128_bit ? low : 0;
    }
    return TranslateMoviConstant(insn, low, high);
  }

  bool TranslateModifiedImmediate(uint32_t insn) {
    const unsigned cmode = (insn >> 12) & 15;
    const bool op = insn & (1u << 29);
    const uint64_t imm = (((insn >> 16) & 7) << 5) | ((insn >> 5) & 31);
    uint64_t value;
    if (cmode < 12) {
      if (cmode < 8) {
        value = imm << (8 * (cmode >> 1));
        value |= value << 32;
      } else {
        value = imm << (8 * ((cmode >> 1) & 1));
        value *= 0x0001'0001'0001'0001ULL;
      }
      if (op) value = ~value;
    } else if (cmode < 14) {
      const unsigned shift = cmode == 12 ? 8 : 16;
      value = (imm << shift) | ((uint64_t{1} << shift) - 1);
      value |= value << 32;
      if (op) value = ~value;
    } else if (cmode == 14) {
      if (!op) {
        value = imm * 0x0101'0101'0101'0101ULL;
      } else {
        value = 0;
        for (unsigned byte = 0; byte < 8; ++byte)
          if (imm & (1u << byte)) value |= uint64_t{255} << (byte * 8);
      }
    } else {
      return false;  // FMOV is recognized separately; remaining shape reserved.
    }
    if (cmode < 12 && (cmode & 1)) {
      LoadV(insn & 31, Assembler::vr1);
      as_.LiOptimized(Assembler::t0, value);
      as_.Vreplgr2vrD(Assembler::vr2, Assembler::t0);
      if (op)
        as_.VandV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      else
        as_.VorV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      StoreVectorResult(insn, Assembler::vr0);
      return true;
    }
    return TranslateMoviConstant(insn, value, (insn & (1u << 30)) ? value : 0);
  }

  bool TranslateMoviConstant(uint32_t insn, uint64_t low, uint64_t high) {
    const uint32_t rd = insn & 31;
    as_.LiOptimized(Assembler::t0, low);
    as_.StD(Assembler::t0, Assembler::s8, VOffset(rd));
    as_.LiOptimized(Assembler::t0, high);
    as_.StD(Assembler::t0, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateFmlaFmls4S(uint32_t insn) {
    uint32_t rm = (insn >> 16) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    LoadV(rd, Assembler::vr0);
    if ((insn & 0x0080'0000u) != 0) {
      // ARM FMLS is fma(-Vn, Vm, Vd).  LoongArch VFNMSUB is arithmetically
      // equivalent for ordinary values but differs for signed zero and NaN
      // sign propagation.  Flip Vn's sign bit explicitly, then use VFMADD to
      // preserve ARM's fused operation and exceptional-value behavior.
      as_.LiOptimized(Assembler::t0, 0x8000'0000u);
      as_.Vreplgr2vrW(Assembler::vr3, Assembler::t0);
      as_.VxorV(Assembler::vr1, Assembler::vr1, Assembler::vr3);
    }
    as_.VfmaddS(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr0);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFmul4S(uint32_t insn) {
    uint32_t rm = (insn >> 16) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.VfmulS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateScalarFpBinary(uint32_t insn, GuestAddr pc) {
    uint32_t ftype = (insn >> 22) & 3;
    uint32_t operation = (insn >> 12) & 15;
    uint32_t rm = (insn >> 16) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    if (ftype > 1 || operation > 7) {
      return false;
    }

    const bool is_double = ftype == 1;
    if (operation >= 4) {
      const bool is_min = (operation & 1) != 0;
      const bool is_number = (operation & 2) != 0;
      Assembler::Label* lhs_nan = as_.MakeLabel();
      Assembler::Label* rhs_nan = as_.MakeLabel();
      Assembler::Label* fallback = as_.MakeLabel();
      Assembler::Label* calculate = as_.MakeLabel();
      Assembler::Label* store_bits = as_.MakeLabel();
      Assembler::Label* done = as_.MakeLabel();

      if (is_double) {
        as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn));
        as_.LdD(Assembler::t1, Assembler::s8, VOffset(rm));
        as_.LiOptimized(Assembler::t4, 0x7fff'ffff'ffff'ffffULL);
        as_.And(Assembler::t2, Assembler::t0, Assembler::t4);
        as_.LiOptimized(Assembler::t3, 0x7ff0'0000'0000'0000ULL);
      } else {
        as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn));
        as_.LdWU(Assembler::t1, Assembler::s8, VOffset(rm));
        as_.LiOptimized(Assembler::t4, 0x7fff'ffffu);
        as_.And(Assembler::t2, Assembler::t0, Assembler::t4);
        as_.LiOptimized(Assembler::t3, 0x7f80'0000u);
      }
      as_.Bltu(Assembler::t3, Assembler::t2, *lhs_nan);
      as_.And(Assembler::t2, Assembler::t1, Assembler::t4);
      as_.Bltu(Assembler::t3, Assembler::t2, *rhs_nan);
      as_.B(*calculate);

      as_.Bind(lhs_nan);
      if (is_number) {
        // FMAXNM/FMINNM return the numeric operand when exactly one input is
        // a NaN.  If both are NaNs, let the interpreter apply FPCR payload
        // and default-NaN rules.
        as_.And(Assembler::t2, Assembler::t1, Assembler::t4);
        as_.Bltu(Assembler::t3, Assembler::t2, *fallback);
        as_.Move(Assembler::t2, Assembler::t1);
        as_.B(*store_bits);
      } else {
        as_.B(*fallback);
      }

      as_.Bind(rhs_nan);
      if (is_number) {
        as_.Move(Assembler::t2, Assembler::t0);
        as_.B(*store_bits);
      } else {
        as_.B(*fallback);
      }

      as_.Bind(fallback);
      if (allow_dispatch_) {
        // Re-dispatching this PC would enter the same cached region without
        // executing the instruction. Enter the interpreter directly so that
        // the NaN path makes progress before returning to translated code.
        SetGuestPc(pc);
        LiHost(Assembler::t0, kEntryInterpret);
        as_.Jirl(Assembler::zero, Assembler::t0, 0);
      } else {
        ExitGeneratedCode(pc);
      }

      as_.Bind(calculate);
      LoadV(rn, Assembler::vr1);
      LoadV(rm, Assembler::vr2);
      if (is_double) {
        is_min ? as_.FminD(Assembler::vr0, Assembler::vr1, Assembler::vr2)
               : as_.FmaxD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      } else {
        is_min ? as_.FminS(Assembler::vr0, Assembler::vr1, Assembler::vr2)
               : as_.FmaxS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
      }
      as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
      as_.B(*done);

      as_.Bind(store_bits);
      if (is_double) {
        as_.StD(Assembler::t2, Assembler::s8, VOffset(rd));
      } else {
        as_.StW(Assembler::t2, Assembler::s8, VOffset(rd));
        as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
      }
      as_.Bind(done);
      if (!is_double) {
        as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
      }
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
      return true;
    }

    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    switch (operation) {
      case 0:
        is_double ? as_.FmulD(Assembler::vr0, Assembler::vr1, Assembler::vr2)
                  : as_.FmulS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        break;
      case 1:
        is_double ? as_.FdivD(Assembler::vr0, Assembler::vr1, Assembler::vr2)
                  : as_.FdivS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        break;
      case 2:
        is_double ? as_.FaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2)
                  : as_.FaddS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        break;
      case 3:
        is_double ? as_.FsubD(Assembler::vr0, Assembler::vr1, Assembler::vr2)
                  : as_.FsubS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
        break;
    }
    as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
    if (!is_double) {
      as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    }
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateScalarFmadd(uint32_t insn) {
    const uint32_t ftype = (insn >> 22) & 3;
    const bool negate_product = (insn & (1u << 21)) != 0;
    const bool subtract_addend = (insn & (1u << 15)) != 0;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t ra = (insn >> 10) & 31;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    if (ftype > 1) {
      return false;
    }

    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    LoadV(ra, Assembler::vr3);
    if (!negate_product && subtract_addend) {
      // ARM FMSUB is fma(-Rn, Rm, Ra). LA FNMSUB negates the rounded
      // (Rn * Rm - Ra) result, producing -0 on exact cancellation where
      // ARM requires +0 under round-to-nearest. Negate the operand instead.
      as_.Movfr2grD(Assembler::t0, Assembler::vr1);
      as_.LiOptimized(Assembler::t1, uint64_t{1} << (ftype ? 63 : 31));
      as_.Xor(Assembler::t0, Assembler::t0, Assembler::t1);
      as_.Movgr2frD(Assembler::vr1, Assembler::t0);
    }
    if (ftype == 0) {
      if (!negate_product) {
        as_.FmaddS(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
      } else if (negate_product && !subtract_addend) {
        as_.FnmaddS(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
      } else {
        as_.FmsubS(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
      }
      as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
      as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    } else {
      if (!negate_product) {
        as_.FmaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
      } else if (negate_product && !subtract_addend) {
        as_.FnmaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
      } else {
        as_.FmsubD(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
      }
      as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
    }
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateScalarFcsel(uint32_t insn) {
    const uint32_t ftype = (insn >> 22) & 3;
    const uint32_t rm = (insn >> 16) & 31;
    const uint32_t condition = (insn >> 12) & 15;
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    if (ftype > 1) {
      return false;
    }

    EmitCondition(condition);
    Assembler::Label* use_false = as_.MakeLabel();
    Assembler::Label* done = as_.MakeLabel();
    as_.Beqz(Assembler::t2, *use_false);
    if (ftype == 0) {
      as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn));
    } else {
      as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn));
    }
    as_.B(*done);
    as_.Bind(use_false);
    if (ftype == 0) {
      as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rm));
    } else {
      as_.LdD(Assembler::t0, Assembler::s8, VOffset(rm));
    }
    as_.Bind(done);
    as_.StD(Assembler::t0, Assembler::s8, VOffset(rd));
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  // Native FP operations use the guest rounding mode but keep their flags
  // separate from ambient host FCSR. NaNs and FZ are handled as ARM bits;
  // ordinary conversion/sqrt goes through the native FP unit.
  void EmitUnaryFpLane(unsigned input_width, unsigned output_width, bool square_root) {
    PreciseFpLane(as_, {}).EmitUnaryFpLane(input_width, output_width, square_root);
  }

  bool TranslateUnaryFp(uint32_t insn) {
    const bool vector = (insn & (1u << 28)) == 0;
    const bool square_root = !vector && (insn & 0xffbf'fc00u) == 0x1e21'c000u;
    const bool narrow = vector ? !(insn & 0x1000) : !square_root && (insn & (1u << 22));
    const unsigned input_width = square_root ? ((insn & (1u << 22)) ? 64 : 32) : narrow ? 64 : 32;
    const unsigned output_width = square_root ? input_width : 96 - input_width;
    const unsigned rn = (insn >> 5) & 31, rd = insn & 31;
    // Preserve all input lanes and FCVTN2's low half before any destination
    // update, including rn==rd. vr9/vr10 are outside the mapped vr4..vr8.
    LoadV(rn, Assembler::vr9);
    if (vector && narrow && (insn & (1u << 30)))
      LoadV(rd, Assembler::vr10);
    else
      as_.VxorV(Assembler::vr10, Assembler::vr10, Assembler::vr10);
    as_.LdWU(Assembler::t6, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
    as_.LdWU(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    // S->D is exact after NaN/FZ classification, so it needs neither a
    // rounding-mode change nor host exception collection.
    if (square_root || narrow) {
      as_.Movfcsr2gr(Assembler::t8);
      as_.BstrpickD(Assembler::t0, Assembler::t6, 23, 22);
      as_.SlliD(Assembler::t0, Assembler::t0, 1);
      as_.LiOptimized(Assembler::t1, 0x78);  // ARM RN/RP/RM/RZ -> LA 0/2/3/1.
      as_.SrlD(Assembler::t1, Assembler::t1, Assembler::t0);
      as_.Andi(Assembler::t1, Assembler::t1, 3);
      as_.BstrpickD(Assembler::t5, Assembler::t8, 9, 8);
      as_.Xor(Assembler::t5, Assembler::t5, Assembler::t1);
      auto* ready = as_.MakeLabel();
      as_.Beqz(Assembler::t5, *ready);
      as_.Move(Assembler::t2, Assembler::t8);
      as_.BstrinsD(Assembler::t2, Assembler::t1, 9, 8);
      as_.Movgr2fcsr(Assembler::t2);
      as_.Bind(ready);
    }
    for (unsigned lane = 0; lane < (vector ? 2u : 1u); ++lane) {
      unsigned offset = lane * input_width / 8;
      if (vector && !narrow && (insn & (1u << 30))) offset += 8;
      if (offset)
        as_.VbsrlV(Assembler::vr1, Assembler::vr9, offset);
      else
        as_.VorV(Assembler::vr1, Assembler::vr9, Assembler::vr9);
      as_.Movfr2grD(Assembler::t0, Assembler::vr1);
      if (input_width == 32) ZeroExtend32(Assembler::t0);
      EmitUnaryFpLane(input_width, output_width, square_root);
      unsigned output_lane = lane * output_width / 32;
      if (vector && narrow && (insn & (1u << 30))) output_lane += 2;
      as_.Vinsgr2vrW(Assembler::vr10, Assembler::t0, output_lane);
      if (output_width == 64) {
        as_.SrliD(Assembler::t0, Assembler::t0, 32);
        as_.Vinsgr2vrW(Assembler::vr10, Assembler::t0, output_lane + 1);
      }
    }
    if (square_root || narrow) {
      auto* restored = as_.MakeLabel();
      as_.Beqz(Assembler::t5, *restored);
      as_.Movgr2fcsr(Assembler::t8);
      as_.Bind(restored);
    }
    as_.StW(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    StoreV(rd, Assembler::vr10);
    return true;
  }

  bool TranslateFcvtDS(uint32_t insn) {
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    as_.FcvtDS(Assembler::vr0, Assembler::vr1);
    as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateFpCompare(uint32_t insn, bool conditional) {
    const unsigned width = (insn & (1u << 22)) ? 64 : 32;
    const unsigned rn = (insn >> 5) & 31, rm = (insn >> 16) & 31;
    const bool with_zero = !conditional && (insn & 8);
    if (with_zero && rm != 0) return false;
    auto* compare = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    auto* equal = as_.MakeLabel();
    auto* less = as_.MakeLabel();
    auto* greater = as_.MakeLabel();
    auto* store = as_.MakeLabel();
    if (conditional) {
      EmitCondition((insn >> 12) & 15);
      as_.Bnez(Assembler::t2, *compare);
      as_.LiOptimized(Assembler::t0, insn & 15);
      as_.StW(Assembler::t0, Assembler::s8, kFlagsOffset);
      as_.B(*done);
    }
    as_.Bind(compare);
    // Keep ordinary comparisons on the native FP unit. Guest FZ handling and
    // NaN exception classification use the exact integer path below. Cached
    // vector sources stay on the FP side instead of paying repeated loads.
    auto* special = as_.MakeLabel();
    // Little-endian FPCR's high byte contains FZ/DN/AHP. Taking the special
    // path for any of them is conservative; rounding mode does not affect FCMP.
    as_.LdBU(Assembler::t4, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr) + 3);
    as_.Andi(Assembler::t4, Assembler::t4, 7);  // Not bit 31 (an ignored FZ).
    LoadV(rn, Assembler::vr1);
    if (with_zero)
      as_.Movgr2frD(Assembler::vr2, Assembler::zero);
    else
      LoadV(rm, Assembler::vr2);
    width == 64 ? as_.FcmpCunD(Assembler::vr1, Assembler::vr2)
                : as_.FcmpCunS(Assembler::vr1, Assembler::vr2);
    as_.Movcf2gr(Assembler::t0);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t4);
    as_.Bnez(Assembler::t0, *special);
    width == 64 ? as_.FcmpCeqD(Assembler::vr1, Assembler::vr2)
                : as_.FcmpCeqS(Assembler::vr1, Assembler::vr2);
    as_.Movcf2gr(Assembler::t0);
    as_.Bnez(Assembler::t0, *equal);
    width == 64 ? as_.FcmpCltD(Assembler::vr1, Assembler::vr2)
                : as_.FcmpCltS(Assembler::vr1, Assembler::vr2);
    as_.Movcf2gr(Assembler::t0);
    as_.Bnez(Assembler::t0, *less);
    pending_fp_compares_.push_back({insn, conditional, special, equal, less, greater, store});
    as_.Bind(greater);
    as_.LiOptimized(Assembler::t0, 2);
    as_.B(*store);
    as_.Bind(equal);
    as_.LiOptimized(Assembler::t0, 6);
    as_.B(*store);
    as_.Bind(less);
    as_.LiOptimized(Assembler::t0, 8);
    as_.Bind(store);
    as_.StW(Assembler::t0, Assembler::s8, kFlagsOffset);
    as_.Bind(done);
    return true;
  }

  void EmitFpCompareSpecial(const PendingFpCompare& entry) {
    const auto [insn, conditional, special, equal, less, greater, store] = entry;
    const unsigned width = (insn & (1u << 22)) ? 64 : 32;
    const unsigned frac = width == 64 ? 52 : 23;
    const uint64_t infinity = width == 64 ? 0x7ff0000000000000ULL : 0x7f800000;
    const unsigned rn = (insn >> 5) & 31, rm = (insn >> 16) & 31;
    const bool with_zero = !conditional && (insn & 8);
    auto* unordered = as_.MakeLabel();
    auto* invalid = as_.MakeLabel();
    as_.Bind(special);
    if (width == 64) {
      as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn));
      if (!with_zero) as_.LdD(Assembler::t1, Assembler::s8, VOffset(rm));
    } else {
      as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn));
      if (!with_zero) as_.LdWU(Assembler::t1, Assembler::s8, VOffset(rm));
    }
    if (with_zero) as_.Move(Assembler::t1, Assembler::zero);
    // Compare IEEE encodings as integers. This preserves signed-zero, sNaN
    // and guest FZ semantics without depending on the host's FP control state.
    as_.BstrpickD(Assembler::t2, Assembler::t0, width - 2, 0);
    as_.BstrpickD(Assembler::t3, Assembler::t1, width - 2, 0);
    auto* normalized = as_.MakeLabel();
    as_.LdWU(Assembler::t4, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
    as_.SrliD(Assembler::t4, Assembler::t4, 24);
    as_.Andi(Assembler::t4, Assembler::t4, 1);
    as_.Beqz(Assembler::t4, *normalized);
    as_.LiOptimized(Assembler::t5, uint64_t{1} << frac);
    for (auto [value, magnitude] :
         {std::pair{Assembler::t0, Assembler::t2}, std::pair{Assembler::t1, Assembler::t3}}) {
      auto* next = as_.MakeLabel();
      as_.Beqz(magnitude, *next);
      as_.Bgeu(magnitude, Assembler::t5, *next);
      as_.Xor(value, value, magnitude);  // retain only the sign
      as_.Move(magnitude, Assembler::zero);
      as_.LdWU(Assembler::t4, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
      as_.Ori(Assembler::t4, Assembler::t4, 0x80);  // input denormal
      as_.StW(Assembler::t4, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
      as_.Bind(next);
    }
    as_.Bind(normalized);
    as_.LiOptimized(Assembler::t4, infinity);
    as_.Bltu(Assembler::t4, Assembler::t2, *unordered);
    as_.Bltu(Assembler::t4, Assembler::t3, *unordered);
    // This cold stub can be far from its hot continuation in a large region.
    auto* unequal = as_.MakeLabel();
    as_.Bne(Assembler::t0, Assembler::t1, *unequal);
    as_.B(*equal);
    as_.Bind(unequal);
    as_.Or(Assembler::t5, Assembler::t2, Assembler::t3);
    as_.Beqz(Assembler::t5, *equal);  // +0 == -0
    as_.SrliD(Assembler::t2, Assembler::t0, width - 1);
    as_.SrliD(Assembler::t3, Assembler::t1, width - 1);
    auto* same_sign = as_.MakeLabel();
    as_.Beq(Assembler::t2, Assembler::t3, *same_sign);
    as_.Bnez(Assembler::t2, *less);
    as_.B(*greater);
    as_.Bind(same_sign);
    as_.Sltu(Assembler::t5, Assembler::t0, Assembler::t1);
    as_.Xor(Assembler::t5, Assembler::t5, Assembler::t2);
    as_.Bnez(Assembler::t5, *less);
    as_.B(*greater);
    as_.Bind(unordered);
    if (insn & 16) {
      as_.B(*invalid);  // FCMPE/FCCMPE signal every NaN
    } else {
      for (auto magnitude : {Assembler::t2, Assembler::t3}) {
        auto* next = as_.MakeLabel();
        as_.Bgeu(Assembler::t4, magnitude, *next);
        as_.BstrpickD(Assembler::t5, magnitude, frac - 1, frac - 1);
        as_.Beqz(Assembler::t5, *invalid);
        as_.Bind(next);
      }
      as_.LiOptimized(Assembler::t0, 3);
      as_.B(*store);
    }
    as_.Bind(invalid);
    as_.LdWU(Assembler::t5, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.Ori(Assembler::t5, Assembler::t5, 1);
    as_.StW(Assembler::t5, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.LiOptimized(Assembler::t0, 3);
    as_.B(*store);
  }

  bool TranslateFmovImmediate(uint32_t insn) {
    const uint8_t imm8 = (insn >> 13) & 255;
    const uint64_t bits =
        (insn & (1u << 22)) ? ExpandFpImmediate64(imm8) : ExpandFpImmediate32(imm8);
    return TranslateMoviConstant(insn, bits, 0);
  }

  bool TranslateScalarFcvtWS(uint32_t insn) {
    const bool uns = insn & (1u << 16);
    auto* special = as_.MakeLabel();
    auto* commit = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.LdWU(Assembler::t0, Assembler::s8, VOffset((insn >> 5) & 31));
    if (uns)
      as_.Move(Assembler::t1, Assembler::t0);
    else
      as_.BstrpickD(Assembler::t1, Assembler::t0, 30, 0);
    // Ordinary |x| >= 1 values fit signed 64-bit conversion exactly. A
    // range subtraction sends small values, NaNs and saturation cases to
    // the exact integer path, including FZ handling for subnormals.
    as_.LiOptimized(Assembler::t4, 0x3f800000);
    as_.SubD(Assembler::t1, Assembler::t1, Assembler::t4);
    as_.LiOptimized(Assembler::t4, (uns ? 0x4f800000u : 0x4f000000u) - 0x3f800000u);
    as_.Sltu(Assembler::t4, Assembler::t1, Assembler::t4);
    as_.Beqz(Assembler::t4, *special);
    // Reconstruct the bounded integer directly. FTINTRZ plus FCSR save/restore
    // retired fewer instructions but serialized the FP pipeline on real hardware.
    // Pure integer shifts leave the host FP environment completely untouched.
    auto* fraction = as_.MakeLabel();
    as_.SrliD(Assembler::t2, Assembler::t1, 23);
    as_.BstrpickD(Assembler::t3, Assembler::t0, 22, 0);
    as_.LiOptimized(Assembler::t4, 0x800000);
    as_.Or(Assembler::t3, Assembler::t3, Assembler::t4);
    as_.AddiD(Assembler::t2, Assembler::t2, -23);
    as_.SrliD(Assembler::t4, Assembler::t2, 63);
    as_.Bnez(Assembler::t4, *fraction);
    as_.SllD(Assembler::t3, Assembler::t3, Assembler::t2);
    as_.B(*commit);
    as_.Bind(fraction);
    as_.SubD(Assembler::t4, Assembler::zero, Assembler::t2);
    as_.SrlD(Assembler::t3, Assembler::t3, Assembler::t4);
    // Shift discarded fraction bits to the top; all retained bits fall out.
    as_.AddiD(Assembler::t2, Assembler::t2, 64);
    as_.SllD(Assembler::t2, Assembler::t1, Assembler::t2);
    as_.Beqz(Assembler::t2, *commit);
    as_.LdWU(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.Ori(Assembler::t7, Assembler::t7, 0x10);
    as_.StW(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.Bind(commit);
    if (!uns) {
      auto* positive = as_.MakeLabel();
      as_.SrliD(Assembler::t2, Assembler::t0, 31);
      as_.Beqz(Assembler::t2, *positive);
      as_.SubD(Assembler::t3, Assembler::zero, Assembler::t3);
      ZeroExtend32(Assembler::t3);
      as_.Bind(positive);
    }
    StoreXOrDiscard(insn & 31, Assembler::t3);
    as_.Bind(done);
    pending_scalar_fcvts_.push_back({insn, special, done});
    return true;
  }

  bool TranslateVectorFcvtToInt(uint32_t insn,
                                bool scalar = false,
                                unsigned fractional = 0,
                                bool leaf = false) {
    CHECK(!leaf || (scalar && !(insn & 0x80400000u) && !fractional));
    const bool wide = insn & (1u << 22), q = insn & (1u << 30);
    const bool uns = insn & (1u << (scalar ? 16 : 29));
    if (!scalar && wide && !q) return false;
    const unsigned width = wide ? 64 : 32, frac = wide ? 52 : 23;
    const unsigned int_width = scalar ? (insn >> 31 ? 64 : 32) : width;
    const unsigned bias = wide ? 1023 : 127;
    const unsigned rn = (insn >> 5) & 31, rd = insn & 31;
    const unsigned count = scalar ? 1 : (q ? 128 : 64) / width;
    const uint64_t infinity = wide ? 0x7ff0000000000000ULL : 0x7f800000;
    auto* complete = as_.MakeLabel();
    if (!scalar) {
      auto* slow = as_.MakeLabel();
      MathFpInsn x;
      x.op = MathFpOp::kToInt;
      x.rd = rd;
      x.rn = rn;
      x.width = width;
      x.int_width = width;
      x.lanes = count;
      x.uns = uns;
      x.rounding = 3;
      x.fractional = fractional;
      MathFpFastExtended(x, *slow);
      as_.B(*complete);
      as_.Bind(slow);
    }
    // Decode mantissa/exponent with integer instructions. This avoids host
    // indefinite results, unsigned-conversion gaps and FP exception mismatches.
    as_.LdWU(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    for (unsigned lane = 0; lane < count; ++lane) {
      auto* nan = as_.MakeLabel();
      auto* overflow = as_.MakeLabel();
      auto* negative_overflow = as_.MakeLabel();
      auto* small = as_.MakeLabel();
      auto* inexact_zero = as_.MakeLabel();
      auto* left = as_.MakeLabel();
      auto* sign = as_.MakeLabel();
      auto* done = as_.MakeLabel();
      auto* zero = as_.MakeLabel();
      const unsigned offset = lane * width / 8;
      if (!leaf) {
        wide ? as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn) + offset)
             : as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn) + offset);
      }
      as_.BstrpickD(Assembler::t1, Assembler::t0, width - 2, 0);
      as_.SrliD(Assembler::t2, Assembler::t0, width - 1);
      as_.Beqz(Assembler::t1, *zero);
      as_.LiOptimized(Assembler::t5, infinity);
      as_.Bltu(Assembler::t5, Assembler::t1, *nan);
      as_.LiOptimized(Assembler::t5, uint64_t{bias - fractional} << frac);  // 1.0
      as_.Bltu(Assembler::t1, Assembler::t5, *small);
      if (uns) as_.Bnez(Assembler::t2, *negative_overflow);
      const uint64_t bound = uint64_t{bias + int_width - (uns ? 0 : 1) - fractional} << frac;
      as_.LiOptimized(Assembler::t5, bound);
      if (!uns && int_width - 1 <= frac) {
        // D -> W may truncate a fractional value below INT_MIN to INT_MIN.
        // Only magnitudes >= abs(INT_MIN)+1 overflow on the negative side.
        auto* range = as_.MakeLabel();
        as_.Beqz(Assembler::t2, *range);
        as_.LiOptimized(Assembler::t5, bound + (uint64_t{1} << (frac - (int_width - 1))));
        as_.Bind(range);
      } else if (!uns) {
        auto* range = as_.MakeLabel();
        as_.Bne(Assembler::t1, Assembler::t5, *range);
        as_.Beqz(Assembler::t2, *overflow);
        as_.LiOptimized(Assembler::t0, uint64_t{1} << (int_width - 1));
        as_.B(*done);
        as_.Bind(range);
      }
      as_.Bgeu(Assembler::t1, Assembler::t5, *overflow);
      as_.SrliD(Assembler::t3, Assembler::t1, frac);
      as_.AddiD(Assembler::t3, Assembler::t3, -int(bias) + int(fractional));
      as_.BstrpickD(Assembler::t4, Assembler::t1, frac - 1, 0);
      as_.LiOptimized(Assembler::t5, uint64_t{1} << frac);
      as_.Or(Assembler::t4, Assembler::t4, Assembler::t5);
      as_.LiOptimized(Assembler::t5, frac);
      as_.Bgeu(Assembler::t3, Assembler::t5, *left);
      as_.SubD(Assembler::t5, Assembler::t5, Assembler::t3);
      as_.SrlD(Assembler::t0, Assembler::t4, Assembler::t5);
      as_.SllD(Assembler::t6, Assembler::t0, Assembler::t5);
      as_.Beq(Assembler::t6, Assembler::t4, *sign);
      as_.Ori(Assembler::t7, Assembler::t7, 0x10);
      as_.B(*sign);
      as_.Bind(left);
      as_.SubD(Assembler::t5, Assembler::t3, Assembler::t5);
      as_.SllD(Assembler::t0, Assembler::t4, Assembler::t5);
      as_.Bind(sign);
      as_.Beqz(Assembler::t2, *done);
      as_.SubD(Assembler::t0, Assembler::zero, Assembler::t0);
      as_.B(*done);
      as_.Bind(small);
      as_.LiOptimized(Assembler::t5, uint64_t{1} << frac);
      as_.Bgeu(Assembler::t1, Assembler::t5, *inexact_zero);
      as_.LdWU(Assembler::t5, Assembler::s8, offsetof(ThreadState, cpu.cached_fpcr));
      as_.BstrpickD(Assembler::t5, Assembler::t5, 24, 24);
      as_.Beqz(Assembler::t5, *inexact_zero);
      as_.Ori(Assembler::t7, Assembler::t7, 0x80);
      as_.B(*zero);
      as_.Bind(inexact_zero);
      as_.Ori(Assembler::t7, Assembler::t7, 0x10);
      as_.B(*zero);
      as_.Bind(overflow);
      as_.Bnez(Assembler::t2, *negative_overflow);
      as_.LiOptimized(
          Assembler::t0,
          uns ? (int_width == 64 ? UINT64_MAX : UINT32_MAX) : (uint64_t{1} << (int_width - 1)) - 1);
      as_.Ori(Assembler::t7, Assembler::t7, 1);
      as_.B(*done);
      as_.Bind(negative_overflow);
      as_.LiOptimized(Assembler::t0, uns ? 0 : uint64_t{1} << (int_width - 1));
      as_.Ori(Assembler::t7, Assembler::t7, 1);
      as_.B(*done);
      as_.Bind(nan);
      as_.Ori(Assembler::t7, Assembler::t7, 1);
      as_.Bind(zero);
      as_.Move(Assembler::t0, Assembler::zero);
      as_.Bind(done);
      if (scalar) {
        if (int_width == 32) ZeroExtend32(Assembler::t0);
        if (!leaf) StoreXOrDiscard(rd, Assembler::t0);
      } else {
        wide ? as_.StD(Assembler::t0, Assembler::s8, VOffset(rd) + offset)
             : as_.StW(Assembler::t0, Assembler::s8, VOffset(rd) + offset);
      }
    }
    if (!scalar && !q) as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    as_.StW(Assembler::t7, Assembler::s8, offsetof(ThreadState, cpu.emulated_fpsr));
    as_.Bind(complete);
    return true;
  }

  bool TranslateVectorFpBinary(uint32_t insn, uint32_t operation) {
    bool is_128_bit = ((insn >> 30) & 1) != 0;
    bool is_double = ((insn >> 22) & 1) != 0;
    if (is_double && !is_128_bit) {
      return false;
    }
    uint32_t rm = (insn >> 16) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    const auto vn = ReadV(rn, Assembler::vr1);
    const auto vm = ReadV(rm, Assembler::vr2);
    switch (operation) {
      case 0:
        is_double ? as_.VfmulD(Assembler::vr0, vn, vm) : as_.VfmulS(Assembler::vr0, vn, vm);
        break;
      case 1:
        is_double ? as_.VfdivD(Assembler::vr0, vn, vm) : as_.VfdivS(Assembler::vr0, vn, vm);
        break;
      case 2:
        is_double ? as_.VfaddD(Assembler::vr0, vn, vm) : as_.VfaddS(Assembler::vr0, vn, vm);
        break;
      case 3:
        is_double ? as_.VfsubD(Assembler::vr0, vn, vm) : as_.VfsubS(Assembler::vr0, vn, vm);
        break;
      default:
        return false;
    }
    StoreV(rd, Assembler::vr0);
    if (!is_128_bit) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateFadd4S(uint32_t insn) {
    uint32_t rm = (insn >> 16) & 31;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.VfaddS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFmla4SByElement(uint32_t insn) {
    uint32_t rm = (((insn >> 20) & 1) << 4) | ((insn >> 16) & 15);
    uint32_t index = (((insn >> 11) & 1) << 1) | ((insn >> 21) & 1);
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    LoadV(rd, Assembler::vr0);
    as_.VreplveiW(Assembler::vr2, Assembler::vr2, index);
    as_.VfmaddS(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr0);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  bool TranslateFmul2S4SByElement(uint32_t insn) {
    const bool is_128_bit = (insn & (1u << 30)) != 0;
    uint32_t rm = (((insn >> 20) & 1) << 4) | ((insn >> 16) & 15);
    uint32_t index = (((insn >> 11) & 1) << 1) | ((insn >> 21) & 1);
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.VreplveiW(Assembler::vr2, Assembler::vr2, index);
    as_.VfmulS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    StoreV(rd, Assembler::vr0);
    if (!is_128_bit) {
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    }
    return true;
  }

  bool TranslateFmulSByElement(uint32_t insn) {
    const uint32_t rm = (((insn >> 20) & 1) << 4) | ((insn >> 16) & 15);
    const uint32_t index = (((insn >> 11) & 1) << 1) | ((insn >> 21) & 1);
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    LoadV(rn, Assembler::vr1);
    LoadV(rm, Assembler::vr2);
    as_.VreplveiW(Assembler::vr2, Assembler::vr2, index);
    as_.FmulS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
    as_.Vst(Assembler::vr0, Assembler::s8, VOffset(rd));
    as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateFmovS(uint32_t insn) {
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn));
    as_.StW(Assembler::t0, Assembler::s8, VOffset(rd));
    as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateFmovD(uint32_t insn) {
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn));
    as_.StD(Assembler::t0, Assembler::s8, VOffset(rd));
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateFmovSFromW(uint32_t insn) {
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    as_.StW(Assembler::t0, Assembler::s8, VOffset(rd));
    as_.StW(Assembler::zero, Assembler::s8, VOffset(rd) + 4);
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateFmovWFromS(uint32_t insn) {
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    as_.LdWU(Assembler::t0, Assembler::s8, VOffset(rn));
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateFmovXFromD(uint32_t insn) {
    const uint32_t rn = (insn >> 5) & 31;
    const uint32_t rd = insn & 31;
    as_.LdD(Assembler::t0, Assembler::s8, VOffset(rn));
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  bool TranslateFmovDFromX(uint32_t insn) {
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    as_.StD(Assembler::t0, Assembler::s8, VOffset(rd));
    as_.StD(Assembler::zero, Assembler::s8, VOffset(rd) + 8);
    return true;
  }

  bool TranslateDup4S(uint32_t insn) {
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;
    LoadXOrZero(rn, Assembler::t0);
    as_.Vreplgr2vrW(Assembler::vr0, Assembler::t0);
    StoreV(rd, Assembler::vr0);
    return true;
  }

  void EmitSimd8LoadStore(bool store, unsigned rt, GuestAddr pc) {
    auto* recovery = AddRecoveryExit(pc);
    if (store) as_.LdBU(Assembler::t1, Assembler::s8, VOffset(rt));
    as_.SetRecoveryPoint(recovery);
    if (store)
      as_.StB(Assembler::t1, Assembler::t0, 0);
    else {
      as_.LdBU(Assembler::t1, Assembler::t0, 0);
      as_.StD(Assembler::t1, Assembler::s8, VOffset(rt));
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rt) + 8);
    }
  }

  // Gather a compile-time byte permutation from up to four LSX vectors.
  // VSHUF addresses two vectors at once; a mask merges the second pair.
  // Invalid/inactive bytes are zeroed explicitly (VSHUF wraps indices).
  void StructureShuffle(SimdRegister dst,
                        const SimdRegister* sources,
                        unsigned count,
                        const std::array<unsigned, 16>& indices,
                        unsigned active) {
    // Whole doublewords need only lane picks, avoiding byte-index constants
    // for LD3/ST3 and LD4/ST4 .2D (and any contiguous eight-byte output).
    bool doublewords = active == 8 || active == 16;
    for (unsigned i = 0; i < active; ++i)
      doublewords &= (indices[i & ~7u] % 8 == 0) && indices[i] == indices[i & ~7u] + (i & 7);
    if (doublewords) {
      const auto low = sources[indices[0] / 16];
      const bool low_high = indices[0] & 8;
      if (active == 8) {
        if (low_high)
          as_.VbsrlV(dst, low, 8);
        else
          as_.VorV(dst, low, low);
        VectorKeepBytes(dst, 8);
      } else {
        const auto high = sources[indices[8] / 16];
        const bool high_high = indices[8] & 8;
        if (!low_high && !high_high)
          as_.VpickevD(dst, high, low);
        else if (low_high && high_high)
          as_.VpickodD(dst, high, low);
        else if (low_high) {
          as_.VbsrlV(Assembler::vr13, low, 8);
          as_.VilvlD(dst, high, Assembler::vr13);
        } else {
          as_.VbsrlV(Assembler::vr13, high, 8);
          as_.VilvlD(dst, Assembler::vr13, low);
        }
      }
      return;
    }
    auto constant = [&](SimdRegister reg, const std::array<uint8_t, 16>& bytes) {
      uint64_t low = 0, high = 0;
      for (unsigned i = 0; i < 8; ++i) {
        low |= uint64_t{bytes[i]} << (8 * i);
        high |= uint64_t{bytes[i + 8]} << (8 * i);
      }
      as_.LiOptimized(Assembler::t1, low);
      as_.Movgr2frD(reg, Assembler::t1);
      as_.LiOptimized(Assembler::t1, high);
      as_.Vinsgr2vrD(reg, Assembler::t1, 1);
    };
    std::array<uint8_t, 16> offsets{}, select{};
    bool second = false;
    for (unsigned i = 0; i < active; ++i) {
      offsets[i] = indices[i] & 31;
      select[i] = indices[i] >= 32 ? 0xff : 0;
      second |= indices[i] >= 32;
    }
    constant(Assembler::vr13, offsets);
    as_.VshufB(dst, sources[count > 1 ? 1 : 0], sources[0], Assembler::vr13);
    if (second) {
      CHECK_GT(count, 2u);
      as_.VshufB(Assembler::vr14, sources[count > 3 ? 3 : 2], sources[2], Assembler::vr13);
      constant(Assembler::vr13, select);
      as_.VbitselV(dst, dst, Assembler::vr14, Assembler::vr13);
    }
    VectorKeepBytes(dst, active);
  }

  bool TranslateStructureMultiple(uint32_t insn, GuestAddr pc) {
    const unsigned count = (insn & 0x4000) ? 3 : 4;
    const unsigned size = (insn >> 10) & 3, rn = (insn >> 5) & 31, rt = insn & 31,
                   rm = (insn >> 16) & 31;
    const bool q = insn & (1u << 30), post = insn & (1u << 23), load = insn & (1u << 22);
    if ((!q && size == 3) || (!post && rm)) return false;
    const unsigned lanes = (q ? 16u : 8u) >> size;
    constexpr SimdRegister regs[] = {
        Assembler::vr9, Assembler::vr10, Assembler::vr11, Assembler::vr12};
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    auto* recovery = AddRecoveryExit(pc);
    auto* slow = as_.MakeLabel();
    auto* transferred = as_.MakeLabel();
    // Word-element interleaved load/store chains remain faster with the
    // scalar sequence on LA64. Retain it rather than forcing byte shuffles.
    if (size != 2) {
      const unsigned vector_bytes = q ? 16 : 8, total = count * vector_bytes;
      // A page-contained access either faults before modifying guest state or
      // uses ordinary contiguous memory. Keep the original per-element order
      // across page boundaries and never read/store beyond the ARM footprint.
      as_.Andi(Assembler::t1, Assembler::t0, 4095);
      as_.LiOptimized(Assembler::t2, 4096 - total);
      as_.Bltu(Assembler::t2, Assembler::t1, *slow);
      constexpr SimdRegister packed[] = {
          Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3};
      const unsigned chunks = (total + 15) / 16;
      if (load) {
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
          as_.SetRecoveryPoint(recovery);
          if (total - chunk * 16 >= 16)
            as_.Vld(packed[chunk], Assembler::t0, chunk * 16);
          else {
            as_.LdD(Assembler::t1, Assembler::t0, chunk * 16);
            as_.VxorV(packed[chunk], packed[chunk], packed[chunk]);
            as_.Vinsgr2vrD(packed[chunk], Assembler::t1, 0);
          }
        }
        for (unsigned r = 0; r < count; ++r) {
          std::array<unsigned, 16> indices{};
          for (unsigned byte = 0; byte < vector_bytes; ++byte)
            indices[byte] = (((byte >> size) * count + r) << size) + (byte & ((1u << size) - 1));
          StructureShuffle(regs[r], packed, chunks, indices, vector_bytes);
        }
      } else {
        for (unsigned r = 0; r < count; ++r) LoadV((rt + r) & 31, packed[r]);
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
          const unsigned active = std::min(16u, total - chunk * 16);
          std::array<unsigned, 16> indices{};
          for (unsigned byte = 0; byte < active; ++byte) {
            const unsigned offset = chunk * 16 + byte;
            const unsigned element = offset >> size;
            indices[byte] = (element % count) * 16 + ((element / count) << size) +
                            (offset & ((1u << size) - 1));
          }
          StructureShuffle(regs[chunk], packed, count, indices, active);
        }
        for (unsigned chunk = 0; chunk < chunks; ++chunk) {
          if (total - chunk * 16 >= 16) {
            as_.SetRecoveryPoint(recovery);
            as_.Vst(regs[chunk], Assembler::t0, chunk * 16);
          } else {
            as_.Movfr2grD(Assembler::t1, regs[chunk]);
            as_.SetRecoveryPoint(recovery);
            as_.StD(Assembler::t1, Assembler::t0, chunk * 16);
          }
        }
      }
      as_.B(*transferred);
    }
    as_.Bind(slow);
    for (unsigned r = 0; r < count; ++r) {
      if (load) as_.VxorV(regs[r], regs[r], regs[r]);
      for (unsigned lane = 0; lane < lanes; ++lane) {
        const unsigned offset = (lane * count + r) << size;
        if (load) {
          as_.SetRecoveryPoint(recovery);
          if (size == 0) as_.LdBU(Assembler::t1, Assembler::t0, offset);
          if (size == 1) as_.LdHU(Assembler::t1, Assembler::t0, offset);
          if (size == 2) as_.LdWU(Assembler::t1, Assembler::t0, offset);
          if (size == 3) as_.LdD(Assembler::t1, Assembler::t0, offset);
          InsertIntegerLane(regs[r], Assembler::t1, size, lane);
        } else {
          ReadIntegerLane((rt + r) & 31, lane, size, false, Assembler::t1);
          as_.SetRecoveryPoint(recovery);
          if (size == 0) as_.StB(Assembler::t1, Assembler::t0, offset);
          if (size == 1) as_.StH(Assembler::t1, Assembler::t0, offset);
          if (size == 2) as_.StW(Assembler::t1, Assembler::t0, offset);
          if (size == 3) as_.StD(Assembler::t1, Assembler::t0, offset);
        }
      }
    }
    as_.Bind(transferred);
    if (load)
      for (unsigned r = 0; r < count; ++r) StoreV((rt + r) & 31, regs[r]);
    if (post) {
      LoadXOrSp(rn, Assembler::t0);
      if (rm == 31)
        as_.AddiD(Assembler::t0, Assembler::t0, count * (q ? 16 : 8));
      else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  bool TranslateLoadLane(uint32_t insn, GuestAddr pc) {
    const unsigned opcode = (insn >> 13) & 7, encoded = (insn >> 10) & 3, scale = opcode >> 1;
    const bool s = insn & (1u << 12), q = insn & (1u << 30), post = insn & (1u << 23);
    const unsigned rm = (insn >> 16) & 31;
    if (scale == 3 || (!post && rm) || (scale == 1 && (encoded & 1)) ||
        (scale == 2 && ((encoded & 2) || ((encoded & 1) && s))))
      return false;
    const unsigned size = scale == 2 && (encoded & 1) ? 3 : scale;
    const unsigned lane = ((unsigned(q) << 3) | (unsigned(s) << 2) | encoded) >> size;
    const unsigned count = 1 + ((opcode & 1) << 1) + ((insn >> 21) & 1), rn = (insn >> 5) & 31,
                   rt = insn & 31;
    constexpr Register values[] = {Assembler::t1, Assembler::t2, Assembler::t3, Assembler::t4};
    LoadXOrSp(rn, Assembler::t0);
    ApplyTbi(Assembler::t0);
    auto* recovery = AddRecoveryExit(pc);
    for (unsigned i = 0; i < count; ++i) {
      as_.SetRecoveryPoint(recovery);
      if (size == 0) as_.LdBU(values[i], Assembler::t0, i << size);
      if (size == 1) as_.LdHU(values[i], Assembler::t0, i << size);
      if (size == 2) as_.LdWU(values[i], Assembler::t0, i << size);
      if (size == 3) as_.LdD(values[i], Assembler::t0, i << size);
    }
    for (unsigned i = 0; i < count; ++i) {
      const unsigned offset = VOffset((rt + i) & 31) + (lane << size);
      if (size == 0) as_.StB(values[i], Assembler::s8, offset);
      if (size == 1) as_.StH(values[i], Assembler::s8, offset);
      if (size == 2) as_.StW(values[i], Assembler::s8, offset);
      if (size == 3) as_.StD(values[i], Assembler::s8, offset);
    }
    if (post) {
      LoadXOrSp(rn, Assembler::t0);
      if (rm == 31)
        as_.AddiD(Assembler::t0, Assembler::t0, count << size);
      else {
        LoadXOrZero(rm, Assembler::t1);
        as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
      }
      StoreXOrSp(rn, Assembler::t0);
    }
    return true;
  }

  void EmitSimd16LoadStore(bool is_store, uint32_t rt, GuestAddr pc) {
    Assembler::Label* recovery = AddRecoveryExit(pc);
    if (!is_store) {
      as_.SetRecoveryPoint(recovery);
      as_.LdHU(Assembler::t1, Assembler::t0, 0);
      as_.StH(Assembler::t1, Assembler::s8, VOffset(rt));
      as_.StH(Assembler::zero, Assembler::s8, VOffset(rt) + 2);
      as_.StW(Assembler::zero, Assembler::s8, VOffset(rt) + 4);
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rt) + 8);
    } else {
      as_.LdHU(Assembler::t1, Assembler::s8, VOffset(rt));
      as_.SetRecoveryPoint(recovery);
      as_.StH(Assembler::t1, Assembler::t0, 0);
    }
  }

  void EmitSimd32LoadStore(bool is_store, uint32_t rt, GuestAddr pc) {
    Assembler::Label* recovery = AddRecoveryExit(pc);
    if (!is_store) {
      as_.SetRecoveryPoint(recovery);
      as_.LdWU(Assembler::t1, Assembler::t0, 0);
      as_.StW(Assembler::t1, Assembler::s8, VOffset(rt));
      as_.StW(Assembler::zero, Assembler::s8, VOffset(rt) + 4);
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rt) + 8);
    } else {
      as_.LdWU(Assembler::t1, Assembler::s8, VOffset(rt));
      as_.SetRecoveryPoint(recovery);
      as_.StW(Assembler::t1, Assembler::t0, 0);
    }
  }

  void EmitSimd64LoadStore(bool is_store, uint32_t rt, GuestAddr pc) {
    Assembler::Label* recovery = AddRecoveryExit(pc);
    if (!is_store) {
      as_.SetRecoveryPoint(recovery);
      as_.LdD(Assembler::t1, Assembler::t0, 0);
      as_.StD(Assembler::t1, Assembler::s8, VOffset(rt));
      as_.StD(Assembler::zero, Assembler::s8, VOffset(rt) + 8);
    } else {
      as_.LdD(Assembler::t1, Assembler::s8, VOffset(rt));
      as_.SetRecoveryPoint(recovery);
      as_.StD(Assembler::t1, Assembler::t0, 0);
    }
  }

  void ReadVectorHalves(uint32_t reg, Register low, Register high) {
    const auto value = ReadV(reg, Assembler::vr0);
    as_.Movfr2grD(low, value);
    as_.VbsrlV(Assembler::vr0, value, 8);
    as_.Movfr2grD(high, Assembler::vr0);
  }

  void EmitSimd128LoadStore(bool is_store, uint32_t rt, GuestAddr pc) {
    Assembler::Label* recovery = AddRecoveryExit(pc);
    if (!is_store) {
      as_.SetRecoveryPoint(recovery);
      as_.Vld(Assembler::vr0, Assembler::t0, 0);
      StoreV(rt, Assembler::vr0);
    } else {
      ReadVectorHalves(rt, Assembler::t1, Assembler::t2);
      as_.SetRecoveryPoint(recovery);
      as_.StD(Assembler::t1, Assembler::t0, 0);
      as_.SetRecoveryPoint(recovery);
      as_.StD(Assembler::t2, Assembler::t0, 8);
    }
  }

  void EmitLoadStore(uint32_t size,
                     uint32_t opc,
                     uint32_t rt,
                     GuestAddr pc,
                     std::optional<uint64_t> store_value = std::nullopt) {
    Assembler::Label* recovery = AddRecoveryExit(pc);
    if (opc != 0) {
      as_.SetRecoveryPoint(recovery);
      if (opc >= 2) {
        switch (size) {
          case 0:
            as_.LdBU(Assembler::t1, Assembler::t0, 0);
            as_.SlliD(Assembler::t1, Assembler::t1, 56);
            as_.SraiD(Assembler::t1, Assembler::t1, 56);
            break;
          case 1:
            as_.LdHU(Assembler::t1, Assembler::t0, 0);
            as_.SlliD(Assembler::t1, Assembler::t1, 48);
            as_.SraiD(Assembler::t1, Assembler::t1, 48);
            break;
          case 2:
            as_.LdW(Assembler::t1, Assembler::t0, 0);
            break;
        }
        if (opc == 3) {
          // LDRSB/LDRSH to a W register sign-extends within 32 bits, then
          // applies normal W-register upper-half zeroing.
          ZeroExtend32(Assembler::t1);
        }
      } else {
        switch (size) {
          case 0:
            as_.LdBU(Assembler::t1, Assembler::t0, 0);
            break;
          case 1:
            as_.LdHU(Assembler::t1, Assembler::t0, 0);
            break;
          case 2:
            as_.LdWU(Assembler::t1, Assembler::t0, 0);
            break;
          case 3:
            as_.LdD(Assembler::t1, Assembler::t0, 0);
            break;
        }
      }
      StoreXOrDiscard(rt, Assembler::t1);
    } else {
      if (store_value)
        as_.LiOptimized(Assembler::t1, *store_value);
      else
        LoadXOrZero(rt, Assembler::t1);
      as_.SetRecoveryPoint(recovery);
      switch (size) {
        case 0:
          as_.StB(Assembler::t1, Assembler::t0, 0);
          break;
        case 1:
          as_.StH(Assembler::t1, Assembler::t0, 0);
          break;
        case 2:
          as_.StW(Assembler::t1, Assembler::t0, 0);
          break;
        case 3:
          as_.StD(Assembler::t1, Assembler::t0, 0);
          break;
      }
    }
  }

  void TranslateBranchImmediate(uint32_t insn, GuestAddr pc) {
    bool link = (insn >> 31) != 0;
    int64_t displacement = SignExtend(insn & 0x03ff'ffff, 26) * 4;
    if (link) {
      LiGuest(Assembler::t0, pc + 4, true);
      StoreXOrDiscard(30, Assembler::t0);
    }
    GuestAddr target = pc + displacement;
    if (Assembler::Label* local = GetLocalBackedgeLabel(target, pc)) {
      as_.B(*local);
    } else {
      Exit(target);
    }
  }

  void TranslateCompareAndBranch(uint32_t insn, GuestAddr pc) {
    bool is_64_bit = (insn >> 31) != 0;
    bool nonzero = ((insn >> 24) & 1) != 0;
    int64_t displacement = SignExtend((insn >> 5) & 0x7ffff, 19) * 4;
    uint32_t rt = insn & 31;

    LoadXOrZero(rt, Assembler::t1);
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t1);
    }
    Assembler::Label* taken = GetBranchTargetLabel(pc + displacement, pc);
    if (nonzero) {
      as_.Bnez(Assembler::t1, *taken);
    } else {
      as_.Beqz(Assembler::t1, *taken);
    }
  }

  void TranslateTestAndBranch(uint32_t insn, GuestAddr pc) {
    uint32_t bit = ((insn >> 26) & 0x20) | ((insn >> 19) & 0x1f);
    bool nonzero = ((insn >> 24) & 1) != 0;
    int64_t displacement = SignExtend((insn >> 5) & 0x3fff, 14) * 4;
    uint32_t rt = insn & 31;

    // TBZ/TBNZ tests exactly one bit.  Testing the shifted value directly
    // would incorrectly include every bit above the requested position.
    Register source = ReadXOrZero(rt, Assembler::t1);
    as_.BstrpickD(Assembler::t1, source, bit, bit);
    Assembler::Label* taken = GetBranchTargetLabel(pc + displacement, pc);
    if (nonzero) {
      as_.Bnez(Assembler::t1, *taken);
    } else {
      as_.Beqz(Assembler::t1, *taken);
    }
  }

  void TranslateConditionalBranch(uint32_t insn, GuestAddr pc) {
    int64_t displacement = SignExtend((insn >> 5) & 0x7ffff, 19) * 4;
    EmitCondition(insn & 0xf);

    as_.Bnez(Assembler::t2, *GetBranchTargetLabel(pc + displacement, pc));
  }

  void EmitCondition(uint32_t condition) {
    // ARM treats both AL and NV as unconditional here.
    if (condition >= 0xe) {
      as_.AddiD(Assembler::t2, Assembler::zero, 1);
      return;
    }
    if (lbt_condition_flags_ != LbtFlags::kNone) {
      if (lbt_condition_flags_ == LbtFlags::kBorrow) {
        if ((condition >> 1) == 1) {
          // Architectural CS/CC invert the hardware subtraction borrow.
          condition ^= 1;
        } else if ((condition >> 1) == 4) {
          // HI = !borrow && !Z; LS is its inverse. Merely inverting the
          // hardware HI/LS condition would also invert the Z requirement.
          as_.SetArmJ(Assembler::t2, 3);  // !borrow
          as_.SetArmJ(Assembler::t3, 1);  // !Z
          as_.And(Assembler::t2, Assembler::t2, Assembler::t3);
          if (condition & 1) as_.Xori(Assembler::t2, Assembler::t2, 1);
          return;
        }
      }
      as_.SetArmJ(Assembler::t2, condition);
      return;
    }
    as_.LdWU(Assembler::t1, Assembler::s8, kFlagsOffset);
    // Only extract the bits used by this condition. The result in t2 is
    // normalized to zero or one; architectural flags remain untouched.
    switch (condition >> 1) {
      case 0:  // EQ/NE: Z
        as_.SrliD(Assembler::t2, Assembler::t1, 2);
        break;
      case 1:  // CS/CC: C
        as_.SrliD(Assembler::t2, Assembler::t1, 1);
        break;
      case 2:  // MI/PL: N
        as_.SrliD(Assembler::t2, Assembler::t1, 3);
        break;
      case 3:  // VS/VC: V
        as_.Andi(Assembler::t2, Assembler::t1, 1);
        if ((condition & 1) != 0) {
          as_.Xori(Assembler::t2, Assembler::t2, 1);
        }
        return;
      case 4:  // HI/LS: C && !Z
        as_.SrliD(Assembler::t2, Assembler::t1, 1);
        as_.SrliD(Assembler::t3, Assembler::t1, 2);
        as_.Xori(Assembler::t3, Assembler::t3, 1);
        as_.And(Assembler::t2, Assembler::t2, Assembler::t3);
        break;
      case 5:  // GE/LT: N == V / N != V
        as_.SrliD(Assembler::t2, Assembler::t1, 3);
        as_.Xor(Assembler::t2, Assembler::t2, Assembler::t1);
        if ((condition & 1) == 0) {
          as_.Xori(Assembler::t2, Assembler::t2, 1);
        }
        as_.Andi(Assembler::t2, Assembler::t2, 1);
        return;
      case 6:  // GT/LE: !Z && N == V
        as_.SrliD(Assembler::t2, Assembler::t1, 3);
        as_.Xor(Assembler::t2, Assembler::t2, Assembler::t1);
        as_.Xori(Assembler::t2, Assembler::t2, 1);
        as_.SrliD(Assembler::t3, Assembler::t1, 2);
        as_.Xori(Assembler::t3, Assembler::t3, 1);
        as_.And(Assembler::t2, Assembler::t2, Assembler::t3);
        break;
    }
    as_.Andi(Assembler::t2, Assembler::t2, 1);
    if ((condition & 1) != 0) {
      as_.Xori(Assembler::t2, Assembler::t2, 1);
    }
  }

  bool TranslateConditionalCompare(uint32_t insn) {
    bool is_64_bit = (insn >> 31) != 0;
    bool is_sub = ((insn >> 30) & 1) != 0;
    bool is_immediate = ((insn >> 11) & 1) != 0;
    uint32_t rm_or_imm = (insn >> 16) & 31;
    uint32_t condition = (insn >> 12) & 15;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t nzcv = insn & 15;

    EmitCondition(condition);
    Assembler::Label* use_immediate_flags = as_.MakeLabel();
    Assembler::Label* done = as_.MakeLabel();
    as_.Beqz(Assembler::t2, *use_immediate_flags);

    LoadXOrZero(rn, Assembler::t0);
    if (is_immediate) {
      as_.LiOptimized(Assembler::t1, rm_or_imm);
    } else {
      LoadXOrZero(rm_or_imm, Assembler::t1);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
      ZeroExtend32(Assembler::t1);
    }
    as_.Move(Assembler::t4, Assembler::t0);
    if (is_sub) {
      as_.SubD(Assembler::t0, Assembler::t0, Assembler::t1);
    } else {
      as_.AddD(Assembler::t0, Assembler::t0, Assembler::t1);
    }
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    if (is_sub) {
      ComputeSubFlags(Assembler::t4, Assembler::t1, Assembler::t0, is_64_bit ? 64 : 32);
    } else {
      ComputeAddFlags(Assembler::t4, Assembler::t1, Assembler::t0, is_64_bit ? 64 : 32);
    }
    as_.B(*done);

    as_.Bind(use_immediate_flags);
    as_.LiOptimized(Assembler::t0, nzcv);
    as_.StW(Assembler::t0, Assembler::s8, kFlagsOffset);
    as_.Bind(done);
    // The false path installs immediate software flags without updating LBT.
    // No hardware-flag fact survives this conditional merge.
    lbt_next_flags_ = LbtFlags::kNone;
    return true;
  }

  bool TranslateConditionalSelect(uint32_t insn) {
    PreserveLbtFlags();
    bool is_64_bit = (insn >> 31) != 0;
    bool invert_or_negate = ((insn >> 30) & 1) != 0;
    bool increment_or_negate = ((insn >> 10) & 1) != 0;
    uint32_t rm = (insn >> 16) & 31;
    uint32_t condition = (insn >> 12) & 0xf;
    uint32_t rn = (insn >> 5) & 31;
    uint32_t rd = insn & 31;

    // General two-source masks regress predictable conditions on LA664. Only
    // use forms that eliminate a path or turn it into one short arithmetic chain.
    const bool plain_select = !invert_or_negate && !increment_or_negate;
    // A constant-valued choice waits on condition evaluation. With software
    // NZCV, the store/reload/extraction chain loses to a predictable branch.
    // Hardware conditions avoid that chain; nonzero same-source aliases also
    // shorten the arithmetic dependency without introducing a second input.
    const bool same_value =
        rn == rm && (rn != 31 || plain_select || (invert_or_negate && increment_or_negate));
    const bool cheap_select = condition >= 14 || same_value ||
                              (lbt_condition_flags_ != LbtFlags::kNone &&
                               (rn == rm || (plain_select && (rn == 31 || rm == 31))));
    if (branchless_select_ && cheap_select) {
      if (condition >= 14 || (rn == rm && plain_select) ||
          (rn == 31 && rm == 31 && invert_or_negate && increment_or_negate)) {
        LoadXOrZero(rn, Assembler::t0);
      } else {
        EmitCondition(condition);
        if (rn == 31 && rm == 31) {
          // CSET/CSETM aliases, including their W zero-extension below.
          if (invert_or_negate && !increment_or_negate)
            as_.AddiD(Assembler::t0, Assembler::t2, -1);
          else if (!invert_or_negate && increment_or_negate)
            as_.Xori(Assembler::t0, Assembler::t2, 1);
          else
            as_.Move(Assembler::t0, Assembler::zero);
        } else if (rn == rm) {
          Register value = ReadXOrZero(rn, Assembler::t0);
          if (!invert_or_negate) {  // CINC: add one only on the false path.
            as_.Xori(Assembler::t1, Assembler::t2, 1);
            as_.AddD(Assembler::t0, value, Assembler::t1);
          } else {  // CINV/CNEG: mask is zero on true, all ones on false.
            as_.AddiD(Assembler::t1, Assembler::t2, -1);
            as_.Xor(Assembler::t0, value, Assembler::t1);
            if (increment_or_negate) as_.SubD(Assembler::t0, Assembler::t0, Assembler::t1);
          }
        } else if (rn == 31) {
          as_.Masknez(Assembler::t0, ReadXOrZero(rm, Assembler::t0), Assembler::t2);
        } else {
          as_.Maskeqz(Assembler::t0, ReadXOrZero(rn, Assembler::t0), Assembler::t2);
        }
      }
      if (!is_64_bit) ZeroExtend32(Assembler::t0);
      StoreXOrDiscard(rd, Assembler::t0);
      return true;
    }

    EmitCondition(condition);
    Assembler::Label* use_false = as_.MakeLabel();
    Assembler::Label* done = as_.MakeLabel();
    as_.Beqz(Assembler::t2, *use_false);
    LoadXOrZero(rn, Assembler::t0);
    as_.B(*done);
    as_.Bind(use_false);
    LoadXOrZero(rm, Assembler::t0);
    if (invert_or_negate && increment_or_negate) {  // CSNEG
      as_.SubD(Assembler::t0, Assembler::zero, Assembler::t0);
    } else if (invert_or_negate) {  // CSINV
      as_.LiOptimized(Assembler::t1, UINT64_MAX);
      as_.Xor(Assembler::t0, Assembler::t0, Assembler::t1);
    } else if (increment_or_negate) {  // CSINC
      as_.AddiD(Assembler::t0, Assembler::t0, 1);
    }
    as_.Bind(done);
    if (!is_64_bit) {
      ZeroExtend32(Assembler::t0);
    }
    StoreXOrDiscard(rd, Assembler::t0);
    return true;
  }

  void TranslateBranchRegister(uint32_t insn, GuestAddr pc) {
    uint32_t rn = (insn >> 5) & 31;
    bool link = (insn & 0xffff'fc1fu) == 0xd63f'0000u;
    LoadXOrZero(rn, Assembler::t1);
    if (link) {
      int64_t delta = static_cast<int64_t>(pc + 4) - static_cast<int64_t>(start_pc_);
      if (delta >= -2048 && delta <= 2047) {
        as_.AddiD(Assembler::t0, Assembler::s7, static_cast<int32_t>(delta));
      } else {
        LiGuest(Assembler::t0, pc + 4, true);
      }
      StoreXOrDiscard(30, Assembler::t0);
    }
    ExitIndirect(Assembler::t1, (insn & 0xffff'fc1fu) == 0xd65f'0000u);
  }

  Assembler as_;
  MachineCode* machine_code_;
  TranslationDiagnostics* diagnostics_;
  EmissionCostTracker costs_;
  GuestAddr start_pc_;
  bool enable_guest_memory_;
  bool allow_dispatch_;
  bool symbolic_references_ = false;
  // Lazy FPSR: Lite helpers must not leave spurious host Flags behind.
  bool lazy_fpsr_ = false;
  // DeferredFpsrFlags(): host Flags may hold guest exceptions of earlier
  // regions; MRS/MSR FPSR and MSR FPCR settle them first.
  bool deferred_fpsr_ = false;
  // NativeFz(): FPCR.FZ alone keeps host Flags as guest exceptions.
  bool native_fz_ = false;
  // enable_fz_ignore: MSR FPCR records FZ in bit 31 (EffectiveFpcr).
  bool fz_ignore_ = false;
  // enable_fast_nan: MSR FPCR records DN in bit 30 (EffectiveFpcr).
  bool fast_nan_ = false;
  bool lbt_arm_ = false;
  bool lbt_x86_ = false;
  bool lbt_flag_spans_ = false;
  bool branchless_select_ = false;
  enum class LbtFlags { kNone, kArm, kBorrow };
  LbtFlags lbt_condition_flags_ = LbtFlags::kNone;
  LbtFlags lbt_next_flags_ = LbtFlags::kNone;
  const XRegisterUsage* lbt_entry_plan_ = nullptr;
  CachedXRegisterMap cached_x_registers_;
  CachedVRegisterMap cached_v_registers_;
  XRegisterUsage* x_register_usage_;
  uint32_t dirty_x_ = 0, dirty_v_ = 0;
  bool defer_current_writes_ = false;
  TranslationMetrics* writeback_metrics_ = nullptr;
  bool compact_dispatch_ = false;
  bool return_cache_ = false;
  bool fp_span_current_ = false;
  bool fp_environment_active_ = false;
  bool fp_guard_reuse_ = true;
  bool fp_s_guard_reuse_ = false;
  bool fp_s_guard_constants_ = false;
  unsigned fp_s_guard_known_ = 0;
  unsigned fp_span_width_ = 0;
  std::optional<uint64_t> integer_ir_constant_;
  std::optional<arm64::SimdIRValue> simd_ir_constant_;
  std::optional<arm64::MemoryAccess> memory_address_;
  bool address_folding_ = false;
  bool forward_links_ = false;
  std::vector<LocalCodeLabel> forward_code_labels_;
  GuestAddr block_start_pc_;
  GuestAddr next_block_pc_ = 0;
  std::vector<std::pair<GuestAddr, uint32_t>> pending_x_loads_;
  size_t next_x_load_ = 0;
  std::vector<LocalCodeLabel> local_code_labels_;
  std::vector<PendingRecoveryExit> pending_recovery_exits_;
  std::vector<PendingFpCompare> pending_fp_compares_;
  std::vector<PendingScalarFcvt> pending_scalar_fcvts_;
  std::vector<PendingMathFp> pending_math_fp_;
  std::vector<MathFpBody> math_fp_bodies_;
  std::array<Assembler::Label*, 2> half_slow_bodies_{};
  std::array<Assembler::Label*, 4> reduction_slow_bodies_{};
  std::vector<PendingLocalBackedge> pending_local_backedges_;
  std::vector<PendingStaticExit> pending_static_exits_;
  uint32_t* profile_counter_location_ = nullptr;
  uint32_t profile_counter_threshold_ = 0;
  Assembler::Label* profile_hot_exit_ = nullptr;
  HostCode profile_threshold_callback_ = nullptr;
  bool region_end_reached_ = false;
};

}  // namespace

std::tuple<bool, GuestAddr> TryLiteTranslateRegion(GuestAddr start_pc,
                                                   MachineCode* machine_code,
                                                   LiteTranslateParams params) {
  CHECK_LT(start_pc, params.end_pc);
  if (params.source && !params.source->Contains(start_pc, params.end_pc - start_pc))
    return {false, start_pc};
  if (params.symbolic_references &&
      (!params.source || !params.target_hwcap || params.enable_self_profiling ||
       !machine_code->recording_code_references()))
    return {false, start_pc};
  if (params.enable_unified_native) {
    auto result = TryUnifiedNative(start_pc, machine_code, params);
    // A function-level unit has no Lite form: Lite code would ignore its entries.
    if (std::get<0>(result) || params.unit_entries) return result;
  } else if (params.unit_entries) {
    return {false, start_pc};
  }
  using arm64::IntegerIROp;
  std::vector<arm64::IntegerIRInsn> integer_ir;
  std::vector<arm64::IntegerIRInsn> extended_integer_ir;
  std::vector<bool> ir_entries;
  struct InstructionEffects {
    GuestAddr block_start_pc;
    size_t begin;
    size_t end;
  };
  std::vector<InstructionEffects> effects;
  std::vector<uint8_t> accesses;
  std::optional<XRegisterUsage> discovery;
  GuestAddr analyzed_end = params.end_pc;
  bool mixed = false;
  const bool memory_ir = params.enable_memory_ir && params.enable_guest_memory;
  const bool simd_ir = params.enable_simd_ir;
  const bool fp_ir = params.enable_fp_ir;
  const bool expanded_values = params.enable_expanded_value_ops;
  const bool deferred = params.enable_deferred_writeback && params.enable_reg_mapping;
  const bool forward_links =
      params.enable_forward_links && params.enable_reg_mapping && config::kLinkJumpsWithinRegion;
  if (params.enable_integer_ir && params.end_pc - start_pc <= 256 * sizeof(uint32_t) &&
      (params.end_pc - start_pc) % sizeof(uint32_t) == 0) {
    TranslationStageTimer decode(params.metrics ? &params.metrics->decode_ns : nullptr);
    if (HasProfitableIntegerSpan(
            params,
            start_pc,
            params.end_pc,
            memory_ir,
            simd_ir,
            fp_ir,
            deferred,
            deferred && params.enable_fp_spans,
            deferred && params.enable_value_ir,
            deferred && params.enable_value_ir && params.enable_extended_value_ir,
            expanded_values)) {
      integer_ir.reserve((params.end_pc - start_pc) / sizeof(uint32_t));
      for (GuestAddr pc = start_pc; pc < params.end_pc; pc += sizeof(uint32_t)) {
        auto insn = arm64::DecodeIntegerIR(
            ReadInstruction(params, pc), pc, memory_ir, simd_ir, fp_ir, expanded_values);
        if (insn) {
          integer_ir.push_back(*insn);
        } else {
          mixed = true;
          integer_ir.push_back(
              {.pc = pc, .op = IntegerIROp::kLite, .original_code = ReadInstruction(params, pc)});
        }
      }
    }
  }

  if (!integer_ir.empty()) {
    ir_entries.resize(integer_ir.size());
    ir_entries[0] = true;
    if (mixed) {
      TranslationStageTimer analysis(params.metrics ? &params.metrics->analysis_ns : nullptr);
      // The existing translator discovers the exact internal edges and Lite
      // effects. No parallel branch decoder or opcode-field register guesses.
      // IR instructions need labels and usage metadata, but no temporary code.
      discovery.emplace(start_pc);
      discovery->forward_limit = params.end_pc;
      MachineCode discovery_code;
      CachedXRegisterMap no_x;
      CachedVRegisterMap no_v;
      no_x.fill(-1);
      no_v.fill(-1);
      LiteTranslator analyzer(&discovery_code,
                              start_pc,
                              no_x,
                              no_v,
                              params.enable_guest_memory,
                              params.allow_dispatch,
                              &*discovery,
                              nullptr,
                              false,
                              false,
                              false,
                              false,
                              false,
                              forward_links,
                              &params);
      discovery->access_trace = &accesses;
      effects.reserve(integer_ir.size());
      GuestAddr pc = start_pc;
      while (pc < params.end_pc && !analyzer.region_end_reached()) {
        size_t i = (pc - start_pc) / 4;
        analyzer.BeginInstruction(pc);
        size_t begin = accesses.size();
        if (integer_ir[i].op != IntegerIROp::kLite) {
          RecordIntegerIRUsage(*discovery, integer_ir[i], analyzer.block_start_pc());
        } else if (params.use_direct_integer_ir_analysis &&
                   RecordDecodedIntegerUsage(
                       *discovery, ReadInstruction(params, pc), analyzer.block_start_pc())) {
          if (params.metrics) ++params.metrics->decoded_analysis_instructions;
        } else if (!analyzer.Translate(ReadInstruction(params, pc), pc)) {
          return {false, pc};
        }
        effects.push_back({analyzer.block_start_pc(), begin, accesses.size()});
        pc += 4;
      }
      discovery->access_trace = nullptr;
      analyzed_end = pc;
      integer_ir.resize(effects.size());
      ir_entries.resize(effects.size());
      for (auto [source, target] : discovery->backedges) {
        ir_entries[(target - start_pc) / 4] = true;
      }
      if (forward_links) {
        for (auto [source, target] : discovery->forward_edges) {
          if (target < analyzed_end) ir_entries[(target - start_pc) / 4] = true;
        }
      }
    }

    TranslationStageTimer optimize(params.metrics ? &params.metrics->optimize_ns : nullptr);
    // Keep tiny islands available to a combined value plan, without changing
    // their established Lite lowering if the combined plan is rejected.
    if (mixed && deferred && params.enable_value_ir && params.enable_extended_value_ir)
      extended_integer_ir = integer_ir;
    size_t accepted = 0;
    size_t spans = 0;
    size_t folds = 0;
    for (size_t begin = 0; begin < integer_ir.size();) {
      if (integer_ir[begin].op == IntegerIROp::kLite) {
        ++begin;
        continue;
      }
      size_t end = begin + 1;
      while (end < integer_ir.size() && !ir_entries[end] &&
             integer_ir[end].op != IntegerIROp::kLite)
        ++end;
      auto span = std::span(integer_ir).subspan(begin, end - begin);
      // Without deferred writeback retain the measured all-X exclusion.
      // Tiny islands in mixed regions stay on Lite.
      const bool bridged_fp =
          deferred && params.enable_fp_spans && params.enable_fp_bridges &&
          params.enable_recovery_snapshots && span.size() == 1 && span[0].op == IntegerIROp::kFp &&
          arm64::DecodeFpSpan(span[0].original_code).op != arm64::MathFpOp::kNone &&
          ((begin && IsFpVectorMemoryBridge(integer_ir[begin - 1].original_code)) ||
           (end < integer_ir.size() && IsFpVectorMemoryBridge(integer_ir[end].original_code)));
      bool profitable = (!mixed || span.size() >= 2 || bridged_fp) &&
                        std::any_of(span.begin(), span.end(), [deferred](const auto& insn) {
                          return deferred || arm64::IsProfitableIntegerIRInsn(insn);
                        });
      if (profitable) {
        folds += arm64::FoldIntegerIR(span, params.enable_address_folding);
        if (params.enable_value_cse) {
          const unsigned common = arm64::EliminateCommonIntegerExpressions(span);
          if (params.metrics) params.metrics->value_common_expressions += common;
        }
        if (!extended_integer_ir.empty())
          std::copy(span.begin(), span.end(), extended_integer_ir.begin() + begin);
        accepted += span.size();
        ++spans;
      } else {
        for (auto& insn : span) insn.op = IntegerIROp::kLite;
      }
      begin = end;
    }
    if (params.metrics && accepted) {
      ++params.metrics->ir_regions;
      params.metrics->ir_instructions += accepted;
      params.metrics->ir_folds += folds;
      params.metrics->ir_spans += spans;
    }
  }

  auto ir_at = [&](GuestAddr pc) -> const arm64::IntegerIRInsn* {
    size_t index = (pc - start_pc) / 4;
    return index < integer_ir.size() && integer_ir[index].op != IntegerIROp::kLite
               ? &integer_ir[index]
               : nullptr;
  };
  std::vector<bool> fp_spans;
  CachedXRegisterMap cached_x_registers{};
  cached_x_registers.fill(-1);
  CachedVRegisterMap cached_v_registers{};
  cached_v_registers.fill(-1);
  XRegisterUsage usage(start_pc);
  usage.forward_limit = params.end_pc;
  if (params.enable_reg_mapping) {
    TranslationStageTimer analysis(params.metrics ? &params.metrics->analysis_ns : nullptr);
    if (discovery) {
      for (uint32_t reg = 0; reg < discovery->reads.size(); ++reg) {
        if (discovery->reads[reg] >= 2) usage.loop_cache_candidates |= uint32_t{1} << reg;
      }
    }
    if (!integer_ir.empty() && params.use_direct_integer_ir_analysis) {
      // Reconstruct effects in original instruction/read/write order. Folded
      // IR may remove source reads, but never architectural writes. Unchanged
      // Lite effects were recorded by the real lowering above.
      if (discovery) {
        usage.backedges = discovery->backedges;
        usage.forward_edges = discovery->forward_edges;
      }
      for (size_t i = 0; i < integer_ir.size(); ++i) {
        usage.instruction_pc = integer_ir[i].pc;
        GuestAddr block = mixed ? effects[i].block_start_pc : start_pc;
        if (integer_ir[i].op != IntegerIROp::kLite) {
          RecordIntegerIRUsage(usage, integer_ir[i], block);
          if (params.metrics) ++params.metrics->direct_analysis_instructions;
        } else {
          CHECK(mixed);
          for (size_t j = effects[i].begin; j < effects[i].end; ++j) {
            uint8_t access = accesses[j];
            if (access & 32)
              usage.RecordWrite(access & 31);
            else
              usage.RecordRead(access, block);
          }
        }
      }
    } else {
      // Reference path and ordinary Lite compilation retain exact analysis
      // through the translator. This also validates the direct IR analysis.
      MachineCode analysis_code;
      CachedXRegisterMap no_x;
      CachedVRegisterMap no_v;
      no_x.fill(-1);
      no_v.fill(-1);
      LiteTranslator analyzer(&analysis_code,
                              start_pc,
                              no_x,
                              no_v,
                              params.enable_guest_memory,
                              params.allow_dispatch,
                              &usage,
                              nullptr,
                              false,
                              false,
                              false,
                              false,
                              false,
                              forward_links,
                              &params);
      GuestAddr pc = start_pc;
      while (pc < params.end_pc && !analyzer.region_end_reached()) {
        analyzer.BeginInstruction(pc);
        const auto* ir = ir_at(pc);
        if (!ir && params.use_direct_integer_ir_analysis &&
            RecordDecodedIntegerUsage(
                usage, ReadInstruction(params, pc), analyzer.block_start_pc())) {
          if (params.metrics) ++params.metrics->decoded_analysis_instructions;
        } else if (!(ir ? analyzer.TranslateIntegerIR(*ir)
                        : analyzer.Translate(ReadInstruction(params, pc), pc))) {
          return {false, pc};
        }
        pc += 4;
      }
      analyzed_end = pc;
    }
    std::erase_if(usage.forward_edges,
                  [&](const auto& edge) { return edge.second >= analyzed_end; });
    usage.HoistLoopInitialLoads();
    cached_x_registers = SelectCachedXRegisters(usage);
    if (!integer_ir.empty() && deferred && params.enable_fp_spans) {
      fp_spans.resize((analyzed_end - start_pc) / 4);
      // One linear scan shares environments through audited non-FP nodes.
      // A join, different precision, helper or other effect terminates a run.
      size_t first = integer_ir.size(), last = 0;
      unsigned width = 0, count = 0;
      auto finish = [&] {
        if (count >= 2) std::fill(fp_spans.begin() + first, fp_spans.begin() + last + 1, true);
        first = integer_ir.size();
        count = width = 0;
      };
      for (size_t i = 0; i < fp_spans.size(); ++i) {
        if (ir_entries[i]) finish();
        const auto& node = integer_ir[i];
        const auto fp = node.op == arm64::IntegerIROp::kFp ? arm64::DecodeFpSpan(node.original_code)
                                                           : arm64::MathFpInsn{};
        if (fp.op != arm64::MathFpOp::kNone) {
          if (count && width != fp.width) finish();
          if (!count) first = i;
          width = fp.width;
          last = i;
          ++count;
        } else if (!params.enable_fp_bridges ||
                   !(arm64::IsValueIRInstruction(node) ||
                     (node.op == arm64::IntegerIROp::kMemory && params.enable_recovery_snapshots) ||
                     (params.enable_recovery_snapshots &&
                      IsFpVectorMemoryBridge(node.original_code)))) {
          finish();
        }
      }
      finish();
    }
    // Cache newly admitted destinations only where their writes actually
    // defer; leave unrelated and cold region mappings unchanged.
    cached_v_registers = SelectCachedVRegisters(params, start_pc, analyzed_end, fp_spans);
  }
  TranslationStageTimer emit(params.metrics ? &params.metrics->emit_ns : nullptr);
  LiteTranslator translator(machine_code,
                            start_pc,
                            cached_x_registers,
                            cached_v_registers,
                            params.enable_guest_memory,
                            params.allow_dispatch,
                            nullptr,
                            params.enable_reg_mapping ? &usage : nullptr,
                            params.enable_lbt,
                            params.enable_lbt_conditions,
                            params.enable_lbt_flag_spans,
                            params.enable_branchless_select,
                            params.enable_address_folding,
                            forward_links,
                            &params);
  translator.EnableCompactDispatch(params.enable_compact_dispatch);
  translator.EnableReturnCache(params.enable_return_cache);
  if (params.enable_self_profiling) {
    translator.EmitSelfProfiling(params);
  }
  GuestAddr pc = start_pc;
  GuestAddr split_entry_pc = 0;
  const auto& extended_ir = extended_integer_ir.empty() ? integer_ir : extended_integer_ir;
  while (pc < params.end_pc && !translator.region_end_reached()) {
    uint32_t insn = ReadInstruction(params, pc);
    const auto* ir = ir_at(pc);
    const bool entry = !ir_entries.empty() && ir_entries[(pc - start_pc) / 4];
    const bool fp_span = (pc - start_pc) / 4 < fp_spans.size() && fp_spans[(pc - start_pc) / 4];
    translator.PrepareIRInstruction(ir,
                                    insn,
                                    entry,
                                    deferred,
                                    params.enable_recovery_snapshots,
                                    fp_span,
                                    params.enable_fp_guard_reuse,
                                    params.metrics);
    translator.BeginInstruction(pc);
    if (entry) {
      // Internal entries cannot reuse temporaries from the linear predecessor.
      translator.ResetIntegerIRTemporary();
    }
    const size_t ir_index = (pc - start_pc) / 4;
    if (ir_index < extended_ir.size() && params.enable_value_ir &&
        params.enable_extended_value_ir && deferred && params.enable_recovery_snapshots &&
        arm64::IsExtendedValueIRInstruction(extended_ir[ir_index]) &&
        (entry || ir_index == 0 || pc == split_entry_pc ||
         !arm64::IsExtendedValueIRInstruction(extended_ir[ir_index - 1]))) {
      size_t end = ir_index;
      while (end < extended_ir.size() && arm64::IsExtendedValueIRInstruction(extended_ir[end])) {
        const auto& node = extended_ir[end++];
        const auto kind = arm64::DecodeValueControl(node);
        if ((kind == arm64::ValueControl::kConditional || kind == arm64::ValueControl::kJump) &&
            arm64::ValueBranchTarget(node) <= node.pc)
          break;
      }
      bool pressure = false;
      auto try_span = [&](size_t finish) {
        pressure = false;
        // Allocated inputs must dominate every entry. An edge entering the
        // middle from outside this group would bypass that initialization.
        auto external_entry = [&](const auto& edge) {
          return edge.second > pc && edge.second < start_pc + finish * 4 &&
                 (edge.first < pc || edge.first >= start_pc + finish * 4);
        };
        if (std::any_of(usage.forward_edges.begin(), usage.forward_edges.end(), external_entry) ||
            std::any_of(usage.backedges.begin(), usage.backedges.end(), external_entry)) {
          if (params.diagnostics)
            params.diagnostics->Attempt(
                pc, finish - ir_index, true, OptimizationRejection::kExternalEntry);
          return false;
        }
        return translator.TryTranslateExtendedValues(
            std::span(extended_ir).subspan(ir_index, finish - ir_index),
            params.enable_fp_spans,
            params.enable_fp_bridges,
            params.enable_loop_joins,
            params.enable_fast_value_analysis,
            params.enable_value_cse,
            params.enable_unified_fp_values,
            params.enable_fp_value_preservation,
            params.enable_value_edge_moves,
            params.enable_fp_guard_reuse,
            &pressure);
      };
      bool translated = try_span(end);
      const bool full_pressure = pressure;
      if (!translated) {
        // Unsupported control shapes retain independent linear memory/FP
        // allocation on the entry path where it is profitable.
        size_t linear = ir_index;
        while (linear < end && (linear == ir_index || !ir_entries[linear]) &&
               arm64::DecodeValueControl(extended_ir[linear]) == arm64::ValueControl::kNone)
          ++linear;
        if (linear < end && try_span(linear)) {
          end = linear;
          translated = true;
        }
      }
      if (!translated && full_pressure && params.enable_value_splitting) {
        // A bounded prefix retry splits lifetimes at an architectural
        // publication point. Existing cache/homes retain the live-out values;
        // no new stack frame or signal ABI is introduced.
        size_t finish = end;
        while (finish - ir_index >= 8) {
          finish = ir_index + (finish - ir_index) / 2;
          if (try_span(finish)) {
            end = finish;
            translated = true;
            if (params.metrics) ++params.metrics->value_split_spans;
            break;
          }
        }
      }
      if (translated) {
        pc = start_pc + end * 4;
        split_entry_pc = pc;
        continue;
      }
    }
    if (ir && params.enable_value_ir && deferred && arm64::IsValueIRInstruction(*ir) &&
        (entry || ir_index == 0 || pc == split_entry_pc ||
         !arm64::IsValueIRInstruction(integer_ir[ir_index - 1]))) {
      const size_t begin = (pc - start_pc) / 4;
      size_t end = begin + 1;
      while (end < integer_ir.size() && !ir_entries[end] &&
             arm64::IsValueIRInstruction(integer_ir[end]))
        ++end;
      bool pressure = false;
      bool translated = translator.TryTranslateValueIR(
          std::span(integer_ir).subspan(begin, end - begin), &pressure);
      if (!translated && pressure && params.enable_value_splitting) {
        size_t finish = end;
        while (finish - begin >= 8) {
          finish = begin + (finish - begin) / 2;
          if (translator.TryTranslateValueIR(
                  std::span(integer_ir).subspan(begin, finish - begin))) {
            end = finish;
            translated = true;
            if (params.metrics) ++params.metrics->value_split_spans;
            break;
          }
        }
      }
      if (translated) {
        pc = start_pc + end * 4;
        split_entry_pc = pc;
        continue;
      }
    }
    if (!(ir ? translator.TranslateIntegerIR(*ir) : translator.Translate(insn, pc))) {
      return {false, pc};
    }
    pc += sizeof(insn);
  }
  translator.FlushDeferredWrites();
  if (!translator.region_end_reached()) {
    translator.Exit(pc);
  }
  translator.Finalize();
  return {true, pc};
}

}  // namespace berberis
