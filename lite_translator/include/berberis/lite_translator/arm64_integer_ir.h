// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_INTEGER_IR_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_INTEGER_IR_H_

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

#include "berberis/decoder/arm64/integer_immediates.h"
#include "berberis/decoder/arm64/integer_registers.h"
#include "berberis/decoder/arm64/memory_accesses.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/lite_translator/arm64_fp_ir.h"
#include "berberis/lite_translator/arm64_simd_ir.h"

namespace berberis::arm64 {

// kLite uses the existing lowering. The extended value allocator recognizes a
// bounded subset of its control effects; all other Lite instructions are barriers.
enum class IntegerIROp : uint8_t {
  kLite,
  kConstant,
  kInsert16,
  kAddImmediate,
  kRegister,
  kShiftImmediate,
  kMultiply,
  kBitfield,
  kMemory,
  kSimd,
  kFp
};

// Each node describes one original guest instruction. FP effects stay ordered;
// architectural writes may coalesce only under the emitter recovery contract.
struct IntegerIRInsn {
  GuestAddr pc;
  IntegerIROp op;
  uint64_t immediate;
  uint8_t dst;
  uint8_t src;
  uint8_t shift;
  bool is_64bit;
  bool dst_is_sp;
  // Unfolded register/shift nodes reuse the audited original Lite lowering.
  uint32_t original_code = 0;
  uint8_t src2 = 31;
  uint8_t shift_type = 0;
  uint8_t opcode = 0;
  bool logical = false;
  bool invert = false;
  MemoryAccess memory{};
  SimdIRInsn simd{};
  FpIRInsn fp{};
  uint8_t src3 = 31;
};

inline bool HasSecondIntegerValue(const IntegerIRInsn& x) {
  return x.op == IntegerIROp::kRegister || x.op == IntegerIROp::kMultiply ||
         (x.op == IntegerIROp::kBitfield && x.opcode == 1);
}

inline bool HasThirdIntegerValue(const IntegerIRInsn& x) {
  return x.op == IntegerIROp::kMultiply;
}

inline std::optional<IntegerIRInsn> DecodeIntegerIR(uint32_t code,
                                                    GuestAddr pc,
                                                    bool memory_ir = false,
                                                    bool simd_ir = false,
                                                    bool fp_ir = false,
                                                    bool expanded_values = true) {
  if (simd_ir) {
    if (auto simd = DecodeSimdIR(code); simd && (expanded_values || simd->op <= SimdIROp::kSub)) {
      return IntegerIRInsn{
          .pc = pc, .op = IntegerIROp::kSimd, .original_code = code, .simd = *simd};
    }
  }
  if (fp_ir) {
    if (auto fp = DecodeFpIR(code)) {
      return IntegerIRInsn{.pc = pc, .op = IntegerIROp::kFp, .original_code = code, .fp = *fp};
    }
  }
  if (memory_ir) {
    if (auto mem = DecodeMemoryAccess(code)) {
      return IntegerIRInsn{
          .pc = pc, .op = IntegerIROp::kMemory, .original_code = code, .memory = *mem};
    }
  }
  if (expanded_values && (code & 0x7fe00000u) == 0x1b000000u) {
    return IntegerIRInsn{.pc = pc,
                         .op = IntegerIROp::kMultiply,
                         .dst = static_cast<uint8_t>(code & 31),
                         .src = static_cast<uint8_t>((code >> 5) & 31),
                         .is_64bit = (code >> 31) != 0,
                         .original_code = code,
                         .src2 = static_cast<uint8_t>((code >> 16) & 31),
                         .opcode = static_cast<uint8_t>((code >> 15) & 1),
                         .src3 = static_cast<uint8_t>((code >> 10) & 31)};
  }
  if (!IsIntegerDataProcessingCandidate(code)) return std::nullopt;
  if (auto move = DecodeMoveWide(code)) {
    uint64_t value = uint64_t{move->imm} << move->shift;
    if (move->opcode == 0) value = ~value;
    value &= move->is_64bit ? UINT64_MAX : UINT32_MAX;
    return IntegerIRInsn{pc,
                         move->opcode == 3 ? IntegerIROp::kInsert16 : IntegerIROp::kConstant,
                         value,
                         move->dst,
                         move->dst,
                         move->shift,
                         move->is_64bit,
                         false};
  }
  if (auto add = DecodeAddSubImmediate(code); add && !add->set_flags) {
    // Unsigned arithmetic deliberately models architectural wraparound.
    uint64_t delta = add->is_sub ? uint64_t{0} - add->imm : add->imm;
    return IntegerIRInsn{
        pc, IntegerIROp::kAddImmediate, delta, add->dst, add->src, 0, add->is_64bit, true};
  }
  for (bool logical : {false, true}) {
    auto reg = DecodeShiftedRegister(code, logical);
    if (!reg || reg->set_flags) continue;
    return IntegerIRInsn{pc,
                         IntegerIROp::kRegister,
                         0,
                         reg->dst,
                         reg->src1,
                         reg->shift_amount,
                         reg->is_64bit,
                         false,
                         code,
                         reg->src2,
                         reg->shift_type,
                         reg->opcode,
                         logical,
                         reg->invert};
  }
  if (auto bitfield = DecodeBitfield(code)) {
    const unsigned width = bitfield->is_64bit ? 64 : 32;
    unsigned shift_type, amount;
    if (bitfield->opcode != 1 && bitfield->imms == width - 1) {
      shift_type = bitfield->opcode == 0 ? 2 : 1;  // ASR / LSR, including zero.
      amount = bitfield->immr;
    } else if (bitfield->opcode == 2 && bitfield->immr == bitfield->imms + 1) {
      shift_type = 0;  // LSL alias of UBFM, not arbitrary UBFIZ.
      amount = width - bitfield->immr;
    } else {
      if (!expanded_values) return std::nullopt;
      return IntegerIRInsn{.pc = pc,
                           .op = IntegerIROp::kBitfield,
                           .immediate = bitfield->imms,
                           .dst = bitfield->dst,
                           .src = bitfield->src,
                           .shift = bitfield->immr,
                           .is_64bit = bitfield->is_64bit,
                           .original_code = code,
                           .src2 = bitfield->opcode == 1 ? bitfield->dst : uint8_t{31},
                           .opcode = bitfield->opcode};
    }
    return IntegerIRInsn{pc,
                         IntegerIROp::kShiftImmediate,
                         0,
                         bitfield->dst,
                         bitfield->src,
                         static_cast<uint8_t>(amount),
                         bitfield->is_64bit,
                         false,
                         code,
                         31,
                         static_cast<uint8_t>(shift_type)};
  }
  return std::nullopt;
}

// ARM shifts normalized to width, with unsigned arithmetic and no shift by 64.
inline uint64_t IntegerIRShift(uint64_t value, unsigned kind, unsigned amount, bool wide) {
  const unsigned width = wide ? 64 : 32;
  const uint64_t mask = wide ? UINT64_MAX : UINT32_MAX;
  value &= mask;
  if (!amount) return value;
  switch (kind) {
    case 0:
      return (value << amount) & mask;
    case 1:
      return value >> amount;
    case 2: {
      const uint64_t sign_fill = value & (uint64_t{1} << (width - 1)) ? mask ^ (mask >> amount) : 0;
      return (value >> amount) | sign_fill;
    }
    default:
      return ((value >> amount) | (value << (width - amount))) & mask;
  }
}

inline bool IsRegisterIntegerIROp(IntegerIROp op) {
  return op == IntegerIROp::kRegister || op == IntegerIROp::kShiftImmediate;
}

inline bool IsProfitableIntegerIRInsn(const IntegerIRInsn& insn) {
  return insn.op == IntegerIROp::kFp || insn.op == IntegerIROp::kSimd ||
         insn.op == IntegerIROp::kMemory || !insn.is_64bit || insn.op == IntegerIROp::kInsert16 ||
         IsRegisterIntegerIROp(insn.op);
}

// The caller splits at every Lite instruction and internal branch target. Facts
// are local to this single-entry span, including when it lives inside a loop.
inline size_t FoldIntegerIR(std::span<IntegerIRInsn> region, bool address_folding = true) {
  std::array<std::optional<uint64_t>, 32> known{};  // Slot 31 represents SP.
  std::array<bool, 32> pure_known{};
  SimdIRFacts vectors{};
  size_t folds = 0;
  for (auto& insn : region) {
    std::optional<uint64_t> value;
    const uint64_t mask = insn.is_64bit ? UINT64_MAX : UINT32_MAX;
    if (insn.op == IntegerIROp::kLite) {
      vectors.fill(std::nullopt);
      known.fill(std::nullopt);
      pure_known.fill(false);
      continue;
    } else if (insn.op == IntegerIROp::kFp) {
      // Preserve unrelated facts, never evaluate FP with the compiler's FP
      // environment. Even an overwritten result may have observable flags.
      if (insn.fp.writes_gpr && insn.fp.dst != 31) {
        known[insn.fp.dst].reset();
        pure_known[insn.fp.dst] = false;
      }
      if (insn.fp.writes_vector) vectors[insn.fp.dst].reset();
      continue;
    } else if (insn.op == IntegerIROp::kSimd) {
      folds += FoldSimdIR(insn.simd, vectors);
      continue;
    } else if (insn.op == IntegerIROp::kMemory) {
      auto& mem = insn.memory;
      if (mem.opc == 0) {
        mem.store_value = mem.reg == 31 ? std::optional<uint64_t>{0} : known[mem.reg];
        if (mem.store_value) {
          // Only materialize values that need one host instruction. A cached
          // source is cheaper than rebuilding a large constant for a store.
          const unsigned bits = 8u << mem.size;
          if (bits < 64) {
            const uint64_t sign = uint64_t{1} << (bits - 1);
            *mem.store_value = ((*mem.store_value & ((sign << 1) - 1)) ^ sign) - sign;
          }
          if (*mem.store_value > 4095 && *mem.store_value < UINT64_MAX - 2047)
            mem.store_value.reset();
        }
      }
      if (address_folding) {
        if (mem.register_offset) {
          auto index = mem.index == 31 ? std::optional<uint64_t>{0} : known[mem.index];
          if (index) {
            mem.offset = MemoryIndexOffset(mem, *index);
            mem.register_offset = false;
            ++folds;
          }
        }
        if (!mem.register_offset && known[mem.base]) {
          mem.address = *known[mem.base] + mem.offset;
          mem.absolute = true;
          ++folds;
        }
      }
      // No load forwarding or memory-value speculation. Loads kill only their
      // destination; stores preserve integer facts, even when addresses alias.
      if (mem.opc && mem.reg != 31) known[mem.reg].reset();
      pure_known.fill(false);
      continue;
    } else if (insn.op == IntegerIROp::kMultiply || insn.op == IntegerIROp::kBitfield) {
      // Keep these inexpensive live operations rather than materializing a
      // possibly large folded constant. Their destination invalidates facts.
      if (insn.dst != 31) {
        known[insn.dst].reset();
        pure_known[insn.dst] = false;
      }
      continue;
    } else if (insn.op == IntegerIROp::kConstant) {
      value = insn.immediate;
    } else if (insn.op == IntegerIROp::kInsert16) {
      auto old = insn.src == 31 ? std::optional<uint64_t>{0} : known[insn.src];
      if (old) value = (*old & ~(uint64_t{0xffff} << insn.shift)) | insn.immediate;
    } else if (insn.op == IntegerIROp::kAddImmediate) {
      if (known[insn.src]) value = *known[insn.src] + insn.immediate;
    } else {
      auto lhs = insn.src == 31 ? std::optional<uint64_t>{0} : known[insn.src];
      if (insn.op == IntegerIROp::kShiftImmediate) {
        if (lhs) value = IntegerIRShift(*lhs, insn.shift_type, insn.shift, insn.is_64bit);
      } else {
        auto rhs = insn.src2 == 31 ? std::optional<uint64_t>{0} : known[insn.src2];
        if (rhs) {
          *rhs = IntegerIRShift(*rhs, insn.shift_type, insn.shift, insn.is_64bit);
          if (insn.invert) *rhs = ~*rhs & mask;
        }
        if (lhs && rhs) {
          if (!insn.logical)
            value = insn.opcode ? *lhs - *rhs : *lhs + *rhs;
          else if (insn.opcode == 0)
            value = *lhs & *rhs;
          else if (insn.opcode == 1)
            value = *lhs | *rhs;
          else
            value = *lhs ^ *rhs;
        } else if (insn.src == insn.src2 && insn.shift == 0) {
          // Identities independent of the live input; ZR still never aliases SP.
          if (!insn.logical && insn.opcode == 1) value = 0;
          if (insn.logical && insn.opcode == 2) value = insn.invert ? mask : 0;
          if (insn.logical && insn.invert && insn.opcode == 0) value = 0;
          if (insn.logical && insn.invert && insn.opcode == 1) value = mask;
        } else if (insn.logical && insn.opcode == 0 &&
                   ((lhs && (*lhs & mask) == 0) || (rhs && *rhs == 0))) {
          value = 0;
        } else if (insn.logical && insn.opcode == 1 &&
                   ((lhs && (*lhs & mask) == mask) || (rhs && *rhs == mask))) {
          value = mask;
        }
      }
    }
    // On LA664, replacing cheap immediate arithmetic using facts carried
    // across a store regressed dense stores despite reducing instruction
    // count. Keep that arithmetic; retain its known value for addresses and
    // store operands. The existing pure-span folding policy is unchanged.
    const bool fold = insn.op != IntegerIROp::kAddImmediate || pure_known[insn.src];
    if (value) {
      *value &= mask;
      if (fold) {
        if (insn.op != IntegerIROp::kConstant) ++folds;
        insn.op = IntegerIROp::kConstant;
        insn.immediate = *value;
      }
    }
    if (insn.dst != 31 || insn.dst_is_sp) {
      known[insn.dst] = value;
      pure_known[insn.dst] = value.has_value() && fold;
    }
  }
  return folds;
}

}  // namespace berberis::arm64
#endif
