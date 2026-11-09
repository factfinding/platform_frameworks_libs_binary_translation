// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_SIMD_IR_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_SIMD_IR_H_

#include <array>
#include <cstdint>
#include <optional>

namespace berberis::arm64 {

// Pure, non-saturating integer SIMD only. These nodes neither read nor write
// GPRs, NZCV, FPCR or FPSR. Q=0 always defines the entire destination (high=0).
enum class SimdIROp : uint8_t {
  kConstant,
  kCopy,
  kAnd,
  kOrr,
  kEor,
  kBic,
  kOrn,
  kNot,
  kAdd,
  kSub,
  kMultiply,
  kShift,
  kCompare,
  kPermute,
  kExt
};

inline unsigned SimdIRSourceCount(SimdIROp op) {
  if (op == SimdIROp::kConstant) return 0;
  if (op == SimdIROp::kCopy || op == SimdIROp::kNot || op == SimdIROp::kShift) return 1;
  return 2;
}

struct SimdIRValue {
  uint64_t low;
  uint64_t high;
  bool operator==(const SimdIRValue&) const = default;
};

struct SimdIRInsn {
  SimdIROp op;
  uint8_t dst;
  uint8_t src;
  uint8_t src2;
  uint8_t size;
  bool q;
  SimdIRValue value{};
};

inline std::optional<SimdIRInsn> DecodeSimdIR(uint32_t code) {
  SimdIRInsn insn{.op = SimdIROp::kConstant,
                  .dst = static_cast<uint8_t>(code & 31),
                  .src = static_cast<uint8_t>((code >> 5) & 31),
                  .src2 = static_cast<uint8_t>((code >> 16) & 31),
                  .size = static_cast<uint8_t>((code >> 22) & 3),
                  .q = (code & (1u << 30)) != 0};
  switch (code & 0xbfe0fc00u) {
    case 0x0e201c00:
      insn.op = SimdIROp::kAnd;
      return insn;
    case 0x0ea01c00:
      insn.op = SimdIROp::kOrr;
      return insn;
    case 0x2e201c00:
      insn.op = SimdIROp::kEor;
      return insn;
    case 0x0e601c00:
      insn.op = SimdIROp::kBic;
      return insn;
    case 0x0ee01c00:
      insn.op = SimdIROp::kOrn;
      return insn;
  }
  if ((code & 0xbffffc00u) == 0x2e205800u) {
    insn.op = SimdIROp::kNot;
    return insn;
  }
  const uint32_t arithmetic = code & 0xbf20fc00u;
  if (arithmetic == 0x0e208400u || arithmetic == 0x2e208400u) {
    if (insn.size == 3 && !insn.q) return std::nullopt;
    insn.op = arithmetic == 0x0e208400u ? SimdIROp::kAdd : SimdIROp::kSub;
    return insn;
  }
  if (arithmetic == 0x0e209c00u && insn.size < 3) {
    insn.op = SimdIROp::kMultiply;
    return insn;
  }
  const uint32_t shift = code & 0xbf80fc00u;
  const unsigned immh = (code >> 19) & 15;
  // immh==0 is the overlapping modified-immediate space, not a shift.
  if (immh && (shift == 0x0f005400u || shift == 0x2f000400u || shift == 0x0f000400u)) {
    if ((immh & 8) && !insn.q) return std::nullopt;
    insn.op = SimdIROp::kShift;
    return insn;
  }
  if ((arithmetic == 0x2e208c00u || arithmetic == 0x2e203c00u) && (insn.q || insn.size != 3)) {
    insn.op = SimdIROp::kCompare;
    return insn;
  }
  if ((code & 0xbf208c00u) == 0x0e000800u && ((code >> 12) & 3) && (insn.q || insn.size != 3)) {
    insn.op = SimdIROp::kPermute;
    return insn;
  }
  if ((code & 0xbfe08400u) == 0x2e000000u && (insn.q || ((code >> 11) & 15) < 8)) {
    insn.op = SimdIROp::kExt;
    return insn;
  }
  if ((code & 0x9ff80c00u) != 0x0f000400u) return std::nullopt;
  const unsigned cmode = (code >> 12) & 15;
  const bool invert = code & (1u << 29);
  // Keep read-modify-write ORR/BIC-immediate and FP immediates on Lite.
  if (cmode == 15 || (cmode < 12 && (cmode & 1))) return std::nullopt;
  const uint64_t imm = (((code >> 16) & 7) << 5) | ((code >> 5) & 31);
  uint64_t value;
  if (cmode < 8) {
    value = imm << (8 * (cmode >> 1));
    value |= value << 32;
  } else if (cmode < 12) {
    value = (imm << (8 * ((cmode >> 1) & 1))) * UINT64_C(0x0001000100010001);
  } else if (cmode < 14) {
    const unsigned shift = cmode == 12 ? 8 : 16;
    value = (imm << shift) | ((uint64_t{1} << shift) - 1);
    value |= value << 32;
  } else if (!invert) {
    value = imm * UINT64_C(0x0101010101010101);
  } else {
    value = 0;
    for (unsigned i = 0; i < 8; ++i)
      if (imm & (1u << i)) value |= UINT64_C(255) << (8 * i);
  }
  if (invert && cmode < 14) value = ~value;
  insn.value = {value, insn.q ? value : 0};
  return insn;
}

using SimdIRFacts = std::array<std::optional<SimdIRValue>, 32>;

// Unsigned per-lane arithmetic, including wraparound, without signed overflow
// or a shift by 64. No host FP operation is used even for NaN-looking bits.
inline uint64_t SimdIRArithmetic(uint64_t a, uint64_t b, unsigned size, bool sub) {
  const unsigned bits = 8u << size;
  if (bits == 64) return sub ? a - b : a + b;
  const uint64_t mask = (uint64_t{1} << bits) - 1;
  uint64_t result = 0;
  for (unsigned shift = 0; shift < 64; shift += bits) {
    const uint64_t x = (a >> shift) & mask, y = (b >> shift) & mask;
    result |= ((sub ? x - y : x + y) & mask) << shift;
  }
  return result;
}

inline bool FoldSimdIR(SimdIRInsn& insn, SimdIRFacts& known) {
  if (insn.op > SimdIROp::kSub) {
    // Ordered LSX lowering and value liveness handle these audited families;
    // their opcode-specific immediates are not part of this constant folder.
    known[insn.dst].reset();
    return false;
  }
  const auto old_op = insn.op;
  auto lhs = known[insn.src], rhs = known[insn.src2];
  auto normalize = [&](SimdIRValue v) {
    if (!insn.q) v.high = 0;
    return v;
  };
  if (lhs) *lhs = normalize(*lhs);
  if (rhs) *rhs = normalize(*rhs);
  const SimdIRValue zero{0, 0}, ones{UINT64_MAX, insn.q ? UINT64_MAX : 0};
  std::optional<SimdIRValue> value;
  auto copy = [&](uint8_t source) {
    insn.op = SimdIROp::kCopy;
    insn.src = source;
    value = known[source];
  };
  if (insn.op == SimdIROp::kConstant) {
    value = insn.value;
  } else if (insn.op == SimdIROp::kNot && lhs) {
    value = SimdIRValue{~lhs->low, ~lhs->high};
  } else if (lhs && rhs && insn.op != SimdIROp::kNot) {
    auto calculate = [&](uint64_t a, uint64_t b) -> uint64_t {
      switch (insn.op) {
        case SimdIROp::kAnd:
          return a & b;
        case SimdIROp::kOrr:
          return a | b;
        case SimdIROp::kEor:
          return a ^ b;
        case SimdIROp::kBic:
          return a & ~b;
        case SimdIROp::kOrn:
          return a | ~b;
        case SimdIROp::kAdd:
          return SimdIRArithmetic(a, b, insn.size, false);
        case SimdIROp::kSub:
          return SimdIRArithmetic(a, b, insn.size, true);
        default:
          return 0;  // Constants and copies are not decoded here.
      }
    };
    value = SimdIRValue{calculate(lhs->low, rhs->low), calculate(lhs->high, rhs->high)};
  } else if (insn.src == insn.src2 && insn.op != SimdIROp::kNot) {
    if (insn.op == SimdIROp::kEor || insn.op == SimdIROp::kBic || insn.op == SimdIROp::kSub)
      value = zero;
    if (insn.op == SimdIROp::kOrn) value = ones;
    if (insn.op == SimdIROp::kAnd || insn.op == SimdIROp::kOrr) copy(insn.src);
  } else if (insn.op == SimdIROp::kAnd) {
    if (lhs == zero || rhs == zero)
      value = zero;
    else if (lhs == ones)
      copy(insn.src2);
    else if (rhs == ones)
      copy(insn.src);
  } else if (insn.op == SimdIROp::kOrr) {
    if (lhs == ones || rhs == ones)
      value = ones;
    else if (lhs == zero)
      copy(insn.src2);
    else if (rhs == zero)
      copy(insn.src);
  } else if (insn.op == SimdIROp::kEor || insn.op == SimdIROp::kAdd) {
    if (lhs == zero)
      copy(insn.src2);
    else if (rhs == zero)
      copy(insn.src);
  } else if (insn.op == SimdIROp::kSub) {
    if (rhs == zero) copy(insn.src);
  } else if (insn.op == SimdIROp::kBic) {
    if (lhs == zero || rhs == ones)
      value = zero;
    else if (rhs == zero)
      copy(insn.src);
  } else if (insn.op == SimdIROp::kOrn) {
    if (lhs == ones || rhs == zero)
      value = ones;
    else if (rhs == ones)
      copy(insn.src);
  }
  if (value) {
    *value = normalize(*value);
    // Keep expensive, nonuniform constants as facts without replacing a cheap
    // live LSX operation with multiple scalar materializations.
    const bool repeated_word = static_cast<uint32_t>(value->low) == (value->low >> 32);
    if (old_op == SimdIROp::kConstant ||
        (repeated_word && (value->high == value->low || value->high == 0))) {
      insn.op = SimdIROp::kConstant;
      insn.value = *value;
    }
  }
  known[insn.dst] = value;
  return insn.op != old_op;
}

}  // namespace berberis::arm64
#endif
