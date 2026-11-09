// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_DECODER_ARM64_MATH_FP_H_
#define BERBERIS_DECODER_ARM64_MATH_FP_H_
#include <cstdint>
namespace berberis::arm64 {
enum class MathFpOp {
  kNone,
  kAbs,
  kNeg,
  kEq,
  kGt,
  kGe,
  kLt,
  kLe,
  kAbsDiff,
  kMul,
  kNegMul,
  kAdd,
  kSub,
  kFma,
  kFms,
  kRecps,
  kRsqrts,
  kRsqrte,
  kRecpe,
  kSqrt,
  kMax,
  kMin,
  kMaxNum,
  kMinNum,
  kRound,
  kToInt,
  kFromInt
};
struct MathFpInsn {
  MathFpOp op = MathFpOp::kNone;
  unsigned width = 32, lanes = 1, rd = 0, rn = 0, rm = 0, element = 0;
  // ARM rounding codes: nearest-even, +inf, -inf, zero, ties-away, FPCR.
  unsigned rounding = 0, int_width = 32, fractional = 0;
  bool absolute = false;
  bool zero = false, indexed = false, pair = false, general = false, uns = false, exact = false;
};
inline MathFpInsn DecodeMathFp(uint32_t code) {
  MathFpInsn x;
  x.rd = code & 31;
  x.rn = (code >> 5) & 31;
  x.rm = (code >> 16) & 31;
  x.width = (code & (1u << 22)) ? 64 : 32;
  const bool scalar = code & (1u << 28), q = code & (1u << 30);
  x.lanes = scalar ? 1 : (q ? 128 : 64) / x.width;
  const bool simd = !scalar || q;
  const uint32_t three = simd ? code & 0xafa0fc00u : 0, two = simd ? code & 0xafbffc00u : 0;
  if ((code & 0xff20fc00u) == 0x1e208800u && ((code >> 22) & 3) < 2)
    x.op = MathFpOp::kNegMul;
  else if ((code & 0xffbffc00u) == 0x1e20c000u)
    x.op = MathFpOp::kAbs;
  else if ((code & 0xffbffc00u) == 0x1e214000u)
    x.op = MathFpOp::kNeg;
  else if (two == 0x0ea0f800u)
    x.op = MathFpOp::kAbs;
  else if (two == 0x2ea0f800u)
    x.op = MathFpOp::kNeg;
  else if (three == 0x0e20e400u)
    x.op = MathFpOp::kEq;
  else if (three == 0x2ea0e400u)
    x.op = MathFpOp::kGt;
  else if (three == 0x2ea0ec00u || three == 0x2e20ec00u) {
    x.op = three == 0x2ea0ec00u ? MathFpOp::kGt : MathFpOp::kGe;
    x.absolute = true;
  } else if (three == 0x2e20e400u)
    x.op = MathFpOp::kGe;
  else if (two == 0x0ea0d800u) {
    x.op = MathFpOp::kEq;
    x.zero = true;
  } else if (two == 0x0ea0c800u) {
    x.op = MathFpOp::kGt;
    x.zero = true;
  } else if (two == 0x2ea0c800u) {
    x.op = MathFpOp::kGe;
    x.zero = true;
  } else if (two == 0x0ea0e800u) {
    x.op = MathFpOp::kLt;
    x.zero = true;
  } else if (two == 0x2ea0d800u) {
    x.op = MathFpOp::kLe;
    x.zero = true;
  } else if (three == 0x2ea0d400u)
    x.op = MathFpOp::kAbsDiff;
  else if (three == 0x0e20fc00u)
    x.op = MathFpOp::kRecps;
  else if (three == 0x0ea0fc00u)
    x.op = MathFpOp::kRsqrts;
  else if (two == 0x0ea1d800u)
    x.op = MathFpOp::kRecpe;
  else if (two == 0x2ea1d800u)
    x.op = MathFpOp::kRsqrte;
  else if (two == 0x2ea1f800u)
    x.op = MathFpOp::kSqrt;
  else if (simd && ((code & 0xaf80f400u) == 0x0f801000u || (code & 0xaf80f400u) == 0x0f805000u ||
                    (code & 0xaf80f400u) == 0x0f809000u)) {
    if ((code & 0xaf80f400u) == 0x0f801000u)
      x.op = MathFpOp::kFma;
    else if ((code & 0xaf80f400u) == 0x0f805000u)
      x.op = MathFpOp::kFms;
    else
      x.op = MathFpOp::kMul;
    x.indexed = true;
    x.element = x.width == 64 ? (code >> 11) & 1 : (((code >> 11) & 1) << 1) | ((code >> 21) & 1);
    if (x.width == 64 && (code & (1u << 21))) x.op = MathFpOp::kNone;
  } else if ((code & 0xbfa0fc00u) == 0x0e20cc00u)
    x.op = MathFpOp::kFma;
  else if ((code & 0xbfa0fc00u) == 0x0ea0cc00u)
    x.op = MathFpOp::kFms;
  else if ((code & 0xbfa0fc00u) == 0x2e20d400u) {
    x.op = MathFpOp::kAdd;
    x.pair = true;
  } else if ((code & 0xffbffc00u) == 0x7e30d800u) {
    x.op = MathFpOp::kAdd;
    x.pair = true;
  } else if ((code & 0x9fa0fc00u) == 0x0e20f400u) {
    x.op = MathFpOp::kMax;
    x.pair = code & (1u << 29);
  } else if ((code & 0x9fa0fc00u) == 0x0ea0f400u) {
    x.op = MathFpOp::kMin;
    x.pair = code & (1u << 29);
  } else if ((code & 0x9fa0fc00u) == 0x0e20c400u) {
    x.op = MathFpOp::kMaxNum;
    x.pair = code & (1u << 29);
  } else if ((code & 0x9fa0fc00u) == 0x0ea0c400u) {
    x.op = MathFpOp::kMinNum;
    x.pair = code & (1u << 29);
  } else if (two == 0x0e21d800u || two == 0x2e21d800u) {
    x.op = MathFpOp::kFromInt;
    x.uns = code & (1u << 29);
  } else if (simd && (code & 0x8f80fc00u) == 0x0f00e400u && ((code >> 19) & 12)) {
    // SIMD fixed-point SCVTF/UCVTF, S/D only. immh selects lane width.
    x.width = (code & (1u << 22)) ? 64 : 32;
    x.lanes = scalar ? 1 : (q ? 128 : 64) / x.width;
    x.fractional = 2 * x.width - ((code >> 16) & 127);
    x.op = MathFpOp::kFromInt;
    x.uns = code & (1u << 29);
  } else {
    constexpr uint32_t round_scalar[] = {
        0x1e244000u, 0x1e24c000u, 0x1e254000u, 0x1e25c000u, 0x1e264000u, 0x1e27c000u, 0x1e274000u};
    constexpr uint32_t round_vector[] = {
        0x0e218800u, 0x0ea18800u, 0x0e219800u, 0x0ea19800u, 0x2e218800u, 0x2ea19800u, 0x2e219800u};
    for (unsigned i = 0; i < 7; ++i)
      if ((code & 0xffbffc00u) == round_scalar[i] ||
          (!scalar && (code & 0xbfbffc00u) == round_vector[i])) {
        x.op = MathFpOp::kRound;
        x.rounding = i < 5 ? i : 5;
        x.exact = i == 6;
        break;
      }
    if (x.op == MathFpOp::kNone) {
      constexpr uint32_t convert_scalar[] = {
          0x1e200000u, 0x1e280000u, 0x1e300000u, 0x1e380000u, 0x1e240000u};
      constexpr uint32_t convert_vector[] = {
          0x0e21a800u, 0x0ea1a800u, 0x0e21b800u, 0x0ea1b800u, 0x0e21c800u};
      for (unsigned i = 0; i < 5; ++i) {
        if ((code & 0x7fbeFC00u) == convert_scalar[i]) {
          x.op = MathFpOp::kToInt;
          x.general = true;
          x.lanes = 1;
          x.rounding = i;
          x.int_width = code >> 31 ? 64 : 32;
          x.uns = code & (1u << 16);
          break;
        }
        if (simd && (code & 0x8fbffc00u) == convert_vector[i]) {
          x.op = MathFpOp::kToInt;
          x.rounding = i;
          x.int_width = x.width;
          x.uns = code & (1u << 29);
          break;
        }
      }
    }
  }
  // Every vector D form requires Q=1. FP16/reserved encodings are excluded
  // by the exact patterns above; scalar integer conversion has independent sf.
  if (!scalar && x.width == 64 && !q) x.op = MathFpOp::kNone;
  return x;
}
}  // namespace berberis::arm64
#endif
