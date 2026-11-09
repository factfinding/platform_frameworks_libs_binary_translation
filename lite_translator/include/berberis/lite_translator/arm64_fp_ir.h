// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_FP_IR_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_FP_IR_H_

#include <cstdint>
#include <optional>

#include "berberis/decoder/arm64/math_fp.h"

namespace berberis::arm64 {

enum class FpIROp : uint8_t {
  kArithmetic,
  kFused,
  kCompare,
  kConvert,
  kRound,
  kEstimate,
  kMinMax,
  kSign,
  kSelect
};

// Effectful FP nodes retain their original encoding for the audited emitter.
// No reassociation, contraction, numerical folding or dead-FP elimination.
// Register 31 is a real vector register, but a discarded/zero GPR operand.
struct FpIRInsn {
  FpIROp op = FpIROp::kArithmetic;
  uint8_t dst = 0, src = 0, src2 = 0, src3 = 0;
  uint8_t input_bits = 32, output_bits = 32, lanes = 1;
  bool reads_gpr = false, writes_gpr = false;
  bool writes_vector = true;
  bool reads_fpcr = true, writes_fpsr = true;
  bool reads_nzcv = false, writes_nzcv = false;
  bool merges_destination = false;
};

// Full-width, nontrapping vector operations audited for the FP span emitter.
// A zero op means that the ordinary per-instruction boundary remains required.
inline MathFpInsn DecodeFpSpan(uint32_t code) {
  auto x = DecodeMathFp(code);
  if (x.general || x.pair || x.width * x.lanes != 128) return {};
  // The S comparison/minmax emitter uses integer order keys and has little
  // environment overhead to remove. Sharing state made its measured fast
  // path slower. D forms benefit from reusable wide input guards.
  if (x.width == 32 &&
      (x.op == MathFpOp::kEq || x.op == MathFpOp::kGt || x.op == MathFpOp::kGe ||
       x.op == MathFpOp::kLt || x.op == MathFpOp::kLe || x.op == MathFpOp::kMin ||
       x.op == MathFpOp::kMax || x.op == MathFpOp::kMinNum || x.op == MathFpOp::kMaxNum))
    return {};
  switch (x.op) {
    case MathFpOp::kAbs:
    case MathFpOp::kNeg:
    case MathFpOp::kMul:
    case MathFpOp::kFma:
    case MathFpOp::kFms:
    case MathFpOp::kAbsDiff:
    case MathFpOp::kSqrt:
    case MathFpOp::kEq:
    case MathFpOp::kGt:
    case MathFpOp::kGe:
    case MathFpOp::kLt:
    case MathFpOp::kLe:
    case MathFpOp::kMin:
    case MathFpOp::kMax:
    case MathFpOp::kMinNum:
    case MathFpOp::kMaxNum:
      return x;
    default:
      return {};
  }
}

inline std::optional<FpIRInsn> DecodeFpIR(uint32_t code) {
  FpIRInsn ir;
  ir.dst = code & 31;
  ir.src = (code >> 5) & 31;
  ir.src2 = (code >> 16) & 31;
  ir.src3 = (code >> 10) & 31;
  ir.input_bits = ir.output_bits = code & (1u << 22) ? 64 : 32;
  if (auto x = DecodeMathFp(code); x.op != MathFpOp::kNone) {
    ir.input_bits = ir.output_bits = x.width;
    ir.lanes = x.lanes;
    switch (x.op) {
      case MathFpOp::kAbs:
      case MathFpOp::kNeg:
        ir.op = FpIROp::kSign;
        ir.reads_fpcr = ir.writes_fpsr = false;
        break;
      case MathFpOp::kEq:
      case MathFpOp::kGt:
      case MathFpOp::kGe:
      case MathFpOp::kLt:
      case MathFpOp::kLe:
        ir.op = FpIROp::kCompare;  // Vector mask, not NZCV.
        break;
      case MathFpOp::kFma:
      case MathFpOp::kFms:
        ir.op = FpIROp::kFused;
        ir.src3 = ir.dst;
        break;
      case MathFpOp::kMax:
      case MathFpOp::kMin:
      case MathFpOp::kMaxNum:
      case MathFpOp::kMinNum:
        ir.op = FpIROp::kMinMax;
        break;
      case MathFpOp::kRound:
        ir.op = FpIROp::kRound;
        break;
      case MathFpOp::kToInt:
      case MathFpOp::kFromInt:
        ir.op = FpIROp::kConvert;
        ir.writes_gpr = x.general;
        ir.writes_vector = !x.general;
        if (x.op == MathFpOp::kToInt) ir.output_bits = x.int_width;
        break;
      case MathFpOp::kRecpe:
      case MathFpOp::kRsqrte:
      case MathFpOp::kRecps:
      case MathFpOp::kRsqrts:
        ir.op = FpIROp::kEstimate;
        break;
      default:
        break;
    }
    return ir;
  }
  // Scalar S/D binary arithmetic and fused forms. Unsupported types and
  // reserved operation fields must never acquire an effects description.
  if ((code & 0xff200c00u) == 0x1e200800u) {
    if (((code >> 22) & 3) > 1 || ((code >> 12) & 15) > 7) return std::nullopt;
    if (((code >> 12) & 15) >= 4) ir.op = FpIROp::kMinMax;
    return ir;
  }
  if ((code & 0xff000000u) == 0x1f000000u) {
    if (((code >> 22) & 3) > 1) return std::nullopt;
    ir.op = FpIROp::kFused;
    return ir;
  }
  if ((code & 0xff200c00u) == 0x1e200c00u) {
    if (((code >> 22) & 3) > 1) return std::nullopt;
    ir.op = FpIROp::kSelect;
    ir.reads_nzcv = true;
    ir.reads_fpcr = ir.writes_fpsr = false;
    return ir;
  }
  const bool conditional = (code & 0xffa00c00u) == 0x1e200400u;
  if (conditional || (code & 0xffa0fc07u) == 0x1e202000u) {
    if (!conditional && (code & 8) && ir.src2 != 0) return std::nullopt;
    ir.op = FpIROp::kCompare;
    ir.reads_nzcv = conditional;
    ir.writes_nzcv = true;
    ir.writes_vector = false;
    return ir;
  }
  if ((code & 0xffbffc00u) == 0x1e21c000u || (code & 0xfffffc00u) == 0x1e624000u ||
      (code & 0xfffffc00u) == 0x1e22c000u) {
    if ((code & 0xffbffc00u) != 0x1e21c000u) {
      ir.op = FpIROp::kConvert;
      ir.output_bits = 96 - ir.input_bits;
    }
    return ir;
  }
  if ((code & 0x7fbefc00u) == 0x1e220000u || (code & 0x7fbe0000u) == 0x1e020000u) {
    if ((code & 0x00200000u) == 0 && !(code & (1u << 31)) && 64 - ((code >> 10) & 63) > 32)
      return std::nullopt;
    ir.op = FpIROp::kConvert;
    ir.reads_gpr = true;
    ir.input_bits = code >> 31 ? 64 : 32;
    return ir;
  }
  if ((code & 0x7fbe0000u) == 0x1e180000u) {
    if (!(code & (1u << 31)) && 64 - ((code >> 10) & 63) > 32) return std::nullopt;
    ir.op = FpIROp::kConvert;
    ir.writes_gpr = true;
    ir.writes_vector = false;
    ir.output_bits = code >> 31 ? 64 : 32;
    return ir;
  }
  // Ordinary vector FP arithmetic, 2S/4S/2D. No FP16 or Q=0 D form.
  if ((code & 0xbfa0fc00u) == 0x0e20d400u || (code & 0xbfa0fc00u) == 0x0ea0d400u ||
      (code & 0xbfa0fc00u) == 0x2e20dc00u || (code & 0xbfa0fc00u) == 0x2e20fc00u) {
    if (ir.input_bits == 64 && !(code & (1u << 30))) return std::nullopt;
    ir.lanes = (code & (1u << 30) ? 128 : 64) / ir.input_bits;
    return ir;
  }
  return std::nullopt;
}

}  // namespace berberis::arm64
#endif
