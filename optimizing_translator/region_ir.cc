// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/region_ir.h"
#include "berberis/optimizing_translator/vector_crypto.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <map>
#include <set>

#include "berberis/decoder/arm64/integer_immediates.h"
#include "berberis/decoder/arm64/integer_registers.h"
#include "berberis/decoder/arm64/math_fp.h"
#include "berberis/decoder/arm64/memory_accesses.h"

namespace berberis::opt {
namespace {
enum class Kind {
  kMove,
  kImmediate,
  kRegister,
  kLogicalImmediate,
  kLogicalRegister,
  kMultiply,
  kMultiplyLong,
  kMultiplyHigh,
  kDivide,
  kUnary,
  kPcAddress,
  kBitfield,
  kExtract,
  kVariableShift,
  kMemory,
  kMteMemory,
  kAtomic,
  kExclusiveLoad,
  kExclusiveStore,
  kClearExclusive,
  kThreadPointer,
  kPairMemory,
  kStructureMemory,
  kLiteral,
  kVectorCopy,
  kVectorAlu,
  kVectorImmediate,
  kVectorTable,
  kCryptoSha,
  kCrc32,
  kRuntime,
  kFloat,
  kFpSelect,
  kNop,
  kBarrier,
  kNzcv,
  kFpRead,
  kFpWrite,
  kBranch,
  kBranchRegister,
  kCompareBranch,
  kConditionalBranch,
  kTestBranch,
  kCarry,
  kExtended,
  kConditionalSelect,
  kConditionalCompare
};
struct Decoded {
  Kind kind;
  uint64_t immediate = 0, target = 0;
  unsigned rd = 0, rn = 0, rm = 0, width = 64, shift = 0, bytes = 0;
  unsigned opcode = 0, shift_type = 0, ra = 31, imms = 0, extend = 3;
  bool subtract = false, insert = false, store = false, nonzero = false;
  bool invert = false, indexed = false, signed_load = false, vector = false;
  bool set_flags = false, writeback = false, postindex = false, link = false, is_return = false;
  unsigned condition = 0;
  VectorOperation vector_op = VectorOperation::kNone;
  FpDescriptor fp{};
};
struct VectorPattern {
  uint32_t key;
  VectorOperation operation;
  uint8_t width, bits, shift;
};
#include "sha_decode.inc"
#include "vector_aes_decode.inc"
#include "vector_decode.inc"
#include "vector_dot_decode.inc"
#include "vector_indexed_decode.inc"
#include "vector_poly_decode.inc"
#include "vector_satmul_decode.inc"
std::optional<Decoded> DecodeVector(uint32_t code) {
  auto find = [&](const auto& patterns, uint32_t mask) -> std::optional<Decoded> {
    const uint32_t key = code & mask;
    const auto* p = std::lower_bound(
        std::begin(patterns), std::end(patterns), key, [](const auto& p, uint32_t k) {
          return p.key < k;
        });
    if (p == std::end(patterns) || p->key != key) return std::nullopt;
    return Decoded{.kind = Kind::kVectorAlu,
                   .immediate = p->bits,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = p->width,
                   .shift = p->shift,
                   .vector = true,
                   .vector_op = p->operation};
  };
  if (auto d = find(kVectorUnaryPatterns, 0xfffffc00u)) return d;
  if (auto d = find(kVectorAesPatterns, 0xfffffc00u)) return d;
  if (auto d = find(kVectorBinaryPatterns, 0xffe0fc00u)) return d;
  if (auto d = find(kVectorSatMulBinaryPatterns, 0xffe0fc00u)) return d;
  if (auto d = find(kVectorDotBinaryPatterns, 0xffe0fc00u)) return d;
  if (auto d = find(kVectorPolyPatterns, 0xffe0fc00u)) return d;
  if (auto d = find(kVectorDotIndexedPatterns, 0xffe0fc00u)) {
    d->indexed = true;
    d->imms = d->shift;
    d->shift = 0;
    return d;
  }
  if (auto d = find(kVectorSatMulIndexed16Patterns, 0xfff0fc00u)) {
    d->rm = (code >> 16) & 15;
    d->indexed = true;
    d->imms = d->shift;
    d->shift = 0;
    return d;
  }
  if (auto d = find(kVectorSatMulIndexed32Patterns, 0xffe0fc00u)) {
    d->indexed = true;
    d->imms = d->shift;
    d->shift = 0;
    return d;
  }
  if (auto d = find(kVectorIndexed16Patterns, 0xfff0fc00u)) {
    d->rm = (code >> 16) & 15;
    d->indexed = true;
    d->imms = d->shift;
    d->shift = 0;
    return d;
  }
  if (auto d = find(kVectorIndexed32Patterns, 0xffe0fc00u)) {
    d->indexed = true;
    d->imms = d->shift;
    d->shift = 0;
    return d;
  }
  return std::nullopt;
}
std::optional<Decoded> DecodeSha(uint32_t code) {
  auto find = [&](const auto& patterns, uint32_t mask) -> std::optional<Decoded> {
    const uint32_t key = code & mask;
    const auto* p = std::lower_bound(
        std::begin(patterns), std::end(patterns), key, [](const auto& p, uint32_t k) {
          return p.key < k;
        });
    if (p == std::end(patterns) || p->key != key) return std::nullopt;
    return Decoded{.kind = Kind::kCryptoSha,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = 128,
                   .opcode = p->operation,
                   .vector = true};
  };
  if (auto d = find(kShaUnaryPatterns, 0xfffffc00u)) return d;
  return find(kShaBinaryPatterns, 0xffe0fc00u);
}
FpOperation FloatOperation(arm64::MathFpOp op) {
  switch (op) {
    case arm64::MathFpOp::kAbs:
      return FpOperation::kAbs;
    case arm64::MathFpOp::kNeg:
      return FpOperation::kNeg;
    case arm64::MathFpOp::kEq:
      return FpOperation::kEq;
    case arm64::MathFpOp::kGt:
      return FpOperation::kGt;
    case arm64::MathFpOp::kGe:
      return FpOperation::kGe;
    case arm64::MathFpOp::kLt:
      return FpOperation::kLt;
    case arm64::MathFpOp::kLe:
      return FpOperation::kLe;
    case arm64::MathFpOp::kAbsDiff:
      return FpOperation::kAbsDiff;
    case arm64::MathFpOp::kMul:
      return FpOperation::kMul;
    case arm64::MathFpOp::kNegMul:
      return FpOperation::kNegMul;
    case arm64::MathFpOp::kAdd:
      return FpOperation::kAdd;
    case arm64::MathFpOp::kSub:
      return FpOperation::kSub;
    case arm64::MathFpOp::kFma:
      return FpOperation::kFma;
    case arm64::MathFpOp::kFms:
      return FpOperation::kFms;
    case arm64::MathFpOp::kSqrt:
      return FpOperation::kSqrt;
    case arm64::MathFpOp::kMax:
      return FpOperation::kMax;
    case arm64::MathFpOp::kMin:
      return FpOperation::kMin;
    case arm64::MathFpOp::kMaxNum:
      return FpOperation::kMaxNum;
    case arm64::MathFpOp::kMinNum:
      return FpOperation::kMinNum;
    case arm64::MathFpOp::kRecps:
      return FpOperation::kRecps;
    case arm64::MathFpOp::kRsqrts:
      return FpOperation::kRsqrts;
    case arm64::MathFpOp::kRsqrte:
      return FpOperation::kRsqrte;
    case arm64::MathFpOp::kRecpe:
      return FpOperation::kRecpe;
    case arm64::MathFpOp::kRound:
      return FpOperation::kRound;
    case arm64::MathFpOp::kToInt:
      return FpOperation::kToInt;
    case arm64::MathFpOp::kFromInt:
      return FpOperation::kFromInt;
    default:
      return FpOperation::kNone;
  }
}
std::optional<Decoded> Decode(uint32_t code, uint64_t pc) {
  if (auto d = DecodeVector(code)) return d;
  if (auto d = DecodeSha(code)) return d;
  if ((code & 0xffe0001fu) == 0xd4000001u)
    return Decoded{.kind = Kind::kRuntime, .opcode = unsigned(RuntimeOperation::kSyscall)};
  if ((code & 0xffffffe0u) == 0xd53be020u || (code & 0xffffffe0u) == 0xd53be040u)
    return Decoded{.kind = Kind::kRuntime,
                   .rd = code & 31,
                   .opcode = unsigned(RuntimeOperation::kReadCounter)};
  if ((code & 0xffffffe0u) == 0xd50b7520u) {
    if ((code & 31) == 31) return Decoded{.kind = Kind::kNop};
    return Decoded{.kind = Kind::kRuntime,
                   .rn = code & 31,
                   .opcode = unsigned(RuntimeOperation::kInvalidateInstructionLine)};
  }
  // CRC always writes a W result; only the message width depends on sf.
  if ((code & 0x7fe0e000u) == 0x1ac04000u) {
    const unsigned bytes = 1u << ((code >> 10) & 3);
    if (bool(code >> 31) != (bytes == 8)) return std::nullopt;
    return Decoded{.kind = Kind::kCrc32,
                   .immediate = (code >> 12) & 1,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = 32,
                   .bytes = bytes};
  }
  // SHLL is the fixed full-element shift, unlike the SSHLL/USHLL immediate
  // encodings. Its shift is performed after zero extension to twice the width.
  if ((code & 0xbf3ffc00u) == 0x2e213800u) {
    const unsigned size = (code >> 22) & 3;
    if (size == 3) return std::nullopt;
    return Decoded{
        .kind = Kind::kVectorAlu,
        .immediate = 8u << size,
        .rd = code & 31,
        .rn = (code >> 5) & 31,
        .width = 128,
        .shift = 8u << size,
        .vector = true,
        .vector_op = (code & (1u << 30)) ? VectorOperation::kUshll2 : VectorOperation::kUshll};
  }
  // These identity constants are the existing runtime's guest CPU contract,
  // not properties of the LoongArch host.
  switch (code & 0xffffffe0u) {
    case 0xd53b00e0u:
      return Decoded{.kind = Kind::kMove, .immediate = 0x10, .rd = code & 31};
    case 0xd53b0020u:
      return Decoded{.kind = Kind::kMove, .immediate = 0x8444c004, .rd = code & 31};
    case 0xd5380000u:
      return Decoded{.kind = Kind::kMove, .immediate = 0x410fd034, .rd = code & 31};
    case 0xd53be000u:
      return Decoded{.kind = Kind::kMove, .immediate = 19200000, .rd = code & 31};
    case 0xd50b7b20u:
    case 0xd50b7e20u:
      return Decoded{.kind = Kind::kBarrier, .immediate = 15, .opcode = 1};
    default:
      break;
  }

  if ((code & 0xbfe08c00u) == 0x0e000000u)
    return Decoded{.kind = Kind::kVectorTable,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code & (1u << 30) ? 128u : 64u,
                   .bytes = ((code >> 13) & 3) + 1,
                   .opcode = (code >> 12) & 1,
                   .vector = true};
  if ((code & 0xffffffe0u) == 0xd53b4400u || (code & 0xffffffe0u) == 0xd53b4420u)
    return Decoded{.kind = Kind::kFpRead, .rd = code & 31, .opcode = (code >> 5) & 1};
  if ((code & 0xffffffe0u) == 0xd51b4400u || (code & 0xffffffe0u) == 0xd51b4420u)
    return Decoded{.kind = Kind::kFpWrite, .rd = code & 31, .opcode = (code >> 5) & 1};
  // A64 fused scalar family: FPNeg applies to operands before FPMulAdd,
  // including their NaN sign/payload. Ra is an independent vector source.
  if ((code & 0xff000000u) == 0x1f000000u && ((code >> 22) & 3) < 2) {
    const bool negate_addend = code & (1u << 21);
    const bool negate_multiplicand = negate_addend != bool(code & (1u << 15));
    FpDescriptor descriptor;
    descriptor.operation = negate_multiplicand ? FpOperation::kFms : FpOperation::kFma;
    descriptor.negate_addend = negate_addend;
    return Decoded{.kind = Kind::kFloat,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = (code & (1u << 22)) ? 64u : 32u,
                   .ra = (code >> 10) & 31,
                   .vector = true,
                   .fp = descriptor};
  }
  if (((code & 0xff20fc00u) == 0x1e201800u && ((code >> 22) & 3) < 2) ||
      ((code & 0xbfa0fc00u) == 0x2e20fc00u && (!(code & (1u << 22)) || (code & (1u << 30))))) {
    const unsigned width = code & (1u << 22) ? 64 : 32;
    const unsigned lanes = code & (1u << 28) ? 1 : (code & (1u << 30) ? 128 : 64) / width;
    return Decoded{.kind = Kind::kFloat,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = width,
                   .ra = code & 31,
                   .vector = true,
                   .fp = {FpOperation::kDiv, uint8_t(lanes)}};
  }
  const bool fp_compare = (code & 0xffa0fc07u) == 0x1e202000u;
  const bool fp_cond_compare = (code & 0xffa00c00u) == 0x1e200400u;
  if ((fp_compare || fp_cond_compare) && ((code >> 22) & 3) < 2) {
    const bool zero = fp_compare && (code & 8);
    if (zero && ((code >> 16) & 31)) return std::nullopt;
    FpDescriptor f;
    f.operation = FpOperation::kCompareFlags;
    f.general = true;
    f.zero = zero;
    f.exact = code & 16;
    f.conditional = fp_cond_compare;
    f.fallback_nzcv = fp_cond_compare ? (code & 15) : 0;
    return Decoded{.kind = Kind::kFloat,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code & (1u << 22) ? 64u : 32u,
                   .set_flags = true,
                   .condition = (code >> 12) & 15,
                   .fp = f};
  }
  if ((code & 0xff200c00u) == 0x1e200c00u && ((code >> 22) & 3) < 2)
    return Decoded{.kind = Kind::kFpSelect,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code & (1u << 22) ? 64u : 32u,
                   .vector = true,
                   .condition = (code >> 12) & 15};
  constexpr uint32_t scalar_convert[]{
      0x1e22c000, 0x1e624000, 0x1e23c000, 0x1e63c000, 0x1ee24000, 0x1ee2c000};
  constexpr unsigned input_precision[]{32, 64, 32, 64, 16, 16};
  constexpr unsigned output_precision[]{64, 32, 16, 16, 32, 64};
  for (unsigned i = 0; i < std::size(scalar_convert); ++i)
    if ((code & 0xfffffc00u) == scalar_convert[i]) {
      FpDescriptor f;
      f.operation = FpOperation::kConvert;
      f.output_width = output_precision[i];
      return Decoded{.kind = Kind::kFloat,
                     .rd = code & 31,
                     .rn = (code >> 5) & 31,
                     .width = input_precision[i],
                     .ra = code & 31,
                     .vector = true,
                     .fp = f};
    }
  constexpr uint32_t vector_convert[]{0x0e616800, 0x0e617800, 0x0e216800, 0x0e217800};
  constexpr unsigned vector_input[]{64, 32, 32, 16}, vector_output[]{32, 64, 16, 32};
  for (unsigned i = 0; i < std::size(vector_convert); ++i)
    if ((code & 0xbffffc00u) == vector_convert[i]) {
      FpDescriptor f;
      f.operation = FpOperation::kConvert;
      f.output_width = vector_output[i];
      f.lanes = i < 2 ? 2 : 4;
      f.high = code & (1u << 30);
      return Decoded{.kind = Kind::kFloat,
                     .rd = code & 31,
                     .rn = (code >> 5) & 31,
                     .width = vector_input[i],
                     .ra = code & 31,
                     .vector = true,
                     .fp = f};
    }
  // FP bit transfers have no numerical conversion or FP status effects.
  const uint32_t move = code & 0xfffffc00u;
  if (move == 0x1e204000u || move == 0x1e604000u || move == 0x1ee04000u || move == 0x1e270000u ||
      move == 0x9e670000u || move == 0x1e260000u || move == 0x9e660000u || move == 0x9eaf0000u ||
      move == 0x9eae0000u) {
    const bool high = move == 0x9eaf0000u || move == 0x9eae0000u;
    const bool to_general = move == 0x1e260000u || move == 0x9e660000u || move == 0x9eae0000u;
    const bool from_general = move == 0x1e270000u || move == 0x9e670000u || move == 0x9eaf0000u;
    const unsigned bits = move == 0x1ee04000u ? 16 : (code & (1u << 22)) || high ? 64 : 32;
    return Decoded{.kind = Kind::kVectorCopy,
                   .immediate = bits,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = high ? 128u : 64u,
                   .shift = high ? 1u : 0u,
                   .opcode = to_general     ? 4u
                             : from_general ? (high ? 2u : 7u)
                                            : 6u,
                   .vector = !to_general};
  }
  const bool scalar_immediate = (code & 0xff201fe0u) == 0x1e201000u && ((code >> 22) & 3) != 2;
  const bool vector_immediate =
      (code & 0xbff8fc00u) == 0x0f00f400u || (code & 0xfff8fc00u) == 0x6f00f400u;
  if (scalar_immediate || vector_immediate) {
    const unsigned bits = scalar_immediate    ? (((code >> 22) & 3) == 3 ? 16
                                                 : code & (1u << 22)     ? 64
                                                                         : 32)
                          : code & (1u << 29) ? 64
                                              : 32;
    const unsigned imm8 =
        scalar_immediate ? (code >> 13) & 255 : (((code >> 16) & 7) << 5) | ((code >> 5) & 31);
    const unsigned frac = bits == 16 ? 10 : bits == 32 ? 23 : 52, exponent_bits = bits - frac - 1;
    const uint64_t b = (imm8 >> 6) & 1;
    const uint64_t exponent = ((1 - b) << (exponent_bits - 1)) |
                              ((b ? (uint64_t{1} << (exponent_bits - 3)) - 1 : 0) << 2) |
                              ((imm8 >> 4) & 3);
    const uint64_t value = (uint64_t{imm8 >> 7} << (bits - 1)) | (exponent << frac) |
                           (uint64_t{imm8 & 15} << (frac - 4));
    return Decoded{.kind = Kind::kVectorImmediate,
                   .immediate = value,
                   .rd = code & 31,
                   .width = scalar_immediate || !(code & (1u << 30)) ? 64u : 128u,
                   .bytes = scalar_immediate ? 64u : bits,
                   .vector = true};
  }
  if ((code & 0x9ff80c00u) == 0x0f000400u && ((code >> 12) & 15) < 15) {
    const unsigned cmode = (code >> 12) & 15;
    const bool invert = code & (1u << 29);
    const uint64_t imm = (((code >> 16) & 7) << 5) | ((code >> 5) & 31);
    uint64_t value = 0;
    if (cmode < 12) {
      const unsigned bits = cmode < 8 ? 32 : 16,
                     shift = 8 * (cmode < 8 ? cmode / 2 : (cmode / 2) & 1);
      for (unsigned bit = 0; bit < 64; bit += bits) value |= imm << (bit + shift);
      if (invert) value = ~value;
    } else if (cmode < 14) {
      const unsigned shift = cmode == 12 ? 8 : 16;
      value = (imm << shift) | ((uint64_t{1} << shift) - 1);
      value |= value << 32;
      if (invert) value = ~value;
    } else if (!invert)
      value = imm * 0x0101010101010101ULL;
    else
      for (unsigned byte = 0; byte < 8; ++byte)
        if (imm & (1u << byte)) value |= uint64_t{255} << (byte * 8);
    return Decoded{.kind = Kind::kVectorImmediate,
                   .immediate = value,
                   .rd = code & 31,
                   .width = code & (1u << 30) ? 128u : 64u,
                   .bytes = 64,
                   .opcode = cmode < 12 && (cmode & 1) ? (invert ? 2u : 1u) : 0u,
                   .vector = true};
  }
  const uint32_t reduce = code & 0xfffffc00u, pair = code & 0xffbffc00u;
  if (reduce == 0x6e30f800u || reduce == 0x6eb0f800u || reduce == 0x6e30c800u ||
      reduce == 0x6eb0c800u || pair == 0x7e30f800u || pair == 0x7eb0f800u || pair == 0x7e30c800u ||
      pair == 0x7eb0c800u) {
    FpDescriptor f;
    f.operation = code & (1u << 23)
                      ? (code & (1u << 12) ? FpOperation::kMin : FpOperation::kMinNum)
                      : (code & (1u << 12) ? FpOperation::kMax : FpOperation::kMaxNum);
    f.reduction = !(code & (1u << 28));
    f.pair = !f.reduction;
    return Decoded{.kind = Kind::kFloat,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = code & (1u << 22) ? 64u : 32u,
                   .vector = true,
                   .fp = f};
  }
  const bool from_general = (code & 0x7fbefc00u) == 0x1e220000u;
  const bool fixed_from_general = (code & 0x7fbe0000u) == 0x1e020000u;
  if ((from_general || fixed_from_general) && ((code >> 22) & 3) < 2) {
    const unsigned integer_width = code >> 31 ? 64 : 32;
    const unsigned fractional = fixed_from_general ? 64 - ((code >> 10) & 63) : 0;
    if (fractional > integer_width) return std::nullopt;
    FpDescriptor descriptor;
    descriptor.operation = FpOperation::kFromInt;
    descriptor.uns = code & (1u << 16);
    descriptor.int_width = integer_width;
    descriptor.fractional = fractional;
    descriptor.from_general = true;
    return Decoded{.kind = Kind::kFloat,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = code & (1u << 22) ? 64u : 32u,
                   .vector = true,
                   .fp = descriptor};
  }
  const bool fixed_to_general = (code & 0x7fbe0000u) == 0x1e180000u;
  const bool fixed_to_vector = (code & 0x8f80fc00u) == 0x0f00fc00u && ((code >> 19) & 12);
  if (fixed_to_general || fixed_to_vector) {
    const unsigned width = code & (1u << 22) ? 64 : 32;
    const bool scalar = code & (1u << 28), q = code & (1u << 30);
    if (fixed_to_general ? ((code >> 22) & 3) >= 2 : ((scalar || width == 64) && !q))
      return std::nullopt;
    FpDescriptor f;
    f.operation = FpOperation::kToInt;
    f.general = fixed_to_general;
    f.int_width = fixed_to_general ? (code >> 31 ? 64 : 32) : width;
    f.fractional = fixed_to_general ? 64 - ((code >> 10) & 63) : 2 * width - ((code >> 16) & 127);
    if (f.fractional > f.int_width) return std::nullopt;
    f.rounding = 3;
    f.uns = code & (1u << (fixed_to_general ? 16 : 29));
    f.lanes = fixed_to_general || scalar ? 1 : (q ? 128 : 64) / width;
    return Decoded{.kind = Kind::kFloat,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = width,
                   .vector = !fixed_to_general,
                   .fp = f};
  }
  auto fp = arm64::DecodeMathFp(code);
  // Ordinary SIMD binary arithmetic has a separate legacy decode path.
  if ((code & 0xbfa0fc00u) == 0x2e20dc00u) fp.op = arm64::MathFpOp::kMul;
  if ((code & 0xbfa0fc00u) == 0x0e20d400u) fp.op = arm64::MathFpOp::kAdd;
  if ((code & 0xbfa0fc00u) == 0x0ea0d400u) fp.op = arm64::MathFpOp::kSub;
  // Remaining scalar S/D binary operations. Division is decoded above; FP16 is excluded.
  if ((code & 0xff200c00u) == 0x1e200800u && ((code >> 22) & 3) < 2) {
    constexpr arm64::MathFpOp binary[] = {arm64::MathFpOp::kMul,
                                          arm64::MathFpOp::kNone,
                                          arm64::MathFpOp::kAdd,
                                          arm64::MathFpOp::kSub,
                                          arm64::MathFpOp::kMax,
                                          arm64::MathFpOp::kMin,
                                          arm64::MathFpOp::kMaxNum,
                                          arm64::MathFpOp::kMinNum,
                                          arm64::MathFpOp::kNegMul};
    const unsigned op = (code >> 12) & 15;
    fp.op = op < std::size(binary) ? binary[op] : arm64::MathFpOp::kNone;
  }
  if ((code & 0xffbffc00u) == 0x1e21c000u) fp.op = arm64::MathFpOp::kSqrt;
  const auto operation = FloatOperation(fp.op);
  if (operation != FpOperation::kNone &&
      ((code & (1u << 28)) || fp.width != 64 || (code & (1u << 30))))
    return Decoded{.kind = Kind::kFloat,
                   .rd = fp.rd,
                   .rn = fp.rn,
                   .rm = fp.rm,
                   .width = fp.width,
                   .ra = fp.rd,
                   .vector = !fp.general,
                   .fp = {operation,
                          uint8_t(fp.lanes),
                          uint8_t(fp.element),
                          fp.absolute,
                          fp.zero,
                          fp.indexed,
                          fp.pair,
                          fp.general,
                          fp.uns,
                          fp.exact,
                          uint8_t(fp.rounding),
                          uint8_t(fp.int_width),
                          uint8_t(fp.fractional)}};

  if (auto x = arm64::DecodeMoveWide(code)) {
    uint64_t imm = uint64_t{x->imm} << x->shift;
    if (!x->opcode) imm = ~imm;
    return Decoded{.kind = Kind::kMove,
                   .immediate = imm,
                   .rd = x->dst,
                   .width = x->is_64bit ? 64u : 32u,
                   .shift = x->shift,
                   .insert = x->opcode == 3};
  }
  if (auto x = arm64::DecodeAddSubImmediate(code))
    return Decoded{.kind = Kind::kImmediate,
                   .immediate = x->imm,
                   .rd = x->dst,
                   .rn = x->src,
                   .width = x->is_64bit ? 64u : 32u,
                   .subtract = x->is_sub,
                   .set_flags = x->set_flags};
  if (auto x = arm64::DecodeShiftedRegister(code, false)) {
    // Decoder also accepts logical operations; restrict to arithmetic here.
    if ((code & 0x1f000000u) == 0x0b000000u)
      return Decoded{.kind = Kind::kRegister,
                     .rd = x->dst,
                     .rn = x->src1,
                     .rm = x->src2,
                     .width = (code >> 31) ? 64u : 32u,
                     .shift = x->shift_amount,
                     .shift_type = x->shift_type,
                     .subtract = bool(code & (1u << 30)),
                     .set_flags = x->set_flags};
  }
  if (auto x = arm64::DecodeShiftedRegister(code, true))
    return Decoded{.kind = Kind::kLogicalRegister,
                   .rd = x->dst,
                   .rn = x->src1,
                   .rm = x->src2,
                   .width = x->is_64bit ? 64u : 32u,
                   .shift = x->shift_amount,
                   .opcode = x->opcode,
                   .shift_type = x->shift_type,
                   .invert = x->invert,
                   .set_flags = x->set_flags};
  if ((code & 0x1f800000u) == 0x12000000u) {
    const unsigned width = code >> 31 ? 64 : 32, n = (code >> 22) & 1;
    const unsigned imms = (code >> 10) & 63, immr = (code >> 16) & 63;
    if (width == 32 && n) return std::nullopt;
    const unsigned pattern = (n << 6) | ((~imms) & 63);
    unsigned len = 0;
    for (unsigned v = pattern; v > 1; v >>= 1) ++len;
    if (len < 1) return std::nullopt;
    const unsigned bits = 1u << len, ones = imms & (bits - 1), rotation = immr & (bits - 1);
    if (ones == bits - 1) return std::nullopt;
    uint64_t element = (uint64_t{1} << (ones + 1)) - 1;
    const uint64_t mask = bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1;
    if (rotation) element = ((element >> rotation) | (element << (bits - rotation))) & mask;
    uint64_t immediate = 0;
    for (unsigned i = 0; i < width; i += bits) immediate |= element << i;
    return Decoded{.kind = Kind::kLogicalImmediate,
                   .immediate = immediate,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = width,
                   .opcode = (code >> 29) & 3,
                   .set_flags = ((code >> 29) & 3) == 3};
  }
  if ((code & 0x1fe00000u) == 0x0b200000u) {
    const unsigned shift = (code >> 10) & 7;
    if (shift > 4) return std::nullopt;
    return Decoded{.kind = Kind::kExtended,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code >> 31 ? 64u : 32u,
                   .shift = shift,
                   .extend = (code >> 13) & 7,
                   .subtract = bool(code & (1u << 30)),
                   .set_flags = bool(code & (1u << 29))};
  }
  if ((code & 0x1fe0fc00u) == 0x1a000000u)
    return Decoded{.kind = Kind::kCarry,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code >> 31 ? 64u : 32u,
                   .subtract = bool(code & (1u << 30)),
                   .set_flags = bool(code & (1u << 29))};
  if ((code & 0x3fe00800u) == 0x1a800000u)
    return Decoded{.kind = Kind::kConditionalSelect,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code >> 31 ? 64u : 32u,
                   .opcode = (((code >> 30) & 1) << 1) | ((code >> 10) & 1),
                   .condition = (code >> 12) & 15};
  if ((code & 0x3fe00410u) == 0x3a400000u)
    return Decoded{.kind = Kind::kConditionalCompare,
                   .immediate = code & 15,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code >> 31 ? 64u : 32u,
                   .subtract = bool(code & (1u << 30)),
                   .indexed = bool(code & (1u << 11)),
                   .condition = (code >> 12) & 15};
  if ((code & 0xff600000u) == 0x9b200000u)
    return Decoded{.kind = Kind::kMultiplyLong,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .opcode = (code >> 23) & 1,
                   .ra = (code >> 10) & 31,
                   .subtract = bool(code & (1u << 15))};
  if ((code & 0xffe0fc00u) == 0x9b407c00u || (code & 0xffe0fc00u) == 0x9bc07c00u)
    return Decoded{.kind = Kind::kMultiplyHigh,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .opcode = (code >> 23) & 1};
  if ((code & 0x7fe0f800u) == 0x1ac00800u)
    return Decoded{.kind = Kind::kDivide,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code >> 31 ? 64u : 32u,
                   .opcode = (code >> 10) & 1};
  if ((code & 0x7fff0000u) == 0x5ac00000u) {
    const unsigned opcode = (code >> 10) & 63;
    if (opcode > 5 || (opcode == 3 && !(code >> 31))) return std::nullopt;
    return Decoded{.kind = Kind::kUnary,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = code >> 31 ? 64u : 32u,
                   .opcode = opcode};
  }
  if ((code & 0x1f000000u) == 0x10000000u) {
    const uint64_t imm = (((code >> 5) & 0x7ffffu) << 2) | ((code >> 29) & 3);
    const unsigned shift = code >> 31 ? 12 : 0;
    return Decoded{.kind = Kind::kPcAddress,
                   .immediate = ((imm ^ 0x100000u) - 0x100000u) << shift,
                   .rd = code & 31,
                   .shift = shift};
  }
  if ((code & 0x7fe00000u) == 0x1b000000u)
    return Decoded{.kind = Kind::kMultiply,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code >> 31 ? 64u : 32u,
                   .ra = (code >> 10) & 31,
                   .subtract = bool(code & (1u << 15))};
  if (auto x = arm64::DecodeBitfield(code))
    return Decoded{.kind = Kind::kBitfield,
                   .rd = x->dst,
                   .rn = x->src,
                   .width = x->is_64bit ? 64u : 32u,
                   .shift = x->immr,
                   .opcode = x->opcode,
                   .imms = x->imms};
  if ((code & 0x7fa00000u) == 0x13800000u) {
    const unsigned width = code >> 31 ? 64 : 32, shift = (code >> 10) & 63;
    if (((code >> 22) & 1) != (code >> 31) || shift >= width) return std::nullopt;
    return Decoded{.kind = Kind::kExtract,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = width,
                   .shift = shift};
  }
  if ((code & 0x7fe0f000u) == 0x1ac02000u)
    return Decoded{.kind = Kind::kVariableShift,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = code >> 31 ? 64u : 32u,
                   .shift_type = (code >> 10) & 3};
  // SIMD/FP memory accesses use V31 normally; their X/SP base is a
  // different register bank, so equal register numbers are not overlaps.
  if ((code & 0x3e000000u) == 0x2c000000u) {
    const unsigned opc = code >> 30, mode = (code >> 23) & 3;
    const bool load = code & (1u << 22);
    const unsigned rt = code & 31, rt2 = (code >> 10) & 31;
    if (opc == 3 || (load && rt == rt2)) return std::nullopt;
    const unsigned bytes = 4u << opc;
    return Decoded{.kind = Kind::kPairMemory,
                   .immediate = (uint64_t{((code >> 15) & 127) ^ 64} - 64) * bytes,
                   .rd = rt,
                   .rn = (code >> 5) & 31,
                   .width = 128,
                   .bytes = bytes,
                   .ra = rt2,
                   .store = !load,
                   .vector = true,
                   .writeback = mode == 1 || mode == 3,
                   .postindex = mode == 1};
  }
  if ((code & 0x3f000000u) == 0x1c000000u) {
    const unsigned opc = code >> 30;
    if (opc == 3) return std::nullopt;
    return Decoded{.kind = Kind::kLiteral,
                   .immediate = (uint64_t{((code >> 5) & 0x7ffff) ^ 0x40000} - 0x40000) * 4,
                   .rd = code & 31,
                   .width = 128,
                   .bytes = 4u << opc,
                   .vector = true};
  }
  const bool vector_scaled = (code & 0x3f000000u) == 0x3d000000u;
  const bool vector_unscaled = (code & 0x3f200c00u) == 0x3c000000u;
  const bool vector_indexed = (code & 0x3f200c00u) == 0x3c200800u;
  const bool vector_writeback = (code & 0x3f200400u) == 0x3c000400u;
  if (vector_scaled || vector_unscaled || vector_indexed || vector_writeback) {
    const unsigned opc = (code >> 22) & 3, size = code >> 30;
    if (opc >= 2 && size) return std::nullopt;
    const unsigned scale = opc >= 2 ? 4 : size, extend = (code >> 13) & 7;
    if (vector_indexed && (extend & 2) == 0) return std::nullopt;
    return Decoded{.kind = Kind::kMemory,
                   .immediate = vector_scaled ? uint64_t{(code >> 10) & 4095} << scale
                                              : uint64_t{((code >> 12) & 511) ^ 256} - 256,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = (code >> 16) & 31,
                   .width = 128,
                   .shift = (code & (1u << 12)) ? scale : 0,
                   .bytes = 1u << scale,
                   .extend = extend,
                   .store = !(opc & 1),
                   .indexed = vector_indexed,
                   .vector = true,
                   .writeback = vector_writeback,
                   .postindex = vector_writeback && !(code & (1u << 11))};
  }
  if ((code & 0xbf000000u) == 0x0c000000u || (code & 0xbf000000u) == 0x0d000000u) {
    const bool single = code & (1u << 24), post = code & (1u << 23), load = code & (1u << 22);
    const bool q = code & (1u << 30), r = code & (1u << 21), s = code & (1u << 12);
    const unsigned rm = (code >> 16) & 31, size = (code >> 10) & 3;
    if (!post && rm) return std::nullopt;
    unsigned bits = 8u << size, structures = 1, repeats = 1, lane = 0, mode = 0;
    if (!single) {
      if (r) return std::nullopt;
      switch ((code >> 12) & 15) {
        case 0:
          structures = 4;
          break;
        case 2:
          repeats = 4;
          break;
        case 4:
          structures = 3;
          break;
        case 6:
          repeats = 3;
          break;
        case 7:
          break;
        case 8:
          structures = 2;
          break;
        case 10:
          repeats = 2;
          break;
        default:
          return std::nullopt;
      }
      if (bits == 64 && !q && structures != 1) return std::nullopt;
    } else {
      const unsigned opcode = (code >> 13) & 7;
      structures = ((opcode & 1) << 1) + unsigned(r) + 1;
      mode = 1;
      switch (opcode >> 1) {
        case 0:
          bits = 8;
          lane = (unsigned(q) << 3) | (unsigned(s) << 2) | size;
          break;
        case 1:
          if (size & 1) return std::nullopt;
          bits = 16;
          lane = (unsigned(q) << 2) | (unsigned(s) << 1) | (size >> 1);
          break;
        case 2:
          if (size & 2) return std::nullopt;
          if (size & 1) {
            if (s) return std::nullopt;
            bits = 64;
            lane = q;
          } else {
            bits = 32;
            lane = (unsigned(q) << 1) | s;
          }
          break;
        case 3:
          if (!load || s) return std::nullopt;
          mode = 2;
          break;
      }
    }
    return Decoded{.kind = Kind::kStructureMemory,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .rm = rm,
                   .width = bits,
                   .shift = lane,
                   .bytes = q ? 16u : 8u,
                   .opcode = mode,
                   .imms = repeats,
                   .extend = structures,
                   .store = !load,
                   .vector = true,
                   .writeback = post};
  }
  if ((code & 0xffe0fc00u) == 0x5e000400u) {
    const unsigned imm5 = (code >> 16) & 31;
    if ((imm5 & 15) == 0) return std::nullopt;
    const unsigned size = std::countr_zero(imm5);
    return Decoded{.kind = Kind::kVectorCopy,
                   .immediate = 8u << size,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = 64,
                   .shift = imm5 >> (size + 1),
                   .opcode = 6,
                   .vector = true};
  }
  // Lane copy operations have explicit typed insert/extract/splat semantics.
  // Insertion consumes the old destination, preserving all other lanes.
  if ((code & 0x9fe08400u) == 0x0e000400u) {
    const unsigned imm5 = (code >> 16) & 31, imm4 = (code >> 11) & 15;
    if ((imm5 & 15) == 0) return std::nullopt;
    const unsigned size = std::countr_zero(imm5), bits = 8u << size;
    const bool q = code & (1u << 30), element_insert = code & (1u << 29);
    unsigned opcode;
    if (element_insert) {
      if (!q || (imm4 & ((1u << size) - 1))) return std::nullopt;
      opcode = 5;
    } else {
      switch (imm4) {
        case 0:
          opcode = 0;
          if (!q && size == 3) return std::nullopt;
          break;
        case 1:
          opcode = 1;
          if (imm5 != (1u << size)) return std::nullopt;
          if (!q && size == 3) return std::nullopt;
          break;
        case 3:
          opcode = 2;
          if (!q) return std::nullopt;
          break;
        case 5:
          opcode = 3;
          if (size >= (q ? 3u : 2u)) return std::nullopt;
          break;
        case 7:
          opcode = 4;
          if (q != (size == 3)) return std::nullopt;
          break;
        default:
          return std::nullopt;
      }
    }
    return Decoded{.kind = Kind::kVectorCopy,
                   .immediate = bits,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = q ? 128u : 64u,
                   .shift = imm5 >> (size + 1),
                   .opcode = opcode,
                   .imms = imm4 >> size,
                   .vector = opcode != 3 && opcode != 4};
  }
  if ((code & 0x3e000000u) == 0x28000000u) {
    const unsigned opc = code >> 30, mode = (code >> 23) & 3;
    const unsigned rn = (code >> 5) & 31, rt = code & 31, rt2 = (code >> 10) & 31;
    const bool load = code & (1u << 22), writeback = mode == 1 || mode == 3;
    if (opc == 3 || (opc == 1 && (!load || mode == 0)) || (load && rt == rt2) ||
        (writeback && rn != 31 && (rn == rt || rn == rt2)))
      return std::nullopt;
    const unsigned bytes = opc == 2 ? 8 : 4;
    return Decoded{.kind = Kind::kPairMemory,
                   .immediate = (uint64_t{((code >> 15) & 127) ^ 64} - 64) * bytes,
                   .rd = rt,
                   .rn = rn,
                   .bytes = bytes,
                   .ra = rt2,
                   .store = !load,
                   .signed_load = opc == 1,
                   .writeback = writeback,
                   .postindex = mode == 1};
  }
  if ((code & 0x3f000000u) == 0x18000000u) {
    const unsigned opc = code >> 30;
    if (opc == 3) return Decoded{.kind = Kind::kNop};  // PRFM literal: hint only.
    return Decoded{.kind = Kind::kLiteral,
                   .immediate = (uint64_t{((code >> 5) & 0x7ffff) ^ 0x40000} - 0x40000) * 4,
                   .rd = code & 31,
                   .bytes = opc == 1 ? 8u : 4u,
                   .signed_load = opc == 2};
  }
  const uint32_t barrier = code & 0xfffff0ffu;
  if (barrier == 0xd503309fu || barrier == 0xd50330bfu || barrier == 0xd50330dfu)
    return Decoded{.kind = Kind::kBarrier,
                   .immediate = (code >> 8) & 15,
                   .opcode = barrier == 0xd503309fu   ? 0u
                             : barrier == 0xd50330bfu ? 1u
                                                      : 2u};
  if ((code & 0xffffffe0u) == 0xd53b4200u || (code & 0xffffffe0u) == 0xd51b4200u)
    return Decoded{.kind = Kind::kNzcv, .rd = code & 31, .opcode = (code & (1u << 21)) ? 0u : 1u};
  // Match the runtime's no-PAC/BTI user-mode policy for architectural hints.
  if ((code & 0xfffff01fu) == 0xd503201fu) return Decoded{.kind = Kind::kNop};
  if ((code & 0xffffffe0u) == 0xd53bd040u || (code & 0xffffffe0u) == 0xd51bd040u)
    return Decoded{.kind = Kind::kThreadPointer, .rd = code & 31, .store = !(code & (1u << 21))};
  if ((code & 0xfffff0ffu) == 0xd503305fu) return Decoded{.kind = Kind::kClearExclusive};
  const bool exclusive_load = (code & 0x3fff7c00u) == 0x085f7c00u;
  const bool exclusive_pair_load = (code & 0x3fff0000u) == 0x087f0000u;
  const bool exclusive_store = (code & 0x3fe07c00u) == 0x08007c00u;
  const bool exclusive_pair_store = (code & 0x3fe00000u) == 0x08200000u;
  if (exclusive_load || exclusive_pair_load || exclusive_store || exclusive_pair_store) {
    const bool pair = exclusive_pair_load || exclusive_pair_store;
    const unsigned size = code >> 30, rt = code & 31, rt2 = (code >> 10) & 31,
                   rs = (code >> 16) & 31;
    if (pair && (size < 2 || (exclusive_pair_load && rt == rt2))) return std::nullopt;
    return Decoded{.kind = (exclusive_load || exclusive_pair_load) ? Kind::kExclusiveLoad
                                                                   : Kind::kExclusiveStore,
                   .rd = (exclusive_load || exclusive_pair_load) ? rt : rs,
                   .rn = (code >> 5) & 31,
                   .rm = rt,
                   .bytes = (1u << size) * (pair ? 2 : 1),
                   .opcode = (code >> 15) & 1,
                   .ra = rt2,
                   .vector = pair};
  }
  // LSE scalar compare/exchange, exchange, add and bitwise RMW.
  // Inputs remain SSA values even when architectural source/destination alias.
  const bool cas = (code & 0x3fa07c00u) == 0x08a07c00u;
  const bool exchange_add = (code & 0x3f207c00u) == 0x38200000u;
  const bool bitwise = (code & 0x3f20cc00u) == 0x38200000u && ((code >> 12) & 3);
  if (cas || exchange_add || bitwise) {
    const unsigned rs = (code >> 16) & 31, rt = code & 31;
    const unsigned operation = cas            ? 0
                               : exchange_add ? ((code & 0x8000) ? 1 : 2)
                                              : 2 + ((code >> 12) & 3);
    const unsigned acquire = (code >> (cas ? 22 : 23)) & 1, release = (code >> (cas ? 15 : 22)) & 1;
    return Decoded{.kind = Kind::kAtomic,
                   .rd = cas ? rs : rt,
                   .rn = (code >> 5) & 31,
                   .rm = rs,
                   .bytes = 1u << (code >> 30),
                   .opcode = operation,
                   .ra = rt,
                   .imms = acquire | (release << 1)};
  }
  // Existing user-mode MTE policy: no tag backing. Keep data zeroing,
  // tagged base writeback and LDG's destination-bit semantics explicit.
  if ((code & 0xff200000u) == 0xd9200000u) {
    const unsigned mode = (code >> 10) & 3, opc = (code >> 22) & 3;
    // The tag-block forms reserve the immediate field.
    if (mode == 0 && opc != 1 && ((code >> 12) & 511)) return std::nullopt;
    return Decoded{.kind = Kind::kMteMemory,
                   .immediate = (uint64_t{((code >> 12) & 511) ^ 256} - 256) * 16,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .opcode = opc,
                   .imms = mode,
                   .writeback = mode == 1 || mode == 3,
                   .postindex = mode == 1};
  }
  // Release stores / acquire loads use an explicit ordered memory chain.
  // The conservative full barrier is before STLR and after LDAR.
  if ((code & 0x3ffffc00u) == 0x089ffc00u || (code & 0x3ffffc00u) == 0x08dffc00u)
    return Decoded{.kind = Kind::kMemory,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .bytes = 1u << (code >> 30),
                   .opcode = 1,
                   .store = !(code & (1u << 22))};
  // Ordinary pre/post-index accesses. Reject constrained-unpredictable base
  // overlaps; do not silently pick a writeback ordering for those encodings.
  if ((code & 0x3f200400u) == 0x38000400u) {
    const unsigned size = code >> 30, opc = (code >> 22) & 3;
    if ((opc == 2 && size == 3) || (opc == 3 && size >= 2) ||
        (((code >> 5) & 31) != 31 && ((code >> 5) & 31) == (code & 31)))
      return std::nullopt;
    return Decoded{.kind = Kind::kMemory,
                   .immediate = uint64_t{((code >> 12) & 511) ^ 256} - 256,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = opc == 3 ? 32u : 64u,
                   .bytes = 1u << size,
                   .store = opc == 0,
                   .signed_load = opc >= 2,
                   .writeback = true,
                   .postindex = !(code & (1u << 11))};
  }
  // Prefetch hints must not fault or change guest registers, even for unmapped
  // or tagged addresses. Preserve reserved address-extension rejection.
  if ((code & 0xffc00000u) == 0xf9800000u || (code & 0xffe00c00u) == 0xf8800000u ||
      ((code & 0xffe00c00u) == 0xf8a00800u && (code & (1u << 14))))
    return Decoded{.kind = Kind::kNop};
  // EL0 unprivileged accesses have the same permissions as ordinary accesses
  // in this user-mode runtime; reuse their precise memory effects/snapshots.
  if ((code & 0x3f200c00u) == 0x38000800u) {
    const unsigned size = code >> 30, opc = (code >> 22) & 3;
    if ((opc == 2 && size == 3) || (opc == 3 && size >= 2)) return std::nullopt;
    return Decoded{.kind = Kind::kMemory,
                   .immediate = uint64_t{((code >> 12) & 511) ^ 256} - 256,
                   .rd = code & 31,
                   .rn = (code >> 5) & 31,
                   .width = opc == 3 ? 32u : 64u,
                   .bytes = 1u << size,
                   .store = opc == 0,
                   .signed_load = opc >= 2};
  }
  if (auto x = arm64::DecodeMemoryAccess(code))
    return Decoded{.kind = Kind::kMemory,
                   .immediate = x->offset,
                   .rd = x->reg,
                   .rn = x->base,
                   .rm = x->index,
                   .width = x->opc == 3 ? 32u : 64u,
                   .shift = x->shift,
                   .bytes = 1u << x->size,
                   .extend = x->extend,
                   .store = x->opc == 0,
                   .indexed = x->register_offset,
                   .signed_load = x->opc >= 2};
  if ((code & 0x7c000000u) == 0x14000000u) {
    uint64_t imm = code & 0x3ffffffu;
    return Decoded{.kind = Kind::kBranch,
                   .target = pc + ((imm ^ 0x2000000u) - 0x2000000u) * 4,
                   .link = bool(code >> 31)};
  }
  if ((code & 0xfffffc1fu) == 0xd61f0000u || (code & 0xfffffc1fu) == 0xd63f0000u ||
      (code & 0xfffffc1fu) == 0xd65f0000u)
    return Decoded{.kind = Kind::kBranchRegister,
                   .rn = (code >> 5) & 31,
                   .link = (code & 0xfffffc1fu) == 0xd63f0000u,
                   .is_return = (code & 0xfffffc1fu) == 0xd65f0000u};
  if ((code & 0x7e000000u) == 0x34000000u) {
    uint64_t imm = (code >> 5) & 0x7ffffu;
    return Decoded{.kind = Kind::kCompareBranch,
                   .target = pc + ((imm ^ 0x40000u) - 0x40000u) * 4,
                   .rn = code & 31,
                   .width = (code >> 31) ? 64u : 32u,
                   .nonzero = bool(code & (1u << 24))};
  }
  if ((code & 0xff000010u) == 0x54000000u) {
    uint64_t imm = (code >> 5) & 0x7ffff;
    return Decoded{.kind = Kind::kConditionalBranch,
                   .target = pc + ((imm ^ 0x40000u) - 0x40000u) * 4,
                   .condition = code & 15};
  }
  if ((code & 0x7e000000u) == 0x36000000u) {
    uint64_t imm = (code >> 5) & 0x3fff;
    return Decoded{.kind = Kind::kTestBranch,
                   .target = pc + ((imm ^ 0x2000u) - 0x2000u) * 4,
                   .rn = code & 31,
                   .shift = ((code >> 26) & 32) | ((code >> 19) & 31),
                   .nonzero = bool(code & (1u << 24))};
  }
  return std::nullopt;
}
bool IsBranch(Kind kind) {
  return kind == Kind::kRuntime || kind == Kind::kBranch || kind == Kind::kBranchRegister ||
         kind == Kind::kCompareBranch || kind == Kind::kConditionalBranch ||
         kind == Kind::kTestBranch;
}
bool IsMemory(Op op) {
  return op == Op::kStoreExclusive || op == Op::kAlignmentCheck || op == Op::kAtomic ||
         op == Op::kLoad || op == Op::kStore || op == Op::kVectorLoad || op == Op::kVectorStore;
}
unsigned InputCount(Op op) {
  switch (op) {
    case Op::kStoreExclusive:
    case Op::kAtomic:
    case Op::kSelect:
    case Op::kFloat:
    case Op::kVectorAlu:
      return 3;
    case Op::kConstant:
    case Op::kPcAddress:
    case Op::kBarrier:
      return 0;
    case Op::kWriteFpcr:
    case Op::kWriteFpsr:
    case Op::kReverseBits:
    case Op::kReverseBytes:
    case Op::kCountLeadingZeros:
    case Op::kCountLeadingSigns:
    case Op::kCondition:
    case Op::kLogicalFlags:
    case Op::kNot:
    case Op::kSignExtend:
    case Op::kInsert16:
    case Op::kAlignmentCheck:
    case Op::kLoad:
    case Op::kVectorLoad:
    case Op::kVectorExtract:
    case Op::kVectorSplat:
    case Op::kVectorBroadcast:
      return 1;
    case Op::kAdd:
    case Op::kSub:
    case Op::kAnd:
    case Op::kOr:
    case Op::kXor:
    case Op::kShl:
    case Op::kLsr:
    case Op::kAsr:
    case Op::kRor:
    case Op::kCrc32:
    case Op::kMul:
    case Op::kMulHighSigned:
    case Op::kMulHighUnsigned:
    case Op::kSignedDivide:
    case Op::kUnsignedDivide:
    case Op::kUlt:
    case Op::kEqual:
    case Op::kAddFlags:
    case Op::kSubFlags:
    case Op::kStore:
    case Op::kVectorStore:
    case Op::kVectorInsert:
      return 2;
  }
  return 0;
}
}  // namespace

bool IsArm64RuntimeBoundary(uint32_t word) {
  const auto d = Decode(word, 0);
  return d && d->kind == Kind::kRuntime;
}
bool SupportsArm64(uint32_t word, uint64_t pc) {
  return Decode(word, pc).has_value();
}

bool MayInlineCalleeWord(uint32_t word) {
  if (word == 0xd65f03c0u) return true;  // RET (x30)
  // Rd/Rt, Rn (also a writeback base) and Rt2 (pair loads) or Ra.
  return (word & 31) != 30 && ((word >> 5) & 31) != 30 && ((word >> 10) & 31) != 30;
}

BuildResult BuildArm64Region(std::span<const uint32_t> words,
                             uint64_t pc,
                             unsigned budget,
                             std::span<const InlineCallee> callees,
                             std::span<const uint64_t> entries) {
  if (words.empty() || pc % 4 || words.size() > (UINT64_MAX - pc) / 4)
    return {std::nullopt, BuildFailure::kInvalidRange, pc};
  if (!entries.empty() && !callees.empty()) return {std::nullopt, BuildFailure::kInvalidRange, pc};
  for (size_t i = 0; i < entries.size(); ++i)
    if (entries[i] % 4 || entries[i] <= pc || entries[i] >= pc + words.size() * 4 ||
        (i && entries[i] <= entries[i - 1]))
      return {std::nullopt, BuildFailure::kInvalidRange, entries[i]};
  size_t total = words.size();
  for (const auto& callee : callees) total += callee.words.size();
  if (total > budget) return {std::nullopt, BuildFailure::kBudget, pc};
  const uint64_t end = pc + words.size() * 4;
  // Segment 0 is the source window; each inlined callee is its own segment
  // with its own leaders and block ids, so one callee can be inlined at
  // several call sites and its copies never share blocks.
  struct Segment {
    uint64_t pc, end, call_pc;
    std::span<const uint32_t> words;
    std::vector<Decoded> decoded;
    std::set<uint64_t> leaders;
    std::map<uint64_t, BlockId> ids;
    BlockId entry = 0;
  };
  std::vector<Segment> segments(1 + callees.size());
  segments[0] = {pc, end, 0, words};
  std::map<uint64_t, unsigned> sites;  // Call pc -> callee segment.
  for (unsigned i = 0; i < callees.size(); ++i) {
    const auto& callee = callees[i];
    if (callee.words.empty() || callee.pc % 4 ||
        callee.words.size() > (UINT64_MAX - callee.pc) / 4 || callee.call_pc < pc ||
        callee.call_pc >= end || callee.call_pc % 4 || !sites.emplace(callee.call_pc, i + 1).second)
      return {std::nullopt, BuildFailure::kInvalidRange, callee.call_pc};
    const uint64_t callee_end = callee.pc + callee.words.size() * 4;
    if (callee.pc < end && callee_end > pc)
      return {std::nullopt, BuildFailure::kInvalidRange, callee.pc};
    segments[i + 1] = {callee.pc, callee_end, callee.call_pc, callee.words};
  }
  for (auto& segment : segments) {
    segment.leaders = {segment.pc, segment.end};
    for (unsigned i = 0; i < segment.words.size(); ++i) {
      const uint64_t at = segment.pc + i * 4;
      if (segment.call_pc && !MayInlineCalleeWord(segment.words[i]))
        return {std::nullopt, BuildFailure::kUnsupportedInstruction, at};
      auto d = Decode(segment.words[i], at);
      if (!d) return {std::nullopt, BuildFailure::kUnsupportedInstruction, at};
      segment.decoded.push_back(*d);
      if (!IsBranch(d->kind)) continue;
      const bool direct = d->kind != Kind::kRuntime && d->kind != Kind::kBranchRegister;
      // An inlined callee is a forward-only leaf: no calls, runtime
      // operations or register branches other than RET, and every direct
      // branch stays inside it, so its copy needs no exits of its own.
      if (segment.call_pc &&
          (d->kind == Kind::kRuntime || d->link ||
           (d->kind == Kind::kBranchRegister && (!d->is_return || d->rn != 30)) ||
           (direct && (d->target <= at || d->target >= segment.end))))
        return {std::nullopt, BuildFailure::kUnsupportedInstruction, at};
      if (direct && d->target >= segment.pc && d->target < segment.end)
        segment.leaders.insert(d->target);
      segment.leaders.insert(at + 4);
    }
  }
  for (uint64_t entry : entries) segments[0].leaders.insert(entry);
  for (const auto& [call_pc, index] : sites) {
    const auto& d = segments[0].decoded[(call_pc - pc) / 4];
    if (d.kind != Kind::kBranch || !d.link || d.target != segments[index].pc)
      return {std::nullopt, BuildFailure::kInvalidRange, call_pc};
  }
  Region r;
  r.source_begin = pc;
  r.source_end = end;
  r.source.assign(words.begin(), words.end());
  for (unsigned i = 1; i < segments.size(); ++i)
    r.inlined.push_back({segments[i].pc, segments[i].end});
  r.entry_count = 1 + entries.size();
  r.blocks.resize(r.entry_count);
  r.blocks[0].pc = pc;
  for (size_t i = 0; i < entries.size(); ++i) r.blocks[1 + i].pc = entries[i];
  std::vector<unsigned> segment_of(r.entry_count, 0);
  auto add_blocks = [&](unsigned index, uint64_t leader) {
    auto& segment = segments[index];
    segment.ids[leader] = r.blocks.size();
    r.blocks.emplace_back();
    r.blocks.back().pc = leader;
    segment_of.push_back(index);
  };
  // A callee's blocks follow the block of its call, so the call and every
  // return are forward edges (block order also guides loop detection).
  for (uint64_t leader : segments[0].leaders) {
    if (leader == end) continue;
    add_blocks(0, leader);
    const uint64_t stop = *segments[0].leaders.upper_bound(leader);
    if (auto site = sites.find(stop - 4); site != sites.end()) {
      auto& callee = segments[site->second];
      callee.entry = r.blocks.size();
      for (uint64_t callee_leader : callee.leaders)
        if (callee_leader != callee.end) add_blocks(site->second, callee_leader);
    }
  }
  auto value = [&](Type type, BlockId block, int definition) {
    ValueId id = r.values.size();
    r.values.push_back({type, block, definition});
    return id;
  };
  for (BlockId b = 0; b < r.blocks.size(); ++b)
    for (unsigned slot = 0; slot < kSlots; ++slot)
      r.blocks[b].parameters[slot] = value(SlotType(slot), b, -1);
  auto edge_in = [&](const Segment& segment, uint64_t target, const StateValues& state) {
    auto it = segment.ids.find(target);
    return Edge{it == segment.ids.end() ? kInvalid : it->second, target, state};
  };
  for (BlockId b = 0; b < r.entry_count; ++b)
    r.blocks[b].successors.push_back(edge_in(segments[0], r.blocks[b].pc, r.blocks[b].parameters));
  for (BlockId b = r.entry_count; b < r.blocks.size(); ++b) {
    auto& block = r.blocks[b];
    const Segment& segment = segments[segment_of[b]];
    auto edge = [&](uint64_t target, const StateValues& state) {
      return edge_in(segment, target, state);
    };
    StateValues state = block.parameters;
    const uint64_t stop = *segment.leaders.upper_bound(block.pc);
    auto definition = [&](ValueId id) -> const Node* {
      if (id == kInvalid || r.values[id].definition < 0) return nullptr;
      const auto& v = r.values[id];
      return &r.blocks[v.block].nodes[v.definition];
    };
    auto is_constant = [&](ValueId id, uint64_t bits) {
      const auto* d = definition(id);
      return d && d->op == Op::kConstant && d->immediate == bits;
    };
    auto zero_extended_word = [&](ValueId id) {
      const auto* d = definition(id);
      if (!d) return false;
      if (d->op == Op::kConstant) return d->immediate <= UINT32_MAX;
      if (d->op == Op::kAnd && is_constant(d->inputs[1], UINT32_MAX)) return true;
      // Only integer operations whose width denotes the result width. In
      // particular FP width denotes its input, not a general integer result.
      switch (d->op) {
        case Op::kAdd:
        case Op::kSub:
        case Op::kAnd:
        case Op::kOr:
        case Op::kXor:
        case Op::kNot:
        case Op::kShl:
        case Op::kLsr:
        case Op::kAsr:
        case Op::kRor:
        case Op::kMul:
          return d->width == 32;
        default:
          return false;
      }
    };
    auto emit = [&](Node node, bool result = true) {
      ValueId identity = kInvalid;
      if (node.op == Op::kAdd || node.op == Op::kOr || node.op == Op::kXor) {
        if (is_constant(node.inputs[0], 0)) identity = node.inputs[1];
        if (is_constant(node.inputs[1], 0)) identity = node.inputs[0];
      } else if (node.op == Op::kSub && is_constant(node.inputs[1], 0)) {
        identity = node.inputs[0];
      } else if (node.op == Op::kAnd && is_constant(node.inputs[1], UINT32_MAX) &&
                 zero_extended_word(node.inputs[0])) {
        identity = node.inputs[0];
      }
      if (result && identity != kInvalid && (node.width == 64 || zero_extended_word(identity)))
        return identity;
      if (result) node.output = value(ResultType(node), b, block.nodes.size());
      if (node.op == Op::kFloat || (node.op == Op::kVectorAlu && VectorSaturates(node.vector_op))) {
        node.fpsr_out = value(Type::kI64, b, block.nodes.size());
        state[kFpsrSlot] = node.fpsr_out;
      }
      if (HasMemoryEffect(node.op)) {
        node.memory_in = state[kMemorySlot];
        node.memory_out = value(Type::kMemory, b, block.nodes.size());
        if (IsMemory(node.op)) {
          node.snapshot = r.snapshots.size();
          r.snapshots.push_back({node.pc, state});
        }
        state[kMemorySlot] = node.memory_out;
      }
      block.nodes.push_back(node);
      return node.output;
    };
    auto constant = [&](uint64_t v, uint64_t at, unsigned width = 64) {
      return emit(Node{.op = Op::kConstant, .pc = at, .immediate = v, .width = uint8_t(width)});
    };
    auto read = [&](unsigned reg, bool sp, uint64_t at) {
      return reg == 31 && !sp ? constant(0, at) : state[reg];
    };
    for (uint64_t at = block.pc; at < stop; at += 4) {
      const auto& d = segment.decoded[(at - segment.pc) / 4];
      // Pure flag expressions are SSA values too. Keeping their bits explicit
      // lets allocation discard overwritten flags and unrelated bit computations.
      auto raw = [&](Op op, ValueId lhs, ValueId rhs) {
        return emit(Node{.op = op, .inputs = {lhs, rhs, kInvalid}, .pc = at});
      };
      auto imm = [&](Op op, ValueId lhs, uint64_t rhs) { return raw(op, lhs, constant(rhs, at)); };
      auto bit = [&](ValueId v, unsigned index) {
        return imm(Op::kAnd, imm(Op::kLsr, v, index), 1);
      };
      auto invert = [&](ValueId v) { return imm(Op::kXor, v, 1); };
      auto select = [&](ValueId condition, ValueId yes, ValueId no, unsigned width = 64) {
        return emit(Node{
            .op = Op::kSelect, .inputs = {condition, yes, no}, .pc = at, .width = uint8_t(width)});
      };
      auto condition = [&](unsigned cc) {
        return emit(Node{.op = Op::kCondition,
                         .inputs = {state[kNzcvSlot], kInvalid, kInvalid},
                         .pc = at,
                         .immediate = cc});
      };
      auto normalize = [&](ValueId v) { return d.width == 64 ? v : imm(Op::kAnd, v, UINT32_MAX); };
      auto flags = [&](ValueId lhs, ValueId rhs, ValueId result, ValueId carry, bool logical) {
        // Preserve arithmetic flag semantics until target lowering. Expanding
        // NZCV to scalar bit arithmetic here hides hardware flag instructions.
        if (logical)
          return emit(Node{.op = Op::kLogicalFlags,
                           .inputs = {result, kInvalid, kInvalid},
                           .pc = at,
                           .width = uint8_t(d.width)});
        if (carry == kInvalid)
          return emit(Node{.op = d.subtract ? Op::kSubFlags : Op::kAddFlags,
                           .inputs = {lhs, rhs, kInvalid},
                           .pc = at,
                           .width = uint8_t(d.width)});
        ValueId n = bit(result, d.width - 1), z = raw(Op::kEqual, result, constant(0, at));
        ValueId c = constant(0, at), v = c;
        if (!logical) {
          lhs = normalize(lhs);
          rhs = normalize(rhs);
          if (carry != kInvalid) {
            // ADC/SBC saturated limbs need the equal-and-carry term: adding
            // carry to RHS first would lose its carry when RHS is all ones.
            ValueId other = d.subtract ? rhs : result;
            ValueId order = d.subtract ? raw(Op::kUlt, rhs, lhs) : raw(Op::kUlt, result, lhs);
            c = raw(Op::kOr, order, raw(Op::kAnd, raw(Op::kEqual, other, lhs), carry));
          } else
            c = d.subtract ? invert(raw(Op::kUlt, lhs, rhs)) : raw(Op::kUlt, result, lhs);
          ValueId signs = raw(Op::kXor, lhs, rhs);
          if (!d.subtract) signs = imm(Op::kXor, signs, UINT64_MAX);
          v = bit(raw(Op::kAnd, signs, raw(Op::kXor, lhs, result)), d.width - 1);
        }
        return raw(Op::kOr,
                   raw(Op::kOr, imm(Op::kShl, n, 3), imm(Op::kShl, z, 2)),
                   raw(Op::kOr, imm(Op::kShl, c, 1), v));
      };
      ValueId result = kInvalid;
      if (d.kind == Kind::kNop) {
        // Architectural NOP and non-faulting prefetch hints have no state effects.
      } else if (d.kind == Kind::kBarrier) {
        emit(
            Node{
                .op = Op::kBarrier, .pc = at, .immediate = d.immediate, .shift = uint8_t(d.opcode)},
            false);
      } else if (d.kind == Kind::kNzcv) {
        if (d.opcode) {
          ValueId bits = raw(Op::kLsr, read(d.rd, false, at), constant(28, at));
          state[kNzcvSlot] = raw(Op::kAnd, bits, constant(15, at));
        } else
          result = raw(Op::kShl, state[kNzcvSlot], constant(28, at));
      } else if (d.kind == Kind::kFpWrite) {
        state[d.opcode ? kFpsrSlot : kFpcrSlot] =
            emit(Node{.op = d.opcode ? Op::kWriteFpsr : Op::kWriteFpcr,
                      .inputs = {read(d.rd, false, at), kInvalid, kInvalid},
                      .pc = at,
                      .width = 32});
      } else if (d.kind == Kind::kFpRead) {
        result = imm(Op::kAnd, state[d.opcode ? kFpsrSlot : kFpcrSlot], UINT32_MAX);
        if (!d.opcode) {
          // ArchitecturalFpcr(): an ignored FZ in RES0 bit 31 reads as FZ,
          // an ignored DN in bit 30 as DN.
          const ValueId fz = raw(Op::kLsr, result, constant(31, at));
          const ValueId dn = imm(Op::kAnd, raw(Op::kLsr, result, constant(30, at)), 1);
          const ValueId kept = imm(Op::kAnd, result, 0x3fffffff);
          result = raw(Op::kOr, kept, raw(Op::kShl, fz, constant(24, at)));
          result = raw(Op::kOr, result, raw(Op::kShl, dn, constant(25, at)));
        }
      } else if (d.kind == Kind::kFpSelect) {
        auto extract = [&](unsigned reg) {
          return emit(Node{.op = Op::kVectorExtract,
                           .inputs = {state[32 + reg], kInvalid, kInvalid},
                           .pc = at,
                           .immediate = d.width});
        };
        const auto value = select(condition(d.condition), extract(d.rn), extract(d.rm));
        result = emit(Node{.op = Op::kVectorSplat,
                           .inputs = {value, kInvalid, kInvalid},
                           .pc = at,
                           .immediate = 64,
                           .width = 64});
      } else if (d.kind == Kind::kFloat) {
        ValueId first = state[32 + d.rn];
        if (d.fp.from_general) {
          // Explicit bit transfer gives the FP node a normal allocated vector
          // value; XZR remains zero and never aliases SP or V31.
          first = emit(Node{.op = Op::kVectorSplat,
                            .inputs = {read(d.rn, false, at), kInvalid, kInvalid},
                            .pc = at,
                            .immediate = 64,
                            .width = 64});
        }
        ValueId third = state[32 + d.ra];
        if (d.fp.conditional) {
          third = emit(Node{.op = Op::kVectorSplat,
                            .inputs = {condition(d.condition), kInvalid, kInvalid},
                            .pc = at,
                            .immediate = 64,
                            .width = 64});
        }
        result = emit(Node{.op = Op::kFloat,
                           .inputs = {first, state[32 + d.rm], third},
                           .pc = at,
                           .width = uint8_t(d.width),
                           .fp = d.fp,
                           .fpcr_in = state[kFpcrSlot],
                           .fpsr_in = state[kFpsrSlot]});
        if (d.set_flags) {
          state[kNzcvSlot] = result;
          result = kInvalid;
        }
      } else if (d.kind == Kind::kVectorAlu) {
        auto first = state[32 + d.rn];
        if (d.vector_op == VectorOperation::kAesSubShift ||
            d.vector_op == VectorOperation::kAesInvSubShift)
          first = emit(Node{.op = Op::kVectorAlu,
                            .inputs = {first, state[32 + d.rd], first},
                            .pc = at,
                            .immediate = 8,
                            .width = 128,
                            .vector_op = VectorOperation::kXor});
        ValueId second = VectorBinary(d.vector_op) ? state[32 + d.rm] : first;
        if (d.indexed)
          second = emit(Node{.op = Op::kVectorBroadcast,
                             .inputs = {second, kInvalid, kInvalid},
                             .pc = at,
                             .immediate = d.immediate,
                             .width = 128,
                             .shift = uint8_t(d.imms)});
        result = emit(Node{
            .op = Op::kVectorAlu,
            .inputs = {first, second, VectorAccumulate(d.vector_op) ? state[32 + d.rd] : first},
            .pc = at,
            .immediate = d.immediate,
            .width = uint8_t(d.width),
            .shift = uint8_t(d.shift),
            .vector_op = d.vector_op,
            .fpsr_in = VectorSaturates(d.vector_op) ? state[kFpsrSlot] : kInvalid});
      } else if (d.kind == Kind::kCryptoSha) {
        // Expand the architecturally specified rounds to normal word SSA.
        // Register allocation and recovery see every intermediate value;
        // no guest opcode, interpreter, or opaque helper survives lowering.
        auto extract = [&](unsigned reg) {
          std::array<ValueId, 4> words{};
          for (unsigned i = 0; i < 4; ++i)
            words[i] = emit(Node{.op = Op::kVectorExtract,
                                 .inputs = {state[32 + reg], kInvalid, kInvalid},
                                 .pc = at,
                                 .immediate = 32,
                                 .shift = uint8_t(i)});
          return words;
        };
        auto bin = [&](Op op, ValueId x, ValueId y) {
          return emit(Node{.op = op, .inputs = {x, y, kInvalid}, .pc = at, .width = 32});
        };
        auto add = [&](ValueId x, ValueId y) { return bin(Op::kAdd, x, y); };
        auto bitxor = [&](ValueId x, ValueId y) { return bin(Op::kXor, x, y); };
        auto bit_and = [&](ValueId x, ValueId y) { return bin(Op::kAnd, x, y); };
        auto rot = [&](ValueId x, unsigned count) {
          return bin(Op::kRor, x, constant(count, at, 32));
        };
        auto choose = [&](ValueId x, ValueId y, ValueId z) {
          return bitxor(bit_and(x, bitxor(y, z)), z);
        };
        auto majority = [&](ValueId x, ValueId y, ValueId z) {
          return bitxor(bit_and(x, bitxor(y, z)), bit_and(y, z));
        };
        auto sigma = [&](ValueId x, unsigned a, unsigned b, unsigned c, bool small) {
          return bitxor(bitxor(rot(x, a), rot(x, b)),
                        small ? bin(Op::kLsr, x, constant(c, at, 32)) : rot(x, c));
        };
        auto old = extract(d.rd), other = extract(d.rn), message = extract(d.rm), out = old;
        if (d.opcode < 3) {
          auto a = old[0], b = old[1], c = old[2], v = old[3], e = other[0];
          for (unsigned i = 0; i < 4; ++i) {
            const auto f = d.opcode == 0   ? choose(b, c, v)
                           : d.opcode == 1 ? bitxor(bitxor(b, c), v)
                                           : majority(b, c, v);
            const auto next = add(add(rot(a, 27), f), add(e, message[i]));
            e = v;
            v = c;
            c = rot(b, 2);
            b = a;
            a = next;
          }
          out = {a, b, c, v};
        } else if (d.opcode == 3) {
          for (unsigned i = 0; i < 4; ++i)
            out[i] = bitxor(bitxor(old[i], i < 2 ? old[i + 2] : other[i - 2]), message[i]);
        } else if (d.opcode == 4)
          out[0] = rot(other[0], 2);
        else if (d.opcode == 5) {
          for (unsigned i = 0; i < 3; ++i) out[i] = rot(bitxor(old[i], other[i + 1]), 31);
          out[3] = bitxor(rot(old[3], 31), rot(out[0], 31));
        } else if (d.opcode == 6 || d.opcode == 7) {
          auto abcd = d.opcode == 6 ? old : other, efgh = d.opcode == 6 ? other : old;
          for (unsigned i = 0; i < 4; ++i) {
            const auto t1 = add(add(efgh[3], sigma(efgh[0], 6, 11, 25, false)),
                                add(choose(efgh[0], efgh[1], efgh[2]), message[i]));
            const auto t2 =
                add(sigma(abcd[0], 2, 13, 22, false), majority(abcd[0], abcd[1], abcd[2]));
            efgh = {add(abcd[3], t1), efgh[0], efgh[1], efgh[2]};
            abcd = {add(t1, t2), abcd[0], abcd[1], abcd[2]};
          }
          out = d.opcode == 6 ? abcd : efgh;
        } else if (d.opcode == 8) {
          for (unsigned i = 0; i < 4; ++i)
            out[i] = add(old[i], sigma(i == 3 ? other[0] : old[i + 1], 7, 18, 3, true));
        } else {
          for (unsigned i = 0; i < 4; ++i)
            out[i] = add(add(old[i], i == 3 ? message[0] : other[i + 1]),
                         sigma(i < 2 ? message[i + 2] : out[i - 2], 17, 19, 10, true));
        }
        if (d.opcode == 4)
          result = emit(Node{.op = Op::kVectorSplat,
                             .inputs = {out[0], kInvalid, kInvalid},
                             .pc = at,
                             .immediate = 64,
                             .width = 64});
        else {
          result = emit(Node{.op = Op::kVectorSplat,
                             .inputs = {constant(0, at), kInvalid, kInvalid},
                             .pc = at,
                             .immediate = 64,
                             .width = 128});
          for (unsigned i = 0; i < 4; ++i)
            result = emit(Node{.op = Op::kVectorInsert,
                               .inputs = {result, out[i], kInvalid},
                               .pc = at,
                               .immediate = 32,
                               .width = 128,
                               .shift = uint8_t(i)});
        }
      } else if (d.kind == Kind::kVectorTable) {
        const auto indices = state[32 + d.rm];
        auto splat = [&](uint64_t value, unsigned bits) {
          return emit(Node{.op = Op::kVectorSplat,
                           .inputs = {constant(value, at), kInvalid, kInvalid},
                           .pc = at,
                           .immediate = bits,
                           .width = 128});
        };
        auto alu = [&](VectorOperation op, ValueId a, ValueId b, ValueId c, unsigned shift = 0) {
          return emit(Node{.op = Op::kVectorAlu,
                           .inputs = {a, b, c},
                           .pc = at,
                           .immediate = 8,
                           .width = uint8_t(d.width),
                           .shift = uint8_t(shift),
                           .vector_op = op});
        };
        const auto zero = d.bytes & 1 ? splat(0, 64) : kInvalid;
        result = alu(VectorOperation::kTable,
                     state[32 + d.rn],
                     d.bytes > 1 ? state[32 + ((d.rn + 1) & 31)] : zero,
                     indices,
                     std::min(d.bytes, 2u) * 16);
        if (d.bytes > 2) {
          const auto offset = splat(32, 8);
          const auto upper_indices = alu(VectorOperation::kSub, indices, offset, indices);
          const auto upper = alu(VectorOperation::kTable,
                                 state[32 + ((d.rn + 2) & 31)],
                                 d.bytes > 3 ? state[32 + ((d.rn + 3) & 31)] : zero,
                                 upper_indices,
                                 (d.bytes - 2) * 16);
          result = alu(VectorOperation::kOr, result, upper, result);
        }
        if (d.opcode) {
          const auto bound = splat(d.bytes * 16, 8);
          const auto mask = alu(VectorOperation::kHi, bound, indices, bound);
          result = alu(VectorOperation::kBit, result, mask, state[32 + d.rd]);
        }
      } else if (d.kind == Kind::kVectorImmediate) {
        result = emit(Node{.op = Op::kVectorSplat,
                           .inputs = {constant(d.immediate, at), kInvalid, kInvalid},
                           .pc = at,
                           .immediate = d.bytes,
                           .width = uint8_t(d.width)});
        if (d.opcode) {
          const auto old = state[32 + d.rd];
          result =
              emit(Node{.op = Op::kVectorAlu,
                        .inputs = {old, result, old},
                        .pc = at,
                        .immediate = 8,
                        .width = uint8_t(d.width),
                        .vector_op = d.opcode == 1 ? VectorOperation::kOr : VectorOperation::kAnd});
        }
      } else if (d.kind == Kind::kVectorCopy) {
        auto extract = [&](unsigned reg, unsigned lane) {
          return emit(Node{.op = Op::kVectorExtract,
                           .inputs = {state[32 + reg], kInvalid, kInvalid},
                           .pc = at,
                           .immediate = d.immediate,
                           .shift = uint8_t(lane)});
        };
        ValueId input = d.opcode == 0 ? kInvalid
                        : d.opcode == 1 || d.opcode == 2 || d.opcode == 7
                            ? read(d.rn, false, at)
                            : extract(d.rn, d.opcode == 5 ? d.imms : d.shift);
        if (d.opcode == 2 || d.opcode == 5) {
          result = emit(Node{.op = Op::kVectorInsert,
                             .inputs = {state[32 + d.rd], input, kInvalid},
                             .pc = at,
                             .immediate = d.immediate,
                             .width = 128,
                             .shift = uint8_t(d.shift)});
        } else if (d.opcode == 6 || d.opcode == 7) {
          if (d.opcode == 7 && d.immediate < 64)
            input = imm(Op::kAnd, input, (uint64_t{1} << d.immediate) - 1);
          // Scalar DUP copies one already zero-extended lane into low 64 bits,
          // with the entire remaining V128 value cleared.
          result = emit(Node{.op = Op::kVectorSplat,
                             .inputs = {input, kInvalid, kInvalid},
                             .pc = at,
                             .immediate = 64,
                             .width = 64});
        } else if (d.opcode == 0) {
          result = emit(Node{.op = Op::kVectorBroadcast,
                             .inputs = {state[32 + d.rn], kInvalid, kInvalid},
                             .pc = at,
                             .immediate = d.immediate,
                             .width = uint8_t(d.width),
                             .shift = uint8_t(d.shift)});
        } else if (d.opcode == 1) {
          result = emit(Node{.op = Op::kVectorSplat,
                             .inputs = {input, kInvalid, kInvalid},
                             .pc = at,
                             .immediate = d.immediate,
                             .width = uint8_t(d.width)});
        } else if (d.opcode == 3) {
          result = emit(Node{.op = Op::kSignExtend,
                             .inputs = {input, kInvalid, kInvalid},
                             .pc = at,
                             .immediate = d.immediate,
                             .width = uint8_t(d.width / 2)});
        } else
          result = input;
      } else if (d.kind == Kind::kMove) {
        if (d.insert)
          result = emit(Node{.op = Op::kInsert16,
                             .inputs = {read(d.rd, false, at), kInvalid, kInvalid},
                             .pc = at,
                             .immediate = d.immediate,
                             .width = uint8_t(d.width),
                             .shift = uint8_t(d.shift)});
        else
          result = constant(d.immediate, at, d.width);
      } else if (d.kind == Kind::kCrc32) {
        result = emit(Node{.op = Op::kCrc32,
                           .inputs = {read(d.rn, false, at), read(d.rm, false, at), kInvalid},
                           .pc = at,
                           .immediate = d.immediate,
                           .width = 32,
                           .access_bytes = uint8_t(d.bytes)});
      } else if (d.kind == Kind::kPcAddress) {
        result = emit(Node{
            .op = Op::kPcAddress, .pc = at, .immediate = d.immediate, .shift = uint8_t(d.shift)});
      } else if (d.kind == Kind::kStructureMemory) {
        // Every access uses the same pre-instruction register snapshot. Stage
        // all loaded vectors before publishing any destination or writeback;
        // earlier stores deliberately remain committed if a later access faults.
        const ValueId base = read(d.rn, true, at);
        const unsigned count = d.imms * d.extend;
        std::array<ValueId, 4> staged{};
        auto empty = [&] {
          return emit(Node{.op = Op::kVectorSplat,
                           .inputs = {constant(0, at), kInvalid, kInvalid},
                           .pc = at,
                           .immediate = 64,
                           .width = 64});
        };
        for (unsigned i = 0; i < count; ++i)
          staged[i] = d.store || d.opcode == 1 ? state[32 + ((d.rd + i) & 31)] : empty();
        unsigned offset = 0;
        if (d.opcode == 0 && d.extend == 1) {
          // LD1/ST1 whole registers need only the established 64/128-bit path.
          for (unsigned i = 0; i < count; ++i) {
            const auto address = imm(Op::kAdd, base, offset);
            auto value = emit(Node{.op = d.store ? Op::kVectorStore : Op::kVectorLoad,
                                   .inputs = {address, d.store ? staged[i] : kInvalid, kInvalid},
                                   .pc = at,
                                   .width = 128,
                                   .access_bytes = uint8_t(d.bytes)},
                              !d.store);
            if (!d.store) staged[i] = value;
            offset += d.bytes;
          }
        } else {
          const unsigned lanes = d.opcode == 0 ? d.bytes * 8 / d.width : 1;
          for (unsigned lane = 0; lane < lanes; ++lane)
            for (unsigned i = 0; i < count; ++i) {
              const unsigned index = d.opcode == 1 ? d.shift : lane;
              const auto address = imm(Op::kAdd, base, offset);
              ValueId input = kInvalid;
              if (d.store)
                input = emit(Node{.op = Op::kVectorExtract,
                                  .inputs = {staged[i], kInvalid, kInvalid},
                                  .pc = at,
                                  .immediate = d.width,
                                  .shift = uint8_t(index)});
              const auto loaded = emit(Node{.op = d.store ? Op::kStore : Op::kLoad,
                                            .inputs = {address, input, kInvalid},
                                            .pc = at,
                                            .access_bytes = uint8_t(d.width / 8)},
                                       !d.store);
              if (!d.store) {
                if (d.opcode == 2)
                  staged[i] = emit(Node{.op = Op::kVectorSplat,
                                        .inputs = {loaded, kInvalid, kInvalid},
                                        .pc = at,
                                        .immediate = d.width,
                                        .width = uint8_t(d.bytes * 8)});
                else
                  staged[i] = emit(Node{.op = Op::kVectorInsert,
                                        .inputs = {staged[i], loaded, kInvalid},
                                        .pc = at,
                                        .immediate = d.width,
                                        .width = 128,
                                        .shift = uint8_t(index)});
              }
              offset += d.width / 8;
            }
        }
        if (!d.store)
          for (unsigned i = 0; i < count; ++i) state[32 + ((d.rd + i) & 31)] = staged[i];
        if (d.writeback)
          state[d.rn] =
              raw(Op::kAdd, base, d.rm == 31 ? constant(offset, at) : read(d.rm, false, at));
      } else if (d.kind == Kind::kThreadPointer) {
        if (d.store)
          state[kThreadPointerSlot] = read(d.rd, false, at);
        else
          result = state[kThreadPointerSlot];
      } else if (d.kind == Kind::kClearExclusive) {
        state[kReservationAddressSlot] = constant(0, at);
      } else if (d.kind == Kind::kExclusiveLoad) {
        const auto address = read(d.rn, true, at);
        emit(Node{.op = Op::kAlignmentCheck,
                  .inputs = {address, kInvalid, kInvalid},
                  .pc = at,
                  .access_bytes = uint8_t(d.bytes)},
             false);
        const auto low = emit(Node{.op = Op::kLoad,
                                   .inputs = {address, kInvalid, kInvalid},
                                   .pc = at,
                                   .access_bytes = uint8_t(std::min(d.bytes, 8u))});
        auto high = state[kReservationHighSlot];
        if (d.bytes == 16)
          high = emit(Node{.op = Op::kLoad,
                           .inputs = {imm(Op::kAdd, address, 8), kInvalid, kInvalid},
                           .pc = at,
                           .access_bytes = 8});
        if (d.opcode) emit(Node{.op = Op::kBarrier, .pc = at, .immediate = 15, .shift = 1}, false);
        state[kReservationAddressSlot] = address;
        state[kReservationLowSlot] = low;
        state[kReservationHighSlot] = high;
        result = d.vector && d.bytes == 8 ? imm(Op::kAnd, low, UINT32_MAX) : low;
        if (d.vector && d.ra != 31) state[d.ra] = d.bytes == 16 ? high : imm(Op::kLsr, low, 32);
      } else if (d.kind == Kind::kExclusiveStore) {
        auto low = read(d.rm, false, at), high = d.vector ? read(d.ra, false, at) : constant(0, at);
        if (d.vector && d.bytes == 8) {
          low = raw(Op::kOr, imm(Op::kAnd, low, UINT32_MAX), imm(Op::kShl, high, 32));
          high = constant(0, at);
        }
        result = emit(Node{.op = Op::kStoreExclusive,
                           .inputs = {read(d.rn, true, at), low, high},
                           .pc = at,
                           .access_bytes = uint8_t(d.bytes),
                           .shift = uint8_t(d.opcode),
                           .reservation_in = {state[kReservationAddressSlot],
                                              state[kReservationLowSlot],
                                              state[kReservationHighSlot]}});
        state[kReservationAddressSlot] = constant(0, at);
      } else if (d.kind == Kind::kAtomic) {
        result = emit(Node{.op = Op::kAtomic,
                           .inputs = {read(d.rn, true, at),
                                      read(d.rm, false, at),
                                      d.opcode == 0 ? read(d.ra, false, at) : constant(0, at)},
                           .pc = at,
                           .immediate = d.opcode,
                           .access_bytes = uint8_t(d.bytes),
                           .shift = uint8_t(d.imms)});
      } else if (d.kind == Kind::kMteMemory) {
        const auto base = read(d.rn, true, at);
        const auto updated = imm(Op::kAdd, base, d.immediate);
        if (d.imms == 0 && d.opcode == 1)
          result = imm(Op::kAnd, read(d.rd, false, at), ~UINT64_C(0x0f00000000000000));
        else if (d.imms == 0 && d.opcode == 3)
          result = constant(0, at);
        else if (d.imms != 0 && (d.opcode == 1 || d.opcode == 3)) {
          // Preserve the runtime's non-MTE compatibility policy for unaligned
          // addresses. Both forms start at a 16-byte granule, including STZ2G
          // at an address that is 16 modulo 32. Every scalar store can fault;
          // all snapshots retain the original base until the final commit.
          const auto start = imm(Op::kAnd, d.postindex ? base : updated, ~UINT64_C(15));
          for (unsigned offset = 0; offset < (d.opcode == 3 ? 32u : 16u); offset += 8)
            emit(Node{.op = Op::kStore,
                      .inputs = {imm(Op::kAdd, start, offset), constant(0, at), kInvalid},
                      .pc = at,
                      .access_bytes = 8},
                 false);
        }
        if (d.writeback) state[d.rn] = updated;
      } else if (d.kind == Kind::kMemory || d.kind == Kind::kPairMemory ||
                 d.kind == Kind::kLiteral) {
        ValueId base = d.kind == Kind::kLiteral ? emit(Node{.op = Op::kPcAddress, .pc = at})
                                                : read(d.rn, true, at),
                offset;
        if (d.indexed) {
          offset = read(d.rm, false, at);
          if (d.extend == 2)
            offset = emit(Node{
                .op = Op::kAnd, .inputs = {offset, constant(UINT32_MAX, at), kInvalid}, .pc = at});
          else if (d.extend == 6)
            offset = emit(Node{.op = Op::kSignExtend,
                               .inputs = {offset, kInvalid, kInvalid},
                               .pc = at,
                               .immediate = 32});
          if (d.shift)
            offset = emit(Node{
                .op = Op::kShl, .inputs = {offset, constant(d.shift, at), kInvalid}, .pc = at});
        } else
          offset = constant(d.immediate, at);
        ValueId address = emit(Node{.op = Op::kAdd, .inputs = {base, offset, kInvalid}, .pc = at});
        ValueId updated_base = address;
        if (d.postindex) address = base;
        ValueId stored = d.store ? (d.vector ? state[32 + d.rd] : read(d.rd, false, at)) : kInvalid;
        const Op memory_op = d.vector ? (d.store ? Op::kVectorStore : Op::kVectorLoad)
                                      : (d.store ? Op::kStore : Op::kLoad);
        if (d.opcode && d.kind == Kind::kMemory && d.store)
          emit(Node{.op = Op::kBarrier, .pc = at, .immediate = 15, .shift = 1}, false);
        result = emit(Node{.op = memory_op,
                           .inputs = {address, stored, kInvalid},
                           .pc = at,
                           .width = uint8_t(d.width),
                           .access_bytes = uint8_t(d.bytes),
                           .signed_load = d.signed_load},
                      !d.store);
        if (d.opcode && d.kind == Kind::kMemory && !d.store)
          emit(Node{.op = Op::kBarrier, .pc = at, .immediate = 15, .shift = 1}, false);
        if (d.kind == Kind::kPairMemory) {
          ValueId second_address = emit(
              Node{.op = Op::kAdd, .inputs = {address, constant(d.bytes, at), kInvalid}, .pc = at});
          ValueId second =
              emit(Node{.op = memory_op,
                        .inputs = {second_address,
                                   d.store ? (d.vector ? state[32 + d.ra] : read(d.ra, false, at))
                                           : kInvalid,
                                   kInvalid},
                        .pc = at,
                        .width = uint8_t(d.width),
                        .access_bytes = uint8_t(d.bytes),
                        .signed_load = d.signed_load},
                   !d.store);
          // Both access snapshots retain the original architectural registers.
          // A failed second load publishes neither result. A first store may
          // already have committed, and is deliberately not rolled back.
          if (!d.store && (d.vector || d.ra != 31)) state[(d.vector ? 32 : 0) + d.ra] = second;
        }
        if (d.writeback) state[d.rn] = updated_base;
      } else if (d.kind == Kind::kRuntime) {
        block.runtime = static_cast<RuntimeOperation>(d.opcode);
        block.runtime_pc = at;
        block.runtime_operand =
            block.runtime == RuntimeOperation::kInvalidateInstructionLine
                ? read(d.rn, false, at)
                : constant(block.runtime == RuntimeOperation::kReadCounter ? d.rd : 0, at);
        // The ABI handler owns this instruction and may reenter translated
        // code, deliver a signal or invalidate the current code object.
        // Publish all state and leave the native activation before tail entry.
        block.successors.push_back(Edge{kInvalid, at, state});
        break;
      } else if (!IsBranch(d.kind)) {
        auto binary = [&](Op op, ValueId lhs, ValueId rhs) {
          return emit(
              Node{.op = op, .inputs = {lhs, rhs, kInvalid}, .pc = at, .width = uint8_t(d.width)});
        };
        auto shift = [&](ValueId input, unsigned kind, unsigned amount) {
          constexpr Op ops[] = {Op::kShl, Op::kLsr, Op::kAsr, Op::kRor};
          return binary(ops[kind], input, constant(amount, at));
        };
        auto extend = [&](ValueId input, unsigned bits) {
          return emit(Node{.op = Op::kSignExtend,
                           .inputs = {input, kInvalid, kInvalid},
                           .pc = at,
                           .immediate = bits,
                           .width = uint8_t(d.width)});
        };
        ValueId lhs = read(d.rn, d.kind == Kind::kImmediate || d.kind == Kind::kExtended, at);
        if (d.kind == Kind::kDivide || d.kind == Kind::kMultiplyHigh) {
          Op op = d.kind == Kind::kDivide ? (d.opcode ? Op::kSignedDivide : Op::kUnsignedDivide)
                                          : (d.opcode ? Op::kMulHighUnsigned : Op::kMulHighSigned);
          result = binary(op, lhs, read(d.rm, false, at));
        } else if (d.kind == Kind::kUnary) {
          constexpr Op ops[] = {Op::kReverseBits,
                                Op::kReverseBytes,
                                Op::kReverseBytes,
                                Op::kReverseBytes,
                                Op::kCountLeadingZeros,
                                Op::kCountLeadingSigns};
          result = emit(Node{.op = ops[d.opcode],
                             .inputs = {lhs, kInvalid, kInvalid},
                             .pc = at,
                             .immediate = d.opcode >= 1 && d.opcode <= 3 ? 8u << d.opcode : 0,
                             .width = uint8_t(d.width)});
        } else if (d.kind == Kind::kMultiplyLong) {
          ValueId rhs = read(d.rm, false, at);
          lhs = d.opcode ? binary(Op::kAnd, lhs, constant(UINT32_MAX, at)) : extend(lhs, 32);
          rhs = d.opcode ? binary(Op::kAnd, rhs, constant(UINT32_MAX, at)) : extend(rhs, 32);
          result = binary(
              d.subtract ? Op::kSub : Op::kAdd, read(d.ra, false, at), binary(Op::kMul, lhs, rhs));
        } else if (d.kind == Kind::kConditionalSelect) {
          ValueId rhs = read(d.rm, false, at);
          if (d.opcode & 2) rhs = binary(Op::kXor, rhs, constant(UINT64_MAX, at));
          if (d.opcode & 1) rhs = binary(Op::kAdd, rhs, constant(1, at));
          result = select(condition(d.condition), lhs, rhs, d.width);
        } else if (d.kind == Kind::kConditionalCompare) {
          ValueId test = condition(d.condition);
          ValueId rhs = d.indexed ? constant(d.rm, at) : read(d.rm, false, at);
          ValueId arithmetic = binary(d.subtract ? Op::kSub : Op::kAdd, lhs, rhs);
          state[kNzcvSlot] =
              select(test, flags(lhs, rhs, arithmetic, kInvalid, false), constant(d.immediate, at));
        } else if (d.kind == Kind::kBitfield) {
          const unsigned bits = d.shift > d.imms ? d.imms + 1 : d.imms - d.shift + 1;
          const unsigned dest = d.shift > d.imms ? d.width - d.shift : 0;
          const uint64_t mask = bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1;
          ValueId field = d.shift > d.imms ? lhs : shift(lhs, 1, d.shift);
          field = d.opcode == 0 ? extend(field, bits) : binary(Op::kAnd, field, constant(mask, at));
          result = dest ? shift(field, 0, dest) : field;
          if (d.opcode == 1)
            result = binary(Op::kOr,
                            result,
                            binary(Op::kAnd, read(d.rd, false, at), constant(~(mask << dest), at)));
        } else if (d.kind == Kind::kExtract) {
          ValueId low = shift(read(d.rm, false, at), 1, d.shift);
          result = d.shift ? binary(Op::kOr, low, shift(lhs, 0, d.width - d.shift)) : low;
        } else if (d.kind == Kind::kVariableShift) {
          constexpr Op ops[] = {Op::kShl, Op::kLsr, Op::kAsr, Op::kRor};
          result = binary(ops[d.shift_type], lhs, read(d.rm, false, at));
        } else {
          const bool immediate = d.kind == Kind::kImmediate || d.kind == Kind::kLogicalImmediate;
          ValueId rhs = immediate ? constant(d.immediate, at) : read(d.rm, false, at);
          if (d.kind == Kind::kExtended) {
            const unsigned bits = std::min(d.width, 8u << (d.extend & 3));
            if (d.extend & 4)
              rhs = extend(rhs, bits);
            else if (bits < 64)
              rhs = binary(Op::kAnd, rhs, constant((uint64_t{1} << bits) - 1, at));
          }
          if (d.shift) rhs = shift(rhs, d.shift_type, d.shift);
          if (d.invert)
            rhs = emit(Node{.op = Op::kNot,
                            .inputs = {rhs, kInvalid, kInvalid},
                            .pc = at,
                            .width = uint8_t(d.width)});
          if (d.kind == Kind::kMultiply) {
            ValueId product = binary(Op::kMul, lhs, rhs);
            result = binary(d.subtract ? Op::kSub : Op::kAdd, read(d.ra, false, at), product);
          } else if (d.kind == Kind::kLogicalImmediate || d.kind == Kind::kLogicalRegister) {
            constexpr Op ops[] = {Op::kAnd, Op::kOr, Op::kXor};
            result = binary(ops[d.opcode == 3 ? 0 : d.opcode], lhs, rhs);
            if (d.set_flags) state[kNzcvSlot] = flags(lhs, rhs, result, kInvalid, true);
          } else {
            ValueId carry = d.kind == Kind::kCarry ? bit(state[kNzcvSlot], 1) : kInvalid;
            result = binary(d.subtract ? Op::kSub : Op::kAdd, lhs, rhs);
            if (carry != kInvalid)
              result = binary(
                  d.subtract ? Op::kSub : Op::kAdd, result, d.subtract ? invert(carry) : carry);
            if (d.set_flags) state[kNzcvSlot] = flags(lhs, rhs, result, carry, false);
          }
        }
      } else {
        if (segment.call_pc && d.is_return) {
          // x30 still holds call_pc + 4: the callee never writes it.
          block.successors.push_back(edge_in(segments[0], segment.call_pc + 4, state));
          break;
        }
        if (d.kind == Kind::kBranchRegister) {
          block.dynamic_target = read(d.rn, false, at);
          block.is_return = d.is_return;
        }
        if (d.link) state[30] = emit(Node{.op = Op::kPcAddress, .pc = at, .immediate = 4});
        if (auto site = sites.find(at); !segment.call_pc && site != sites.end()) {
          const auto& callee = segments[site->second];
          block.successors.push_back(Edge{callee.entry, callee.pc, state});
          break;
        }
        if (d.kind == Kind::kConditionalBranch) {
          block.condition = condition(d.condition);
          block.successors.push_back(edge(at + 4, state));
          block.successors.push_back(edge(d.target, state));
        } else if (d.kind == Kind::kCompareBranch || d.kind == Kind::kTestBranch) {
          block.condition = read(d.rn, false, at);
          if (d.kind == Kind::kTestBranch) block.condition = bit(block.condition, d.shift);
          block.condition_width = d.width;
          block.successors.push_back(edge(d.nonzero ? at + 4 : d.target, state));
          block.successors.push_back(edge(d.nonzero ? d.target : at + 4, state));
        } else if (d.kind == Kind::kBranchRegister)
          block.successors.push_back(Edge{kInvalid, 0, state});
        else
          block.successors.push_back(edge(d.target, state));
        break;
      }
      if (result != kInvalid &&
          ((d.vector && d.kind != Kind::kExclusiveLoad && d.kind != Kind::kExclusiveStore) ||
           d.rd != 31 ||
           (!d.set_flags && (d.kind == Kind::kImmediate || d.kind == Kind::kExtended ||
                             d.kind == Kind::kLogicalImmediate))))
        state[((d.vector && d.kind != Kind::kExclusiveLoad && d.kind != Kind::kExclusiveStore)
                   ? 32
                   : 0) +
              d.rd] = result;
    }
    if (block.successors.empty()) block.successors.push_back(edge(stop, state));
  }
  return {std::move(r), BuildFailure::kNone, end};
}

std::optional<std::string> Verify(const Region& r) {
  if (r.blocks.empty() || r.source.empty() || r.source_begin % 4 ||
      r.source.size() > (UINT64_MAX - r.source_begin) / 4 ||
      r.source_end != r.source_begin + r.source.size() * 4)
    return "invalid source/entry";
  if (!r.entry_count || r.entry_count > r.blocks.size() || r.blocks[0].pc != r.source_begin)
    return "invalid entry blocks";
  for (BlockId b = 0; b < r.entry_count; ++b) {
    const auto& entry = r.blocks[b];
    if (!entry.nodes.empty() || entry.successors.size() != 1 || entry.condition != kInvalid ||
        entry.dynamic_target != kInvalid || entry.runtime != RuntimeOperation::kNone ||
        entry.successors[0].target == kInvalid || entry.successors[0].exit_pc != entry.pc ||
        entry.successors[0].arguments != entry.parameters || entry.pc < r.source_begin ||
        entry.pc >= r.source_end || (b && entry.pc <= r.blocks[b - 1].pc))
      return "invalid entry block";
  }
  std::vector<bool> definitions(r.values.size());
  auto define = [&](ValueId id, Type type, BlockId b, int i) {
    if (id >= r.values.size() || definitions[id]) return false;
    const auto& v = r.values[id];
    if (v.type != type || v.block != b || v.definition != i) return false;
    definitions[id] = true;
    return true;
  };
  // Block-argument SSA requires all cross-block values to travel through an
  // edge. Local availability is therefore sufficient to establish dominance.
  // A value is available in block b when its stamp is b + 1: one array for the
  // whole region, since clearing one per block is quadratic in a large unit.
  std::vector<uint32_t> available(r.values.size());
  for (BlockId b = 0; b < r.blocks.size(); ++b) {
    const auto& block = r.blocks[b];
    const uint32_t here = b + 1;
    auto use = [&](ValueId id, Type type) {
      return id < r.values.size() && available[id] == here && r.values[id].type == type;
    };
    for (unsigned slot = 0; slot < kSlots; ++slot) {
      auto id = block.parameters[slot];
      if (!define(id, SlotType(slot), b, -1)) return "invalid block parameter";
      available[id] = here;
    }
    ValueId effect = block.parameters[kMemorySlot];
    ValueId fp_effect = block.parameters[kFpsrSlot];
    ValueId fp_control = block.parameters[kFpcrSlot];
    for (unsigned i = 0; i < block.nodes.size(); ++i) {
      const auto& n = block.nodes[i];
      if (static_cast<unsigned>(n.op) > static_cast<unsigned>(Op::kStore)) return "invalid opcode";
      if ((n.pc < r.source_begin || n.pc >= r.source_end) &&
          std::none_of(r.inlined.begin(), r.inlined.end(), [&](const auto& range) {
            return n.pc >= range.first && n.pc < range.second;
          }))
        return "invalid guest location";
      if (n.pc % 4) return "invalid guest location";
      const bool vector_result = ResultType(n) == Type::kV128;
      const bool vector_memory = n.op == Op::kVectorLoad || n.op == Op::kVectorStore;
      if (vector_memory || n.op == Op::kVectorInsert) {
        if (n.width != 128) return "invalid vector width";
      } else if (n.op == Op::kVectorAlu) {
        if (n.width != 8 && n.width != 16 && n.width != 32 && n.width != 64 && n.width != 128)
          return "invalid vector width";
      } else if (n.op == Op::kVectorSplat || n.op == Op::kVectorBroadcast) {
        if (n.width != 64 && n.width != 128) return "invalid splat width";
      } else if (n.width != 32 && n.width != 64 &&
                 !(n.op == Op::kFloat && n.fp.operation == FpOperation::kConvert && n.width == 16))
        return "invalid width";
      if (n.op == Op::kVectorInsert || n.op == Op::kVectorExtract || n.op == Op::kVectorSplat ||
          n.op == Op::kVectorBroadcast) {
        if (n.immediate != 8 && n.immediate != 16 && n.immediate != 32 && n.immediate != 64)
          return "invalid lane width";
        if (n.shift >= 128 / n.immediate || (n.op == Op::kVectorSplat && n.shift))
          return "invalid lane index";
        if (n.op == Op::kVectorExtract && n.width != 64) return "invalid extract result";
      }
      if ((n.op == Op::kWriteFpcr || n.op == Op::kWriteFpsr) &&
          (n.width != 32 || n.immediate || n.shift || n.access_bytes))
        return "invalid FP state write";
      if (n.op == Op::kBarrier && (n.immediate > 15 || n.shift > 2 || n.width != 64 ||
                                   n.access_bytes || n.snapshot != kInvalid))
        return "invalid barrier";
      if (n.op == Op::kPcAddress && (n.width != 64 || (n.shift != 0 && n.shift != 12)))
        return "invalid PC address";
      if ((n.op == Op::kMulHighSigned || n.op == Op::kMulHighUnsigned) && n.width != 64)
        return "invalid high multiply width";
      if (n.op == Op::kReverseBytes &&
          ((n.immediate != 16 && n.immediate != 32 && n.immediate != 64) || n.immediate > n.width))
        return "invalid reverse group";
      if (n.op == Op::kCrc32 && (n.width != 32 || n.immediate > 1 || n.shift ||
                                 (n.access_bytes != 1 && n.access_bytes != 2 &&
                                  n.access_bytes != 4 && n.access_bytes != 8)))
        return "invalid CRC semantics";
      if (n.op == Op::kAtomic && (n.width != 64 || n.immediate > 5 || n.shift > 3 || n.signed_load))
        return "invalid atomic semantics";
      if (n.op == Op::kStoreExclusive) {
        if (n.width != 64 || n.immediate || n.shift > 1 || n.signed_load)
          return "invalid exclusive store";
        for (auto id : n.reservation_in)
          if (!use(id, Type::kI64)) return "invalid exclusive monitor input";
      } else if (n.reservation_in != std::array<ValueId, 3>{kInvalid, kInvalid, kInvalid})
        return "monitor on unrelated node";
      if (n.op == Op::kAlignmentCheck && (n.width != 64 || n.immediate || n.shift || n.signed_load))
        return "invalid alignment check";
      if (n.op == Op::kCondition && (n.immediate >= 16 || n.width != 64))
        return "invalid condition code";
      if (n.op == Op::kInsert16 && (n.shift % 16 || n.shift >= n.width)) return "invalid insert";
      if (n.op == Op::kSignExtend && (n.immediate == 0 || n.immediate > n.width))
        return "invalid extension width";
      if (n.signed_load && (n.op != Op::kLoad || n.access_bytes * 8 >= n.width))
        return "invalid signed access";
      for (unsigned j = 0; j < InputCount(n.op); ++j)
        if (!use(n.inputs[j],
                 ((n.op == Op::kFloat || n.op == Op::kVectorAlu) ||
                  (n.op == Op::kVectorStore && j == 1) ||
                  ((n.op == Op::kVectorInsert || n.op == Op::kVectorExtract ||
                    n.op == Op::kVectorBroadcast) &&
                   j == 0))
                     ? Type::kV128
                     : Type::kI64))
          return "use before definition/type mismatch";
      for (unsigned j = InputCount(n.op); j < n.inputs.size(); ++j)
        if (n.inputs[j] != kInvalid) return "unexpected operand";
      if (n.op == Op::kVectorAlu) {
        const auto op = n.vector_op;
        using V = VectorOperation;
        if (op <= V::kNone || op >= V::kCount ||
            (n.immediate != 8 && n.immediate != 16 && n.immediate != 32 && n.immediate != 64) ||
            n.immediate > n.width ||
            (n.width < 64 && (!VectorSaturates(op) || n.width != n.immediate)) || n.access_bytes ||
            n.signed_load)
          return "invalid vector semantics";
        if ((VectorPairLong(op) || VectorLongSum(op)) &&
            (n.immediate == 64 || (VectorLongSum(op) && n.width == 64 && n.immediate == 32)))
          return "invalid long pair/reduction width";
        if ((op == V::kSqdmulh || op == V::kSqrdmulh) && n.immediate != 16 && n.immediate != 32)
          return "invalid saturating multiply element";
        if ((op == V::kSdot || op == V::kUdot) && n.immediate != 32) return "invalid dot element";
        if ((op == V::kPmul && n.immediate != 8) ||
            ((op == V::kPmull || op == V::kPmull2) &&
             ((n.immediate != 8 && n.immediate != 64) || n.width != 128)))
          return "invalid polynomial multiply shape";
        if (VectorAes(op) && (n.immediate != 8 || n.width != 128)) return "invalid AES shape";
        if (VectorHighNarrow(op) && n.shift != n.immediate) return "invalid high-narrow shift";
        if (VectorWiden(op) || VectorNarrow(op)) {
          const bool xtn = op == V::kXtn || op == V::kXtn2 || op == V::kSqxtn || op == V::kSqxtn2 ||
                           op == V::kUqxtn || op == V::kUqxtn2 || op == V::kSqxtun ||
                           op == V::kSqxtun2;
          if (n.immediate == 64 || (VectorWiden(op) && n.width != 128) ||
              (VectorNarrow(op) && n.width != (VectorHighHalf(op) ? 128 : 64) &&
               !(VectorSaturatingNarrow(op) && !VectorHighHalf(op) && n.width == n.immediate)) ||
              (WideAction(op) == VectorWideAction::Shift &&
               (n.shift > n.immediate || (n.shift == n.immediate && !VectorUnsignedWide(op)))) ||
              (VectorWiden(op) && WideAction(op) != VectorWideAction::Shift && n.shift) ||
              (xtn && n.shift) || (VectorNarrow(op) && !xtn && (!n.shift || n.shift > n.immediate)))
            return "invalid widening/narrowing vector semantics";
        } else {
          const bool extra = op == V::kShadd || op == V::kUhadd || op == V::kSrhadd ||
                             op == V::kUrhadd || op == V::kShsub || op == V::kUhsub ||
                             op == V::kSabd || op == V::kUabd || op == V::kSaba || op == V::kUaba ||
                             op == V::kSmaxp || op == V::kSminp || op == V::kUmaxp ||
                             op == V::kUminp;
          if ((extra && n.immediate == 64) ||
              ((VectorReduction(op) || op == V::kAddp) && n.width <= n.immediate) ||
              (VectorReduction(op) && n.immediate == 64 && op != V::kAddv) ||
              (VectorReduction(op) && n.immediate == 32 && n.width == 64))
            return "invalid vector pair/reduction width";
          const bool left = op == V::kShl || op == V::kSli || VectorSaturatingShiftImmediate(op);
          const bool right = op == V::kLsr || op == V::kAsr || op == V::kRlsr || op == V::kRasr ||
                             op == V::kLsra || op == V::kAsra || op == V::kRlsra ||
                             op == V::kRasra || op == V::kSri;
          const bool permute = op == V::kZip1 || op == V::kZip2 || op == V::kUzp1 ||
                               op == V::kUzp2 || op == V::kTrn1 || op == V::kTrn2;
          if ((left && n.shift >= n.immediate) || (right && (!n.shift || n.shift > n.immediate)) ||
              (op == V::kExt && (n.immediate != 8 || n.shift >= n.width / 8)) ||
              (op == V::kTable && (n.immediate != 8 || (n.shift != 16 && n.shift != 32))) ||
              (op == V::kReverse &&
               ((n.shift != 2 && n.shift != 4 && n.shift != 8) || n.immediate >= n.shift * 8)) ||
              (!left && !right && op != V::kExt && op != V::kReverse && op != V::kTable &&
               n.shift) ||
              (permute && n.width <= n.immediate) ||
              ((op == V::kCnt || op == V::kRbit || op == V::kNot) && n.immediate != 8) ||
              ((op == V::kClz || op == V::kCls || op == V::kMul || op == V::kMla ||
                op == V::kMls) &&
               n.immediate == 64))
            return "invalid vector width/shift";
        }
      } else if (n.vector_op != VectorOperation::kNone)
        return "vector operation on other node";
      if (n.op == Op::kFloat) {
        const auto& f = n.fp;
        if (f.operation == FpOperation::kNone || f.operation > FpOperation::kCompareFlags ||
            (f.lanes != 1 && f.lanes != 2 && f.lanes != 4) || f.lanes * n.width > 128 ||
            f.element >= 128 / n.width || (!f.indexed && f.element) || n.immediate || n.shift ||
            n.access_bytes ||
            (f.pair && (f.indexed || f.zero || f.absolute ||
                        (f.operation != FpOperation::kAdd && f.operation != FpOperation::kMax &&
                         f.operation != FpOperation::kMin && f.operation != FpOperation::kMaxNum &&
                         f.operation != FpOperation::kMinNum))))
          return "invalid FP semantics";
        if ((f.indexed && f.operation != FpOperation::kMul && f.operation != FpOperation::kFma &&
             f.operation != FpOperation::kFms) ||
            (f.absolute && f.operation != FpOperation::kGt && f.operation != FpOperation::kGe) ||
            (f.zero && f.operation != FpOperation::kCompareFlags &&
             (f.operation < FpOperation::kEq || f.operation > FpOperation::kLe)))
          return "invalid FP operand mode";
        if ((f.general &&
             ((f.operation != FpOperation::kToInt && f.operation != FpOperation::kCompareFlags) ||
              f.lanes != 1)) ||
            (f.int_width != 32 && f.int_width != 64) ||
            (f.uns && f.operation != FpOperation::kToInt && f.operation != FpOperation::kFromInt) ||
            (f.exact && f.operation != FpOperation::kRound &&
             f.operation != FpOperation::kCompareFlags) ||
            f.rounding > 5 ||
            (f.rounding && f.operation != FpOperation::kRound &&
             f.operation != FpOperation::kToInt) ||
            (f.operation == FpOperation::kToInt && f.rounding == 5) ||
            (f.fractional && f.operation != FpOperation::kFromInt &&
             (f.operation != FpOperation::kToInt || f.rounding != 3)) ||
            f.fractional >
                ((f.from_general || f.operation == FpOperation::kToInt) ? f.int_width : n.width) ||
            (f.operation == FpOperation::kToInt && !f.general && f.int_width != n.width))
          return "invalid FP conversion/rounding";
        if (f.reduction &&
            (n.width != 32 || f.lanes != 1 || f.general || f.from_general || f.pair || f.indexed ||
             f.zero || f.absolute || f.uns || f.exact || f.rounding || f.fractional ||
             f.negate_addend || f.conditional ||
             (f.operation != FpOperation::kMin && f.operation != FpOperation::kMax &&
              f.operation != FpOperation::kMinNum && f.operation != FpOperation::kMaxNum)))
          return "invalid FP reduction";
        if (f.operation == FpOperation::kCompareFlags) {
          if (!f.general || f.lanes != 1 || (f.conditional && f.zero) || f.fallback_nzcv > 15 ||
              (!f.conditional && f.fallback_nzcv))
            return "invalid FP comparison";
        } else if (f.conditional || f.fallback_nzcv)
          return "FP predicate on other operation";
        if (f.operation == FpOperation::kConvert) {
          if ((f.output_width != 16 && f.output_width != 32 && f.output_width != 64) ||
              f.output_width == n.width || f.lanes * f.output_width > 128 || f.general ||
              f.from_general || f.indexed || f.pair || f.absolute || f.zero || f.uns || f.exact ||
              f.rounding || f.fractional || f.negate_addend ||
              (f.lanes > 1 && (std::max<unsigned>(n.width, f.output_width) !=
                                   2 * std::min<unsigned>(n.width, f.output_width) ||
                               f.lanes * std::max<unsigned>(n.width, f.output_width) != 128)) ||
              (f.high && f.lanes == 1))
            return "invalid FP precision conversion";
        } else if (f.output_width || f.high)
          return "precision fields on other FP operation";
        if (f.from_general && (f.operation != FpOperation::kFromInt || f.lanes != 1 || f.general ||
                               f.indexed || f.pair || f.negate_addend))
          return "invalid general integer FP source";
        if (f.negate_addend &&
            (f.lanes != 1 || f.indexed || f.pair || f.general ||
             (f.operation != FpOperation::kFma && f.operation != FpOperation::kFms)))
          return "invalid fused addend negation";
        if (n.fpcr_in != fp_control) return "broken FP control order";
        if (n.fpsr_in != fp_effect) return "broken FP status order";
        if (!use(n.fpcr_in, Type::kI64) || !use(n.fpsr_in, Type::kI64))
          return "unavailable FP environment";
        if (!define(n.fpsr_out, Type::kI64, b, i)) return "invalid FP status result";
        available[n.fpsr_out] = here;
        fp_effect = n.fpsr_out;
      } else if (n.op == Op::kVectorAlu && VectorSaturates(n.vector_op)) {
        if (n.fp != FpDescriptor{} || n.fpcr_in != kInvalid) return "FP control on saturation";
        if (n.fpsr_in != fp_effect || !use(n.fpsr_in, Type::kI64))
          return "broken saturation status order";
        if (!define(n.fpsr_out, Type::kI64, b, i)) return "invalid saturation status result";
        available[n.fpsr_out] = here;
        fp_effect = n.fpsr_out;
      } else if (n.fp != FpDescriptor{} || n.fpcr_in != kInvalid || n.fpsr_in != kInvalid ||
                 n.fpsr_out != kInvalid)
        return "FP effect on non-FP node";
      if (HasMemoryEffect(n.op)) {
        if (IsMemory(n.op) &&
            (n.access_bytes != 1 && n.access_bytes != 2 && n.access_bytes != 4 &&
             n.access_bytes != 8 &&
             !((vector_memory || n.op == Op::kStoreExclusive || n.op == Op::kAlignmentCheck) &&
               n.access_bytes == 16)))
          return "invalid memory width";
        if (n.memory_in != effect || !use(n.memory_in, Type::kMemory) ||
            (IsMemory(n.op) && n.snapshot >= r.snapshots.size()))
          return "broken memory order/snapshot";
        if (IsMemory(n.op)) {
          const auto& snap = r.snapshots[n.snapshot];
          if (snap.values[kFpcrSlot] != fp_control || snap.values[kFpsrSlot] != fp_effect)
            return "snapshot loses FP state";
          if (snap.pc != n.pc || snap.values[kMemorySlot] != effect)
            return "wrong pre-access state";
          for (unsigned slot = 0; slot < kSlots; ++slot)
            if (!use(snap.values[slot], SlotType(slot))) return "unavailable recovery value";
        }
        if (!define(n.memory_out, Type::kMemory, b, i)) return "invalid effect definition";
        available[n.memory_out] = here;
        effect = n.memory_out;
      } else if (n.memory_in != kInvalid || n.memory_out != kInvalid || n.snapshot != kInvalid)
        return "effect on pure operation";
      if (HasResult(n.op)) {
        if (!define(n.output, vector_result ? Type::kV128 : Type::kI64, b, i))
          return "invalid result definition";
        available[n.output] = here;
        if (n.op == Op::kWriteFpcr) fp_control = n.output;
        if (n.op == Op::kWriteFpsr) fp_effect = n.output;
      } else if (n.output != kInvalid)
        return "effect-only operation has scalar result";
    }
    if (block.runtime != RuntimeOperation::kNone) {
      if (block.runtime > RuntimeOperation::kInvalidateInstructionLine ||
          !use(block.runtime_operand, Type::kI64) || block.dynamic_target != kInvalid ||
          block.condition != kInvalid || block.successors.size() != 1 ||
          block.successors[0].target != kInvalid ||
          block.runtime_pc != block.successors[0].exit_pc || block.runtime_pc < block.pc ||
          block.runtime_pc >= r.source_end || block.runtime_pc % 4)
        return "invalid runtime terminator";
    } else if (block.runtime_operand != kInvalid || block.runtime_pc)
      return "runtime fields on ordinary block";
    if (block.is_return && block.dynamic_target == kInvalid) return "return hint without target";
    if (block.dynamic_target != kInvalid &&
        (!use(block.dynamic_target, Type::kI64) || block.condition != kInvalid ||
         block.successors.size() != 1 || block.successors[0].target != kInvalid))
      return "invalid indirect terminator";
    if (block.successors.size() != (block.condition == kInvalid ? 1u : 2u))
      return "invalid terminator";
    if (block.condition != kInvalid &&
        (!use(block.condition, Type::kI64) ||
         (block.condition_width != 32 && block.condition_width != 64)))
      return "invalid condition";
    for (const auto& edge : block.successors) {
      if (edge.target != kInvalid &&
          (edge.target < r.entry_count || edge.target >= r.blocks.size()))
        return "invalid successor";
      if (edge.exit_pc % 4) return "unaligned successor";
      if (edge.target != kInvalid && r.blocks[edge.target].pc != edge.exit_pc)
        return "successor PC mismatch";
      for (unsigned slot = 0; slot < kSlots; ++slot)
        if (!use(edge.arguments[slot], SlotType(slot))) return "unavailable edge argument";
      if (edge.arguments[kFpcrSlot] != fp_control) return "edge loses FP control";
      if (edge.arguments[kFpsrSlot] != fp_effect) return "edge loses FP status effects";
      if (edge.arguments[kMemorySlot] != effect) return "edge loses memory effects";
    }
  }
  if (std::find(definitions.begin(), definitions.end(), false) != definitions.end())
    return "undefined value";
  return std::nullopt;
}

ExecuteResult Execute(const Region& r,
                      GuestState& state,
                      Memory& memory,
                      uint64_t budget,
                      unsigned entry) {
  if (Verify(r) || entry >= r.entry_count) return {ExecuteStatus::kInvalidIR};
  for (const auto& b : r.blocks)
    for (const auto& n : b.nodes)
      if (n.op == Op::kFloat) return {ExecuteStatus::kUnsupportedFloatingPoint};
  std::vector<Bits> values(r.values.size());
  auto materialize = [&](const StateValues& snapshot, uint64_t pc) {
    for (unsigned s = 0; s < kStateSlots; ++s) state.slots[s] = values[snapshot[s]];
    state.pc = pc;
  };
  for (unsigned s = 0; s < kStateSlots; ++s) values[r.blocks[entry].parameters[s]] = state.slots[s];
  BlockId current = entry;
  for (uint64_t steps = 0; steps < budget; ++steps) {
    const auto& block = r.blocks[current];
    for (const auto& n : block.nodes) {
      uint64_t result = 0;
      Bits vector_result{};
      auto input = [&](unsigned i) { return values[n.inputs[i]].low; };
      switch (n.op) {
        case Op::kFloat:
          return {ExecuteStatus::kUnsupportedFloatingPoint};
        case Op::kConstant:
          result = n.immediate;
          break;
        case Op::kWriteFpcr:
        case Op::kWriteFpsr:
          result = input(0) & UINT32_MAX;
          break;
        case Op::kInsert16:
          result = (input(0) & ~(uint64_t{0xffff} << n.shift)) | n.immediate;
          break;
        case Op::kAdd:
          result = input(0) + input(1);
          break;
        case Op::kSub:
          result = input(0) - input(1);
          break;
        case Op::kCondition: {
          const uint64_t f = input(0);
          const bool nbit = f & 8, z = f & 4, c = f & 2, v = f & 1;
          switch (n.immediate >> 1) {
            case 0:
              result = z;
              break;
            case 1:
              result = c;
              break;
            case 2:
              result = nbit;
              break;
            case 3:
              result = v;
              break;
            case 4:
              result = c && !z;
              break;
            case 5:
              result = nbit == v;
              break;
            case 6:
              result = nbit == v && !z;
              break;
            default:
              result = 1;
              break;
          }
          if ((n.immediate & 1) && n.immediate != 15) result ^= 1;
          break;
        }
        case Op::kAddFlags:
        case Op::kSubFlags:
        case Op::kLogicalFlags: {
          const uint64_t mask = n.width == 32 ? UINT32_MAX : UINT64_MAX;
          const uint64_t lhs = input(0) & mask;
          const bool logical = n.op == Op::kLogicalFlags, sub = n.op == Op::kSubFlags;
          const uint64_t rhs = logical ? 0 : input(1) & mask;
          const uint64_t value = logical ? lhs : (sub ? lhs - rhs : lhs + rhs) & mask;
          const uint64_t carry = !logical && (sub ? lhs >= rhs : value < lhs);
          const uint64_t overflow =
              logical ? 0
                      : (((lhs ^ value) & (sub ? lhs ^ rhs : ~(lhs ^ rhs))) >> (n.width - 1)) & 1;
          result = ((value >> (n.width - 1)) << 3) | ((value == 0) << 2) | (carry << 1) | overflow;
          break;
        }
        case Op::kUlt:
        case Op::kEqual: {
          const uint64_t mask = n.width == 32 ? UINT32_MAX : UINT64_MAX;
          result = n.op == Op::kUlt ? (input(0) & mask) < (input(1) & mask)
                                    : (input(0) & mask) == (input(1) & mask);
          break;
        }
        case Op::kSelect:
          result = input(0) ? input(1) : input(2);
          break;
        case Op::kAnd:
          result = input(0) & input(1);
          break;
        case Op::kOr:
          result = input(0) | input(1);
          break;
        case Op::kXor:
          result = input(0) ^ input(1);
          break;
        case Op::kNot:
          result = ~input(0);
          break;
        case Op::kCrc32: {
          uint32_t crc = uint32_t(input(0));
          uint64_t message = input(1);
          const uint32_t polynomial = n.immediate ? 0x82f63b78u : 0xedb88320u;
          for (unsigned i = 0; i < n.access_bytes * 8; ++i) {
            crc = (crc >> 1) ^ ((0u - ((crc ^ uint32_t(message)) & 1)) & polynomial);
            message >>= 1;
          }
          result = crc;
          break;
        }
        case Op::kMul:
          result = input(0) * input(1);
          break;
        case Op::kMulHighUnsigned:
          result = (__uint128_t{input(0)} * input(1)) >> 64;
          break;
        case Op::kMulHighSigned:
          result = static_cast<__uint128_t>(__int128_t{std::bit_cast<int64_t>(input(0))} *
                                            std::bit_cast<int64_t>(input(1))) >>
                   64;
          break;
        case Op::kSignedDivide:
        case Op::kUnsignedDivide: {
          const uint64_t mask = n.width == 32 ? UINT32_MAX : UINT64_MAX;
          const uint64_t a = input(0) & mask, b = input(1) & mask;
          const bool neg_a = n.op == Op::kSignedDivide && (a >> (n.width - 1));
          const bool neg_b = n.op == Op::kSignedDivide && (b >> (n.width - 1));
          const uint64_t mag_a = neg_a ? (-a & mask) : a, mag_b = neg_b ? (-b & mask) : b;
          result = mag_b ? mag_a / mag_b : 0;
          if (neg_a != neg_b) result = -result;
          break;
        }
        case Op::kReverseBits:
          for (unsigned i = 0; i < n.width; ++i)
            result |= ((input(0) >> i) & 1) << (n.width - 1 - i);
          break;
        case Op::kReverseBytes:
          for (unsigned i = 0; i < n.width; i += 8) {
            unsigned target = (i / n.immediate) * n.immediate + n.immediate - 8 - i % n.immediate;
            result |= ((input(0) >> i) & 255) << target;
          }
          break;
        case Op::kCountLeadingZeros:
        case Op::kCountLeadingSigns: {
          const uint64_t mask = n.width == 32 ? UINT32_MAX : UINT64_MAX;
          uint64_t v = input(0) & mask;
          if (n.op == Op::kCountLeadingSigns && (v >> (n.width - 1))) v ^= mask;
          result = std::countl_zero(v) - (64 - n.width);
          if (n.op == Op::kCountLeadingSigns) --result;
          break;
        }
        case Op::kPcAddress:
          result = (n.shift ? n.pc & ~uint64_t{4095} : n.pc) + n.immediate;
          break;
        case Op::kSignExtend: {
          const uint64_t sign = uint64_t{1} << (n.immediate - 1);
          result = ((input(0) & (sign | (sign - 1))) ^ sign) - sign;
          break;
        }
        case Op::kShl:
        case Op::kLsr:
        case Op::kAsr:
        case Op::kRor: {
          const unsigned amount = input(1) & (n.width - 1);
          const uint64_t mask = n.width == 64 ? UINT64_MAX : UINT32_MAX;
          const uint64_t v = input(0) & mask;
          if (n.op == Op::kShl)
            result = v << amount;
          else if (n.op == Op::kLsr)
            result = v >> amount;
          else if (n.op == Op::kRor)
            result = amount ? (v >> amount) | (v << (n.width - amount)) : v;
          else {
            result = v >> amount;
            if (amount && (v & (uint64_t{1} << (n.width - 1))))
              result |= mask << (n.width - amount);
          }
          break;
        }
        case Op::kVectorAlu: {
          using V = VectorOperation;
          const auto op = n.vector_op;
          if (VectorAes(op)) {
            const auto source = values[n.inputs[0]];
            uint8_t bytes[16]{};
            auto read = [&](unsigned i) {
              return uint8_t((i < 8 ? source.low : source.high) >> ((i % 8) * 8));
            };
            if (op == V::kAesSubShift || op == V::kAesInvSubShift) {
              const unsigned inverse = op == V::kAesInvSubShift;
              for (unsigned i = 0; i < 16; ++i)
                bytes[i] = kAesTables[inverse][read(kAesRows[inverse][i])];
            } else {
              constexpr uint8_t coefficients[2][4] = {{2, 3, 1, 1}, {14, 11, 13, 9}};
              const unsigned inverse = op == V::kAesInvMix;
              for (unsigned column = 0; column < 4; ++column)
                for (unsigned row = 0; row < 4; ++row)
                  for (unsigned j = 0; j < 4; ++j)
                    bytes[column * 4 + row] ^=
                        AesMultiply(read(column * 4 + j), coefficients[inverse][(j + 4 - row) % 4]);
            }
            for (unsigned i = 0; i < 16; ++i)
              (i < 8 ? vector_result.low : vector_result.high) |= uint64_t(bytes[i])
                                                                  << ((i % 8) * 8);
            break;
          }
          if (op == V::kPmul || op == V::kPmull || op == V::kPmull2) {
            const unsigned bits = n.immediate;
            const bool wide = op != V::kPmul, high = op == V::kPmull2;
            const unsigned lanes = wide ? 64 / bits : n.width / bits,
                           outbits = wide ? bits * 2 : bits;
            auto read = [&](unsigned arg, unsigned lane) {
              const auto source = values[n.inputs[arg]];
              const unsigned bit = lane * bits + (high ? 64 : 0);
              return ((bit < 64 ? source.low : source.high) >> (bit % 64)) &
                     (bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1);
            };
            for (unsigned lane = 0; lane < lanes; ++lane) {
              const uint64_t a = read(0, lane), b = read(1, lane);
              __uint128_t product = 0;
              for (unsigned bit = 0; bit < bits; ++bit)
                if ((b >> bit) & 1) product ^= __uint128_t(a) << bit;
              if (outbits == 128) {
                vector_result = {uint64_t(product), uint64_t(product >> 64)};
              } else {
                const unsigned pos = lane * outbits;
                const uint64_t mask = (uint64_t{1} << outbits) - 1;
                (pos < 64 ? vector_result.low : vector_result.high) |= (uint64_t(product) & mask)
                                                                       << (pos % 64);
              }
            }
            break;
          }
          if (VectorPairLong(op) || VectorLongSum(op)) {
            const unsigned bits = n.immediate, outbits = bits * 2, lanes = n.width / bits;
            const bool uns = op == V::kUaddlp || op == V::kUadalp || op == V::kUaddlv;
            const uint64_t inmask = (uint64_t{1} << bits) - 1;
            const uint64_t outmask = outbits == 64 ? UINT64_MAX : (uint64_t{1} << outbits) - 1;
            auto lane = [&](unsigned i) -> __int128 {
              const auto v = values[n.inputs[0]];
              const unsigned bit = i * bits;
              uint64_t x = ((bit < 64 ? v.low : v.high) >> (bit % 64)) & inmask;
              return !uns && (x & (uint64_t{1} << (bits - 1))) ? __int128(x) - (__int128{1} << bits)
                                                               : __int128(x);
            };
            if (VectorLongSum(op)) {
              __int128 total = 0;
              for (unsigned i = 0; i < lanes; ++i) total += lane(i);
              vector_result.low = uint64_t(total) & outmask;
            } else
              for (unsigned i = 0; i < lanes / 2; ++i) {
                const unsigned bit = i * outbits;
                __int128 total = lane(i * 2) + lane(i * 2 + 1);
                if (VectorAccumulate(op)) {
                  const auto v = values[n.inputs[2]];
                  total += ((bit < 64 ? v.low : v.high) >> (bit % 64)) & outmask;
                }
                (bit < 64 ? vector_result.low : vector_result.high) |= (uint64_t(total) & outmask)
                                                                       << (bit % 64);
              }
            break;
          }
          if (VectorWiden(op) || VectorNarrow(op)) {
            const unsigned bits = n.immediate, lanes = n.width < 64 ? 1 : 64 / bits;
            bool saturated = false;
            const bool high = VectorHighHalf(op), widen = VectorWiden(op);
            auto read = [&](unsigned arg, unsigned index, unsigned width) {
              const auto v = values[n.inputs[arg]];
              const unsigned bit = index * width;
              const uint64_t mask = width == 64 ? UINT64_MAX : (uint64_t{1} << width) - 1;
              return ((bit < 64 ? v.low : v.high) >> (bit % 64)) & mask;
            };
            auto sign = [&](uint64_t v, unsigned width) -> __int128 {
              return v & (uint64_t{1} << (width - 1)) ? __int128(v) - (__int128{1} << width) : v;
            };
            if (!widen && high) vector_result.low = values[n.inputs[2]].low;
            for (unsigned i = 0; i < lanes; ++i) {
              const unsigned outbits = widen ? bits * 2 : bits;
              const uint64_t mask = outbits == 64 ? UINT64_MAX : (uint64_t{1} << outbits) - 1;
              __int128 value;
              if (widen) {
                const bool uns = VectorUnsignedWide(op), widefirst = VectorWideInput(op);
                const uint64_t x =
                    read(0, widefirst ? i : i + (high ? lanes : 0), widefirst ? bits * 2 : bits);
                const uint64_t y = read(1, i + (high ? lanes : 0), bits);
                const __int128 av = uns ? __int128(x) : sign(x, widefirst ? bits * 2 : bits);
                const __int128 bv = uns ? __int128(y) : sign(y, bits);
                const __int128 acc = read(2, i, bits * 2);
                switch (WideAction(op)) {
                  case VectorWideAction::Shift:
                    value = av * (__int128{1} << n.shift);
                    break;
                  case VectorWideAction::Add:
                    value = av + bv;
                    break;
                  case VectorWideAction::Sub:
                    value = av - bv;
                    break;
                  case VectorWideAction::Mul:
                    value = av * bv;
                    break;
                  case VectorWideAction::Mla:
                    value = acc + av * bv;
                    break;
                  case VectorWideAction::Mls:
                    value = acc - av * bv;
                    break;
                  case VectorWideAction::Abs:
                    value = av > bv ? av - bv : bv - av;
                    break;
                  case VectorWideAction::AbsAcc:
                    value = acc + (av > bv ? av - bv : bv - av);
                    break;
                  default:
                    value = 0;
                    break;
                }
              } else {
                uint64_t src = read(0, i, bits * 2);
                if (VectorHighNarrow(op)) {
                  const auto rhs = read(1, i, bits * 2);
                  const bool sub =
                      op == V::kSubhn || op == V::kSubhn2 || op == V::kRsubhn || op == V::kRsubhn2;
                  src = sub ? src - rhs : src + rhs;
                  if (bits < 32) src &= (uint64_t{1} << (bits * 2)) - 1;
                }
                value = VectorSaturatingNarrow(op) && !VectorNarrowUnsignedInput(op)
                            ? sign(src, bits * 2)
                            : __int128(src);
                if (VectorNarrowRounding(op)) value += __int128{1} << (n.shift - 1);
                value >>= n.shift;
                if (VectorSaturatingNarrow(op)) {
                  const bool uns = VectorNarrowUnsignedOutput(op);
                  const __int128 lo = uns ? 0 : -(__int128{1} << (bits - 1));
                  const __int128 hi = (__int128{1} << (bits - !uns)) - 1;
                  saturated |= value < lo || value > hi;
                  value = std::max(lo, std::min(hi, value));
                }
              }
              const unsigned bit = i * outbits + (!widen && high ? 64 : 0);
              (bit < 64 ? vector_result.low : vector_result.high) |= (uint64_t(value) & mask)
                                                                     << (bit % 64);
            }
            if (VectorSaturatingNarrow(op))
              values[n.fpsr_out] = {values[n.fpsr_in].low | (saturated ? uint64_t{1} << 27 : 0), 0};
            break;
          }
          const unsigned bits = n.immediate, lanes = n.width / bits;
          const uint64_t mask = bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1;
          const uint64_t sign = uint64_t{1} << (bits - 1);
          auto lane = [&](unsigned arg, unsigned i) {
            const auto& v = values[n.inputs[arg]];
            return ((i * bits < 64 ? v.low : v.high) >> ((i * bits) % 64)) & mask;
          };
          auto signed_value = [&](uint64_t v) -> __int128 {
            return v & sign ? __int128(v) - (__int128{1} << bits) : v;
          };
          bool saturated = false;
          auto clamp = [&](const __int128 value, bool uns) -> uint64_t {
            const __int128 lo = uns ? 0 : -(__int128{1} << (bits - 1));
            const __int128 hi = uns ? __int128(mask) : (__int128{1} << (bits - 1)) - 1;
            saturated |= value < lo || value > hi;
            return std::min(hi, std::max(lo, value));
          };
          for (unsigned i = 0; i < (VectorReduction(op) ? 1 : lanes); ++i) {
            const uint64_t a = lane(0, i), b = lane(1, i), c = lane(2, i);
            uint64_t v = 0;
            switch (op) {
              case V::kSqshlImmediate:
              case V::kUqshlImmediate:
              case V::kSqshluImmediate:
                v = clamp((op == V::kUqshlImmediate ? __int128(a) : signed_value(a)) *
                              (__int128{1} << n.shift),
                          op != V::kSqshlImmediate);
                break;
              case V::kSqrshl:
              case V::kSqshl:
              case V::kUqrshl:
              case V::kUqshl:
              case V::kSshl:
              case V::kUshl:
              case V::kSrshl:
              case V::kUrshl: {
                const int count = int(b & 255) - ((b & 128) ? 256 : 0);
                const bool arithmetic =
                    op == V::kSshl || op == V::kSrshl || op == V::kSqshl || op == V::kSqrshl;
                const bool rounding =
                    op == V::kSrshl || op == V::kUrshl || op == V::kSqrshl || op == V::kUqrshl;
                if (count >= 0) {
                  if (VectorSaturatingVariableShift(op)) {
                    if (unsigned(count) >= bits)
                      v = a ? clamp(arithmetic && (a & sign) ? -(__int128{1} << bits)
                                                             : (__int128{1} << bits),
                                    !arithmetic)
                            : 0;
                    else
                      v = clamp(
                          (arithmetic ? signed_value(a) : __int128(a)) * (__int128{1} << count),
                          !arithmetic);
                  } else
                    v = unsigned(count) >= bits ? 0 : a << count;
                } else {
                  const unsigned right = -count;
                  if (rounding) {
                    if (right > bits)
                      v = 0;
                    else
                      v = ((arithmetic ? signed_value(a) : __int128(a)) +
                           (__int128{1} << (right - 1))) >>
                          right;
                  } else if (arithmetic)
                    v = signed_value(a) >> std::min(right, bits - 1);
                  else
                    v = right >= bits ? 0 : a >> right;
                }
                break;
              }
              case V::kSdot:
              case V::kUdot: {
                int64_t sum = c;
                for (unsigned j = 0; j < 4; ++j) {
                  int x = (a >> (j * 8)) & 255, y = (b >> (j * 8)) & 255;
                  if (op == V::kSdot) {
                    x -= x & 128 ? 256 : 0;
                    y -= y & 128 ? 256 : 0;
                  }
                  sum += x * y;
                }
                v = sum;
                break;
              }
              case V::kTable:
                v = c < n.shift ? lane(c >= 16 ? 1 : 0, c % 16) : 0;
                break;
              case V::kSqdmulh:
              case V::kSqrdmulh: {
                const __int128 product = 2 * signed_value(a) * signed_value(b);
                const __int128 bias = op == V::kSqrdmulh ? (__int128{1} << (bits - 1)) : 0;
                v = clamp((product + bias) >> bits, false);
                break;
              }
              case V::kShadd:
                v = (signed_value(a) + signed_value(b)) >> 1;
                break;
              case V::kUhadd:
                v = (__int128(a) + b) >> 1;
                break;
              case V::kSrhadd:
                v = (signed_value(a) + signed_value(b) + 1) >> 1;
                break;
              case V::kUrhadd:
                v = (__int128(a) + b + 1) >> 1;
                break;
              case V::kShsub:
                v = (signed_value(a) - signed_value(b)) >> 1;
                break;
              case V::kUhsub:
                v = (__int128(a) - b) >> 1;
                break;
              case V::kSabd:
              case V::kSaba: {
                const auto difference = signed_value(a) - signed_value(b);
                v = (difference < 0 ? -difference : difference) + (op == V::kSaba ? c : 0);
                break;
              }
              case V::kUabd:
              case V::kUaba:
                v = (a > b ? a - b : b - a) + (op == V::kUaba ? c : 0);
                break;
              case V::kAddp:
              case V::kSmaxp:
              case V::kSminp:
              case V::kUmaxp:
              case V::kUminp: {
                const unsigned arg = i / (lanes / 2), index = (i % (lanes / 2)) * 2;
                const uint64_t x = lane(arg, index), y = lane(arg, index + 1);
                if (op == V::kAddp) v = x + y;
                if (op == V::kSmaxp) v = (x ^ sign) > (y ^ sign) ? x : y;
                if (op == V::kSminp) v = (x ^ sign) < (y ^ sign) ? x : y;
                if (op == V::kUmaxp) v = std::max(x, y);
                if (op == V::kUminp) v = std::min(x, y);
                break;
              }
              case V::kAddv:
              case V::kSmaxv:
              case V::kSminv:
              case V::kUmaxv:
              case V::kUminv:
                v = a;
                for (unsigned j = 1; j < lanes; ++j) {
                  const uint64_t x = lane(0, j);
                  if (op == V::kAddv) v += x;
                  if (op == V::kSmaxv) v = (v ^ sign) > (x ^ sign) ? v : x;
                  if (op == V::kSminv) v = (v ^ sign) < (x ^ sign) ? v : x;
                  if (op == V::kUmaxv) v = std::max(v, x);
                  if (op == V::kUminv) v = std::min(v, x);
                }
                break;
              case V::kSqadd:
                v = clamp(signed_value(a) + signed_value(b), false);
                break;
              case V::kUqadd:
                v = clamp(__int128(a) + b, true);
                break;
              case V::kSqsub:
                v = clamp(signed_value(a) - signed_value(b), false);
                break;
              case V::kUqsub:
                v = clamp(__int128(a) - b, true);
                break;
              case V::kSqabs:
                v = clamp(a & sign ? -signed_value(a) : signed_value(a), false);
                break;
              case V::kSqneg:
                v = clamp(-signed_value(a), false);
                break;
              case V::kSuqadd:
                v = clamp(signed_value(c) + a, false);
                break;
              case V::kUsqadd:
                v = clamp(__int128(c) + signed_value(a), true);
                break;
              case V::kAdd:
                v = a + b;
                break;
              case V::kSub:
                v = a - b;
                break;
              case V::kMul:
                v = a * b;
                break;
              case V::kMla:
                v = c + a * b;
                break;
              case V::kMls:
                v = c - a * b;
                break;
              case V::kAnd:
                v = a & b;
                break;
              case V::kOr:
                v = a | b;
                break;
              case V::kXor:
                v = a ^ b;
                break;
              case V::kBic:
                v = a & ~b;
                break;
              case V::kOrn:
                v = a | ~b;
                break;
              case V::kBsl:
                v = (a & c) | (b & ~c);
                break;
              case V::kBit:
                v = (a & b) | (c & ~b);
                break;
              case V::kBif:
                v = (a & ~b) | (c & b);
                break;
              case V::kNot:
                v = ~a;
                break;
              case V::kNeg:
                v = -a;
                break;
              case V::kAbs:
                v = a & sign ? -a : a;
                break;
              case V::kEq:
                v = a == b ? mask : 0;
                break;
              case V::kGt:
                v = (a ^ sign) > (b ^ sign) ? mask : 0;
                break;
              case V::kGe:
                v = (a ^ sign) >= (b ^ sign) ? mask : 0;
                break;
              case V::kHi:
                v = a > b ? mask : 0;
                break;
              case V::kHs:
                v = a >= b ? mask : 0;
                break;
              case V::kTest:
                v = (a & b) ? mask : 0;
                break;
              case V::kEqz:
                v = a == 0 ? mask : 0;
                break;
              case V::kGtz:
                v = a && !(a & sign) ? mask : 0;
                break;
              case V::kGez:
                v = !(a & sign) ? mask : 0;
                break;
              case V::kLtz:
                v = a & sign ? mask : 0;
                break;
              case V::kLez:
                v = !a || (a & sign) ? mask : 0;
                break;
              case V::kSmax:
                v = (a ^ sign) > (b ^ sign) ? a : b;
                break;
              case V::kSmin:
                v = (a ^ sign) < (b ^ sign) ? a : b;
                break;
              case V::kUmax:
                v = std::max(a, b);
                break;
              case V::kUmin:
                v = std::min(a, b);
                break;
              case V::kCnt:
                v = std::popcount(a);
                break;
              case V::kClz:
                v = std::countl_zero(a) - (64 - bits);
                break;
              case V::kCls:
                v = std::countl_zero(a ^ (a & sign ? mask : 0)) - (64 - bits) - 1;
                break;
              case V::kRbit:
                for (unsigned j = 0; j < 8; ++j) v |= ((a >> j) & 1) << (7 - j);
                break;
              case V::kShl:
                v = a << n.shift;
                break;
              case V::kLsr:
              case V::kLsra:
                v = n.shift == bits ? 0 : a >> n.shift;
                break;
              case V::kAsr:
              case V::kAsra:
                v = signed_value(a) >> n.shift;
                break;
              case V::kRlsr:
              case V::kRlsra:
                v = (__uint128_t(a) + (__uint128_t{1} << (n.shift - 1))) >> n.shift;
                break;
              case V::kRasr:
              case V::kRasra:
                v = (signed_value(a) + (__int128{1} << (n.shift - 1))) >> n.shift;
                break;
              case V::kSli:
                v = (a << n.shift) | (c & ((uint64_t{1} << n.shift) - 1));
                break;
              case V::kSri:
                v = n.shift == bits ? c : (a >> n.shift) | (c & (mask << (bits - n.shift)));
                break;
              case V::kZip1:
              case V::kZip2:
                v = lane(i & 1, (op == V::kZip2 ? lanes / 2 : 0) + i / 2);
                break;
              case V::kUzp1:
              case V::kUzp2:
                v = lane(i / (lanes / 2), (i % (lanes / 2)) * 2 + (op == V::kUzp2));
                break;
              case V::kTrn1:
              case V::kTrn2:
                v = lane(i & 1, (i / 2) * 2 + (op == V::kTrn2));
                break;
              case V::kExt:
                v = lane((i + n.shift) / lanes, (i + n.shift) % lanes);
                break;
              case V::kReverse: {
                const unsigned group = n.shift * 8 / bits;
                v = lane(0, (i / group) * group + group - 1 - i % group);
                break;
              }
              case V::kRshrn:
              case V::kRshrn2:
              case V::kSabal:
              case V::kSabal2:
              case V::kSabdl:
              case V::kSabdl2:
              case V::kSaddl:
              case V::kSaddl2:
              case V::kSaddw:
              case V::kSaddw2:
              case V::kShrn:
              case V::kShrn2:
              case V::kSmlal:
              case V::kSmlal2:
              case V::kSmlsl:
              case V::kSmlsl2:
              case V::kSmull:
              case V::kSmull2:
              case V::kSshll:
              case V::kSshll2:
              case V::kSsubl:
              case V::kSsubl2:
              case V::kSsubw:
              case V::kSsubw2:
              case V::kUabal:
              case V::kUabal2:
              case V::kUabdl:
              case V::kUabdl2:
              case V::kUaddl:
              case V::kUaddl2:
              case V::kUaddw:
              case V::kUaddw2:
              case V::kUmlal:
              case V::kUmlal2:
              case V::kUmlsl:
              case V::kUmlsl2:
              case V::kUmull:
              case V::kUmull2:
              case V::kUshll:
              case V::kUshll2:
              case V::kUsubl:
              case V::kUsubl2:
              case V::kUsubw:
              case V::kUsubw2:
              case V::kXtn:
              case V::kXtn2:
              case V::kSqrshrn:
              case V::kSqrshrn2:
              case V::kSqrshrun:
              case V::kSqrshrun2:
              case V::kSqshrn:
              case V::kSqshrn2:
              case V::kSqshrun:
              case V::kSqshrun2:
              case V::kSqxtn:
              case V::kSqxtn2:
              case V::kSqxtun:
              case V::kSqxtun2:
              case V::kUqrshrn:
              case V::kUqrshrn2:
              case V::kUqshrn:
              case V::kUqshrn2:
              case V::kUqxtn:
              case V::kUqxtn2:
              case V::kAddhn:
              case V::kAddhn2:
              case V::kRaddhn:
              case V::kRaddhn2:
              case V::kRsubhn:
              case V::kRsubhn2:
              case V::kSadalp:
              case V::kSaddlp:
              case V::kSaddlv:
              case V::kSubhn:
              case V::kSubhn2:
              case V::kUadalp:
              case V::kUaddlp:
              case V::kUaddlv:
              case V::kPmul:
              case V::kPmull:
              case V::kPmull2:
              case V::kAesSubShift:
              case V::kAesInvSubShift:
              case V::kAesMix:
              case V::kAesInvMix:
              case V::kNone:
              case V::kCount:
                break;
            }
            if (op == V::kLsra || op == V::kAsra || op == V::kRlsra || op == V::kRasra) v += c;
            (i * bits < 64 ? vector_result.low : vector_result.high) |= (v & mask)
                                                                        << ((i * bits) % 64);
          }
          if (VectorSaturates(op))
            values[n.fpsr_out] = {values[n.fpsr_in].low | (saturated ? uint64_t{1} << 27 : 0), 0};
          break;
        }
        case Op::kVectorExtract: {
          const auto v = values[n.inputs[0]];
          const unsigned bit = n.shift * n.immediate;
          const uint64_t mask = n.immediate == 64 ? UINT64_MAX : (uint64_t{1} << n.immediate) - 1;
          result = ((bit < 64 ? v.low : v.high) >> (bit % 64)) & mask;
          break;
        }
        case Op::kVectorInsert: {
          vector_result = values[n.inputs[0]];
          const unsigned bit = n.shift * n.immediate;
          const uint64_t mask = n.immediate == 64 ? UINT64_MAX : (uint64_t{1} << n.immediate) - 1;
          auto& half = bit < 64 ? vector_result.low : vector_result.high;
          half = (half & ~(mask << (bit % 64))) | ((input(1) & mask) << (bit % 64));
          break;
        }
        case Op::kVectorBroadcast: {
          const auto source = values[n.inputs[0]];
          const unsigned bit = n.shift * n.immediate;
          const uint64_t mask = n.immediate == 64 ? UINT64_MAX : (uint64_t{1} << n.immediate) - 1;
          const uint64_t lane = ((bit < 64 ? source.low : source.high) >> (bit % 64)) & mask;
          for (unsigned pos = 0; pos < 64; pos += n.immediate) vector_result.low |= lane << pos;
          if (n.width == 128) vector_result.high = vector_result.low;
          break;
        }
        case Op::kVectorSplat: {
          const uint64_t mask = n.immediate == 64 ? UINT64_MAX : (uint64_t{1} << n.immediate) - 1;
          for (unsigned bit = 0; bit < 64; bit += n.immediate)
            vector_result.low |= (input(0) & mask) << bit;
          if (n.width == 128) vector_result.high = vector_result.low;
          break;
        }
        case Op::kVectorLoad:
        case Op::kVectorStore: {
          // Q accesses are two ordered 64-bit accesses, also in native code.
          // Registers publish only after both succeed; a first store is not rolled back.
          if (n.op == Op::kVectorStore) vector_result = values[n.inputs[1]];
          for (unsigned offset = 0; offset < n.access_bytes; offset += 8) {
            auto& half = offset ? vector_result.high : vector_result.low;
            const unsigned bytes = std::min(8u, unsigned(n.access_bytes));
            const bool ok = n.op == Op::kVectorLoad ? memory.Load(input(0) + offset, bytes, half)
                                                    : memory.Store(input(0) + offset, bytes, half);
            if (!ok) {
              materialize(r.snapshots[n.snapshot].values, n.pc);
              return {ExecuteStatus::kMemoryFault, n.snapshot, input(0) + offset};
            }
            if (bytes < 8) half &= (uint64_t{1} << (bytes * 8)) - 1;
          }
          values[n.memory_out] = {values[n.memory_in].low + 1, 0};
          break;
        }
        case Op::kAlignmentCheck:
          if (input(0) & (n.access_bytes - 1)) {
            const auto& snap = r.snapshots[n.snapshot];
            materialize(snap.values, snap.pc);
            return {ExecuteStatus::kMemoryFault, n.snapshot, input(0)};
          }
          break;
        case Op::kStoreExclusive: {
          result = 1;
          if (input(0) != values[n.reservation_in[0]].low) break;
          Bits expected{values[n.reservation_in[1]].low, values[n.reservation_in[2]].low}, old{};
          bool ok;
          if (n.access_bytes == 16) {
            ok = !(input(0) & 15) &&
                 memory.CompareExchangePair(input(0), expected, {input(1), input(2)}, old);
            result = old == expected ? 0 : 1;
          } else {
            ok = memory.Atomic(input(0), n.access_bytes, 0, expected.low, input(1), old.low);
            const auto mask =
                n.access_bytes == 8 ? UINT64_MAX : ((uint64_t{1} << (n.access_bytes * 8)) - 1);
            result = old.low == (expected.low & mask) ? 0 : 1;
          }
          if (!ok) {
            const auto& snap = r.snapshots[n.snapshot];
            materialize(snap.values, snap.pc);
            return {ExecuteStatus::kMemoryFault, n.snapshot, input(0)};
          }
          break;
        }
        case Op::kAtomic:
          if (!memory.Atomic(input(0), n.access_bytes, n.immediate, input(1), input(2), result)) {
            const auto& snap = r.snapshots[n.snapshot];
            materialize(snap.values, snap.pc);
            return {ExecuteStatus::kMemoryFault, n.snapshot, input(0)};
          }
          break;
        case Op::kBarrier:
          memory.Barrier(n.shift, n.immediate);
          values[n.memory_out] = {values[n.memory_in].low + 1, 0};
          break;
        case Op::kLoad:
        case Op::kStore: {
          bool ok = n.op == Op::kLoad ? memory.Load(input(0), n.access_bytes, result)
                                      : memory.Store(input(0), n.access_bytes, input(1));
          if (!ok) {
            materialize(r.snapshots[n.snapshot].values, n.pc);
            return {ExecuteStatus::kMemoryFault, n.snapshot, input(0)};
          }
          if (n.op == Op::kLoad && n.access_bytes < 8)
            result &= (uint64_t{1} << (8 * n.access_bytes)) - 1;
          if (n.op == Op::kLoad && n.signed_load) {
            const uint64_t sign = uint64_t{1} << (8 * n.access_bytes - 1);
            result = (result ^ sign) - sign;
          }
          values[n.memory_out] = {values[n.memory_in].low + 1, 0};
          break;
        }
      }
      if (n.output != kInvalid)
        values[n.output] = ResultType(n) == Type::kV128
                               ? vector_result
                               : Bits{result & (n.width == 32 ? UINT32_MAX : UINT64_MAX), 0};
    }
    unsigned chosen = 0;
    if (block.condition != kInvalid)
      chosen = (values[block.condition].low &
                (block.condition_width == 32 ? UINT32_MAX : UINT64_MAX)) != 0;
    const auto& edge = block.successors[chosen];
    if (edge.target == kInvalid) {
      materialize(
          edge.arguments,
          block.dynamic_target == kInvalid ? edge.exit_pc : values[block.dynamic_target].low);
      // Reference execution never calls guest/host ABI services.
      return {block.runtime == RuntimeOperation::kNone ? ExecuteStatus::kExit
                                                       : ExecuteStatus::kRuntimeBoundary};
    }
    std::array<Bits, kSlots> parallel;
    for (unsigned s = 0; s < kSlots; ++s) parallel[s] = values[edge.arguments[s]];
    for (unsigned s = 0; s < kSlots; ++s) values[r.blocks[edge.target].parameters[s]] = parallel[s];
    current = edge.target;
  }
  materialize(r.blocks[current].parameters, r.blocks[current].pc);
  return {ExecuteStatus::kBudget};
}
}  // namespace berberis::opt
