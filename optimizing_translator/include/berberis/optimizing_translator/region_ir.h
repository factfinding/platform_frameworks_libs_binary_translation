// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_REGION_IR_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_REGION_IR_H_

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace berberis::opt {
using ValueId = uint32_t;
using BlockId = uint32_t;
constexpr uint32_t kInvalid = UINT32_MAX;
constexpr unsigned kStateSlots = 71;  // Registers, FP state and software exclusive monitor.
constexpr unsigned kReservationAddressSlot = 67, kReservationLowSlot = 68,
                   kReservationHighSlot = 69;
constexpr unsigned kThreadPointerSlot = 70;
constexpr unsigned kNzcvSlot = 64;  // Canonical N:3, Z:2, C:1, V:0.
constexpr unsigned kFpcrSlot = 65, kFpsrSlot = 66;
constexpr unsigned kMemorySlot = kStateSlots;
constexpr unsigned kSlots = kStateSlots + 1;
enum class Type : uint8_t { kI64, kV128, kMemory };
constexpr Type SlotType(unsigned slot) {
  return slot == kMemorySlot ? Type::kMemory : (slot >= 32 && slot < 64 ? Type::kV128 : Type::kI64);
}
struct Bits {
  uint64_t low = 0, high = 0;
  bool operator==(const Bits&) const = default;
};
struct GuestState {
  std::array<Bits, kStateSlots> slots{};
  uint64_t pc = 0;
  bool operator==(const GuestState&) const = default;
};
using StateValues = std::array<ValueId, kSlots>;
struct Value {
  Type type;
  BlockId block;
  int32_t definition;
};  // -1 = block parameter.
// Explicit FP semantics, independent of guest register numbers/encodings.
// Numerical and sticky-status results are separate SSA values.
enum class FpOperation : uint8_t {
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
  kSqrt,
  kMax,
  kMin,
  kMaxNum,
  kMinNum,
  kRecps,
  kRsqrts,
  kRsqrte,
  kRecpe,
  kRound,
  kToInt,
  kFromInt,
  kDiv,
  kConvert,
  kCompareFlags
};
struct FpDescriptor {
  FpOperation operation = FpOperation::kNone;
  uint8_t lanes = 1, element = 0;
  bool absolute = false, zero = false, indexed = false, pair = false;
  bool general = false, uns = false, exact = false;
  uint8_t rounding = 0, int_width = 32, fractional = 0;
  bool negate_addend = false;
  bool from_general = false;  // Integer operand comes from a W/X register, lifted to V128.
  uint8_t output_width = 0;   // Precision conversion only; node width is input precision.
  bool high = false;          // Narrow into high half, or widen from high half.
  bool reduction = false;     // Pairwise tree over four S lanes, producing one S result.
  bool conditional = false;
  uint8_t fallback_nzcv = 0;
  bool operator==(const FpDescriptor&) const = default;
};
enum class VectorOperation : uint8_t {
  kNone,
  kAbs,
  kAdd,
  kAddhn,
  kAddhn2,
  kAddp,
  kAesSubShift,
  kAesInvSubShift,
  kAesMix,
  kAesInvMix,
  kAddv,
  kAnd,
  kAsr,
  kAsra,
  kBic,
  kBif,
  kBit,
  kBsl,
  kCls,
  kClz,
  kCnt,
  kEq,
  kEqz,
  kExt,
  kGe,
  kGez,
  kGt,
  kGtz,
  kHi,
  kHs,
  kLez,
  kLsr,
  kLsra,
  kLtz,
  kMla,
  kMls,
  kMul,
  kNeg,
  kNot,
  kOr,
  kOrn,
  kRaddhn,
  kRaddhn2,
  kPmul,
  kPmull,
  kPmull2,
  kRasr,
  kRasra,
  kRbit,
  kReverse,
  kRlsr,
  kRlsra,
  kRshrn,
  kRshrn2,
  kRsubhn,
  kRsubhn2,
  kSaba,
  kSabal,
  kSabal2,
  kSabd,
  kSabdl,
  kSabdl2,
  kSadalp,
  kSaddl,
  kSaddl2,
  kSaddlp,
  kSaddlv,
  kSaddw,
  kSaddw2,
  kSdot,
  kShadd,
  kShl,
  kShrn,
  kShrn2,
  kShsub,
  kSli,
  kSmax,
  kSmaxp,
  kSmaxv,
  kSmin,
  kSminp,
  kSminv,
  kSmlal,
  kSmlal2,
  kSmlsl,
  kSmlsl2,
  kSmull,
  kSmull2,
  kSqabs,
  kSqadd,
  kSqdmulh,
  kSqneg,
  kSqrdmulh,
  kSqrshl,
  kSqrshrn,
  kSqrshrn2,
  kSqrshrun,
  kSqrshrun2,
  kSqshl,
  kSqshlImmediate,
  kSqshluImmediate,
  kSqshrn,
  kSqshrn2,
  kSqshrun,
  kSqshrun2,
  kSqsub,
  kSqxtn,
  kSqxtn2,
  kSqxtun,
  kSqxtun2,
  kSrhadd,
  kSri,
  kSrshl,
  kSshl,
  kSshll,
  kSshll2,
  kSsubl,
  kSsubl2,
  kSsubw,
  kSsubw2,
  kSub,
  kSubhn,
  kSubhn2,
  kSuqadd,
  kTable,
  kTest,
  kTrn1,
  kTrn2,
  kUaba,
  kUabal,
  kUabal2,
  kUabd,
  kUabdl,
  kUabdl2,
  kUadalp,
  kUaddl,
  kUaddl2,
  kUaddlp,
  kUaddlv,
  kUaddw,
  kUaddw2,
  kUdot,
  kUhadd,
  kUhsub,
  kUmax,
  kUmaxp,
  kUmaxv,
  kUmin,
  kUminp,
  kUminv,
  kUmlal,
  kUmlal2,
  kUmlsl,
  kUmlsl2,
  kUmull,
  kUmull2,
  kUqadd,
  kUqrshl,
  kUqrshrn,
  kUqrshrn2,
  kUqshl,
  kUqshlImmediate,
  kUqshrn,
  kUqshrn2,
  kUqsub,
  kUqxtn,
  kUqxtn2,
  kUrhadd,
  kUrshl,
  kUshl,
  kUshll,
  kUshll2,
  kUsqadd,
  kUsubl,
  kUsubl2,
  kUsubw,
  kUsubw2,
  kUzp1,
  kUzp2,
  kXor,
  kXtn,
  kXtn2,
  kZip1,
  kZip2,
  kCount
};
constexpr bool VectorSaturatingVariableShift(VectorOperation op) {
  return op == VectorOperation::kSqrshl || op == VectorOperation::kSqshl ||
         op == VectorOperation::kUqrshl || op == VectorOperation::kUqshl;
}
constexpr bool VectorHighNarrow(VectorOperation op) {
  return op == VectorOperation::kAddhn || op == VectorOperation::kAddhn2 ||
         op == VectorOperation::kRaddhn || op == VectorOperation::kRaddhn2 ||
         op == VectorOperation::kRsubhn || op == VectorOperation::kRsubhn2 ||
         op == VectorOperation::kSubhn || op == VectorOperation::kSubhn2;
}
constexpr bool VectorPairLong(VectorOperation op) {
  return op == VectorOperation::kSaddlp || op == VectorOperation::kUaddlp ||
         op == VectorOperation::kSadalp || op == VectorOperation::kUadalp;
}
constexpr bool VectorLongSum(VectorOperation op) {
  return op == VectorOperation::kSaddlv || op == VectorOperation::kUaddlv;
}
constexpr bool VectorSaturatingShiftImmediate(VectorOperation op) {
  return op == VectorOperation::kSqshlImmediate || op == VectorOperation::kSqshluImmediate ||
         op == VectorOperation::kUqshlImmediate;
}
constexpr bool VectorSaturatingNarrow(VectorOperation op) {
  return op == VectorOperation::kSqrshrn || op == VectorOperation::kSqrshrn2 ||
         op == VectorOperation::kSqrshrun || op == VectorOperation::kSqrshrun2 ||
         op == VectorOperation::kSqshrn || op == VectorOperation::kSqshrn2 ||
         op == VectorOperation::kSqshrun || op == VectorOperation::kSqshrun2 ||
         op == VectorOperation::kSqxtn || op == VectorOperation::kSqxtn2 ||
         op == VectorOperation::kSqxtun || op == VectorOperation::kSqxtun2 ||
         op == VectorOperation::kUqrshrn || op == VectorOperation::kUqrshrn2 ||
         op == VectorOperation::kUqshrn || op == VectorOperation::kUqshrn2 ||
         op == VectorOperation::kUqxtn || op == VectorOperation::kUqxtn2;
}
constexpr bool VectorNarrowUnsignedInput(VectorOperation op) {
  return op == VectorOperation::kUqrshrn || op == VectorOperation::kUqrshrn2 ||
         op == VectorOperation::kUqshrn || op == VectorOperation::kUqshrn2 ||
         op == VectorOperation::kUqxtn || op == VectorOperation::kUqxtn2;
}
constexpr bool VectorNarrowUnsignedOutput(VectorOperation op) {
  return op == VectorOperation::kSqrshrun || op == VectorOperation::kSqrshrun2 ||
         op == VectorOperation::kSqshrun || op == VectorOperation::kSqshrun2 ||
         op == VectorOperation::kSqxtun || op == VectorOperation::kSqxtun2 ||
         op == VectorOperation::kUqrshrn || op == VectorOperation::kUqrshrn2 ||
         op == VectorOperation::kUqshrn || op == VectorOperation::kUqshrn2 ||
         op == VectorOperation::kUqxtn || op == VectorOperation::kUqxtn2;
}
constexpr bool VectorNarrowRounding(VectorOperation op) {
  return op == VectorOperation::kRaddhn || op == VectorOperation::kRaddhn2 ||
         op == VectorOperation::kRsubhn || op == VectorOperation::kRsubhn2 ||
         op == VectorOperation::kSqrshrn || op == VectorOperation::kSqrshrn2 ||
         op == VectorOperation::kSqrshrun || op == VectorOperation::kSqrshrun2 ||
         op == VectorOperation::kUqrshrn || op == VectorOperation::kUqrshrn2 ||
         op == VectorOperation::kRshrn || op == VectorOperation::kRshrn2;
}
enum class VectorWideAction : uint8_t { None, Shift, Add, Sub, Mul, Mla, Mls, Abs, AbsAcc };
constexpr VectorWideAction WideAction(VectorOperation op) {
  switch (op) {
    case VectorOperation::kSshll:
    case VectorOperation::kSshll2:
    case VectorOperation::kUshll:
    case VectorOperation::kUshll2:
      return VectorWideAction::Shift;
    case VectorOperation::kSaddl:
    case VectorOperation::kSaddl2:
    case VectorOperation::kSaddw:
    case VectorOperation::kSaddw2:
    case VectorOperation::kUaddl:
    case VectorOperation::kUaddl2:
    case VectorOperation::kUaddw:
    case VectorOperation::kUaddw2:
      return VectorWideAction::Add;
    case VectorOperation::kSsubl:
    case VectorOperation::kSsubl2:
    case VectorOperation::kSsubw:
    case VectorOperation::kSsubw2:
    case VectorOperation::kUsubl:
    case VectorOperation::kUsubl2:
    case VectorOperation::kUsubw:
    case VectorOperation::kUsubw2:
      return VectorWideAction::Sub;
    case VectorOperation::kSmull:
    case VectorOperation::kSmull2:
    case VectorOperation::kUmull:
    case VectorOperation::kUmull2:
      return VectorWideAction::Mul;
    case VectorOperation::kSmlal:
    case VectorOperation::kSmlal2:
    case VectorOperation::kUmlal:
    case VectorOperation::kUmlal2:
      return VectorWideAction::Mla;
    case VectorOperation::kSmlsl:
    case VectorOperation::kSmlsl2:
    case VectorOperation::kUmlsl:
    case VectorOperation::kUmlsl2:
      return VectorWideAction::Mls;
    case VectorOperation::kSabdl:
    case VectorOperation::kSabdl2:
    case VectorOperation::kUabdl:
    case VectorOperation::kUabdl2:
      return VectorWideAction::Abs;
    case VectorOperation::kSabal:
    case VectorOperation::kSabal2:
    case VectorOperation::kUabal:
    case VectorOperation::kUabal2:
      return VectorWideAction::AbsAcc;
    default:
      return VectorWideAction::None;
  }
}
constexpr bool VectorWiden(VectorOperation op) {
  return WideAction(op) != VectorWideAction::None;
}
constexpr bool VectorNarrow(VectorOperation op) {
  return op == VectorOperation::kAddhn || op == VectorOperation::kAddhn2 ||
         op == VectorOperation::kRaddhn || op == VectorOperation::kRaddhn2 ||
         op == VectorOperation::kRsubhn || op == VectorOperation::kRsubhn2 ||
         op == VectorOperation::kSubhn || op == VectorOperation::kSubhn2 ||
         op == VectorOperation::kSqrshrn || op == VectorOperation::kSqrshrn2 ||
         op == VectorOperation::kSqrshrun || op == VectorOperation::kSqrshrun2 ||
         op == VectorOperation::kSqshrn || op == VectorOperation::kSqshrn2 ||
         op == VectorOperation::kSqshrun || op == VectorOperation::kSqshrun2 ||
         op == VectorOperation::kSqxtn || op == VectorOperation::kSqxtn2 ||
         op == VectorOperation::kSqxtun || op == VectorOperation::kSqxtun2 ||
         op == VectorOperation::kUqrshrn || op == VectorOperation::kUqrshrn2 ||
         op == VectorOperation::kUqshrn || op == VectorOperation::kUqshrn2 ||
         op == VectorOperation::kUqxtn || op == VectorOperation::kUqxtn2 ||
         op == VectorOperation::kRshrn || op == VectorOperation::kRshrn2 ||
         op == VectorOperation::kShrn || op == VectorOperation::kShrn2 ||
         op == VectorOperation::kXtn || op == VectorOperation::kXtn2;
}
constexpr bool VectorHighHalf(VectorOperation op) {
  return op == VectorOperation::kAddhn2 || op == VectorOperation::kRaddhn2 ||
         op == VectorOperation::kRsubhn2 || op == VectorOperation::kSubhn2 ||
         op == VectorOperation::kSqrshrn2 || op == VectorOperation::kSqrshrun2 ||
         op == VectorOperation::kSqshrn2 || op == VectorOperation::kSqshrun2 ||
         op == VectorOperation::kSqxtn2 || op == VectorOperation::kSqxtun2 ||
         op == VectorOperation::kUqrshrn2 || op == VectorOperation::kUqshrn2 ||
         op == VectorOperation::kUqxtn2 || op == VectorOperation::kRshrn2 ||
         op == VectorOperation::kSabal2 || op == VectorOperation::kSabdl2 ||
         op == VectorOperation::kSaddl2 || op == VectorOperation::kSaddw2 ||
         op == VectorOperation::kShrn2 || op == VectorOperation::kSmlal2 ||
         op == VectorOperation::kSmlsl2 || op == VectorOperation::kSmull2 ||
         op == VectorOperation::kSshll2 || op == VectorOperation::kSsubl2 ||
         op == VectorOperation::kSsubw2 || op == VectorOperation::kUabal2 ||
         op == VectorOperation::kUabdl2 || op == VectorOperation::kUaddl2 ||
         op == VectorOperation::kUaddw2 || op == VectorOperation::kUmlal2 ||
         op == VectorOperation::kUmlsl2 || op == VectorOperation::kUmull2 ||
         op == VectorOperation::kUshll2 || op == VectorOperation::kUsubl2 ||
         op == VectorOperation::kUsubw2 || op == VectorOperation::kXtn2;
}
constexpr bool VectorWideInput(VectorOperation op) {
  return op == VectorOperation::kSaddw || op == VectorOperation::kSaddw2 ||
         op == VectorOperation::kSsubw || op == VectorOperation::kSsubw2 ||
         op == VectorOperation::kUaddw || op == VectorOperation::kUaddw2 ||
         op == VectorOperation::kUsubw || op == VectorOperation::kUsubw2;
}
constexpr bool VectorUnsignedWide(VectorOperation op) {
  return op == VectorOperation::kUabal || op == VectorOperation::kUabal2 ||
         op == VectorOperation::kUabdl || op == VectorOperation::kUabdl2 ||
         op == VectorOperation::kUaddl || op == VectorOperation::kUaddl2 ||
         op == VectorOperation::kUaddw || op == VectorOperation::kUaddw2 ||
         op == VectorOperation::kUmlal || op == VectorOperation::kUmlal2 ||
         op == VectorOperation::kUmlsl || op == VectorOperation::kUmlsl2 ||
         op == VectorOperation::kUmull || op == VectorOperation::kUmull2 ||
         op == VectorOperation::kUshll || op == VectorOperation::kUshll2 ||
         op == VectorOperation::kUsubl || op == VectorOperation::kUsubl2 ||
         op == VectorOperation::kUsubw || op == VectorOperation::kUsubw2;
}
constexpr bool VectorReduction(VectorOperation op) {
  return op == VectorOperation::kAddv || op == VectorOperation::kSmaxv ||
         op == VectorOperation::kSminv || op == VectorOperation::kUmaxv ||
         op == VectorOperation::kUminv;
}
constexpr bool VectorSaturates(VectorOperation op) {
  return op == VectorOperation::kSqdmulh || op == VectorOperation::kSqrdmulh ||
         VectorSaturatingVariableShift(op) || VectorSaturatingShiftImmediate(op) ||
         op == VectorOperation::kSqrshrn || op == VectorOperation::kSqrshrn2 ||
         op == VectorOperation::kSqrshrun || op == VectorOperation::kSqrshrun2 ||
         op == VectorOperation::kSqshrn || op == VectorOperation::kSqshrn2 ||
         op == VectorOperation::kSqshrun || op == VectorOperation::kSqshrun2 ||
         op == VectorOperation::kSqxtn || op == VectorOperation::kSqxtn2 ||
         op == VectorOperation::kSqxtun || op == VectorOperation::kSqxtun2 ||
         op == VectorOperation::kUqrshrn || op == VectorOperation::kUqrshrn2 ||
         op == VectorOperation::kUqshrn || op == VectorOperation::kUqshrn2 ||
         op == VectorOperation::kUqxtn || op == VectorOperation::kUqxtn2 ||
         op == VectorOperation::kSqadd || op == VectorOperation::kUqadd ||
         op == VectorOperation::kSqsub || op == VectorOperation::kUqsub ||
         op == VectorOperation::kSqabs || op == VectorOperation::kSqneg ||
         op == VectorOperation::kSuqadd || op == VectorOperation::kUsqadd;
}
constexpr bool VectorAes(VectorOperation op) {
  return op == VectorOperation::kAesSubShift || op == VectorOperation::kAesInvSubShift ||
         op == VectorOperation::kAesMix || op == VectorOperation::kAesInvMix;
}
constexpr bool VectorBinary(VectorOperation op) {
  return op == VectorOperation::kPmul || op == VectorOperation::kPmull ||
         op == VectorOperation::kPmull2 || op == VectorOperation::kSdot ||
         op == VectorOperation::kUdot || op == VectorOperation::kTable ||
         op == VectorOperation::kSqdmulh || op == VectorOperation::kSqrdmulh ||
         VectorSaturatingVariableShift(op) || op == VectorOperation::kAdd ||
         op == VectorOperation::kAddhn || op == VectorOperation::kAddhn2 ||
         op == VectorOperation::kAddp || op == VectorOperation::kAnd ||
         op == VectorOperation::kBic || op == VectorOperation::kBif ||
         op == VectorOperation::kBit || op == VectorOperation::kBsl || op == VectorOperation::kEq ||
         op == VectorOperation::kExt || op == VectorOperation::kGe || op == VectorOperation::kGt ||
         op == VectorOperation::kHi || op == VectorOperation::kHs || op == VectorOperation::kMla ||
         op == VectorOperation::kMls || op == VectorOperation::kMul || op == VectorOperation::kOr ||
         op == VectorOperation::kOrn || op == VectorOperation::kRaddhn ||
         op == VectorOperation::kRaddhn2 || op == VectorOperation::kRsubhn ||
         op == VectorOperation::kRsubhn2 || op == VectorOperation::kSaba ||
         op == VectorOperation::kSabal || op == VectorOperation::kSabal2 ||
         op == VectorOperation::kSabd || op == VectorOperation::kSabdl ||
         op == VectorOperation::kSabdl2 || op == VectorOperation::kSaddl ||
         op == VectorOperation::kSaddl2 || op == VectorOperation::kSaddw ||
         op == VectorOperation::kSaddw2 || op == VectorOperation::kShadd ||
         op == VectorOperation::kShsub || op == VectorOperation::kSmax ||
         op == VectorOperation::kSmaxp || op == VectorOperation::kSmin ||
         op == VectorOperation::kSminp || op == VectorOperation::kSmlal ||
         op == VectorOperation::kSmlal2 || op == VectorOperation::kSmlsl ||
         op == VectorOperation::kSmlsl2 || op == VectorOperation::kSmull ||
         op == VectorOperation::kSmull2 || op == VectorOperation::kSqadd ||
         op == VectorOperation::kSqsub || op == VectorOperation::kSrhadd ||
         op == VectorOperation::kSrshl || op == VectorOperation::kSshl ||
         op == VectorOperation::kSsubl || op == VectorOperation::kSsubl2 ||
         op == VectorOperation::kSsubw || op == VectorOperation::kSsubw2 ||
         op == VectorOperation::kSub || op == VectorOperation::kSubhn ||
         op == VectorOperation::kSubhn2 || op == VectorOperation::kTest ||
         op == VectorOperation::kTrn1 || op == VectorOperation::kTrn2 ||
         op == VectorOperation::kUaba || op == VectorOperation::kUabal ||
         op == VectorOperation::kUabal2 || op == VectorOperation::kUabd ||
         op == VectorOperation::kUabdl || op == VectorOperation::kUabdl2 ||
         op == VectorOperation::kUaddl || op == VectorOperation::kUaddl2 ||
         op == VectorOperation::kUaddw || op == VectorOperation::kUaddw2 ||
         op == VectorOperation::kUhadd || op == VectorOperation::kUhsub ||
         op == VectorOperation::kUmax || op == VectorOperation::kUmaxp ||
         op == VectorOperation::kUmin || op == VectorOperation::kUminp ||
         op == VectorOperation::kUmlal || op == VectorOperation::kUmlal2 ||
         op == VectorOperation::kUmlsl || op == VectorOperation::kUmlsl2 ||
         op == VectorOperation::kUmull || op == VectorOperation::kUmull2 ||
         op == VectorOperation::kUqadd || op == VectorOperation::kUqsub ||
         op == VectorOperation::kUrhadd || op == VectorOperation::kUrshl ||
         op == VectorOperation::kUshl || op == VectorOperation::kUsubl ||
         op == VectorOperation::kUsubl2 || op == VectorOperation::kUsubw ||
         op == VectorOperation::kUsubw2 || op == VectorOperation::kUzp1 ||
         op == VectorOperation::kUzp2 || op == VectorOperation::kXor ||
         op == VectorOperation::kZip1 || op == VectorOperation::kZip2;
}
constexpr bool VectorAccumulate(VectorOperation op) {
  return op == VectorOperation::kSdot || op == VectorOperation::kUdot ||
         op == VectorOperation::kTable || op == VectorOperation::kAddhn2 ||
         op == VectorOperation::kAsra || op == VectorOperation::kBif ||
         op == VectorOperation::kBit || op == VectorOperation::kBsl ||
         op == VectorOperation::kLsra || op == VectorOperation::kMla ||
         op == VectorOperation::kMls || op == VectorOperation::kRaddhn2 ||
         op == VectorOperation::kRasra || op == VectorOperation::kRlsra ||
         op == VectorOperation::kRshrn2 || op == VectorOperation::kRsubhn2 ||
         op == VectorOperation::kSaba || op == VectorOperation::kSabal ||
         op == VectorOperation::kSabal2 || op == VectorOperation::kSadalp ||
         op == VectorOperation::kShrn2 || op == VectorOperation::kSli ||
         op == VectorOperation::kSmlal || op == VectorOperation::kSmlal2 ||
         op == VectorOperation::kSmlsl || op == VectorOperation::kSmlsl2 ||
         op == VectorOperation::kSqrshrn2 || op == VectorOperation::kSqrshrun2 ||
         op == VectorOperation::kSqshrn2 || op == VectorOperation::kSqshrun2 ||
         op == VectorOperation::kSqxtn2 || op == VectorOperation::kSqxtun2 ||
         op == VectorOperation::kSri || op == VectorOperation::kSubhn2 ||
         op == VectorOperation::kSuqadd || op == VectorOperation::kUaba ||
         op == VectorOperation::kUabal || op == VectorOperation::kUabal2 ||
         op == VectorOperation::kUadalp || op == VectorOperation::kUmlal ||
         op == VectorOperation::kUmlal2 || op == VectorOperation::kUmlsl ||
         op == VectorOperation::kUmlsl2 || op == VectorOperation::kUqrshrn2 ||
         op == VectorOperation::kUqshrn2 || op == VectorOperation::kUqxtn2 ||
         op == VectorOperation::kUsqadd || op == VectorOperation::kXtn2;
}
enum class Op : uint8_t {
  kConstant,
  kInsert16,
  kAdd,
  kSub,
  kAnd,
  kOr,
  kXor,
  kNot,
  kShl,
  kLsr,
  kAsr,
  kRor,
  kMul,
  kCrc32,
  kMulHighSigned,
  kMulHighUnsigned,
  kSignedDivide,
  kUnsignedDivide,
  kReverseBits,
  kReverseBytes,
  kCountLeadingZeros,
  kCountLeadingSigns,
  kPcAddress,
  kSignExtend,
  kUlt,
  kEqual,
  kSelect,
  kAddFlags,
  kSubFlags,
  kLogicalFlags,
  kCondition,
  kVectorLoad,
  kVectorStore,
  kVectorInsert,
  kVectorExtract,
  kVectorSplat,
  kVectorBroadcast,
  kVectorAlu,
  kFloat,
  kWriteFpcr,
  kWriteFpsr,
  kBarrier,
  kAtomic,
  kStoreExclusive,
  kAlignmentCheck,
  kLoad,
  kStore
};
// Names of the Op values, for diagnostics.
inline constexpr const char* kOpNames[] = {"constant",
                                           "insert16",
                                           "add",
                                           "sub",
                                           "and",
                                           "or",
                                           "xor",
                                           "not",
                                           "shl",
                                           "lsr",
                                           "asr",
                                           "ror",
                                           "mul",
                                           "crc32",
                                           "mul_high_signed",
                                           "mul_high_unsigned",
                                           "signed_divide",
                                           "unsigned_divide",
                                           "reverse_bits",
                                           "reverse_bytes",
                                           "count_leading_zeros",
                                           "count_leading_signs",
                                           "pc_address",
                                           "sign_extend",
                                           "ult",
                                           "equal",
                                           "select",
                                           "add_flags",
                                           "sub_flags",
                                           "logical_flags",
                                           "condition",
                                           "vector_load",
                                           "vector_store",
                                           "vector_insert",
                                           "vector_extract",
                                           "vector_splat",
                                           "vector_broadcast",
                                           "vector_alu",
                                           "float",
                                           "write_fpcr",
                                           "write_fpsr",
                                           "barrier",
                                           "atomic",
                                           "store_exclusive",
                                           "alignment_check",
                                           "load",
                                           "store"};
static_assert(sizeof(kOpNames) / sizeof(kOpNames[0]) == static_cast<size_t>(Op::kStore) + 1);
constexpr bool HasMemoryEffect(Op op) {
  return op == Op::kLoad || op == Op::kStore || op == Op::kVectorLoad || op == Op::kVectorStore ||
         op == Op::kBarrier || op == Op::kAtomic || op == Op::kStoreExclusive ||
         op == Op::kAlignmentCheck;
}
constexpr bool HasResult(Op op) {
  return op != Op::kStore && op != Op::kVectorStore && op != Op::kBarrier &&
         op != Op::kAlignmentCheck;
}
constexpr Type ResultType(Op op) {
  return op == Op::kVectorLoad || op == Op::kVectorInsert || op == Op::kVectorSplat ||
                 op == Op::kVectorBroadcast || op == Op::kVectorAlu || op == Op::kFloat
             ? Type::kV128
             : Type::kI64;
}
struct Snapshot {
  uint64_t pc;
  StateValues values;
};
struct Node {
  Op op;
  std::array<ValueId, 3> inputs{kInvalid, kInvalid, kInvalid};
  ValueId output = kInvalid;
  ValueId memory_in = kInvalid, memory_out = kInvalid;
  uint32_t snapshot = kInvalid;
  uint64_t pc = 0, immediate = 0;
  uint8_t width = 64, access_bytes = 0, shift = 0;
  bool signed_load = false;
  VectorOperation vector_op = VectorOperation::kNone;
  FpDescriptor fp{};
  ValueId fpcr_in = kInvalid, fpsr_in = kInvalid, fpsr_out = kInvalid;
  std::array<ValueId, 3> reservation_in{kInvalid, kInvalid, kInvalid};
};
constexpr Type ResultType(const Node& n) {
  return n.op == Op::kFloat && n.fp.general ? Type::kI64 : ResultType(n.op);
}
constexpr std::array<ValueId, 8> Inputs(const Node& n) {
  return {n.inputs[0],
          n.inputs[1],
          n.inputs[2],
          n.fpcr_in,
          n.fpsr_in,
          n.reservation_in[0],
          n.reservation_in[1],
          n.reservation_in[2]};
}
struct Edge {
  BlockId target = kInvalid;  // kInvalid exits to exit_pc, with values materialized.
  uint64_t exit_pc = 0;
  StateValues arguments{};
};
enum class RuntimeOperation : uint8_t { kNone, kSyscall, kReadCounter, kInvalidateInstructionLine };
struct Block {
  uint64_t pc = 0;
  StateValues parameters{};
  std::vector<Node> nodes;
  std::vector<Edge> successors;  // zero edge first; one edge for an unconditional branch.
  ValueId condition = kInvalid;
  ValueId dynamic_target = kInvalid;  // External indirect branch; read before link-register update.
  bool is_return = false;             // RET hint; still resolves the current live dispatch slot.
  uint8_t condition_width = 64;
  RuntimeOperation runtime = RuntimeOperation::kNone;
  ValueId runtime_operand = kInvalid;
  uint64_t runtime_pc = 0;
};
struct Region {
  static constexpr uint32_t kSemanticVersion = 64;
  uint64_t source_begin = 0, source_end = 0;
  std::vector<uint32_t> source;  // Own immutable dependencies; no caller buffer lifetime.
  std::vector<Value> values;
  // Blocks [0, entry_count) are synthetic entries: no nodes, external
  // parameters (the guest state at entry), and one edge to the code block at
  // their pc. Block 0 enters at source_begin; this also handles loop
  // backedges to the root. No edge targets an entry block.
  std::vector<Block> blocks;
  uint32_t entry_count = 1;
  std::vector<Snapshot> snapshots;
  // Guest code of inlined callees, [begin, end), outside the source window.
  // Their nodes carry the callee's own guest addresses. Not in `source`.
  std::vector<std::pair<uint64_t, uint64_t>> inlined;
};
// A leaf callee inlined at one call site: the BL at `call_pc` enters a copy of
// `words` at `pc`, and each RET in it continues at call_pc + 4. The callee
// must not write x30 and may branch only forward within its own words; the
// caller keeps `pc` out of its window. See BuildArm64Region.
struct InlineCallee {
  uint64_t call_pc = 0;
  uint64_t pc = 0;
  std::vector<uint32_t> words;
};
// The conservative register-30 filter of InlineCallee: no Rd/Rt, Rn or
// Rt2/Ra field names register 30, except in RET (x30) itself.
bool MayInlineCalleeWord(uint32_t word);
enum class BuildFailure { kNone, kInvalidRange, kBudget, kUnsupportedInstruction };
struct BuildResult {
  std::optional<Region> region;
  BuildFailure failure = BuildFailure::kNone;
  uint64_t stopped_pc = 0;
};
// Explicit integer subset: MOVN/Z/K, ADD/SUB/ADC/SBC and logical operations
// including flags/extended operands, conditional select/compare, shifts,
// bitfields/EXTR, multiply/long/high multiply, signed/unsigned division,
// reverse/count-leading operations, ADR/ADRP, scalar/pair/literal memory,
// scalar/pair pre/post writeback, and direct/indirect branches/calls/returns.
// Unsupported effects reject the region; no opaque operation is assumed pure.
bool IsArm64RuntimeBoundary(uint32_t word);
bool SupportsArm64(uint32_t word, uint64_t pc);
// `callees` are inlined at their call sites; together with `words` they count
// against `max_instructions`. An ineligible callee fails the whole build.
// `entries` are further entry PCs inside the window (sorted, unique, aligned,
// not `pc`), for example the return points of calls: each gets a synthetic
// entry block. Entries and callees exclude each other.
BuildResult BuildArm64Region(std::span<const uint32_t> words,
                             uint64_t pc,
                             unsigned max_instructions = 256,
                             std::span<const InlineCallee> callees = {},
                             std::span<const uint64_t> entries = {});
std::optional<std::string> Verify(const Region& region);

class Memory {
 public:
  virtual ~Memory() = default;
  // A false result means this one scalar access did not commit. This contract
  // is for the reference executor, NOT a claim about native vector/pair stores.
  virtual bool Load(uint64_t address, unsigned bytes, uint64_t& value) = 0;
  virtual bool Store(uint64_t address, unsigned bytes, uint64_t value) = 0;
  // Sequential reference model only. Production lowering uses host atomic
  // operations. Failure must leave the addressed cell unchanged.
  virtual bool Atomic(uint64_t address,
                      unsigned bytes,
                      unsigned operation,
                      uint64_t operand,
                      uint64_t desired,
                      uint64_t& old) {
    if ((address & (bytes - 1)) || !Load(address, bytes, old)) return false;
    const uint64_t mask = bytes == 8 ? UINT64_MAX : ((uint64_t{1} << (bytes * 8)) - 1);
    old &= mask;
    operand &= mask;
    desired &= mask;
    if (operation == 0 && old != operand) return true;
    uint64_t value = desired;
    if (operation == 1) value = operand;
    if (operation == 2) value = old + operand;
    if (operation == 3) value = old & ~operand;
    if (operation == 4) value = old ^ operand;
    if (operation == 5) value = old | operand;
    return Store(address, bytes, value & mask);
  }
  // Implementations that model a 16-byte cell must commit both halves or
  // neither. The generic scalar interface cannot promise this transaction.
  virtual bool CompareExchangePair(uint64_t, Bits, Bits, Bits&) { return false; }
  // Reference executor is sequential; callers may observe the ordered effect.
  // kind: 0 DSB, 1 DMB, 2 ISB. This callback cannot fault or alter guest state.
  virtual void Barrier(unsigned, unsigned) {}
};
enum class ExecuteStatus {
  kExit,
  kMemoryFault,
  kBudget,
  kInvalidIR,
  kUnsupportedFloatingPoint,
  kRuntimeBoundary
};
struct ExecuteResult {
  ExecuteStatus status;
  uint32_t snapshot = kInvalid;
  uint64_t fault_address = 0;
};
// Reference executor for semantics/CFG/recovery validation. Not a production
// replacement for Lite and never called by the runtime dispatch path.
// FP arithmetic is validated with external ARM/QEMU oracle data in native tests.
// This integer/bit reference rejects FP regions BEFORE executing any effects;
// it must never silently approximate FP flags/NaNs using host C++ arithmetic.
// Enters at entry block `entry` (< region.entry_count).
ExecuteResult Execute(const Region& region,
                      GuestState& state,
                      Memory& memory,
                      uint64_t max_blocks = 10000,
                      unsigned entry = 0);
}  // namespace berberis::opt
#endif
