// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_LITE_TRANSLATOR_PRECISE_FP_LANE_H_
#define BERBERIS_LITE_TRANSLATOR_PRECISE_FP_LANE_H_
#include <array>
#include <functional>
#include "berberis/assembler/loongarch64.h"
#include "berberis/decoder/arm64/math_fp.h"
namespace berberis {
// Exact integer midpoint construction for ARM's reciprocal-sqrt estimate table.
constexpr auto MakePreciseFpRsqrtEstimate() {
  std::array<uint8_t, 512> out{};
  for (unsigned i = 128; i < 512; ++i) {
    const unsigned midpoint = i < 256 ? 2 * i + 1 : 2 * ((i & ~1u) + 1);
    unsigned root = 512;
    while (midpoint * (root + 1) * (root + 1) < (1u << 28)) ++root;
    out[i] = static_cast<uint8_t>((root + 1) / 2);
  }
  return out;
}
alignas(16) inline constexpr auto kPreciseFpRsqrtEstimate = MakePreciseFpRsqrtEstimate();

// Shared mathematical lowering, not a guest decoder/dispatcher. Emits native
// code only: no runtime helper, guest memory access, or guest-state home access.
// Inputs: t0/t1/t2 raw lanes, t6 FPCR, t7 incoming sticky FPSR.
// Outputs: t0 raw result, t7 sticky FPSR. Clobbers t0..t5, t7/t8,
// vr0..vr2 and vr13..vr16. Caller owns the host FCSR save/restore boundary.
// The table-address callback must record relocations when producing mapped AOT.
class PreciseFpLane {
  using Assembler = loongarch64::Assembler;
  using Register = loongarch64::Register;
  using MathFpOp = arm64::MathFpOp;
  using MathFpInsn = arm64::MathFpInsn;

 public:
  using HostAddress = std::function<void(Register, uint64_t)>;
  explicit PreciseFpLane(Assembler& as, HostAddress address) : as_(as), address_(address) {}
  static bool Supports(MathFpOp op) {
    switch (op) {
      case MathFpOp::kAbs:
      case MathFpOp::kNeg:
      case MathFpOp::kEq:
      case MathFpOp::kGt:
      case MathFpOp::kGe:
      case MathFpOp::kLt:
      case MathFpOp::kLe:
      case MathFpOp::kAbsDiff:
      case MathFpOp::kMul:
      case MathFpOp::kNegMul:
      case MathFpOp::kAdd:
      case MathFpOp::kSub:
      case MathFpOp::kFma:
      case MathFpOp::kFms:
      case MathFpOp::kRecps:
      case MathFpOp::kRsqrts:
      case MathFpOp::kRsqrte:
      case MathFpOp::kRecpe:
      case MathFpOp::kSqrt:
      case MathFpOp::kMax:
      case MathFpOp::kMin:
      case MathFpOp::kMaxNum:
      case MathFpOp::kMinNum:
      case MathFpOp::kRound:
      case MathFpOp::kToInt:
      case MathFpOp::kFromInt:
        return true;
      default:
        return false;
    }
  }
  void Emit(const MathFpInsn& x) { EmitArithmetic(x, false); }
  void EmitDivide(unsigned width) {
    MathFpInsn x;
    x.op = MathFpOp::kMul;  // Binary classification and shared NaN/tininess handling.
    x.width = width;
    EmitArithmetic(x, true);
  }

  void EmitFromGeneral(unsigned width, unsigned integer_width, bool uns, unsigned fractional) {
    MathFpInsn x;
    x.op = MathFpOp::kFromInt;
    x.width = width;
    x.int_width = integer_width;
    x.uns = uns;
    x.fractional = fractional;
    EmitArithmetic(x, false, true);
  }

  void CompareFlags(unsigned width, bool signaling) {
    MathFpFlushInput(Assembler::t0, width);
    MathFpFlushInput(Assembler::t1, width);
    const unsigned frac = width == 64 ? 52 : 23;
    const uint64_t inf = width == 64 ? 0x7ff0000000000000ULL : 0x7f800000;
    auto* unordered = as_.MakeLabel();
    auto* invalid = as_.MakeLabel();
    auto* equal = as_.MakeLabel();
    auto* less = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.BstrpickD(Assembler::t2, Assembler::t0, width - 2, 0);
    as_.BstrpickD(Assembler::t3, Assembler::t1, width - 2, 0);
    as_.LiOptimized(Assembler::t4, inf);
    as_.Bltu(Assembler::t4, Assembler::t2, *unordered);
    as_.Bltu(Assembler::t4, Assembler::t3, *unordered);
    MathFpOrder(width);
    as_.Beq(Assembler::t3, Assembler::t4, *equal);
    as_.Bltu(Assembler::t3, Assembler::t4, *less);
    as_.LiOptimized(Assembler::t0, 2);
    as_.B(*done);
    as_.Bind(equal);
    as_.LiOptimized(Assembler::t0, 6);
    as_.B(*done);
    as_.Bind(less);
    as_.LiOptimized(Assembler::t0, 8);
    as_.B(*done);
    as_.Bind(unordered);
    if (signaling)
      as_.B(*invalid);
    else {
      for (auto magnitude : {Assembler::t2, Assembler::t3}) {
        auto* next = as_.MakeLabel();
        as_.Bgeu(Assembler::t4, magnitude, *next);
        as_.BstrpickD(Assembler::t5, magnitude, frac - 1, frac - 1);
        as_.Beqz(Assembler::t5, *invalid);
        as_.Bind(next);
      }
      as_.LiOptimized(Assembler::t0, 3);
      as_.B(*done);
    }
    as_.Bind(invalid);
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    as_.LiOptimized(Assembler::t0, 3);
    as_.Bind(done);
  }

  void HalfWidenLane(unsigned output_width) {
    const unsigned frac = output_width == 64 ? 52 : 23, bias = output_width == 64 ? 1023 : 127;
    const uint64_t inf = output_width == 64 ? 0x7ff0000000000000ULL : 0x7f800000;
    auto* normal = as_.MakeLabel();
    auto* subnormal = as_.MakeLabel();
    auto* pack = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.BstrpickD(Assembler::t5, Assembler::t0, 15, 15);
    as_.SlliD(Assembler::t5, Assembler::t5, output_width - 1);
    as_.BstrpickD(Assembler::t1, Assembler::t0, 14, 10);
    as_.Andi(Assembler::t2, Assembler::t0, 1023);
    as_.Beqz(Assembler::t1, *subnormal);
    as_.LiOptimized(Assembler::t3, 31);
    as_.Bne(Assembler::t1, Assembler::t3, *normal);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 26, 26);
    as_.Bnez(Assembler::t3, *normal);
    as_.LiOptimized(Assembler::t0, inf);
    auto* infinity = as_.MakeLabel();
    as_.Beqz(Assembler::t2, *infinity);
    as_.Andi(Assembler::t3, Assembler::t2, 512);
    auto* quiet = as_.MakeLabel();
    as_.Bnez(Assembler::t3, *quiet);
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    as_.Bind(quiet);
    as_.Ori(Assembler::t2, Assembler::t2, 512);
    as_.SlliD(Assembler::t2, Assembler::t2, frac - 10);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t2);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 25, 25);
    as_.Beqz(Assembler::t3, *infinity);
    as_.LiOptimized(Assembler::t0, inf | (uint64_t{1} << (frac - 1)));
    as_.B(*done);
    as_.Bind(infinity);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t5);
    as_.B(*done);
    as_.Bind(normal);
    as_.AddiD(Assembler::t1, Assembler::t1, bias - 15);
    as_.B(*pack);
    as_.Bind(subnormal);
    as_.Move(Assembler::t0, Assembler::t5);
    as_.Beqz(Assembler::t2, *done);
    as_.LiOptimized(Assembler::t1, bias - 14);
    as_.LiOptimized(Assembler::t3, 1024);
    auto* normalize = as_.MakeLabel();
    as_.Bind(normalize);
    as_.Bgeu(Assembler::t2, Assembler::t3, *pack);
    as_.SlliD(Assembler::t2, Assembler::t2, 1);
    as_.AddiD(Assembler::t1, Assembler::t1, -1);
    as_.B(*normalize);
    as_.Bind(pack);
    as_.Andi(Assembler::t2, Assembler::t2, 1023);
    as_.SlliD(Assembler::t2, Assembler::t2, frac - 10);
    as_.SlliD(Assembler::t1, Assembler::t1, frac);
    as_.Or(Assembler::t0, Assembler::t1, Assembler::t2);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t5);
    as_.Bind(done);
  }

  void HalfNarrowLane(unsigned input_width) {
    const unsigned frac = input_width == 64 ? 52 : 23, bias = input_width == 64 ? 1023 : 127;
    MathFpFlushInput(Assembler::t0, input_width);
    auto* finite = as_.MakeLabel();
    auto* infinity = as_.MakeLabel();
    auto* overflow = as_.MakeLabel();
    auto* ahp_overflow = as_.MakeLabel();
    auto* signed_result = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.BstrpickD(Assembler::t5, Assembler::t0, input_width - 1, input_width - 1);
    as_.SlliD(Assembler::t5, Assembler::t5, 15);
    as_.BstrpickD(Assembler::t1, Assembler::t0, input_width - 2, 0);
    as_.LiOptimized(Assembler::t3, input_width == 64 ? 0x7ff0000000000000ULL : 0x7f800000);
    as_.Bltu(Assembler::t1, Assembler::t3, *finite);
    as_.Beq(Assembler::t1, Assembler::t3, *infinity);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 26, 26);
    auto* ieee_nan = as_.MakeLabel();
    as_.Beqz(Assembler::t3, *ieee_nan);
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    as_.Move(Assembler::t0, Assembler::zero);
    as_.B(*signed_result);
    as_.Bind(ieee_nan);
    as_.BstrpickD(Assembler::t3, Assembler::t0, frac - 1, frac - 1);
    auto* quiet = as_.MakeLabel();
    as_.Bnez(Assembler::t3, *quiet);
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    as_.Bind(quiet);
    as_.BstrpickD(Assembler::t0, Assembler::t0, frac - 1, frac - 10);
    as_.LiOptimized(Assembler::t3, 0x7e00);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t3);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 25, 25);
    as_.Beqz(Assembler::t3, *signed_result);
    as_.LiOptimized(Assembler::t0, 0x7e00);
    as_.B(*done);
    as_.Bind(infinity);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 26, 26);
    as_.Bnez(Assembler::t3, *ahp_overflow);
    as_.LiOptimized(Assembler::t0, 0x7c00);
    as_.B(*signed_result);
    as_.Bind(finite);
    as_.Move(Assembler::t0, Assembler::zero);
    as_.Beqz(Assembler::t1, *signed_result);
    as_.SrliD(Assembler::t2, Assembler::t1, frac);
    as_.BstrpickD(Assembler::t0, Assembler::t1, frac - 1, 0);
    as_.LiOptimized(Assembler::t3, uint64_t{1} << frac);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t3);
    as_.LiOptimized(Assembler::t3, bias - 14);
    auto* normal = as_.MakeLabel();
    auto* shift = as_.MakeLabel();
    as_.Bgeu(Assembler::t2, Assembler::t3, *normal);
    as_.LiOptimized(Assembler::t3, bias + frac - 24);
    as_.SubD(Assembler::t3, Assembler::t3, Assembler::t2);
    as_.LiOptimized(Assembler::t4, 63);
    auto* bounded = as_.MakeLabel();
    as_.Bgeu(Assembler::t4, Assembler::t3, *bounded);
    as_.Move(Assembler::t3, Assembler::t4);
    as_.Bind(bounded);
    as_.LiOptimized(Assembler::t2, 1);
    as_.B(*shift);
    as_.Bind(normal);
    as_.AddiD(Assembler::t2, Assembler::t2, 15 - int(bias));
    as_.LiOptimized(Assembler::t3, frac - 10);
    as_.Bind(shift);
    as_.LiOptimized(Assembler::t4, 1);
    as_.SllD(Assembler::t4, Assembler::t4, Assembler::t3);
    as_.AddiD(Assembler::t8, Assembler::t4, -1);
    as_.And(Assembler::t8, Assembler::t8, Assembler::t0);
    as_.SrlD(Assembler::t0, Assembler::t0, Assembler::t3);
    auto* rounded = as_.MakeLabel();
    auto* nearest = as_.MakeLabel();
    auto* increment = as_.MakeLabel();
    as_.Beqz(Assembler::t8, *rounded);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 23, 22);
    as_.Beqz(Assembler::t3, *nearest);
    as_.LiOptimized(Assembler::t4, 3);
    as_.Beq(Assembler::t3, Assembler::t4, *rounded);
    as_.SrliD(Assembler::t4, Assembler::t5, 15);
    as_.AddiD(Assembler::t4, Assembler::t4, 1);
    as_.Beq(Assembler::t3, Assembler::t4, *increment);
    as_.B(*rounded);
    as_.Bind(nearest);
    as_.SrliD(Assembler::t4, Assembler::t4, 1);
    as_.Bltu(Assembler::t4, Assembler::t8, *increment);
    as_.Bne(Assembler::t4, Assembler::t8, *rounded);
    as_.Andi(Assembler::t3, Assembler::t0, 1);
    as_.Beqz(Assembler::t3, *rounded);
    as_.Bind(increment);
    as_.AddiD(Assembler::t0, Assembler::t0, 1);
    as_.Bind(rounded);
    as_.AddiD(Assembler::t2, Assembler::t2, -1);
    as_.SlliD(Assembler::t2, Assembler::t2, 10);
    as_.AddD(Assembler::t0, Assembler::t0, Assembler::t2);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 26, 26);
    as_.SlliD(Assembler::t3, Assembler::t3, 10);
    as_.LiOptimized(Assembler::t4, 0x7c00);
    as_.AddD(Assembler::t3, Assembler::t3, Assembler::t4);
    as_.Bgeu(Assembler::t0, Assembler::t3, *overflow);
    as_.Beqz(Assembler::t8, *signed_result);
    as_.Ori(Assembler::t7, Assembler::t7, 16);
    as_.LiOptimized(Assembler::t3, uint64_t{bias - 14} << frac);
    as_.Bgeu(Assembler::t1, Assembler::t3, *signed_result);
    as_.Ori(Assembler::t7, Assembler::t7, 8);
    as_.B(*signed_result);
    as_.Bind(overflow);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 26, 26);
    as_.Bnez(Assembler::t3, *ahp_overflow);
    as_.Ori(Assembler::t7, Assembler::t7, 20);
    as_.LiOptimized(Assembler::t0, 0x7c00);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 23, 22);
    as_.Beqz(Assembler::t3, *signed_result);
    auto* maxnormal = as_.MakeLabel();
    as_.LiOptimized(Assembler::t4, 3);
    as_.Beq(Assembler::t3, Assembler::t4, *maxnormal);
    as_.SrliD(Assembler::t4, Assembler::t5, 15);
    as_.AddiD(Assembler::t4, Assembler::t4, 1);
    as_.Beq(Assembler::t3, Assembler::t4, *signed_result);
    as_.Bind(maxnormal);
    as_.LiOptimized(Assembler::t0, 0x7bff);
    as_.B(*signed_result);
    as_.Bind(ahp_overflow);
    as_.LiOptimized(Assembler::t0, 0x7fff);
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    as_.Bind(signed_result);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t5);
    as_.Bind(done);
  }

  void EmitUnaryFpLane(unsigned input_width, unsigned output_width, bool square_root) {
    const unsigned frac = input_width == 64 ? 52 : 23;
    const uint64_t infinity = input_width == 64 ? 0x7ff0000000000000ULL : 0x7f800000;
    const uint64_t out_inf = output_width == 64 ? 0x7ff0000000000000ULL : 0x7f800000;
    const uint64_t out_quiet = uint64_t{1} << (output_width == 64 ? 51 : 22);
    auto* nan = as_.MakeLabel();
    auto* normal = as_.MakeLabel();
    auto* input_ready = as_.MakeLabel();
    auto* default_nan = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.BstrpickD(Assembler::t1, Assembler::t0, input_width - 2, 0);
    as_.LiOptimized(Assembler::t2, infinity);
    as_.Bltu(Assembler::t2, Assembler::t1, *nan);
    as_.LiOptimized(Assembler::t2, uint64_t{1} << frac);
    as_.Bgeu(Assembler::t1, Assembler::t2, *input_ready);
    as_.Beqz(Assembler::t1, *input_ready);
    as_.BstrpickD(Assembler::t2, Assembler::t6, 24, 24);
    as_.Beqz(Assembler::t2, *input_ready);
    as_.Ori(Assembler::t7, Assembler::t7, 0x80);  // Input denormal flushed.
    as_.SrliD(Assembler::t0, Assembler::t0, input_width - 1);
    as_.SlliD(Assembler::t0, Assembler::t0, input_width - 1);
    as_.Move(Assembler::t1, Assembler::zero);
    as_.Bind(input_ready);
    if (square_root) {
      as_.Beqz(Assembler::t1, *normal);  // Preserve -0.
      as_.SrliD(Assembler::t2, Assembler::t0, input_width - 1);
      as_.Beqz(Assembler::t2, *normal);
      as_.Ori(Assembler::t7, Assembler::t7, 1);
      as_.B(*default_nan);
    } else if (input_width == 64) {
      // ARM FZ tests tininess before rounding. Even a tiny exact result
      // flushes to signed zero with UFC (without adding IXC).
      as_.Beqz(Assembler::t1, *normal);
      as_.BstrpickD(Assembler::t2, Assembler::t6, 24, 24);
      as_.Beqz(Assembler::t2, *normal);
      as_.LiOptimized(Assembler::t2, uint64_t{1023 - 126} << 52);
      as_.Bgeu(Assembler::t1, Assembler::t2, *normal);
      as_.SrliD(Assembler::t0, Assembler::t0, 63);
      as_.SlliD(Assembler::t0, Assembler::t0, 31);
      as_.Ori(Assembler::t7, Assembler::t7, 8);
      as_.B(*done);
    }
    as_.Bind(normal);
    input_width == 64 ? as_.Movgr2frD(Assembler::vr0, Assembler::t0)
                      : as_.Movgr2frW(Assembler::vr0, Assembler::t0);
    if (square_root) {
      input_width == 64 ? as_.FsqrtD(Assembler::vr0, Assembler::vr0)
                        : as_.FsqrtS(Assembler::vr0, Assembler::vr0);
    } else {
      input_width == 64 ? as_.FcvtSD(Assembler::vr0, Assembler::vr0)
                        : as_.FcvtDS(Assembler::vr0, Assembler::vr0);
    }
    if (square_root || input_width == 64) {
      // Cause[28:24] belongs to this single native operation. Capture it
      // immediately, before another FP operation can replace it. Cumulative
      // Flags may contain ambient host exceptions and must not be imported.
      as_.Movfcsr2gr(Assembler::t3);
      as_.BitrevW(Assembler::t3, Assembler::t3);
      as_.BstrpickD(Assembler::t3, Assembler::t3, 7, 3);
      as_.Or(Assembler::t7, Assembler::t7, Assembler::t3);
    }
    as_.Movfr2grD(Assembler::t0, Assembler::vr0);
    if (output_width == 32) ZeroExtend32(Assembler::t0);
    if (!square_root && input_width == 64) {
      as_.LiOptimized(Assembler::t2, uint64_t{1023 - 126} << 52);
      as_.Bgeu(Assembler::t1, Assembler::t2, *done);
      as_.BstrpickD(Assembler::t2, Assembler::t0, 30, 0);
      as_.LiOptimized(Assembler::t3, 0x00800000);
      as_.Bne(Assembler::t2, Assembler::t3, *done);
      as_.Ori(Assembler::t7, Assembler::t7, 8);  // Tininess before rounding.
    }
    as_.B(*done);
    as_.Bind(nan);
    as_.BstrpickD(Assembler::t2, Assembler::t0, frac - 1, frac - 1);
    as_.Xori(Assembler::t2, Assembler::t2, 1);
    as_.Or(Assembler::t7, Assembler::t7, Assembler::t2);  // sNaN -> IOC
    as_.BstrpickD(Assembler::t2, Assembler::t6, 25, 25);
    as_.Bnez(Assembler::t2, *default_nan);
    if (input_width != output_width) {
      as_.SrliD(Assembler::t2, Assembler::t0, input_width - 1);
      as_.SlliD(Assembler::t2, Assembler::t2, output_width - 1);
      as_.BstrpickD(Assembler::t0, Assembler::t0, frac - 1, 0);
      if (input_width == 64)
        as_.SrliD(Assembler::t0, Assembler::t0, 29);
      else
        as_.SlliD(Assembler::t0, Assembler::t0, 29);
      as_.Or(Assembler::t0, Assembler::t0, Assembler::t2);
    }
    as_.LiOptimized(Assembler::t2, out_inf | out_quiet);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t2);
    as_.B(*done);
    as_.Bind(default_nan);
    as_.LiOptimized(Assembler::t0, out_inf | out_quiet);
    as_.Bind(done);
  }

 private:
  void EmitArithmetic(const MathFpInsn& x, bool divide, bool from_general = false) {
    CHECK(Supports(x.op));
    CHECK(!divide || x.op == MathFpOp::kMul);
    const auto op = x.op;
    const unsigned width = x.width, frac = width == 64 ? 52 : 23;
    const uint64_t sign = uint64_t{1} << (width - 1),
                   inf = width == 64 ? 0x7ff0000000000000ULL : 0x7f800000;
    const bool cmp = MathFpCompare(op), fma = op == MathFpOp::kFma || op == MathFpOp::kFms;
    const bool step = op == MathFpOp::kRecps || op == MathFpOp::kRsqrts;
    const bool unary = op == MathFpOp::kRound || op == MathFpOp::kRsqrte ||
                       op == MathFpOp::kRecpe || op == MathFpOp::kSqrt || op == MathFpOp::kToInt;
    auto* done = as_.MakeLabel();
    if (op == MathFpOp::kAbs || op == MathFpOp::kNeg) {
      if (op == MathFpOp::kAbs)
        as_.BstrpickD(Assembler::t0, Assembler::t0, width - 2, 0);
      else {
        as_.LiOptimized(Assembler::t3, sign);
        as_.Xor(Assembler::t0, Assembler::t0, Assembler::t3);
      }
      return;
    }
    if (op == MathFpOp::kFromInt) {
      auto* ordinary = as_.MakeLabel();
      auto* converted = as_.MakeLabel();
      const unsigned integer_width = from_general ? x.int_width : width;
      auto convert = [&] {
        as_.Movgr2frD(Assembler::vr0, Assembler::t0);
        width == 64 ? as_.FfintDL(Assembler::vr0, Assembler::vr0)
                    : as_.FfintSL(Assembler::vr0, Assembler::vr0);
      };
      if (integer_width == 32) {
        if (x.uns)
          ZeroExtend32(Assembler::t0);
        else {
          as_.SlliD(Assembler::t0, Assembler::t0, 32);
          as_.SraiD(Assembler::t0, Assembler::t0, 32);
        }
        convert();
      } else {
        if (x.uns) {
          as_.SrliD(Assembler::t3, Assembler::t0, 63);
          as_.Beqz(Assembler::t3, *ordinary);
          // Right shift with sticky low bit preserves the rounding decision
          // for both S and D. Doubling the converted result is exact.
          as_.Andi(Assembler::t3, Assembler::t0, 1);
          as_.SrliD(Assembler::t0, Assembler::t0, 1);
          as_.Or(Assembler::t0, Assembler::t0, Assembler::t3);
          convert();
          MathFpCause();
          width == 64 ? as_.FaddD(Assembler::vr0, Assembler::vr0, Assembler::vr0)
                      : as_.FaddS(Assembler::vr0, Assembler::vr0, Assembler::vr0);
          as_.B(*converted);
        }
        as_.Bind(ordinary);
        convert();
      }
      MathFpCause();
      as_.Bind(converted);
      // The power-of-two scale is exact and cannot underflow for these
      // integer widths and legal fbits. Preserve conversion rounding/flags.
      if (x.fractional) {
        ScaleFixedConversion(width == 64, x.fractional);
      }
      as_.Movfr2grD(Assembler::t0, Assembler::vr0);
      if (width == 32) ZeroExtend32(Assembler::t0);
      return;
    }
    if (x.absolute) {
      as_.BstrpickD(Assembler::t0, Assembler::t0, width - 2, 0);
      as_.BstrpickD(Assembler::t1, Assembler::t1, width - 2, 0);
    }
    MathFpFlushInput(Assembler::t0, width);
    if (!unary) MathFpFlushInput(Assembler::t1, width);
    if (fma) MathFpFlushInput(Assembler::t2, width);
    if (op == MathFpOp::kToInt) {
      MathFpToInt(x);
      return;
    }
    if (step || op == MathFpOp::kFms) {
      as_.LiOptimized(Assembler::t3, sign);
      as_.Xor(Assembler::t0, Assembler::t0, Assembler::t3);
    }
    // Signaling NaNs have priority over quiet NaNs. For fused multiply-add
    // the addend is the first NaN operand in ARM's propagation order.
    const std::array<Register, 3> operands =
        fma ? std::array<Register, 3>{Assembler::t2, Assembler::t0, Assembler::t1}
            : std::array<Register, 3>{Assembler::t0, Assembler::t1, Assembler::t2};
    const unsigned count = unary ? 1 : fma ? 3 : 2;
    for (unsigned phase = 0; phase < 2; ++phase) {
      if (fma && phase) {
        // With a quiet NaN addend, infinity times zero still raises invalid
        // and returns the default NaN, before ordinary quiet propagation.
        auto* ordinary = as_.MakeLabel();
        auto* second = as_.MakeLabel();
        auto* invalid = as_.MakeLabel();
        as_.BstrpickD(Assembler::t3, Assembler::t2, width - 2, 0);
        as_.LiOptimized(Assembler::t5, inf);
        as_.Bgeu(Assembler::t5, Assembler::t3, *ordinary);
        as_.BstrpickD(Assembler::t3, Assembler::t0, width - 2, 0);
        as_.BstrpickD(Assembler::t4, Assembler::t1, width - 2, 0);
        as_.Bnez(Assembler::t3, *second);
        as_.Beq(Assembler::t4, Assembler::t5, *invalid);
        as_.B(*ordinary);
        as_.Bind(second);
        as_.Bnez(Assembler::t4, *ordinary);
        as_.Bne(Assembler::t3, Assembler::t5, *ordinary);
        as_.Bind(invalid);
        as_.Ori(Assembler::t7, Assembler::t7, 1);
        as_.LiOptimized(Assembler::t0, inf | (uint64_t{1} << (frac - 1)));
        as_.B(*done);
        as_.Bind(ordinary);
      }
      for (unsigned i = 0; i < count; ++i) {
        auto* next = as_.MakeLabel();
        const Register value = operands[i];
        as_.BstrpickD(Assembler::t3, value, width - 2, 0);
        as_.LiOptimized(Assembler::t4, inf);
        as_.Bgeu(Assembler::t4, Assembler::t3, *next);
        if (!phase) {
          as_.BstrpickD(Assembler::t3, value, frac - 1, frac - 1);
          as_.Bnez(Assembler::t3, *next);
          as_.Ori(Assembler::t7, Assembler::t7, 1);
        }
        if (cmp) {
          if (op != MathFpOp::kEq) as_.Ori(Assembler::t7, Assembler::t7, 1);
          as_.Move(Assembler::t0, Assembler::zero);
        } else if (phase && (op == MathFpOp::kMaxNum || op == MathFpOp::kMinNum)) {
          const Register other = i ? Assembler::t0 : Assembler::t1;
          auto* both = as_.MakeLabel();
          as_.BstrpickD(Assembler::t3, other, width - 2, 0);
          as_.Bltu(Assembler::t4, Assembler::t3, *both);
          as_.Move(Assembler::t0, other);
          as_.B(*done);
          as_.Bind(both);
          MathFpNaNResult(value, width);
        } else
          MathFpNaNResult(value, width);
        as_.B(*done);
        as_.Bind(next);
      }
    }
    if (cmp) {
      MathFpOrder(width);
      switch (op) {
        case MathFpOp::kEq:
          as_.Xor(Assembler::t0, Assembler::t3, Assembler::t4);
          as_.Sltu(Assembler::t0, Assembler::zero, Assembler::t0);
          as_.Xori(Assembler::t0, Assembler::t0, 1);
          break;
        case MathFpOp::kGt:
        case MathFpOp::kLe:
          as_.Sltu(Assembler::t0, Assembler::t4, Assembler::t3);
          break;
        default:
          as_.Sltu(Assembler::t0, Assembler::t3, Assembler::t4);
          break;
      }
      if (op == MathFpOp::kGe || op == MathFpOp::kLe) as_.Xori(Assembler::t0, Assembler::t0, 1);
      as_.SubD(Assembler::t0, Assembler::zero, Assembler::t0);
    } else if (op == MathFpOp::kRound)
      MathFpRoundBits(width, x.rounding, x.exact);
    else if (op == MathFpOp::kRsqrte)
      MathFpRsqrte(width);
    else if (op == MathFpOp::kRecpe)
      MathFpRecpe(width);
    else if (op == MathFpOp::kMax || op == MathFpOp::kMin || op == MathFpOp::kMaxNum ||
             op == MathFpOp::kMinNum) {
      const bool minimum = op == MathFpOp::kMin || op == MathFpOp::kMinNum;
      MathFpOrder(width);
      auto* nonzero = as_.MakeLabel();
      auto* other = as_.MakeLabel();
      as_.BstrpickD(Assembler::t5, Assembler::t0, width - 2, 0);
      as_.Bnez(Assembler::t5, *nonzero);
      as_.BstrpickD(Assembler::t5, Assembler::t1, width - 2, 0);
      as_.Bnez(Assembler::t5, *nonzero);
      if (minimum)
        as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
      else
        as_.And(Assembler::t0, Assembler::t0, Assembler::t1);
      as_.B(*done);
      as_.Bind(nonzero);
      as_.Bltu(
          minimum ? Assembler::t4 : Assembler::t3, minimum ? Assembler::t3 : Assembler::t4, *other);
      as_.B(*done);
      as_.Bind(other);
      as_.Move(Assembler::t0, Assembler::t1);
    } else {
      // Step operations define zero-times-infinity separately from FMA.
      if (step) {
        auto* regular = as_.MakeLabel();
        auto* special = as_.MakeLabel();
        auto* check_second = as_.MakeLabel();
        as_.BstrpickD(Assembler::t3, Assembler::t0, width - 2, 0);
        as_.BstrpickD(Assembler::t4, Assembler::t1, width - 2, 0);
        as_.LiOptimized(Assembler::t5, inf);
        as_.Bnez(Assembler::t3, *check_second);
        as_.Beq(Assembler::t4, Assembler::t5, *special);
        as_.B(*regular);
        as_.Bind(check_second);
        as_.Bnez(Assembler::t4, *regular);
        as_.Bne(Assembler::t3, Assembler::t5, *regular);
        as_.Bind(special);
        as_.LiOptimized(Assembler::t0,
                        op == MathFpOp::kRecps
                            ? (width == 64 ? 0x4000000000000000ULL : 0x40000000)
                            : (width == 64 ? 0x3ff8000000000000ULL : 0x3fc00000));
        as_.B(*done);
        as_.Bind(regular);
      }
      if (op == MathFpOp::kRsqrts) {
        // Halve a normal operand exactly BEFORE the fused operation to avoid
        // intermediate overflow/double rounding. If both are tiny, 3-a*b is
        // near 3 and halving its correctly rounded result is exact.
        auto* halve_a = as_.MakeLabel();
        auto* halve_b = as_.MakeLabel();
        auto* ready = as_.MakeLabel();
        auto* scaled = as_.MakeLabel();
        auto* unscaled = as_.MakeLabel();
        as_.BstrpickD(Assembler::t3, Assembler::t0, width - 2, frac);
        as_.BstrpickD(Assembler::t4, Assembler::t1, width - 2, frac);
        as_.LiOptimized(Assembler::t5, 1);
        as_.LiOptimized(Assembler::t5, width == 64 ? 2047 : 255);
        as_.Beq(Assembler::t3, Assembler::t5, *unscaled);
        as_.Beq(Assembler::t4, Assembler::t5, *unscaled);
        as_.LiOptimized(Assembler::t5, 1);
        as_.Bltu(Assembler::t5, Assembler::t3, *halve_a);
        as_.Bltu(Assembler::t5, Assembler::t4, *halve_b);
        as_.Bind(unscaled);
        as_.LiOptimized(Assembler::t2, width == 64 ? 0x4008000000000000ULL : 0x40400000);
        as_.B(*ready);
        as_.Bind(halve_a);
        as_.LiOptimized(Assembler::t5, uint64_t{1} << frac);
        as_.SubD(Assembler::t0, Assembler::t0, Assembler::t5);
        as_.B(*scaled);
        as_.Bind(halve_b);
        as_.LiOptimized(Assembler::t5, uint64_t{1} << frac);
        as_.SubD(Assembler::t1, Assembler::t1, Assembler::t5);
        as_.Bind(scaled);
        as_.LiOptimized(Assembler::t2, width == 64 ? 0x3ff8000000000000ULL : 0x3fc00000);
        as_.Bind(ready);
      } else if (op == MathFpOp::kRecps)
        as_.LiOptimized(Assembler::t2, width == 64 ? 0x4000000000000000ULL : 0x40000000);
      auto move = width == 64 ? &Assembler::Movgr2frD : &Assembler::Movgr2frW;
      (as_.*move)(Assembler::vr0, Assembler::t0);
      (as_.*move)(Assembler::vr1, Assembler::t1);
      (as_.*move)(Assembler::vr2, Assembler::t2);
      as_.Movgr2frD(Assembler::vr15, Assembler::t7);
      auto arithmetic = [&]() {
        switch (op) {
          case MathFpOp::kNegMul:
          case MathFpOp::kMul:
            if (divide)
              width == 64 ? as_.FdivD(Assembler::vr0, Assembler::vr0, Assembler::vr1)
                          : as_.FdivS(Assembler::vr0, Assembler::vr0, Assembler::vr1);
            else
              width == 64 ? as_.FmulD(Assembler::vr0, Assembler::vr0, Assembler::vr1)
                          : as_.FmulS(Assembler::vr0, Assembler::vr0, Assembler::vr1);
            break;
          case MathFpOp::kAdd:
            width == 64 ? as_.FaddD(Assembler::vr0, Assembler::vr0, Assembler::vr1)
                        : as_.FaddS(Assembler::vr0, Assembler::vr0, Assembler::vr1);
            break;
          case MathFpOp::kAbsDiff:
          case MathFpOp::kSub:
            width == 64 ? as_.FsubD(Assembler::vr0, Assembler::vr0, Assembler::vr1)
                        : as_.FsubS(Assembler::vr0, Assembler::vr0, Assembler::vr1);
            break;
          case MathFpOp::kSqrt:
            width == 64 ? as_.FsqrtD(Assembler::vr0, Assembler::vr0)
                        : as_.FsqrtS(Assembler::vr0, Assembler::vr0);
            break;
          default:
            width == 64
                ? as_.FmaddD(Assembler::vr0, Assembler::vr0, Assembler::vr1, Assembler::vr2)
                : as_.FmaddS(Assembler::vr0, Assembler::vr0, Assembler::vr1, Assembler::vr2);
            break;
        }
      };
      arithmetic();
      MathFpCause();
      as_.Movgr2frD(Assembler::vr16, Assembler::t3);  // original operation causes
      if (op == MathFpOp::kRsqrts) {
        auto* finish = as_.MakeLabel();
        as_.LiOptimized(Assembler::t3, width == 64 ? 0x4008000000000000ULL : 0x40400000);
        as_.Bne(Assembler::t2, Assembler::t3, *finish);
        as_.LiOptimized(Assembler::t3, width == 64 ? 0x3fe0000000000000ULL : 0x3f000000);
        (as_.*move)(Assembler::vr1, Assembler::t3);
        width == 64 ? as_.FmulD(Assembler::vr0, Assembler::vr0, Assembler::vr1)
                    : as_.FmulS(Assembler::vr0, Assembler::vr0, Assembler::vr1);
        as_.Bind(finish);
      }
      // ARM detects tininess before rounding, whereas the host FPU may
      // round a tiny result to the smallest normal value first. Re-evaluate
      // only that boundary with round-toward-zero to distinguish it exactly.
      auto* not_tiny = as_.MakeLabel();
      auto* tiny = as_.MakeLabel();
      auto* less = as_.MakeLabel();
      as_.Movfr2grD(Assembler::t3, Assembler::vr0);
      as_.BstrpickD(Assembler::t3, Assembler::t3, width - 2, 0);
      as_.LiOptimized(Assembler::t4, uint64_t{1} << frac);
      as_.Bltu(Assembler::t4, Assembler::t3, *not_tiny);
      as_.Bltu(Assembler::t3, Assembler::t4, *less);
      as_.Movfr2grD(Assembler::t3, Assembler::vr16);
      as_.Andi(Assembler::t3, Assembler::t3, 16);
      as_.Beqz(Assembler::t3, *not_tiny);
      as_.VorV(Assembler::vr13, Assembler::vr0, Assembler::vr0);
      as_.Movfcsr2gr(Assembler::t3);
      as_.Movgr2frD(Assembler::vr14, Assembler::t3);
      as_.LiOptimized(Assembler::t3, 0x100);
      as_.Movgr2fcsr(Assembler::t3);
      (as_.*move)(Assembler::vr0, Assembler::t0);
      (as_.*move)(Assembler::vr1, Assembler::t1);
      (as_.*move)(Assembler::vr2, Assembler::t2);
      arithmetic();
      as_.Movfr2grD(Assembler::t3, Assembler::vr0);
      as_.BstrpickD(Assembler::t3, Assembler::t3, width - 2, 0);
      as_.Movfr2grD(Assembler::t5, Assembler::vr14);
      as_.Movgr2fcsr(Assembler::t5);
      as_.VorV(Assembler::vr0, Assembler::vr13, Assembler::vr13);
      as_.Bgeu(Assembler::t3, Assembler::t4, *not_tiny);
      as_.B(*tiny);
      as_.Bind(less);
      as_.Bnez(Assembler::t3, *tiny);
      as_.Movfr2grD(Assembler::t3, Assembler::vr16);
      as_.Andi(Assembler::t3, Assembler::t3, 8);
      as_.Beqz(Assembler::t3, *not_tiny);
      as_.Bind(tiny);
      auto* gradual = as_.MakeLabel();
      as_.BstrpickD(Assembler::t3, Assembler::t6, 24, 24);
      as_.Beqz(Assembler::t3, *gradual);
      // FZ reports underflow without adding inexact. Preserve sticky flags
      // from preceding lanes and input-denormal handling.
      as_.Movfr2grD(Assembler::t7, Assembler::vr15);
      as_.Ori(Assembler::t7, Assembler::t7, 8);
      as_.Movfr2grD(Assembler::t3, Assembler::vr0);
      as_.BstrpickD(Assembler::t3, Assembler::t3, width - 1, width - 1);
      as_.SlliD(Assembler::t3, Assembler::t3, width - 1);
      (as_.*move)(Assembler::vr0, Assembler::t3);
      as_.B(*not_tiny);
      as_.Bind(gradual);
      as_.Movfr2grD(Assembler::t3, Assembler::vr16);
      as_.Andi(Assembler::t3, Assembler::t3, 16);
      as_.Beqz(Assembler::t3, *not_tiny);
      as_.Ori(Assembler::t7, Assembler::t7, 8);
      as_.Bind(not_tiny);
      as_.Movfr2grD(Assembler::t0, Assembler::vr0);
      if (width == 32) ZeroExtend32(Assembler::t0);
      // Native invalid operations produce ARM's canonical default NaN.
      as_.BstrpickD(Assembler::t3, Assembler::t0, width - 2, 0);
      as_.LiOptimized(Assembler::t4, inf);
      auto* output = as_.MakeLabel();
      as_.Bgeu(Assembler::t4, Assembler::t3, *output);
      as_.LiOptimized(Assembler::t0, inf | (uint64_t{1} << (frac - 1)));
      as_.B(*done);
      as_.Bind(output);
    }
    as_.Bind(done);
    if (op == MathFpOp::kAbsDiff) as_.BstrpickD(Assembler::t0, Assembler::t0, width - 2, 0);
    if (op == MathFpOp::kNegMul) {
      as_.LiOptimized(Assembler::t3, sign);
      as_.Xor(Assembler::t0, Assembler::t0, Assembler::t3);
    }
  }

 private:
  void ZeroExtend32(Register r) { as_.BstrpickD(r, r, 31, 0); }
  void LiHost(Register r, uint64_t value) { address_(r, value); }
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
  void MathFpNaNResult(Register value, unsigned width) {
    const uint64_t quiet = uint64_t{1} << (width == 64 ? 51 : 22);
    auto* payload = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.BstrpickD(Assembler::t3, Assembler::t6, 25, 25);
    as_.Beqz(Assembler::t3, *payload);
    as_.LiOptimized(Assembler::t0, width == 64 ? 0x7ff8000000000000ULL : 0x7fc00000);
    as_.B(*done);
    as_.Bind(payload);
    as_.LiOptimized(Assembler::t3, quiet);
    as_.Or(Assembler::t0, value, Assembler::t3);
    as_.Bind(done);
  }
  void MathFpCause() {
    as_.Movfcsr2gr(Assembler::t3);
    as_.BitrevW(Assembler::t3, Assembler::t3);
    as_.BstrpickD(Assembler::t3, Assembler::t3, 7, 3);
    as_.Or(Assembler::t7, Assembler::t7, Assembler::t3);
  }
  // t0/t1: finite operands. Return unsigned order keys in t3/t4; both
  // zero signs map to the same key. No host FP exceptions are generated.
  void MathFpOrder(unsigned width) {
    constexpr Register inputs[] = {Assembler::t0, Assembler::t1};
    constexpr Register outputs[] = {Assembler::t3, Assembler::t4};
    for (unsigned i = 0; i < 2; ++i) {
      auto* positive = as_.MakeLabel();
      auto* done = as_.MakeLabel();
      as_.BstrpickD(outputs[i], inputs[i], width - 2, 0);
      as_.Beqz(outputs[i], *positive);
      as_.SrliD(Assembler::t5, inputs[i], width - 1);
      as_.Beqz(Assembler::t5, *positive);
      as_.SubD(outputs[i], Assembler::zero, outputs[i]);
      as_.B(*done);
      as_.Bind(positive);
      as_.Bind(done);
      as_.LiOptimized(Assembler::t5, uint64_t{1} << 63);
      as_.Xor(outputs[i], outputs[i], Assembler::t5);
    }
  }
  // Round finite/infinite t0 to integral FP bits, preserving the sign of
  // zero. t8 records whether a fraction was discarded (for FCVT's IXC).
  void MathFpRoundBits(unsigned width, unsigned rounding, bool exact) {
    const unsigned frac = width == 64 ? 52 : 23, bias = width == 64 ? 1023 : 127;
    auto* done = as_.MakeLabel();
    auto* small = as_.MakeLabel();
    auto* increment = as_.MakeLabel();
    auto* choose = as_.MakeLabel();
    auto* truncate = as_.MakeLabel();
    as_.Move(Assembler::t8, Assembler::zero);
    as_.BstrpickD(Assembler::t1, Assembler::t0, width - 2, 0);
    as_.LiOptimized(Assembler::t3, uint64_t{bias + frac} << frac);
    as_.Bgeu(Assembler::t1, Assembler::t3, *done);
    as_.Beqz(Assembler::t1, *done);
    as_.LiOptimized(Assembler::t3, uint64_t{bias} << frac);
    as_.Bltu(Assembler::t1, Assembler::t3, *small);
    as_.SrliD(Assembler::t3, Assembler::t1, frac);
    as_.LiOptimized(Assembler::t4, bias + frac);
    as_.SubD(Assembler::t3, Assembler::t4, Assembler::t3);
    as_.LiOptimized(Assembler::t4, 1);
    as_.SllD(Assembler::t4, Assembler::t4, Assembler::t3);
    as_.AddiD(Assembler::t3, Assembler::t4, -1);
    as_.And(Assembler::t2, Assembler::t0, Assembler::t3);
    as_.Beqz(Assembler::t2, *done);
    as_.LiOptimized(Assembler::t8, 1);
    as_.LiOptimized(Assembler::t5, -1);
    as_.Xor(Assembler::t3, Assembler::t3, Assembler::t5);
    as_.And(Assembler::t0, Assembler::t0, Assembler::t3);
    // t2 remainder, t4 output increment, t1 sign; t3 half increment.
    as_.SrliD(Assembler::t1, Assembler::t0, width - 1);
    as_.SrliD(Assembler::t3, Assembler::t4, 1);
    as_.B(*choose);
    as_.Bind(small);
    as_.LiOptimized(Assembler::t8, 1);
    as_.Move(Assembler::t2, Assembler::t1);
    as_.LiOptimized(Assembler::t3, uint64_t{bias - 1} << frac);  // compare magnitude with 0.5
    as_.SrliD(Assembler::t1, Assembler::t0, width - 1);
    as_.SlliD(Assembler::t0, Assembler::t1, width - 1);
    as_.LiOptimized(Assembler::t4, uint64_t{bias} << frac);  // 0 -> 1.0
    as_.Bind(choose);
    if (rounding == 5)
      as_.BstrpickD(Assembler::t5, Assembler::t6, 23, 22);
    else
      as_.LiOptimized(Assembler::t5, rounding);
    auto* nearest = as_.MakeLabel();
    auto* up = as_.MakeLabel();
    auto* down = as_.MakeLabel();
    auto* away = as_.MakeLabel();
    as_.Beqz(Assembler::t5, *nearest);
    as_.AddiD(Assembler::t5, Assembler::t5, -1);
    as_.Beqz(Assembler::t5, *up);
    as_.AddiD(Assembler::t5, Assembler::t5, -1);
    as_.Beqz(Assembler::t5, *down);
    as_.AddiD(Assembler::t5, Assembler::t5, -1);
    as_.Beqz(Assembler::t5, *truncate);
    as_.B(*away);
    as_.Bind(up);
    as_.Beqz(Assembler::t1, *increment);
    as_.B(*truncate);
    as_.Bind(down);
    as_.Bnez(Assembler::t1, *increment);
    as_.B(*truncate);
    as_.Bind(nearest);
    as_.Bltu(Assembler::t3, Assembler::t2, *increment);
    as_.Bne(Assembler::t2, Assembler::t3, *truncate);
    as_.And(Assembler::t5, Assembler::t0, Assembler::t4);
    as_.Bnez(Assembler::t5, *increment);
    as_.B(*truncate);
    as_.Bind(away);
    as_.Bgeu(Assembler::t2, Assembler::t3, *increment);
    as_.B(*truncate);
    as_.Bind(increment);
    as_.AddD(Assembler::t0, Assembler::t0, Assembler::t4);
    as_.Bind(truncate);
    if (exact) as_.Ori(Assembler::t7, Assembler::t7, 16);
    as_.Bind(done);
  }
  // Fixed-point conversion truncates the mathematically scaled significand.
  // Do not scale in host FP: overflow there would raise spurious OFC/IXC and
  // may hide whether conversion itself saturates. Input FZ was handled above.
  void MathFpFixedToInt(const MathFpInsn& x) {
    const unsigned width = x.width, frac = width == 64 ? 52 : 23, bias = width == 64 ? 1023 : 127;
    auto* nan = as_.MakeLabel();
    auto* tiny = as_.MakeLabel();
    auto* left = as_.MakeLabel();
    auto* bounds = as_.MakeLabel();
    auto* overflow = as_.MakeLabel();
    auto* valid = as_.MakeLabel();
    auto* negative = as_.MakeLabel();
    auto* flags = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.SrliD(Assembler::t2, Assembler::t0, width - 1);
    as_.BstrpickD(Assembler::t1, Assembler::t0, width - 2, 0);
    as_.Move(Assembler::t8, Assembler::zero);
    as_.Move(Assembler::t0, Assembler::zero);
    as_.Beqz(Assembler::t1, *done);
    as_.LiOptimized(Assembler::t3, width == 64 ? 0x7ff0000000000000ULL : 0x7f800000);
    as_.Bltu(Assembler::t3, Assembler::t1, *nan);
    as_.SrliD(Assembler::t3, Assembler::t1, frac);
    as_.AddiD(Assembler::t3, Assembler::t3, int(x.fractional) - int(bias));
    as_.SrliD(Assembler::t4, Assembler::t3, 63);
    as_.Bnez(Assembler::t4, *tiny);
    as_.LiOptimized(Assembler::t4, 64);
    as_.Bgeu(Assembler::t3, Assembler::t4, *overflow);
    as_.BstrpickD(Assembler::t0, Assembler::t1, frac - 1, 0);
    as_.LiOptimized(Assembler::t4, uint64_t{1} << frac);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t4);
    as_.AddiD(Assembler::t3, Assembler::t3, -int(frac));
    as_.SrliD(Assembler::t4, Assembler::t3, 63);
    as_.Beqz(Assembler::t4, *left);
    as_.SubD(Assembler::t3, Assembler::zero, Assembler::t3);
    as_.SrlD(Assembler::t1, Assembler::t0, Assembler::t3);
    as_.SllD(Assembler::t4, Assembler::t1, Assembler::t3);
    as_.Xor(Assembler::t8, Assembler::t0, Assembler::t4);
    as_.Sltu(Assembler::t8, Assembler::zero, Assembler::t8);
    as_.Move(Assembler::t0, Assembler::t1);
    as_.B(*bounds);
    as_.Bind(left);
    as_.SllD(Assembler::t0, Assembler::t0, Assembler::t3);
    as_.Bind(bounds);
    if (x.uns) {
      as_.Bnez(Assembler::t2, *overflow);
      if (x.int_width == 32) {
        as_.LiOptimized(Assembler::t4, UINT32_MAX);
        as_.Bltu(Assembler::t4, Assembler::t0, *overflow);
      }
    } else {
      as_.LiOptimized(Assembler::t4, uint64_t{1} << (x.int_width - 1));
      as_.Bnez(Assembler::t2, *negative);
      as_.Bgeu(Assembler::t0, Assembler::t4, *overflow);
      as_.B(*valid);
      as_.Bind(negative);
      as_.Bltu(Assembler::t4, Assembler::t0, *overflow);
      as_.SubD(Assembler::t0, Assembler::zero, Assembler::t0);
    }
    as_.Bind(valid);
    as_.Bind(flags);
    as_.SlliD(Assembler::t8, Assembler::t8, 4);
    as_.Or(Assembler::t7, Assembler::t7, Assembler::t8);
    as_.B(*done);
    as_.Bind(tiny);
    as_.LiOptimized(Assembler::t8, 1);
    as_.B(*flags);
    as_.Bind(overflow);
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    auto* negative_bound = as_.MakeLabel();
    as_.Bnez(Assembler::t2, *negative_bound);
    as_.LiOptimized(Assembler::t0,
                    x.uns ? (x.int_width == 64 ? UINT64_MAX : UINT32_MAX)
                          : (uint64_t{1} << (x.int_width - 1)) - 1);
    as_.B(*done);
    as_.Bind(negative_bound);
    as_.LiOptimized(Assembler::t0, x.uns ? 0 : uint64_t{1} << (x.int_width - 1));
    as_.B(*done);
    as_.Bind(nan);
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    as_.Move(Assembler::t0, Assembler::zero);
    as_.Bind(done);
    if (x.int_width == 32) ZeroExtend32(Assembler::t0);
  }
  void MathFpToInt(const MathFpInsn& x) {
    if (x.fractional) {
      MathFpFixedToInt(x);
      return;
    }
    const unsigned width = x.width, frac = width == 64 ? 52 : 23, bias = width == 64 ? 1023 : 127;
    auto* nan = as_.MakeLabel();
    auto* negative = as_.MakeLabel();
    auto* overflow = as_.MakeLabel();
    auto* valid = as_.MakeLabel();
    auto* zero = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.BstrpickD(Assembler::t1, Assembler::t0, width - 2, 0);
    as_.LiOptimized(Assembler::t3, width == 64 ? 0x7ff0000000000000ULL : 0x7f800000);
    as_.Bltu(Assembler::t3, Assembler::t1, *nan);
    MathFpRoundBits(width, x.rounding, false);
    as_.BstrpickD(Assembler::t1, Assembler::t0, width - 2, 0);
    as_.Beqz(Assembler::t1, *zero);
    as_.SrliD(Assembler::t2, Assembler::t0, width - 1);
    as_.LiOptimized(Assembler::t3, uint64_t{bias + x.int_width - (x.uns ? 0 : 1)} << frac);
    as_.Bnez(Assembler::t2, *negative);
    as_.Bgeu(Assembler::t1, Assembler::t3, *overflow);
    as_.B(*valid);
    as_.Bind(negative);
    if (x.uns)
      as_.B(*overflow);
    else
      as_.Bltu(Assembler::t3, Assembler::t1, *overflow);
    as_.Bind(valid);
    as_.SrliD(Assembler::t3, Assembler::t1, frac);
    as_.AddiD(Assembler::t3, Assembler::t3, -int(bias + frac));
    as_.BstrpickD(Assembler::t0, Assembler::t1, frac - 1, 0);
    as_.LiOptimized(Assembler::t4, uint64_t{1} << frac);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t4);
    auto* left = as_.MakeLabel();
    auto* sign = as_.MakeLabel();
    as_.SrliD(Assembler::t4, Assembler::t3, 63);
    as_.Beqz(Assembler::t4, *left);
    as_.SubD(Assembler::t3, Assembler::zero, Assembler::t3);
    as_.SrlD(Assembler::t0, Assembler::t0, Assembler::t3);
    as_.B(*sign);
    as_.Bind(left);
    as_.SllD(Assembler::t0, Assembler::t0, Assembler::t3);
    as_.Bind(sign);
    auto* flags = as_.MakeLabel();
    as_.Beqz(Assembler::t2, *flags);
    as_.SubD(Assembler::t0, Assembler::zero, Assembler::t0);
    as_.Bind(flags);
    as_.SlliD(Assembler::t8, Assembler::t8, 4);
    as_.Or(Assembler::t7, Assembler::t7, Assembler::t8);
    as_.B(*done);
    as_.Bind(zero);
    as_.Move(Assembler::t0, Assembler::zero);
    as_.B(*flags);
    as_.Bind(overflow);
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    auto* negative_bound = as_.MakeLabel();
    as_.Bnez(Assembler::t2, *negative_bound);
    as_.LiOptimized(Assembler::t0,
                    x.uns ? (x.int_width == 64 ? UINT64_MAX : UINT32_MAX)
                          : (uint64_t{1} << (x.int_width - 1)) - 1);
    as_.B(*done);
    as_.Bind(negative_bound);
    as_.LiOptimized(Assembler::t0, x.uns ? 0 : uint64_t{1} << (x.int_width - 1));
    as_.B(*done);
    as_.Bind(nan);
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    as_.Move(Assembler::t0, Assembler::zero);
    as_.Bind(done);
    if (x.int_width == 32) ZeroExtend32(Assembler::t0);
  }
  void MathFpRecpe(unsigned width) {
    const unsigned frac = width == 64 ? 52 : 23, bias = width == 64 ? 1023 : 127;
    const uint64_t inf = width == 64 ? 0x7ff0000000000000ULL : 0x7f800000;
    auto* zero = as_.MakeLabel();
    auto* infinity = as_.MakeLabel();
    auto* overflow = as_.MakeLabel();
    auto* ordinary = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.BstrpickD(Assembler::t1, Assembler::t0, width - 2, 0);
    as_.SrliD(Assembler::t5, Assembler::t0, width - 1);
    as_.SlliD(Assembler::t5, Assembler::t5, width - 1);
    as_.Beqz(Assembler::t1, *zero);
    as_.LiOptimized(Assembler::t3, inf);
    as_.Beq(Assembler::t1, Assembler::t3, *infinity);
    as_.LiOptimized(Assembler::t3, uint64_t{1} << (frac - 2));
    as_.Bltu(Assembler::t1, Assembler::t3, *overflow);
    as_.SrliD(Assembler::t1, Assembler::t1, frac);
    as_.LiOptimized(Assembler::t3, 2 * bias - 1);
    as_.Bltu(Assembler::t1, Assembler::t3, *ordinary);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 24, 24);
    as_.Beqz(Assembler::t3, *ordinary);
    as_.Ori(Assembler::t7, Assembler::t7, 8);
    as_.B(*infinity);
    as_.Bind(ordinary);
    as_.BstrpickD(Assembler::t2, Assembler::t0, frac - 1, 0);
    auto* normalized = as_.MakeLabel();
    auto* shifted = as_.MakeLabel();
    as_.Bnez(Assembler::t1, *normalized);
    as_.BstrpickD(Assembler::t3, Assembler::t2, frac - 1, frac - 1);
    as_.SlliD(Assembler::t2, Assembler::t2, 1);
    as_.Bnez(Assembler::t3, *normalized);
    as_.AddiD(Assembler::t1, Assembler::zero, -1);
    as_.SlliD(Assembler::t2, Assembler::t2, 1);
    as_.Bind(normalized);
    // ARM's nine-bit fixed-point reciprocal estimate, using exact integers.
    as_.BstrpickD(Assembler::t2, Assembler::t2, frac - 1, frac - 8);
    as_.Ori(Assembler::t2, Assembler::t2, 256);
    as_.SlliD(Assembler::t2, Assembler::t2, 1);
    as_.Ori(Assembler::t2, Assembler::t2, 1);
    as_.LiOptimized(Assembler::t3, 1u << 19);
    as_.DivDU(Assembler::t2, Assembler::t3, Assembler::t2);
    as_.AddiD(Assembler::t2, Assembler::t2, 1);
    as_.SrliD(Assembler::t2, Assembler::t2, 1);
    as_.Andi(Assembler::t2, Assembler::t2, 255);
    as_.SlliD(Assembler::t2, Assembler::t2, frac - 8);
    as_.LiOptimized(Assembler::t3, 2 * bias - 1);
    as_.SubD(Assembler::t1, Assembler::t3, Assembler::t1);
    as_.LiOptimized(Assembler::t3, 1);
    as_.Bgeu(Assembler::t1, Assembler::t3, *shifted);
    // Exponent zero: produce a subnormal without inexact/underflow.
    as_.LiOptimized(Assembler::t3, uint64_t{1} << frac);
    as_.Or(Assembler::t2, Assembler::t2, Assembler::t3);
    as_.SrliD(Assembler::t2, Assembler::t2, 1);
    as_.Bind(shifted);
    auto* pack = as_.MakeLabel();
    as_.LiOptimized(Assembler::t3, UINT64_MAX);
    as_.Bne(Assembler::t1, Assembler::t3, *pack);
    as_.LiOptimized(Assembler::t3, uint64_t{1} << frac);
    as_.Or(Assembler::t2, Assembler::t2, Assembler::t3);
    as_.SrliD(Assembler::t2, Assembler::t2, 2);
    as_.Move(Assembler::t1, Assembler::zero);
    as_.Bind(pack);
    as_.SlliD(Assembler::t1, Assembler::t1, frac);
    as_.Or(Assembler::t0, Assembler::t1, Assembler::t2);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t5);
    as_.B(*done);
    as_.Bind(overflow);
    as_.Ori(Assembler::t7, Assembler::t7, 20);
    as_.LiOptimized(Assembler::t0, inf);
    as_.BstrpickD(Assembler::t3, Assembler::t6, 23, 22);
    auto* signed_result = as_.MakeLabel();
    auto* maxnormal = as_.MakeLabel();
    as_.Beqz(Assembler::t3, *signed_result);
    as_.LiOptimized(Assembler::t4, 3);
    as_.Beq(Assembler::t3, Assembler::t4, *maxnormal);
    as_.SrliD(Assembler::t4, Assembler::t5, width - 1);
    as_.AddiD(Assembler::t4, Assembler::t4, 1);
    as_.Beq(Assembler::t3, Assembler::t4, *signed_result);
    as_.Bind(maxnormal);
    as_.AddiD(Assembler::t0, Assembler::t0, -1);
    as_.Bind(signed_result);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t5);
    as_.B(*done);
    as_.Bind(zero);
    as_.LiOptimized(Assembler::t0, inf);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t5);
    as_.Ori(Assembler::t7, Assembler::t7, 2);
    as_.B(*done);
    as_.Bind(infinity);
    as_.Move(Assembler::t0, Assembler::t5);
    as_.Bind(done);
  }

  void MathFpRsqrte(unsigned width) {
    const unsigned frac = width == 64 ? 52 : 23, bias = width == 64 ? 1023 : 127;
    const uint64_t inf = width == 64 ? 0x7ff0000000000000ULL : 0x7f800000;
    auto* zero = as_.MakeLabel();
    auto* invalid = as_.MakeLabel();
    auto* infinity = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    as_.BstrpickD(Assembler::t1, Assembler::t0, width - 2, 0);
    as_.Beqz(Assembler::t1, *zero);
    as_.SrliD(Assembler::t2, Assembler::t0, width - 1);
    as_.Bnez(Assembler::t2, *invalid);
    as_.LiOptimized(Assembler::t2, inf);
    as_.Beq(Assembler::t1, Assembler::t2, *infinity);
    as_.SrliD(Assembler::t1, Assembler::t0, frac);
    as_.BstrpickD(Assembler::t2, Assembler::t0, frac - 1, 0);
    auto* normalized = as_.MakeLabel();
    auto* normalize = as_.MakeLabel();
    auto* shift_done = as_.MakeLabel();
    as_.Bnez(Assembler::t1, *normalized);
    as_.LiOptimized(Assembler::t3, uint64_t{1} << (frac - 1));
    as_.Bind(normalize);
    as_.Bgeu(Assembler::t2, Assembler::t3, *shift_done);
    as_.SlliD(Assembler::t2, Assembler::t2, 1);
    as_.AddiD(Assembler::t1, Assembler::t1, -1);
    as_.B(*normalize);
    as_.Bind(shift_done);
    as_.BstrpickD(Assembler::t2, Assembler::t2, frac - 2, 0);
    as_.SlliD(Assembler::t2, Assembler::t2, 1);
    as_.Bind(normalized);
    as_.Andi(Assembler::t3, Assembler::t1, 1);
    auto* even = as_.MakeLabel();
    auto* lookup = as_.MakeLabel();
    as_.Beqz(Assembler::t3, *even);
    as_.SrliD(Assembler::t2, Assembler::t2, frac - 7);
    as_.Ori(Assembler::t2, Assembler::t2, 128);
    as_.B(*lookup);
    as_.Bind(even);
    as_.SrliD(Assembler::t2, Assembler::t2, frac - 8);
    as_.Ori(Assembler::t2, Assembler::t2, 256);
    as_.Bind(lookup);
    LiHost(Assembler::t3, reinterpret_cast<uintptr_t>(kPreciseFpRsqrtEstimate.data()));
    as_.AddD(Assembler::t3, Assembler::t3, Assembler::t2);
    as_.LdBU(Assembler::t0, Assembler::t3, 0);
    as_.SlliD(Assembler::t0, Assembler::t0, frac - 8);
    as_.LiOptimized(Assembler::t3, 3 * bias - 1);
    as_.SubD(Assembler::t1, Assembler::t3, Assembler::t1);
    as_.SrliD(Assembler::t1, Assembler::t1, 1);
    as_.SlliD(Assembler::t1, Assembler::t1, frac);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
    as_.B(*done);
    as_.Bind(zero);
    as_.LiOptimized(Assembler::t1, inf);
    as_.Or(Assembler::t0, Assembler::t0, Assembler::t1);
    as_.Ori(Assembler::t7, Assembler::t7, 2);
    as_.B(*done);
    as_.Bind(invalid);
    as_.LiOptimized(Assembler::t0, inf | (uint64_t{1} << (frac - 1)));
    as_.Ori(Assembler::t7, Assembler::t7, 1);
    as_.B(*done);
    as_.Bind(infinity);
    as_.Move(Assembler::t0, Assembler::zero);
    as_.Bind(done);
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

  Assembler& as_;
  HostAddress address_;
};
}  // namespace berberis
#endif
