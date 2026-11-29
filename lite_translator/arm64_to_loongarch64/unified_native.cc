// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/lite_translator/unified_native.h"

#include <asm/hwcap.h>
#include <asm/sigcontext.h>
#include <sys/auxv.h>
#include <sys/ucontext.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <climits>
#include <cstring>
#include <map>
#include <optional>
#include <vector>

#include "berberis/assembler/loongarch64.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/precise_fp_lane.h"
#include "berberis/lite_translator/shared_fp_helper.h"
#include "berberis/lite_translator/translation_diagnostics.h"
#include "berberis/optimizing_translator/fp_class_analysis.h"
#include "berberis/optimizing_translator/fp_helper_key.h"
#include "berberis/optimizing_translator/live_range_split.h"
#include "berberis/optimizing_translator/machine_ir.h"
#include "berberis/optimizing_translator/native_allocation.h"
#include "berberis/optimizing_translator/recovery_table.h"
#include "berberis/optimizing_translator/region_optimizer.h"
#include "berberis/optimizing_translator/vector_crypto.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/recovery_code.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {
using namespace opt;
using A = loongarch64::Assembler;
using R = loongarch64::Register;
using V = loongarch64::SimdRegister;
// No Lite fixed-cache, ABI-preserved, thread, or guest-PC register is stolen.
constexpr std::array<R, 15> kRegisters = {A::a0,
                                          A::a1,
                                          A::a2,
                                          A::a3,
                                          A::a4,
                                          A::a5,
                                          A::a6,
                                          A::a7,
                                          A::t2,
                                          A::t3,
                                          A::t4,
                                          A::t5,
                                          A::t6,
                                          A::t7,
                                          A::t8};
// enable_callee_saved_gprs: $s0..$s5 join the bank. The unified backend has no
// other use for them ($s6 is the FPCR flag, $s7/$s8 the PC and ThreadState);
// every helper, trampoline and the host-call recovery setjmp preserve them,
// and Lite regions reload their own $s0..$s6 caches at entry, so values in
// them never need saving around calls and never outlive the region.
constexpr std::array<R, 6> kCalleeSavedRegisters = {A::s0, A::s1, A::s2, A::s3, A::s4, A::s5};
R Physical(unsigned index) {
  for (auto r : kRegisters)
    if (r.GetPhysicalIndex() == index) return r;
  for (auto r : kCalleeSavedRegisters)
    if (r.GetPhysicalIndex() == index) return r;
  UNREACHABLE();
}
// vr0..vr3 are scratch; FP activations preserve and borrow vr4/vr5. vr6..vr8
// belong to Lite's fixed cache, and
// vr24..vr31 are host ABI-preserved. Helpers are not admitted in this region.
constexpr std::array<V, 15> kVectorRegisters = {A::vr9,
                                                A::vr10,
                                                A::vr11,
                                                A::vr12,
                                                A::vr13,
                                                A::vr14,
                                                A::vr15,
                                                A::vr16,
                                                A::vr17,
                                                A::vr18,
                                                A::vr19,
                                                A::vr20,
                                                A::vr21,
                                                A::vr22,
                                                A::vr23};
V VectorPhysical(unsigned index) {
  for (auto r : kVectorRegisters)
    if (r.GetPhysicalIndex() == index) return r;
  UNREACHABLE();
}
constexpr auto kNativeSlots = [] {
  std::array<unsigned, kStateSlots> slots{};
  for (unsigned i = 0; i < slots.size(); ++i) slots[i] = i;
  return slots;
}();
static_assert(CPUState::kFlagNegative == 8 && CPUState::kFlagZero == 4 &&
              CPUState::kFlagCarry == 2 && CPUState::kFlagOverflow == 1);
bool HasScalarMinMaxFast(const FpDescriptor& f, unsigned width) {
  const bool minimum = f.operation == FpOperation::kMin || f.operation == FpOperation::kMinNum;
  if ((!minimum && f.operation != FpOperation::kMax && f.operation != FpOperation::kMaxNum) ||
      f.lanes != 1 || f.absolute || f.zero || f.pair || f.general || f.from_general || f.indexed ||
      f.reduction || f.conditional || (width != 32 && width != 64))
    return false;
  return true;
}
bool HasVectorFloatFast(const FpDescriptor& f, unsigned width) {
  const bool fused = f.operation == FpOperation::kFma;
  if (f.lanes <= 1 || f.absolute || f.zero || f.pair || f.general || f.from_general ||
      f.reduction || f.conditional || f.negate_addend || (width != 32 && width != 64) ||
      (!fused && f.operation != FpOperation::kMul && f.operation != FpOperation::kAdd &&
       f.operation != FpOperation::kSub))
    return false;
  return true;
}
bool HasFloatingPoint(const Region& r) {
  for (const auto& b : r.blocks)
    for (const auto& n : b.nodes)
      if (n.op == Op::kFloat) return true;
  return false;
}
// Target of a direct B, B.cond, CBZ/CBNZ or TBZ/TBNZ; nullopt for anything else.
std::optional<uint64_t> DirectBranchTarget(uint32_t word, uint64_t pc) {
  auto offset = [](uint32_t field, unsigned bits) {
    return int64_t(uint64_t(field) << (64 - bits)) >> (64 - bits);
  };
  if ((word & 0xfc000000u) == 0x14000000u) return pc + offset(word & 0x3ffffffu, 26) * 4;
  if ((word & 0xff000010u) == 0x54000000u || (word & 0x7e000000u) == 0x34000000u)
    return pc + offset((word >> 5) & 0x7ffffu, 19) * 4;
  if ((word & 0x7e000000u) == 0x36000000u) return pc + offset((word >> 5) & 0x3fffu, 14) * 4;
  return std::nullopt;
}
// With `bitwise_without_fcsr` (native FP and berberis.bitwise_fp_skip_fcsr),
// FABS/FNEG do not count: their native lowering reads neither rounding mode
// nor exception enables, raises no Flags and passes FPSR through, and FPCR
// special modes still branch to the fallback. A region whose FP work is only
// these then skips the FCSR save/set, Flag folding and restore at its entry
// and every exit, e.g. a libm fabs() reached through its PLT stub.
bool NeedsHardwareFpEnvironment(const Region& r, bool bitwise_without_fcsr = false) {
  for (const auto& b : r.blocks)
    for (const auto& n : b.nodes)
      if (n.op == Op::kFloat && n.fp.operation != FpOperation::kToInt &&
          !(bitwise_without_fcsr &&
            (n.fp.operation == FpOperation::kAbs || n.fp.operation == FpOperation::kNeg)))
        return true;
  return false;
}
// Node shapes that NativeFloat/NativeCompare lower without an unconditional
// exact leaf. Keep in sync with their early returns.
bool NativeCompareShape(const Node& n) {
  const auto& f = n.fp;
  return f.operation == FpOperation::kCompareFlags && !f.conditional && f.lanes == 1 &&
         (n.width == 32 || n.width == 64);
}
bool NativeFloatShape(const Node& n) {
  const auto& f = n.fp;
  const bool fused = f.operation == FpOperation::kFma || f.operation == FpOperation::kFms;
  if ((n.width != 32 && n.width != 64) || f.absolute || f.zero || f.pair || f.general ||
      f.from_general || f.reduction || f.conditional || (f.negate_addend && !fused))
    return false;
  switch (f.operation) {
    case FpOperation::kAdd:
    case FpOperation::kSub:
    case FpOperation::kMul:
    case FpOperation::kDiv:
    case FpOperation::kSqrt:
    case FpOperation::kMaxNum:
    case FpOperation::kMinNum:
    case FpOperation::kMax:
    case FpOperation::kMin:
    case FpOperation::kFma:
    case FpOperation::kFms:
    case FpOperation::kAbs:
    case FpOperation::kNeg:
      break;
    default:
      return false;
  }
  const bool unary = f.operation == FpOperation::kSqrt || f.operation == FpOperation::kAbs ||
                     f.operation == FpOperation::kNeg;
  if (f.indexed && unary) return false;
  const bool vector = f.lanes > 1;
  return !vector || f.lanes * n.width == 128 || f.lanes * n.width == 64;
}
// FRECPS/FRSQRTS (enable_native_fp_step) and FRECPE/FRSQRTE
// (enable_fast_estimate) lowered by NativeReciprocal.
bool NativeReciprocalShape(const Node& n, bool step, bool estimate) {
  const auto& f = n.fp;
  const auto op = f.operation;
  const bool is_step = op == FpOperation::kRecps || op == FpOperation::kRsqrts;
  const bool is_estimate = op == FpOperation::kRecpe || op == FpOperation::kRsqrte;
  if (!(is_step && step) && !(is_estimate && estimate)) return false;
  if ((n.width != 32 && n.width != 64) || f.absolute || f.zero || f.pair || f.general ||
      f.from_general || f.reduction || f.conditional || f.indexed || f.negate_addend || f.high ||
      f.fractional)
    return false;
  return f.lanes == 1 || f.lanes * n.width == 128 || f.lanes * n.width == 64;
}
// Scalar conversions lowered by NativeConvert. ARM rounding 0..3 (N, P, M, Z)
// maps to ftintrne/rp/rm/rz, ties-away (4) to a biased ftintrz with
// enable_native_ties_away (TiesAwayBias); fixed-point, vector and unsigned
// results stay exact. UCVTF only for 32-bit sources (exact via int64).
// Lanes of a full 128-bit vector, a 64-bit vector, or a scalar SIMD element.
bool LaneShape(const FpDescriptor& f, unsigned width) {
  return f.lanes == 1 || f.lanes * width == 128 || f.lanes * width == 64;
}
// `fixed` (enable_native_fp_fixed) admits fixed-point forms, `ucvtf64`
// (enable_native_ucvtf64) UCVTF from a 64-bit general register, `ties_away`
// (enable_native_ties_away) FCVTAS and FCVTAU.
bool NativeConvertShape(const Node& n,
                        bool fixed = false,
                        bool ucvtf64 = false,
                        bool ties_away = false) {
  const auto& f = n.fp;
  // Truncation, also of the biased ties-away value.
  const bool truncating = f.rounding == 3 || (ties_away && f.rounding == 4);
  if ((f.fractional && !fixed) || f.high || f.pair || f.reduction || f.indexed || f.conditional ||
      f.absolute || f.zero || f.negate_addend || (n.width != 32 && n.width != 64))
    return false;
  switch (f.operation) {
    case FpOperation::kToInt:
      if (f.general) {
        // To W/X: signed with ARM rounding 0..3; unsigned truncation for the
        // same-width forms provided by LSX (W from S, X from D).
        if (f.lanes != 1 || (f.int_width != 32 && f.int_width != 64)) return false;
        return f.uns ? truncating && f.int_width == n.width : f.rounding <= 3 || truncating;
      }
      // SIMD forms keep the lane width; LSX has unsigned truncation only.
      return LaneShape(f, n.width) && f.int_width == n.width &&
             (f.uns ? truncating : f.rounding <= 3 || truncating);
    case FpOperation::kFromInt:
      if (f.from_general)
        return f.lanes == 1 && !f.general && (f.int_width == 32 || f.int_width == 64) &&
               (!f.uns || f.int_width == 32 || ucvtf64);
      return !f.general && LaneShape(f, n.width);
    case FpOperation::kConvert:
      return f.lanes == 1 &&
             ((n.width == 32 && f.output_width == 64) || (n.width == 64 && f.output_width == 32));
    default:
      return false;
  }
}
// FRINTN/P/M/Z/I/X lowered by NativeRound (enable_native_fp_round). FRINTA
// has no LoongArch mode: with enable_native_ties_away too, it truncates the
// biased value (TiesAwayBias); otherwise it stays exact.
bool NativeRoundShape(const Node& n, bool enabled, bool ties_away = false) {
  const auto& f = n.fp;
  if (!enabled || f.operation != FpOperation::kRound || (n.width != 32 && n.width != 64) ||
      (f.rounding == 4 && !ties_away) || f.absolute || f.zero || f.pair || f.general ||
      f.from_general || f.reduction || f.conditional || f.indexed || f.negate_addend || f.high ||
      f.fractional || f.uns)
    return false;
  return LaneShape(f, n.width);
}
// FCVTL[2]/FCVTN[2] between S and D, lowered by NativeVectorConvert
// (enable_native_fp_vconvert).
bool NativeVectorConvertShape(const Node& n, bool enabled) {
  const auto& f = n.fp;
  return enabled && f.operation == FpOperation::kConvert && f.lanes == 2 &&
         ((n.width == 32 && f.output_width == 64) || (n.width == 64 && f.output_width == 32)) &&
         !f.absolute && !f.zero && !f.pair && !f.general && !f.from_general && !f.reduction &&
         !f.conditional && !f.indexed && !f.negate_addend && !f.fractional && !f.uns;
}
// Pairwise (FADDP/FMAX[NM]P/FMIN[NM]P, vector or scalar) and the 4S tree
// reductions (FMAX[NM]V/FMIN[NM]V): even/odd lanes in ARM operand order.
bool NativePairShape(const Node& n) {
  const auto& f = n.fp;
  if (!(f.pair || f.reduction) || f.absolute || f.zero || f.indexed || f.general ||
      f.from_general || f.conditional || f.negate_addend || (n.width != 32 && n.width != 64))
    return false;
  switch (f.operation) {
    case FpOperation::kAdd:
    case FpOperation::kMax:
    case FpOperation::kMin:
    case FpOperation::kMaxNum:
    case FpOperation::kMinNum:
      break;
    default:
      return false;
  }
  if (f.reduction) return n.width == 32 && f.operation != FpOperation::kAdd;
  return f.lanes == 1 || f.lanes * n.width == 128 || (n.width == 32 && f.lanes == 2);
}
// Lazy FPSR pays an FCSR save/restore around every exact leaf call, so it is
// only profitable when no FP node in the region needs the leaf by shape.
bool AllFloatNative(const Region& r, const LiteTranslateParams& p) {
  for (const auto& b : r.blocks)
    for (const auto& n : b.nodes)
      if (n.op == Op::kFloat && !NativeFloatShape(n) && !NativeCompareShape(n) &&
          !NativeConvertShape(
              n, p.enable_native_fp_fixed, p.enable_native_ucvtf64, p.enable_native_ties_away) &&
          !NativePairShape(n) &&
          !NativeReciprocalShape(n, p.enable_native_fp_step, p.enable_fast_estimate) &&
          !NativeRoundShape(n, p.enable_native_fp_round, p.enable_native_ties_away) &&
          !NativeVectorConvertShape(n, p.enable_native_fp_vconvert))
        return false;
  return true;
}
// True when guest code reads FPSR as data (MRS FPSR) inside the region. Lazy
bool WritesFpcr(const Region& r) {
  for (const auto& b : r.blocks)
    for (const auto& n : b.nodes)
      if (n.op == Op::kWriteFpcr) return true;
  return false;
}
// enable_fz_guard_sharing, for a region without FPCR writes: the values no
// lane of which is subnormal whenever FPCR.FZ is set. Under FZ every FP
// arithmetic result is flushed (ARM FPRound; the native FZ path flushes or
// keeps results away from the tiny range, the exact path is ARM itself), and
// the whole region runs with the FPCR it was entered with. Zero splats
// qualify too; a block parameter does when every incoming argument does.
// FABS/FNEG are excluded (they do not flush), so are general, conditional
// and high-half forms, whose results keep other lanes or are not FP data.
std::vector<bool> FzNormalValues(const Region& r) {
  std::vector<bool> normal(r.values.size(), false);
  auto zero_constant = [&](ValueId id) {
    if (id == kInvalid || id >= r.values.size() || r.values[id].definition < 0) return false;
    const auto& d = r.blocks[r.values[id].block].nodes[r.values[id].definition];
    return d.op == Op::kConstant && d.immediate == 0;
  };
  for (const auto& b : r.blocks)
    for (const auto& n : b.nodes) {
      if (n.output == kInvalid || n.output >= normal.size()) continue;
      if (n.op == Op::kVectorSplat && zero_constant(n.inputs[0])) normal[n.output] = true;
      if (n.op != Op::kFloat || n.fp.general || n.fp.conditional || n.fp.high ||
          (n.width != 32 && n.width != 64))
        continue;
      switch (n.fp.operation) {
        case FpOperation::kAdd:
        case FpOperation::kSub:
        case FpOperation::kMul:
        case FpOperation::kDiv:
        case FpOperation::kSqrt:
        case FpOperation::kFma:
        case FpOperation::kFms:
        case FpOperation::kMax:
        case FpOperation::kMin:
        case FpOperation::kMaxNum:
        case FpOperation::kMinNum:
          normal[n.output] = true;
          break;
        default:
          break;
      }
    }
  // Block parameters: optimistic, then refuted by any incoming argument. The
  // entry blocks' parameters come from outside the region.
  for (unsigned b = r.entry_count; b < r.blocks.size(); ++b)
    for (ValueId p : r.blocks[b].parameters)
      if (p != kInvalid && p < normal.size() && r.values[p].definition < 0) normal[p] = true;
  for (unsigned b = 0; b < r.entry_count; ++b)
    for (ValueId p : r.blocks[b].parameters)
      if (p != kInvalid && p < normal.size()) normal[p] = false;
  for (bool changed = true; changed;) {
    changed = false;
    for (const auto& b : r.blocks)
      for (const auto& e : b.successors) {
        if (e.target == kInvalid) continue;
        const auto& params = r.blocks[e.target].parameters;
        for (unsigned s = 0; s < kSlots; ++s) {
          const ValueId p = params[s];
          if (p == kInvalid || p >= normal.size() || !normal[p] || r.values[p].definition >= 0)
            continue;
          const ValueId a = e.arguments[s];
          if (a == kInvalid || a >= normal.size() || !normal[a]) {
            normal[p] = false;
            changed = true;
          }
        }
      }
  }
  return normal;
}
// FPSR keeps native exception bits in host Flags until a region exit, so such
// regions keep exact per-operation FPSR instead.
bool ObservesFpsr(const Region& r) {
  std::vector<bool> fpsr(r.values.size(), false);
  auto mark = [&](ValueId id) {
    if (id != kInvalid && id < fpsr.size()) fpsr[id] = true;
  };
  for (const auto& b : r.blocks) {
    mark(b.parameters[kFpsrSlot]);
    for (const auto& n : b.nodes) {
      mark(n.fpsr_out);
      if (n.op == Op::kWriteFpsr) mark(n.output);
    }
  }
  for (const auto& b : r.blocks)
    for (const auto& n : b.nodes)
      for (ValueId input : n.inputs)
        if (input != kInvalid && input < fpsr.size() && fpsr[input]) return true;
  return false;
}
bool HasAtomic(const Region& r) {
  for (const auto& b : r.blocks)
    for (const auto& n : b.nodes)
      if (n.op == Op::kAtomic || n.op == Op::kStoreExclusive) return true;
  return false;
}
bool HasRepeatedFpPair(const Region& r) {
  for (const auto& b : r.blocks) {
    std::vector<std::array<uint32_t, 3>> pairs;
    for (const auto& n : b.nodes) {
      if (n.op != Op::kFloat || n.fp.lanes <= 1) continue;
      const std::array<uint32_t, 3> pair{n.inputs[0], n.inputs[1], n.width};
      if (std::find(pairs.begin(), pairs.end(), pair) != pairs.end()) return true;
      pairs.push_back(pair);
    }
  }
  return false;
}
constexpr unsigned kFpScratchBytes = 336;  // +16: lazy-FPSR FCSR save slot.
// Both LBT flag lowerings (Emitter::lbt_arm_ and lbt_x86_).
bool LbtHost(const LiteTranslateParams& p) {
  const unsigned long hwcap = p.target_hwcap ? *p.target_hwcap : getauxval(AT_HWCAP);
  return (hwcap & HWCAP_LOONGARCH_LBT_ARM) && (hwcap & HWCAP_LOONGARCH_LBT_X86);
}

unsigned FrameBytes(const Region& r, const NativeAllocation& plan) {
  // A small leaf with no spills, memory effects or cyclic home copies needs
  // neither private temporaries nor a recovery frame. Keep all other cases
  // on the general frame path, including software arithmetic flags.
  if (!plan.spill_bytes && r.blocks.size() == 2 && r.snapshots.empty()) {
    const auto& block = r.blocks[1];
    bool leaf = block.runtime == RuntimeOperation::kNone;
    for (const auto& n : block.nodes)
      if (HasMemoryEffect(n.op) || n.op == Op::kFloat || n.op == Op::kAddFlags ||
          n.op == Op::kSubFlags)
        leaf = false;
    for (const auto& edge : block.successors) {
      if (edge.target != kInvalid) leaf = false;
      for (unsigned slot = 0; slot < kStateSlots; ++slot) {
        const auto& loc = *plan.locations[edge.arguments[slot]];
        if (loc.kind == LocationKind::kHome && loc.index != slot) leaf = false;
      }
    }
    if (leaf) return 0;
  }
  return (plan.spill_bytes + 32 + (HasFloatingPoint(r) ? kFpScratchBytes : 0) +
          (HasAtomic(r) ? 64 : 0) + 15) &
         ~15u;
}
int Home(unsigned slot) {
  if (slot == kThreadPointerSlot) return offsetof(ThreadState, tls);
  if (slot == kReservationAddressSlot) return offsetof(ThreadState, cpu.reservation_address);
  if (slot == kReservationLowSlot) return offsetof(ThreadState, cpu.reservation_value);
  if (slot == kReservationHighSlot) return offsetof(ThreadState, cpu.reservation_value) + 8;
  if (slot == kFpcrSlot) return offsetof(ThreadState, cpu.cached_fpcr);
  if (slot == kFpsrSlot) return offsetof(ThreadState, cpu.emulated_fpsr);
  if (slot == kNzcvSlot) return offsetof(ThreadState, cpu) + offsetof(CPUState, flags);
  if (slot >= 32 && slot < 64)
    return offsetof(ThreadState, cpu) + offsetof(CPUState, v) + (slot - 32) * 16;
  CHECK_LT(slot, 32u);
  return offsetof(ThreadState, cpu) +
         (slot == 31 ? offsetof(CPUState, sp) : offsetof(CPUState, x) + slot * 8);
}
// One mathematical body for local and process-wide leaves. The explicit
// frame base is independent of the caller's spill layout and never changes sp.
void EmitFpLeaf(A& as, const FpDescriptor& descriptor, unsigned width, bool hardware_environment,
                R frame, int base, const PreciseFpLane::HostAddress& address) {
  as.Vld(A::vr9, frame, base + 192);
  as.Vld(A::vr10, frame, base + 208);
  as.Vld(A::vr11, frame, base + 224);
  as.LdWU(A::t6, frame, base + 256);
  as.LdWU(A::t7, frame, base + 264);
  if (hardware_environment) {
    // ARM RMode 0,1,2,3 -> host 0,2,3,1 with traps disabled. Lanes read only
    // the per-operation Cause of their own instruction, never sticky Flags, so
    // skip the serializing write when rounding and enables already match.
    as.BstrpickD(A::t0, A::t6, 23, 22);
    as.SlliD(A::t0, A::t0, 1);
    as.LiOptimized(A::t1, 0x78);
    as.SrlD(A::t1, A::t1, A::t0);
    as.Andi(A::t1, A::t1, 3);
    as.SlliD(A::t1, A::t1, 8);
    auto* environment_ready = as.MakeLabel();
    as.Movfcsr2gr(A::t0);
    as.Andi(A::t0, A::t0, 0x31f);
    as.Beq(A::t0, A::t1, *environment_ready);
    as.Movgr2fcsr(A::t1);
    as.Bind(environment_ready);
  }
  arm64::MathFpInsn x;
  x.width = width;
  x.absolute = descriptor.absolute;
  x.general = descriptor.general;
  x.uns = descriptor.uns;
  x.exact = descriptor.exact;
  x.rounding = descriptor.rounding;
  x.int_width = descriptor.int_width;
  x.fractional = descriptor.fractional;
  switch (descriptor.operation) {
    case FpOperation::kCompareFlags:
    case FpOperation::kConvert:
      break;
    case FpOperation::kAbs:
      x.op = arm64::MathFpOp::kAbs;
      break;
    case FpOperation::kNeg:
      x.op = arm64::MathFpOp::kNeg;
      break;
    case FpOperation::kEq:
      x.op = arm64::MathFpOp::kEq;
      break;
    case FpOperation::kGt:
      x.op = arm64::MathFpOp::kGt;
      break;
    case FpOperation::kGe:
      x.op = arm64::MathFpOp::kGe;
      break;
    case FpOperation::kLt:
      x.op = arm64::MathFpOp::kLt;
      break;
    case FpOperation::kLe:
      x.op = arm64::MathFpOp::kLe;
      break;
    case FpOperation::kAbsDiff:
      x.op = arm64::MathFpOp::kAbsDiff;
      break;
    case FpOperation::kDiv:
    case FpOperation::kMul:
      x.op = arm64::MathFpOp::kMul;
      break;
    case FpOperation::kNegMul:
      x.op = arm64::MathFpOp::kNegMul;
      break;
    case FpOperation::kAdd:
      x.op = arm64::MathFpOp::kAdd;
      break;
    case FpOperation::kSub:
      x.op = arm64::MathFpOp::kSub;
      break;
    case FpOperation::kFma:
      x.op = arm64::MathFpOp::kFma;
      break;
    case FpOperation::kFms:
      x.op = arm64::MathFpOp::kFms;
      break;
    case FpOperation::kSqrt:
      x.op = arm64::MathFpOp::kSqrt;
      break;
    case FpOperation::kMax:
      x.op = arm64::MathFpOp::kMax;
      break;
    case FpOperation::kMin:
      x.op = arm64::MathFpOp::kMin;
      break;
    case FpOperation::kMaxNum:
      x.op = arm64::MathFpOp::kMaxNum;
      break;
    case FpOperation::kMinNum:
      x.op = arm64::MathFpOp::kMinNum;
      break;
    case FpOperation::kRecps:
      x.op = arm64::MathFpOp::kRecps;
      break;
    case FpOperation::kRsqrts:
      x.op = arm64::MathFpOp::kRsqrts;
      break;
    case FpOperation::kRsqrte:
      x.op = arm64::MathFpOp::kRsqrte;
      break;
    case FpOperation::kRecpe:
      x.op = arm64::MathFpOp::kRecpe;
      break;
    case FpOperation::kRound:
      x.op = arm64::MathFpOp::kRound;
      break;
    case FpOperation::kToInt:
      x.op = arm64::MathFpOp::kToInt;
      break;
    case FpOperation::kFromInt:
      x.op = arm64::MathFpOp::kFromInt;
      break;
    default:
      UNREACHABLE();
  }
  auto lane = [&](V source, unsigned index, R dest) {
    if (index)
      as.VbsrlV(A::vr0, source, index * (width / 8));
    else
      as.VorV(A::vr0, source, source);
    as.Movfr2grD(dest, A::vr0);
    if (width == 32) as.BstrpickD(dest, dest, 31, 0);
  };
  const bool conversion = descriptor.operation == FpOperation::kConvert;
  const bool narrow = conversion && width > descriptor.output_width;
  if (narrow && descriptor.high)
    as.VorV(A::vr12, A::vr11, A::vr11);
  else
    as.VxorV(A::vr12, A::vr12, A::vr12);
  for (unsigned i = 0; i < (descriptor.reduction ? 3u : descriptor.lanes); ++i) {
    if (conversion) {
      const unsigned out = descriptor.output_width;
      const unsigned input_lane = i + (descriptor.high && !narrow ? 64 / width : 0);
      as.VbsrlV(A::vr0, A::vr9, input_lane * (width / 8));
      as.Movfr2grD(A::t0, A::vr0);
      if (width < 64) as.BstrpickD(A::t0, A::t0, width - 1, 0);
      PreciseFpLane precise(as, {});
      if (width == 16)
        precise.HalfWidenLane(out);
      else if (out == 16)
        precise.HalfNarrowLane(width);
      else
        precise.EmitUnaryFpLane(width, out, false);
      const unsigned output_lane = i + (descriptor.high && narrow ? 64 / out : 0);
      if (out == 64)
        as.Vinsgr2vrD(A::vr12, A::t0, output_lane);
      else if (out == 32)
        as.Vinsgr2vrW(A::vr12, A::t0, output_lane);
      else
        as.Vinsgr2vrH(A::vr12, A::t0, output_lane);
      continue;
    }
    if (descriptor.reduction) {
      const V source = i < 2 ? A::vr9 : A::vr12;
      const unsigned first = i < 2 ? 2 * i : 0;
      lane(source, first, A::t0);
      lane(source, first + 1, A::t1);
    } else if (descriptor.pair) {
      const unsigned pairs = std::max(1u, unsigned(descriptor.lanes) / 2);
      const V source = i < pairs ? A::vr9 : A::vr10;
      lane(source, 2 * (i % pairs), A::t0);
      lane(source, 2 * (i % pairs) + 1, A::t1);
    } else {
      if (descriptor.from_general)
        as.Movfr2grD(A::t0, A::vr9);
      else
        lane(A::vr9, i, A::t0);
      if (descriptor.zero)
        as.Move(A::t1, A::zero);
      else
        lane(A::vr10, descriptor.indexed ? descriptor.element : i, A::t1);
    }
    lane(A::vr11, i, A::t2);
    if (descriptor.negate_addend) {
      as.LiOptimized(A::t3, uint64_t{1} << (width - 1));
      as.Xor(A::t2, A::t2, A::t3);
    }
    PreciseFpLane precise(as, address);
    if (descriptor.operation == FpOperation::kCompareFlags) {
      auto* done = as.MakeLabel();
      if (descriptor.conditional) {
        auto* compare = as.MakeLabel();
        as.Bnez(A::t2, *compare);
        as.LiOptimized(A::t0, descriptor.fallback_nzcv);
        as.B(*done);
        as.Bind(compare);
      }
      precise.CompareFlags(width, descriptor.exact);
      as.Bind(done);
    } else if (descriptor.from_general)
      precise.EmitFromGeneral(width, descriptor.int_width, descriptor.uns, descriptor.fractional);
    else if (descriptor.operation == FpOperation::kDiv)
      precise.EmitDivide(width);
    else
      precise.Emit(x);
    if (descriptor.reduction && i == 2) {
      as.VxorV(A::vr12, A::vr12, A::vr12);
      as.Vinsgr2vrW(A::vr12, A::t0, 0);
    } else if (width == 64 || x.general)
      as.Vinsgr2vrD(A::vr12, A::t0, i);
    else
      as.Vinsgr2vrW(A::vr12, A::t0, i);
  }
  as.Vst(A::vr12, frame, base + 240);
  as.StW(A::t7, frame, base + 264);
  // The activation owns host FCSR. All normal/runtime/recovery exits restore
  // it; guest memory accesses keep exact SSA snapshots while the mode is live.
  as.Jirl(A::zero, A::ra, 0);
}

class Emitter {
 public:
  Emitter(const Region& r, const NativeAllocation& plan, MachineCode* code,
          const LiteTranslateParams& p, const opt::MachineIR* machine = nullptr)
      : region_(r),
        plan_(plan),
        machine_(machine),
        code_(code),
        params_(p),
        as_(code),
        costs_(p.diagnostics, code, r.source_begin),
        frame_(FrameBytes(r, plan)) {
    const unsigned long hwcap = p.target_hwcap ? *p.target_hwcap : getauxval(AT_HWCAP);
    as_.set_relaxation_slots(!p.enable_compact_branches);
    cache_fp_pair_ = HasRepeatedFpPair(r);
    if (p.enable_fp_class_analysis && HasFloatingPoint(r)) {
      // Avoid a whole-region dataflow pass for integer-only code and ordinary
      // unknown FP inputs. Bit-copy-only zero proofs can be added later; this
      // gate only forgoes opportunities, never changes the fallback semantics.
      bool seed = false;
      for (const auto& block : r.blocks)
        for (const auto& n : block.nodes)
          seed |= n.op == Op::kConstant || n.op == Op::kInsert16 ||
                  (n.op == Op::kXor && n.inputs[0] == n.inputs[1]);
      if (seed) fp_classes_ = opt::AnalyzeFpClasses(r);
    }
    unaligned_vector_load_ = (hwcap & HWCAP_LOONGARCH_UAL) != 0;
    hardware_fp_ =
        NeedsHardwareFpEnvironment(r, p.enable_native_fp && p.enable_bitwise_fp_skip_fcsr);
    chained_fp_mode_ = p.enable_chained_fp_mode;
    // The prologue loads FPCR only for regions that need the FP environment.
    fpcr_flag_ = p.enable_native_fp && p.enable_fpcr_flag && hardware_fp_;
    special_fallback_ = p.enable_native_fp && p.enable_fp_special_fallback;
    eager_fp_environment_ = p.enable_eager_fp_environment && hardware_fp_;
    // With the special-FPCR fallback a lazy region decides at each exit, from
    // the FPCR it ran with, whether to fold host Flags; that FPCR must stay
    // constant inside the region.
    lazy_fpsr_ = p.enable_native_fp && p.enable_lazy_fpsr && hardware_fp_ && !ObservesFpsr(r) &&
                 AllFloatNative(r, p) && !(special_fallback_ && WritesFpcr(r));
    lazy_fpsr_enabled_ = p.enable_native_fp && p.enable_lazy_fpsr;
    deferred_fpsr_ = DeferredFpsrFlags(p);
    native_fz_ = NativeFz(p);
    // The guard bits live in kFpcrFlag, and a region-wide FZ proof needs an
    // FPCR that stays as entered.
    fz_share_ = FzGuardSharing(p) && fpcr_flag_ && special_fallback_ && !WritesFpcr(r);
    if (fz_share_) fz_normal_ = FzNormalValues(r);
    // Guest FPSR read as data, or an FPCR change that decides whether later
    // host Flags are guest state, first needs the Flags earlier regions left.
    // Lazy regions do neither (WritesFpcr excludes them with the fallback).
    settle_at_entry_ = deferred_fpsr_ && (ObservesFpsr(r) || WritesFpcr(r));
    lbt_arm_ = p.enable_lbt && (hwcap & HWCAP_LOONGARCH_LBT_ARM);
    lbt_x86_ = lbt_arm_ && (hwcap & HWCAP_LOONGARCH_LBT_X86);
    data_recovery_ = p.enable_data_recovery;
    if (data_recovery_) EnableDataRecovery();
    // Machine IR emits FP nodes on its own.
    if (p.enable_lazy_fp_upper && p.enable_native_fp && !machine_) LazyFpUpper();
    // Must match NativeAllocationOptions::pc_relative_addresses.
    pc_relative_ = p.enable_pc_relative_addresses && !machine_;
  }
  // False when, with compact_branches, a forward conditional branch does not
  // reach its target: the caller rewinds the code and emits it again.
  [[nodiscard]] bool Run() {
    for (unsigned i = 0; i < region_.blocks.size(); ++i) labels_.push_back(as_.MakeLabel());
    EmitPrologue();
    costs_.Area(CodeArea::kBody);
    // Only an external entry imports homes. Internal edges pass the block
    // arguments directly into their assigned locations, including root loops.
    // The root entry falls through into the first code block, its target.
    const BlockId first = region_.entry_count;
    CHECK_EQ(region_.blocks[0].successors[0].target, first);
    Transfer(Locations(region_.blocks[0].successors[0].arguments), first);
    EmitBlocks();
    return EmitColdPaths();
  }

 private:
  void EmitPrologue() {
    if (frame_) as_.AddiD(A::sp, A::sp, -int(frame_));
    // Homes are still in ThreadState: an external entry imports them below.
    if (settle_at_entry_) SettleHostFpFlags();
    if (hardware_fp_) {
      ScopedEmissionCost environment(costs_, CodeCost::kFpEnvironment);
      // enable_chained_fp_mode: host FCSR already holds the guest rounding
      // mode for the FPCR home (trampolines and all regions keep it so).
      if (!chained_fp_mode_) {
        as_.Movfcsr2gr(A::t0);
        as_.StD(A::t0, A::sp, FpBase() + 272);
      }
      as_.Vst(A::vr4, A::sp, FpBase() + 288);
      if (cache_fp_pair_) as_.Vst(A::vr5, A::sp, FpBase() + 304);
      LoadHome(kFpcrSlot, A::t0);
      if (fpcr_flag_) SetFpcrFlag(A::t0);
      if (chained_fp_mode_)
        as_.StW(A::t0, A::sp, FpBase() + 256);
      else
        SetFpEnvironment(true);
    }
  }
  void EmitBlocks() {
    // loop_alignment: blocks that an edge from themselves or a later block
    // enters (loop headers) start on a 16-byte boundary. Code before a loop
    // then cannot shift the loop across fetch blocks (a 3% swing in scalar lu
    // on 3A6000 from a header at 0x52c instead of 0x530).
    std::vector<bool> loop_header(region_.blocks.size());
    if (params_.enable_loop_alignment)
      for (unsigned b = region_.entry_count; b < region_.blocks.size(); ++b)
        for (const auto& edge : region_.blocks[b].successors)
          if (edge.target != kInvalid && edge.target <= b) loop_header[edge.target] = true;
    for (unsigned b = region_.entry_count; b < region_.blocks.size(); ++b) {
      const auto& block = region_.blocks[b];
      if (loop_header[b])
        while (as_.pc() % 16) as_.Ori(A::zero, A::zero, 0);
      as_.Bind(labels_[b]);
      hardware_flags_ = kInvalid;  // No flag-state assumption at a CFG join.
      // eager_fp_environment: the prologue establishes FCSR for the entry
      // FPCR and every MSR FPCR re-establishes it at once, while edges pass
      // the current FPCR value, so FCSR already matches this parameter.
      known_fpcr_ = eager_fp_environment_ ? block.parameters[kFpcrSlot] : kInvalid;
      cached_fp_pair_ = {kInvalid, kInvalid, 0};
      memory_ordered_ = false;
      // Stored FZ guards hold for straight-line code after them only.
      fz_stored_.clear();
      fz_next_bit_ = kFzFirstBit;
      fz_uses_.clear();
      if (fz_share_)
        for (const auto& node : block.nodes)
          if (node.op == Op::kFloat)
            for (ValueId v : node.inputs)
              if (v != kInvalid) ++fz_uses_[v];
      fused_condition_ = machine_ ? kInvalid : FusedCondition(block);
      pc_bases_.clear();
      for (unsigned i = 0; i < block.nodes.size(); ++i) {
        node_index_ = i;
        costs_.BeginNode();
        if (machine_ && !machine_->blocks[b][i].barrier)
          EmitMachine(machine_->blocks[b][i]);
        else
          Emit(block.nodes[i], block);
        costs_.EndNode(static_cast<uint8_t>(block.nodes[i].op));
      }
      if (block.runtime != RuntimeOperation::kNone) {
        costs_.Area(CodeArea::kExit);
        costs_.Piece();
        ScopedEmissionCost dispatch(costs_, CodeCost::kDispatch);
        Read(*plan_.locations[block.runtime_operand], A::t0);
        as_.StD(A::t0, A::sp, plan_.spill_bytes + 24);
        Materialize(ExitLocations(block.successors[0].arguments));
        as_.LdD(A::a1, A::sp, plan_.spill_bytes + 24);
        LiteRuntimeOperation operation = LiteRuntimeOperation::kSyscall;
        if (block.runtime == RuntimeOperation::kReadCounter)
          operation = LiteRuntimeOperation::kReadCounter;
        if (block.runtime == RuntimeOperation::kInvalidateInstructionLine)
          operation = LiteRuntimeOperation::kInvalidateInstructionLine;
        as_.LiOptimized(A::a2, static_cast<uint64_t>(operation));
        // A function-level unit can place the operation beyond addi.d's
        // 12-bit immediate from its start.
        const int64_t runtime_delta = static_cast<int64_t>(block.runtime_pc - region_.source_begin);
        if (runtime_delta >= -2048 && runtime_delta <= 2047) {
          as_.AddiD(A::s7, A::s7, runtime_delta);
        } else {
          as_.LiOptimized(A::t0, runtime_delta);
          as_.AddD(A::s7, A::s7, A::t0);
        }
        FoldHostFpFlags();
        RestoreFpEnvironment();
        if (frame_) as_.AddiD(A::sp, A::sp, frame_);
        auto* entry = params_.allow_dispatch && config::kLinkJumpsBetweenRegions
                          ? berberis_entry_LiteRuntime
                          : berberis_entry_LiteRuntimeAndExit;
        const auto address = reinterpret_cast<uint64_t>(entry);
        Reference(A::t0, address, CodeReferenceKind::kHostAddress, address);
        as_.Jirl(A::zero, A::t0, 0);
        costs_.Area(CodeArea::kBody);
      } else if (block.dynamic_target != kInvalid) {
        costs_.Area(CodeArea::kExit);
        costs_.Piece();
        ScopedEmissionCost dispatch(costs_, CodeCost::kDispatch);
        // Read the target before materializing potentially aliased homes.
        // s7 is reserved for the dispatch PC; state copies and FP restoration
        // never use it, so no activation store/reload is needed here.
        Read(*plan_.locations[block.dynamic_target], A::s7);
        Materialize(ExitLocations(block.successors[0].arguments));
        FoldHostFpFlags();
        RestoreFpEnvironment();
        if (frame_) as_.AddiD(A::sp, A::sp, frame_);
        IndirectDispatch(block.is_return);
        costs_.Area(CodeArea::kBody);
      } else if (block.condition != kInvalid) {
        const unsigned fallthrough = block.successors[1].target == b + 1 ? 1 : 0;
        const unsigned side = 1 - fallthrough;
        auto* label = as_.MakeLabel();
        if (block.condition == fused_condition_) {
          // The side edge is taken when the condition holds (successor 1) or
          // fails (successor 0).
          const Node& n = block.nodes.back();
          LazyBranch(*Lazy(n.inputs[0]), side ? n.immediate : n.immediate ^ 1, *label);
        } else {
          R condition = Input(block.condition, A::t0);
          if (block.condition_width == 32) {
            as_.BstrpickD(A::t0, condition, 31, 0);
            condition = A::t0;
          }
          if (side)
            as_.Bne(condition, A::zero, *label);
          else
            as_.Beq(condition, A::zero, *label);
        }
        side_exits_.push_back({label, b, side});
        EdgeExit(
            block, block.successors[fallthrough], block.successors[fallthrough].target == b + 1);
      } else
        EdgeExit(block, block.successors[0], block.successors[0].target == b + 1);
    }
  }
  [[nodiscard]] bool EmitColdPaths() {
    // Keep normal fallthrough contiguous. Side edges retain their own parallel
    // copies, while pending-signal materialization is always out of the hot path.
    costs_.Area(CodeArea::kEntryStub);
    // Further entries of a function-level unit. The dispatcher enters with s7
    // holding the entry's guest PC, while the region addresses guest PCs
    // relative to source_begin: rebase it, then run the same prologue.
    std::vector<uint32_t> entry_hosts{0};
    for (BlockId e = 1; e < region_.entry_count; ++e) {
      const auto& entry = region_.blocks[e];
      costs_.Piece();
      entry_hosts.push_back(as_.pc());
      const int64_t delta = static_cast<int64_t>(entry.pc - region_.source_begin);
      if (delta <= 2048) {
        as_.AddiD(A::s7, A::s7, -delta);
      } else {
        as_.LiOptimized(A::t0, delta);
        as_.SubD(A::s7, A::s7, A::t0);
      }
      EmitPrologue();
      Transfer(Locations(entry.successors[0].arguments), entry.successors[0].target);
      as_.B(*labels_[entry.successors[0].target]);
    }
    costs_.Area(CodeArea::kControl);
    for (const auto& side : side_exits_) {
      costs_.Piece();
      as_.Bind(side.label);
      const auto& block = region_.blocks[side.block];
      EdgeExit(block, block.successors[side.edge]);
    }
    costs_.Area(CodeArea::kSignalPollExit);
    for (const auto& pending : pending_exits_) {
      costs_.Piece();
      as_.Bind(pending.label);
      Materialize(pending.values);
      Exit(pending.pc, false);
    }
    costs_.Area(CodeArea::kRecovery);
    for (const auto& recovery : recoveries_) {
      costs_.Piece();
      as_.Bind(recovery.label);
      Materialize(recovery.record.slots);
      Exit(recovery.record.guest_pc, false);
    }
    costs_.Area(CodeArea::kFpCold);
    for (const auto& site : fp_special_sites_) {
      costs_.Piece();
      EmitSpecialFallback(site);
    }
    for (const auto& site : fp_call_sites_) {
      costs_.Piece();
      as_.Bind(site.slow);
      FloatSlow(*site.node, *site.block);
      as_.B(*site.resume);
    }
    // Local semantic routines are deduplicated by operation/shape. They never
    // decode or dispatch guest instructions and contain no guest memory access.
    costs_.Area(CodeArea::kFpShared);
    for (const auto& body : fp_bodies_) {
      costs_.Piece();
      EmitFpBody(body);
    }
    EmitFaultPoints();
    as_.Finalize();
    if (as_.out_of_range()) return false;
    costs_.Finish();
    if (region_.entry_count > 1) {
      // Each entry covers the rest of the window. Code entered there can also
      // reach blocks before it: an installer must make the whole window
      // [source_begin, source_end) a dependency of every entry.
      for (BlockId e = 0; e < region_.entry_count; ++e)
        code_->AddEntryPoint({.guest_offset = uint32_t(region_.blocks[e].pc - region_.source_begin),
                              .guest_size = uint32_t(region_.source_end - region_.blocks[e].pc),
                              .host_offset = entry_hosts[e],
                              .host_size = code_->install_size() - entry_hosts[e]});
    }
    return true;
  }

  struct Recovery {
    A::Label* label;
    RecoveryRecord record;
  };
  void LoadHome(unsigned slot, R dst) {
    if (slot == kFpcrSlot || slot == kFpsrSlot)
      as_.LdWU(dst, A::s8, Home(slot));
    else if (slot == kNzcvSlot)
      as_.LdHU(dst, A::s8, Home(slot));
    else
      as_.LdD(dst, A::s8, Home(slot));
  }
  void StoreHome(unsigned slot, R src) {
    if (slot == kFpcrSlot || slot == kFpsrSlot)
      as_.StW(src, A::s8, Home(slot));
    else if (slot == kNzcvSlot)
      as_.StH(src, A::s8, Home(slot));
    else
      as_.StD(src, A::s8, Home(slot));
  }
  void Read(const ValueLocation& loc, R dst) {
    switch (loc.kind) {
      case LocationKind::kHome:
        LoadHome(loc.index, dst);
        break;
      case LocationKind::kGpr:
        if (dst != Physical(loc.index)) as_.Move(dst, Physical(loc.index));
        break;
      case LocationKind::kSpill:
        as_.LdD(dst, A::sp, loc.index);
        break;
      case LocationKind::kConstant:
        as_.LiOptimized(dst, loc.constant.low);
        break;
      default:
        UNREACHABLE();
    }
  }
  R Input(ValueId id, R scratch) {
    const auto& loc = *plan_.locations[id];
    if (loc.kind == LocationKind::kGpr) return Physical(loc.index);
    Read(loc, scratch);
    return scratch;
  }
  const Node& Definition(ValueId id) const {
    const auto& value = region_.values[id];
    CHECK_GE(value.definition, 0);
    return region_.blocks[value.block].nodes[value.definition];
  }
  // pc_relative_addresses: the offset of a kPcAddress value from s7, which
  // holds region_.source_begin throughout the body. ADRP's page is known at
  // translation time because generated code only runs at guest PCs with the
  // page offset it was translated for: the AOT loader checks it, and the
  // persistent JIT cache matches the file offsets of page-aligned mappings.
  int64_t PcOffset(const Node& n) const {
    const uint64_t pc = n.shift ? n.pc & ~uint64_t{4095} : n.pc;
    return static_cast<int64_t>(pc + n.immediate - region_.source_begin);
  }
  // pc_relative_addresses: a base register and a displacement d for the guest
  // address s7 + offset. Every d + k for k in [0, span] lies in [low, high]
  // and d is a multiple of align. The base is s7, a kPcAddress value of this
  // block that is still in its register, or scratch, which then holds one of
  // them plus a constant (one ADDI.D, or LU12I.W [+ LU32I.D] and ADD.D).
  // A guest PC plus an ADRP or literal offset has no tag, so there is no
  // sanitizing: such an address only differs from its sanitized form when it
  // is below zero, where both fault.
  std::pair<R, int32_t> PcAddress(int64_t offset,
                                  unsigned span,
                                  R scratch,
                                  int32_t low = -2048,
                                  int32_t high = 2047,
                                  int32_t align = 1) {
    auto fits = [&](int64_t d) { return d >= low && d + int64_t{span} <= high && d % align == 0; };
    std::vector<std::pair<R, int64_t>> bases{{A::s7, offset}};
    for (const auto& [v, at] : pc_bases_)
      if (plan_.last_use[v] >= int(node_index_))
        bases.push_back({Physical(plan_.locations[v]->index), offset - at});
    for (const auto& [base, d] : bases)
      if (fits(d)) return {base, int32_t(d)};
    for (const auto& [base, d] : bases)
      for (const int32_t step : {int32_t(2047 / align * align), int32_t(-2048)})
        if (fits(d - step)) {
          as_.AddiD(scratch, base, step);
          return {scratch, int32_t(d - step)};
        }
    int64_t rest = ((offset & 4095) ^ 2048) - 2048;
    if (!fits(rest)) rest = 0;
    as_.LiOptimized(scratch, offset - rest);
    as_.AddD(scratch, A::s7, scratch);
    return {scratch, int32_t(rest)};
  }
  void Reference(R reg, uint64_t address, CodeReferenceKind kind, uint64_t value) {
    code_->AddCodeReference(as_.pc(), kind, value);
    if (params_.symbolic_references) {
      as_.Pcalau12i(reg, 0);
      as_.LdD(reg, reg, 0);
    } else
      as_.Li(reg, address);
  }
  void Exit(uint64_t pc, bool dispatch, bool poll = true) {
    ScopedEmissionCost cost(costs_, CodeCost::kDispatch);
    FoldHostFpFlags();
    const int64_t delta = static_cast<int64_t>(pc - region_.source_begin);
    if (delta >= -2048 && delta <= 2047)
      as_.AddiD(A::s7, A::s7, delta);
    else
      Reference(A::s7, pc, CodeReferenceKind::kGuestPc, pc - region_.source_begin);
    RestoreFpEnvironment();
    if (frame_) as_.AddiD(A::sp, A::sp, frame_);
    if (dispatch && params_.allow_dispatch && config::kLinkJumpsBetweenRegions) {
      auto* pending = poll ? as_.MakeLabel() : nullptr;
      if (pending) {
        as_.LdBU(A::t0, A::s8, offsetof(ThreadState, pending_signals_status));
        as_.AddiD(A::t1, A::zero, kPendingSignalsPresent);
        as_.Beq(A::t0, A::t1, *pending);
      }
      uint64_t slot =
          params_.symbolic_references
              ? 0
              : reinterpret_cast<uint64_t>(TranslationCache::GetInstance()->GetHostCodePtr(pc));
      const uint32_t slot_load = as_.pc();
      Reference(A::t0, slot, CodeReferenceKind::kDispatchSlot, pc - region_.source_begin);
      as_.LdD(A::t0, A::t0, 0);
      as_.Jirl(A::zero, A::t0, 0);
      if (!params_.symbolic_references) code_->AddDispatchSlotLoad(slot_load, slot);
      if (!pending) return;
      as_.Bind(pending);
    }
    Reference(
        A::t0, kEntryExitGeneratedCode, CodeReferenceKind::kHostAddress, kEntryExitGeneratedCode);
    as_.Jirl(A::zero, A::t0, 0);
  }
  void IndirectDispatch(bool is_return) {
    ScopedEmissionCost cost(costs_, CodeCost::kDispatch);
    if (params_.allow_dispatch && config::kLinkJumpsBetweenRegions) {
      auto* pending = as_.MakeLabel();
      as_.LdBU(A::t0, A::s8, offsetof(ThreadState, pending_signals_status));
      as_.AddiD(A::t1, A::zero, kPendingSignalsPresent);
      as_.Beq(A::t0, A::t1, *pending);
      const bool cache_return = is_return && params_.enable_return_cache;
      constexpr size_t cache_offset = offsetof(ThreadState, return_cache);
      static_assert(cache_offset + sizeof(ThreadState::return_cache) <= 2048);
      if (cache_return) {
        auto* miss = as_.MakeLabel();
        as_.BstrpickD(A::t4, A::s7, 47, 24);
        as_.LdD(A::t3, A::s8, cache_offset);
        as_.LdD(A::t2, A::s8, cache_offset + 8);
        as_.Bne(A::t3, A::t4, *miss);
        as_.BstrpickD(A::t1, A::s7, 23, 0);
        as_.AlslD(A::t1, A::t1, A::t2, 3);
        as_.LdD(A::t0, A::t1, 0);
        as_.Jirl(A::zero, A::t0, 0);
        as_.Bind(miss);
      }
      uint64_t table =
          params_.symbolic_references
              ? 0
              : reinterpret_cast<uint64_t>(TranslationCache::GetInstance()->main_table_ptr());
      Reference(A::t0, table, CodeReferenceKind::kDispatchTable, 0);
      // Match the authoritative table's low-48-bit key, preserving the full
      // guest target in s7. Read live slots so invalidation remains effective.
      as_.BstrpickD(A::t1, A::s7, 47, 24);
      as_.AlslD(A::t0, A::t1, A::t0, 3);
      as_.LdD(A::t0, A::t0, 0);
      if (cache_return) as_.Move(A::t2, A::t0);
      as_.BstrpickD(A::t1, A::s7, 23, 0);
      as_.AlslD(A::t0, A::t1, A::t0, 3);
      as_.LdD(A::t0, A::t0, 0);
      if (cache_return) {
        auto* dispatch = as_.MakeLabel();
        Reference(A::t3, kEntryNotTranslated, CodeReferenceKind::kHostAddress, kEntryNotTranslated);
        as_.Beq(A::t0, A::t3, *dispatch);
        // Retain only allocated directory pages, whose lifetime matches the
        // translation cache. Never cache an executable address or default page.
        as_.StD(A::t2, A::s8, cache_offset + 8);
        as_.StD(A::t4, A::s8, cache_offset);
        as_.Bind(dispatch);
      }
      as_.Jirl(A::zero, A::t0, 0);
      as_.Bind(pending);
    }
    Reference(
        A::t0, kEntryExitGeneratedCode, CodeReferenceKind::kHostAddress, kEntryExitGeneratedCode);
    as_.Jirl(A::zero, A::t0, 0);
  }
  static bool SameLocation(const ValueLocation& a, const ValueLocation& b) {
    return a.kind == b.kind && a.type == b.type && a.index == b.index;
  }
  void Write(const ValueLocation& dst, R src) {
    if (dst.kind == LocationKind::kHome)
      StoreHome(dst.index, src);
    else if (dst.kind == LocationKind::kSpill)
      as_.StD(src, A::sp, dst.index);
    else if (dst.kind == LocationKind::kGpr) {
      if (Physical(dst.index) != src) as_.Move(Physical(dst.index), src);
    } else
      UNREACHABLE();
  }
  void ReadVector(const ValueLocation& loc, V dst) {
    CHECK(loc.type == Type::kV128);
    switch (loc.kind) {
      case LocationKind::kHome:
        as_.Vld(dst, A::s8, Home(loc.index));
        break;
      case LocationKind::kVector:
        if (dst != VectorPhysical(loc.index))
          as_.VorV(dst, VectorPhysical(loc.index), VectorPhysical(loc.index));
        break;
      case LocationKind::kSpill:
        as_.Vld(dst, A::sp, loc.index);
        break;
      case LocationKind::kConstant:
        as_.LiOptimized(A::t1, loc.constant.low);
        as_.Vinsgr2vrD(dst, A::t1, 0);
        as_.LiOptimized(A::t1, loc.constant.high);
        as_.Vinsgr2vrD(dst, A::t1, 1);
        break;
      default:
        UNREACHABLE();
    }
  }
  V VectorInput(ValueId id, V scratch) {
    const auto& loc = *plan_.locations[id];
    if (loc.kind == LocationKind::kVector) return VectorPhysical(loc.index);
    ReadVector(loc, scratch);
    return scratch;
  }
  void WriteVector(const ValueLocation& loc, V src) {
    CHECK(loc.type == Type::kV128);
    if (loc.kind == LocationKind::kHome)
      as_.Vst(src, A::s8, Home(loc.index));
    else if (loc.kind == LocationKind::kSpill)
      as_.Vst(src, A::sp, loc.index);
    else if (loc.kind == LocationKind::kVector) {
      if (src != VectorPhysical(loc.index)) as_.VorV(VectorPhysical(loc.index), src, src);
    } else
      UNREACHABLE();
  }
  // berberis.lazy_fp_upper. ARM clears the rest of Vn when it writes Sn or Dn;
  // LoongArch scalar FP instructions and FLD.S/FLD.D leave it unspecified,
  // hence the clearing in WriteLowVector and after loads. A scalar result may
  // skip it when it lives in a vector register for its whole life and every
  // node that reads it reads at most its low 32 or 64 bits there, on every
  // path: the scalar NativeFloat instructions (not an indexed operand) and
  // scalar stores. Their cold paths clear their inputs first (FloatSlow,
  // EmitSpecialFallback). So may a block parameter in a vector register whose
  // stale arguments all have the same valid bits, which the parameter keeps,
  // and whose other arguments are zero above them (ZeroAbove, with
  // known_zero_upper; otherwise there are none): an edge passes the stale
  // part on (a loop-carried sum that starts as such a result, or as a zero or
  // other known constant, is never cleared in the loop: a clear on the back
  // edge, a GPR-to-vector move, would lengthen its chain by 3 cycles where
  // the producer's VEXTRINS costs 1). A value that reaches a
  // reader of more bits, or a parameter that must be whole, is cleared where
  // it is computed. Exits and recovery points get its location from
  // Locations() and UseHomes(), marked with the valid bits; ParallelCopy
  // clears the register before it copies it to a whole destination, and the
  // recovery table masks it.
  static bool LazyUpperFloat(const Node& n) {
    const auto op = n.fp.operation;
    const bool unary =
        op == FpOperation::kSqrt || op == FpOperation::kAbs || op == FpOperation::kNeg;
    return n.op == Op::kFloat && n.fp.lanes == 1 && NativeFloatShape(n) && !(n.fp.indexed && unary);
  }
  // The valid bits a lazy result of `n` would have, or 0.
  unsigned LazyUpperResult(const Node& n) const {
    if (LazyUpperFloat(n)) return n.width;
    if (n.op == Op::kVectorLoad && (n.access_bytes == 4 || n.access_bytes == 8) &&
        params_.enable_fp_memory_direct && unaligned_vector_load_)
      return n.access_bytes * 8;
    return 0;
  }
  // berberis.known_zero_upper: the low bits above which the architectural
  // value of `v` is known to be zero, or 128. A scalar NativeFloat result or
  // an S/D load has its width. A 64-bit splat (MOVI Dd, FMOV Sd/Dd #imm, FMOV
  // from a GPR) has 64, or 32 when its 64-bit lane is a constant below 2^32;
  // a splat of zero has 0 (parameters: LazyFpUpper). Such a value that does
  // not itself keep a stale part may enter a parameter that does, of at least
  // that many valid bits: the clearing at exits and recovery leaves it as it
  // is.
  unsigned ZeroAbove(ValueId v) const {
    if (!params_.enable_known_zero_upper || v >= region_.values.size()) return 128;
    const auto& value = region_.values[v];
    if (value.definition < 0) return 128;
    const Node& n = region_.blocks[value.block].nodes[value.definition];
    if (LazyUpperFloat(n)) return n.width;
    if (n.op == Op::kVectorLoad && (n.access_bytes == 4 || n.access_bytes == 8))
      return n.access_bytes * 8;
    if (n.op != Op::kVectorSplat || n.inputs[0] >= region_.values.size()) return 128;
    if (const auto& input = region_.values[n.inputs[0]]; input.definition >= 0) {
      const Node& c = region_.blocks[input.block].nodes[input.definition];
      if (c.op == Op::kConstant) {
        uint64_t lane = c.immediate & (c.width == 32 ? UINT32_MAX : UINT64_MAX);
        if (n.immediate < 64) lane &= (uint64_t{1} << n.immediate) - 1;
        if (!lane) return 0;
        if (n.width == 64 && n.immediate == 64 && lane <= UINT32_MAX) return 32;
      }
    }
    return n.width == 64 ? 64 : 128;
  }
  // Whether input `i` of `n` reads at most the low `bits` of its register.
  // Every FP node also has the old value of its destination as input 2 (and
  // a unary one its second operand register as input 1), which NativeFloat
  // does not read; FloatSlow and the special-FPCR fallback clear every
  // stale input. With unread_destination such an input does not count as a
  // reader; otherwise it did, so a value lost its stale part whenever an FP
  // operation overwrote its register, and a loop-carried sum always did.
  bool ReadsLowBits(const Node& n, unsigned i, unsigned bits) const {
    if (LazyUpperFloat(n)) {
      const auto op = n.fp.operation;
      const bool unary =
          op == FpOperation::kSqrt || op == FpOperation::kAbs || op == FpOperation::kNeg;
      const bool fused = op == FpOperation::kFma || op == FpOperation::kFms;
      if (i >= (unary ? 1u : fused ? 3u : 2u)) return params_.enable_unread_destination;
      return !(n.fp.indexed && i == 1) && n.width <= bits;
    }
    return n.op == Op::kVectorStore && i == 1 && (n.access_bytes == 4 || n.access_bytes == 8) &&
           n.access_bytes * 8u <= bits;
  }
  void LazyFpUpper() {
    constexpr uint8_t kWhole = 128;
    const size_t count = region_.values.size();
    auto in_vector = [&](ValueId v) {
      if (v >= count) return false;
      const auto& loc = plan_.locations[v];
      return loc && loc->kind == LocationKind::kVector && loc->type == Type::kV128;
    };
    // allowed: the value may keep a stale part; bits: its valid low bits.
    std::vector<bool> allowed(count, false), parameter(count, false);
    std::vector<uint8_t> bits(count, kWhole);
    for (const auto& block : region_.blocks)
      for (const auto& n : block.nodes)
        if (in_vector(n.output) && LazyUpperResult(n)) {
          allowed[n.output] = true;
          bits[n.output] = LazyUpperResult(n);
        }
    // Code blocks' V parameters; entry blocks' come from the homes.
    struct Incoming {
      BlockId from;
      unsigned edge;
    };
    std::vector<std::vector<Incoming>> into(region_.blocks.size());
    for (BlockId b = 0; b < region_.blocks.size(); ++b)
      for (unsigned e = 0; e < region_.blocks[b].successors.size(); ++e)
        if (const BlockId t = region_.blocks[b].successors[e].target; t != kInvalid)
          into[t].push_back({b, e});
    for (BlockId b = region_.entry_count; b < region_.blocks.size(); ++b)
      for (unsigned s = 32; s < 64; ++s)
        if (const ValueId p = region_.blocks[b].parameters[s]; in_vector(p))
          allowed[p] = parameter[p] = true;
    // known_zero_upper: ZeroAbove of every value; a code block's parameter
    // has the largest of its arguments' (a fixed point from below, so a
    // value a loop passes on unchanged keeps its start's).
    std::vector<uint8_t> zero(count, 128);
    if (params_.enable_known_zero_upper) {
      for (ValueId v = 0; v < count; ++v) zero[v] = ZeroAbove(v);
      for (BlockId b = region_.entry_count; b < region_.blocks.size(); ++b)
        for (unsigned s = 32; s < 64; ++s) zero[region_.blocks[b].parameters[s]] = 0;
      for (bool raised = true; raised;) {
        raised = false;
        for (BlockId b = region_.entry_count; b < region_.blocks.size(); ++b)
          for (unsigned s = 32; s < 64; ++s) {
            const ValueId p = region_.blocks[b].parameters[s];
            for (const auto& e : into[b]) {
              const ValueId a = region_.blocks[e.from].successors[e.edge].arguments[s];
              const uint8_t z = a < count ? zero[a] : 128;
              if (z > zero[p]) {
                zero[p] = z;
                raised = true;
              }
            }
          }
      }
    }
    for (bool changed = true; changed;) {
      changed = false;
      auto disallow = [&](ValueId v) {
        allowed[v] = false;
        if (parameter[v]) bits[v] = kWhole;
        changed = true;
      };
      // Parameter bits: those of its stale arguments, which must agree. With
      // fewer bits an exit would clear the meaningful bits 32..63 that a D
      // argument brings; with more it would keep the stale ones of an S
      // argument. A parameter without a stale argument stays whole.
      for (ValueId v = 0; v < count; ++v)
        if (parameter[v]) bits[v] = allowed[v] ? 0 : kWhole;
      for (bool progress = true; progress;) {
        progress = false;
        for (BlockId b = region_.entry_count; b < region_.blocks.size(); ++b)
          for (unsigned s = 32; s < 64; ++s) {
            const ValueId p = region_.blocks[b].parameters[s];
            if (!in_vector(p) || !allowed[p]) continue;
            for (const auto& e : into[b]) {
              const ValueId a = region_.blocks[e.from].successors[e.edge].arguments[s];
              if (a >= count || !allowed[a] || !bits[a]) continue;
              if (!bits[p]) {
                bits[p] = bits[a];
                progress = true;
              } else if (bits[p] != bits[a]) {
                disallow(p);
                progress = true;
                break;
              }
            }
          }
      }
      // Every other argument must be zero above those bits: a value kept
      // whole (a home, a vector result) can have a meaningful upper part,
      // which the stale part would stand for.
      for (BlockId b = region_.entry_count; b < region_.blocks.size(); ++b)
        for (unsigned s = 32; s < 64; ++s) {
          const ValueId p = region_.blocks[b].parameters[s];
          if (!in_vector(p) || !allowed[p]) continue;
          if (!bits[p]) {
            disallow(p);
            continue;
          }
          for (const auto& e : into[b]) {
            const ValueId a = region_.blocks[e.from].successors[e.edge].arguments[s];
            if (a >= count || (!allowed[a] && zero[a] > bits[p])) {
              disallow(p);
              break;
            }
          }
        }
      for (const auto& block : region_.blocks)
        for (const auto& n : block.nodes)
          for (unsigned i = 0; i < 3; ++i)
            if (const ValueId v = n.inputs[i];
                v < count && allowed[v] && bits[v] < kWhole && !ReadsLowBits(n, i, bits[v]))
              disallow(v);
      // An argument with a stale part passed to a parameter that must be
      // whole is cleared where it is computed, not on the edge.
      for (BlockId b = region_.entry_count; b < region_.blocks.size(); ++b)
        for (unsigned s = 32; s < 64; ++s) {
          const ValueId p = region_.blocks[b].parameters[s];
          if (p < count && allowed[p]) continue;
          for (const auto& e : into[b]) {
            const ValueId a = region_.blocks[e.from].successors[e.edge].arguments[s];
            if (a < count && allowed[a] && bits[a] < kWhole) disallow(a);
          }
        }
    }
    dirty_.assign(count, 0);
    for (ValueId v = 0; v < count; ++v)
      if (allowed[v] && bits[v] < kWhole) dirty_[v] = bits[v];
  }
  // 32 or 64 when the register of `v` may hold only that many valid low bits.
  unsigned DirtyBits(ValueId v) const { return v < dirty_.size() ? dirty_[v] : 0; }
  // Clears the bits of `reg` above its low `bits` (32 or 64).
  void ClearUpper(V reg, unsigned bits) {
    if (bits == 32) as_.Vinsgr2vrW(reg, A::zero, 1);
    as_.Vinsgr2vrD(reg, A::zero, 1);
  }
  // Writes the low `width` bits (32 or 64) of the scratch register `src` with
  // every higher bit clear, as ARM scalar and 64-bit vector results require.
  // enable_fp_result_insert: the zero idiom does not depend on the result, so
  // only VEXTRINS joins the dependency chain (+1 cycle on 3A6000, against +6
  // for the FPR->GPR->vector round trip). `src` is never an allocated register.
  void WriteLowVector(const ValueLocation& loc, V src, unsigned width) {
    CHECK(width == 32 || width == 64);
    if (!params_.enable_fp_result_insert) {
      if (width == 32) {
        as_.Movfr2grD(A::t0, src);
        as_.BstrpickD(A::t0, A::t0, 31, 0);
        as_.VxorV(src, src, src);
        as_.Vinsgr2vrD(src, A::t0, 0);
      } else {
        as_.Vinsgr2vrD(src, A::zero, 1);
      }
      WriteVector(loc, src);
      return;
    }
    const bool in_register = loc.kind == LocationKind::kVector;
    const V dst = in_register ? VectorPhysical(loc.index) : src == A::vr0 ? A::vr1 : A::vr0;
    CHECK(dst != src);
    as_.VxorV(dst, dst, dst);
    if (width == 32)
      as_.VextrinsW(dst, src, 0, 0);
    else
      as_.VextrinsD(dst, src, 0, 0);
    if (!in_register) WriteVector(loc, dst);
  }
  // Destination for a full 128-bit result: the allocated register itself when
  // enable_fp_result_insert allows it (saves a dependent VOR), else `scratch`.
  // Callers must emit every guard before writing the destination.
  V VectorResult(ValueId id, V scratch) {
    const auto& loc = plan_.locations[id];
    if (params_.enable_fp_result_insert && loc && loc->kind == LocationKind::kVector)
      return VectorPhysical(loc->index);
    return scratch;
  }
  void Copy(const ValueLocation& src, const ValueLocation& dst) {
    CHECK(src.type == dst.type);
    if (SameLocation(src, dst)) return;
    if (src.type == Type::kV128) {
      if (dst.kind == LocationKind::kVector)
        ReadVector(src, VectorPhysical(dst.index));
      else if (src.kind == LocationKind::kVector)
        WriteVector(dst, VectorPhysical(src.index));
      else {
        ReadVector(src, A::vr0);
        WriteVector(dst, A::vr0);
      }
    } else {
      if (dst.kind == LocationKind::kGpr)
        Read(src, Physical(dst.index));
      else if (src.kind == LocationKind::kGpr)
        Write(dst, Physical(src.index));
      else {
        Read(src, A::t0);
        Write(dst, A::t0);
      }
    }
  }
  // How an edge passes NZCV to a tagged parameter (lazy_flags).
  enum class FlagsEdge { kValue, kRecipe, kTag };
  // lazy_flags: resolves the NZCV slot before the other copies, which could
  // overwrite a kFlags source's operands. A lazy destination receives
  // nothing (its operands arrive in their own slots); a tagged one is its tag
  // holder, which receives kFlagsTag (kRecipe), the source's tag (kTag), or
  // NZCV; a kFlags source of anything else is computed into the NZCV home or
  // a private temporary.
  void PrepareFlagsCopy(std::array<ValueLocation, kStateSlots>& sources,
                        std::array<ValueLocation, kStateSlots>& destinations,
                        FlagsEdge edge) {
    auto& source = sources[kNzcvSlot];
    auto& destination = destinations[kNzcvSlot];
    if (source.kind != LocationKind::kFlags && destination.kind != LocationKind::kFlags) return;
    if (destination.kind == LocationKind::kFlags) {
      FlagsOperands target;
      CHECK(DecodeFlagsLocation(destination, &target));
      if (!target.tagged) {
        CHECK(source.kind == LocationKind::kFlags);
        source = destination;
        return;
      }
      destination = target.tag;
      if (edge == FlagsEdge::kRecipe) {
        source = {LocationKind::kConstant, Type::kI64, 0, {kFlagsTag, 0}};
        return;
      }
      FlagsOperands from;
      if (edge == FlagsEdge::kTag && DecodeFlagsLocation(source, &from) && from.tagged) {
        source = from.tag;
        return;
      }
    }
    if (source.kind != LocationKind::kFlags) return;
    EmitFlagsValue(source);
    if (destination.kind == LocationKind::kHome && destination.index == kNzcvSlot) {
      StoreHome(kNzcvSlot, A::t0);
      source = destination;
      return;
    }
    // A register that no other copy reads: written at once.
    if (destination.kind == LocationKind::kGpr) {
      bool read = false;
      for (unsigned s : kNativeSlots)
        read |= s != kNzcvSlot && sources[s].kind == LocationKind::kGpr &&
                sources[s].index == destination.index;
      if (!read) {
        Write(destination, A::t0);
        source = destination;
        return;
      }
    }
    // After ParallelCopy's cycle temporary (16 bytes at spill_bytes).
    CHECK(frame_);
    as_.StD(A::t0, A::sp, plan_.spill_bytes + 16);
    source = {LocationKind::kSpill, Type::kI64, plan_.spill_bytes + 16, {}};
  }
  void ParallelCopy(std::array<ValueLocation, kStateSlots> sources,
                    std::array<ValueLocation, kStateSlots> destinations,
                    FlagsEdge flags_edge = FlagsEdge::kValue) {
    ScopedEmissionCost cost(costs_, CodeCost::kStateAccess);
    // lazy_fp_upper: a source with a stale upper part (marked by Locations)
    // is cleared in place first when its destination must be whole, so that
    // every copy below, and a source already in its destination register,
    // holds the whole guest register; a cleared part is as valid for the
    // source value. A destination that may keep one (a marked parameter)
    // takes the register as it is.
    auto marked = [](const ValueLocation& loc) {
      return loc.kind == LocationKind::kVector && loc.type == Type::kV128 && loc.constant.low;
    };
    for (unsigned s : kNativeSlots) {
      if (!marked(sources[s]) || marked(destinations[s])) continue;
      const uint32_t reg = sources[s].index;
      ClearUpper(VectorPhysical(reg), sources[s].constant.low);
      for (unsigned t : kNativeSlots)
        if (sources[t].kind == LocationKind::kVector && sources[t].index == reg)
          sources[t].constant = {};
    }
    for (unsigned s : kNativeSlots) {
      if (marked(sources[s])) sources[s].constant = {};
      if (marked(destinations[s])) destinations[s].constant = {};
    }
    PrepareFlagsCopy(sources, destinations, flags_edge);
    std::array<bool, kStateSlots> pending{};
    unsigned left = 0;
    for (unsigned s : kNativeSlots)
      if (!SameLocation(sources[s], destinations[s])) {
        pending[s] = true;
        ++left;
      }
    while (left) {
      bool progress = false;
      for (unsigned s : kNativeSlots)
        if (pending[s]) {
          bool needed = false;
          for (unsigned t : kNativeSlots)
            if (pending[t] && t != s && SameLocation(sources[t], destinations[s])) needed = true;
          if (needed) continue;
          Copy(sources[s], destinations[s]);
          pending[s] = false;
          --left;
          progress = true;
        }
      if (progress) continue;
      unsigned s = 0;
      while (!pending[s]) ++s;
      ValueLocation temporary{LocationKind::kSpill, destinations[s].type, plan_.spill_bytes, {}};
      Copy(destinations[s], temporary);
      for (unsigned t : kNativeSlots)
        if (pending[t] && SameLocation(sources[t], destinations[s])) sources[t] = temporary;
    }
  }
  void Materialize(const std::array<ValueLocation, kStateSlots>& slots) {
    std::array<ValueLocation, kStateSlots> homes;
    for (unsigned s : kNativeSlots) homes[s] = {LocationKind::kHome, SlotType(s), s, {}};
    ParallelCopy(slots, homes);
  }
  // The source locations of state values, as ParallelCopy and recovery see
  // them: with lazy_fp_upper, a register's stale upper part is marked.
  std::array<ValueLocation, kStateSlots> Locations(const StateValues& values) {
    std::array<ValueLocation, kStateSlots> result;
    for (unsigned s = 0; s < kStateSlots; ++s) {
      result[s] = *plan_.locations[values[s]];
      MarkStaleUpper(result[s], values[s]);
    }
    return result;
  }
  void MarkStaleUpper(ValueLocation& loc, ValueId v) const {
    if (unsigned bits = DirtyBits(v); bits && loc.kind == LocationKind::kVector)
      loc.constant = {bits, 0};
  }
  void Transfer(const std::array<ValueLocation, kStateSlots>& sources, BlockId target) {
    ParallelCopy(sources, Locations(region_.blocks[target].parameters));
  }
  // home_values (NativeAllocation::home_slots): `v` equals the home of slot
  // `s` wherever it is live, so a copy of it into that home writes nothing new.
  bool HomeEqual(ValueId v, unsigned s) const {
    return v < plan_.home_slots.size() && plan_.home_slots[v] == int(s);
  }
  static ValueLocation OwnHome(unsigned s) { return {LocationKind::kHome, SlotType(s), s, {}}; }
  // What a region exit writes to the homes: a slot whose value is still its
  // home is skipped.
  std::array<ValueLocation, kStateSlots> ExitLocations(const StateValues& values) {
    auto result = Locations(values);
    for (unsigned s = 0; s < kStateSlots; ++s)
      if (HomeEqual(values[s], s)) result[s] = OwnHome(s);
    return result;
  }
  // An internal edge: a home value passed to a parameter kept in that home
  // needs no copy.
  void TransferValues(const StateValues& values, BlockId target) {
    auto sources = Locations(values);
    const auto targets = Locations(region_.blocks[target].parameters);
    for (unsigned s = 0; s < kStateSlots; ++s)
      if (targets[s].kind == LocationKind::kHome && targets[s].index == s &&
          HomeEqual(values[s], s))
        sources[s] = targets[s];
    // dead_parameters: a parameter that nothing in its block reads, not even
    // an edge or exit that passes it on, needs no value, and its home keeps
    // what it holds. lazy_flags always skips such an NZCV parameter: a lazy
    // source would cost the LBT sequence for nobody (a loop without memory
    // accesses reads its NZCV parameter nowhere).
    const auto& parameters = region_.blocks[target].parameters;
    for (unsigned s = 0; s < kStateSlots; ++s)
      if ((params_.enable_dead_parameters || (s == kNzcvSlot && !plan_.lazy_flags.empty())) &&
          plan_.last_use[parameters[s]] < 0)
        sources[s] = targets[s];
    // lazy_flags: an edge whose source computes the tagged target's recipe.
    FlagsEdge flags_edge = FlagsEdge::kValue;
    const LazyFlags* to = Lazy(region_.blocks[target].parameters[kNzcvSlot]);
    if (const LazyFlags* from = Lazy(values[kNzcvSlot]); to && to->tagged && from) {
      const auto renamed = RenameFlags(region_, values, target, *from);
      if (renamed && renamed->Computes(*to))
        flags_edge = from->tagged ? FlagsEdge::kTag : FlagsEdge::kRecipe;
    }
    ParallelCopy(sources, targets, flags_edge);
  }
  // A recovery record reads a home value from its home: fewer stub stores and
  // table entries. With lazy_fp_upper it also marks stale upper parts, which
  // the stub clears (ParallelCopy) and the table masks (VectorLocationValue).
  void UseHomes(RecoveryRecord& record, uint32_t snapshot) const {
    for (unsigned s = 0; s < kStateSlots; ++s) {
      const ValueId v = region_.snapshots[snapshot].values[s];
      if (HomeEqual(v, s))
        record.slots[s] = OwnHome(s);
      else
        MarkStaleUpper(record.slots[s], v);
    }
  }
  void EdgeExit(const Block& block, const Edge& edge, bool fallthrough = false) {
    if (edge.target == kInvalid) {
      // An exit ending a block (not a side exit) is its own area.
      const bool inline_exit = costs_.area() == CodeArea::kBody;
      if (inline_exit) {
        costs_.Area(CodeArea::kExit);
        costs_.Piece();
      }
      Materialize(ExitLocations(edge.arguments));
      // A forward exit needs no pending-signal check under
      // forward_exit_no_poll, for the same reason as a forward edge below.
      Exit(edge.exit_pc,
           true,
           !params_.enable_forward_exit_no_poll || edge.exit_pc <= block.pc);
      if (inline_exit) costs_.Area(CodeArea::kBody);
      return;
    }
    // Every cycle contains a non-forward edge. Strictly forward edges visit
    // at most source.size() guest instructions before a poll or external exit;
    // TryUnifiedNative bounds that source to 64 words and admits no helpers.
    // Synchronous memory faults still use their exact pre-access snapshots.
    if (edge.exit_pc <= block.pc) {
      ScopedEmissionCost poll(costs_, CodeCost::kDispatch);
      auto* pending = as_.MakeLabel();
      as_.LdBU(A::t0, A::s8, offsetof(ThreadState, pending_signals_status));
      as_.AddiD(A::t1, A::zero, kPendingSignalsPresent);
      as_.Beq(A::t0, A::t1, *pending);
      pending_exits_.push_back({pending, edge.exit_pc, ExitLocations(edge.arguments)});
    }
    TransferValues(edge.arguments, edge.target);
    if (!fallthrough) as_.B(*labels_[edge.target]);
  }
  void Condition(const Node& n, R dst) {
    unsigned cc = n.immediate;
    if (cc >= 14) {
      as_.AddiD(dst, A::zero, 1);
      return;
    }
    bool computed = false;
    if (const LazyFlags* flags = Lazy(n.inputs[0])) {
      if (!flags->tagged && LazyCondition(*flags, cc, dst)) return;
      EmitFlagsValue(*plan_.locations[n.inputs[0]]);
      computed = true;
    }
    // The owner is a specific SSA flag value, not merely the last guest PC.
    // CCMP selects, software/logical flags and CFG joins cannot reuse stale LBT.
    if (!computed && params_.enable_lbt_conditions && n.inputs[0] == hardware_flags_ &&
        (params_.enable_lbt_flag_spans || n.pc == hardware_flags_pc_ ||
         n.pc == hardware_flags_pc_ + 4)) {
      if (hardware_subtract_ && (cc >> 1) == 4) {
        as_.SetArmJ(A::t0, 3);  // !hardware borrow
        as_.SetArmJ(A::t1, 1);  // !Z
        as_.And(dst, A::t0, A::t1);
        if (cc & 1) as_.Xori(dst, dst, 1);
      } else {
        if (hardware_subtract_ && (cc >> 1) == 1) cc ^= 1;
        as_.SetArmJ(dst, cc);
      }
      return;
    }
    if (!computed) Read(*plan_.locations[n.inputs[0]], A::t0);
    switch (cc >> 1) {
      case 0:
        as_.SrliD(dst, A::t0, 2);
        break;
      case 1:
        as_.SrliD(dst, A::t0, 1);
        break;
      case 2:
        as_.SrliD(dst, A::t0, 3);
        break;
      case 3:
        as_.Move(dst, A::t0);
        break;
      case 4:
        as_.SrliD(A::t1, A::t0, 1);
        as_.SrliD(A::t0, A::t0, 2);
        as_.Xori(A::t0, A::t0, 1);
        as_.And(dst, A::t0, A::t1);
        break;
      case 5:
        as_.SrliD(A::t1, A::t0, 3);
        as_.Xor(dst, A::t1, A::t0);
        as_.Xori(dst, dst, 1);
        break;
      case 6:
        as_.SrliD(A::t1, A::t0, 3);
        as_.Xor(A::t1, A::t1, A::t0);
        as_.Xori(A::t1, A::t1, 1);
        as_.SrliD(A::t0, A::t0, 2);
        as_.Xori(A::t0, A::t0, 1);
        as_.And(dst, A::t0, A::t1);
        break;
    }
    as_.Andi(dst, dst, 1);
    if (cc & 1) as_.Xori(dst, dst, 1);
  }
  // lazy_flags (NativeAllocation::lazy_flags): the analysis of value `v`, if
  // it is lazy or tagged.
  const LazyFlags* Lazy(ValueId v) const {
    return v < plan_.lazy_flags.size() && plan_.lazy_flags[v] ? &*plan_.lazy_flags[v] : nullptr;
  }
  R FlagsOperand(const FlagsValue& v, R scratch) {
    if (v.value != kInvalid) return Input(v.value, scratch);
    if (v.constant == 0) return A::zero;
    as_.LiOptimized(scratch, v.constant);
    return scratch;
  }
  // Whether LazyCondition handles condition `cc` of `flags` (LazyBranch too).
  static bool LazyConditionSupported(const LazyFlags& flags, unsigned cc) {
    const unsigned test = cc >> 1;
    const bool zero_or_sign = test == 0 || test == 2;
    return cc < 14 && test != 3 && (flags.recipe.op == FlagsOp::kSub || zero_or_sign);
  }
  // lazy_flags: the condition of `block` when the block's last node computes
  // it from a lazy value and nothing else reads it (values are local to their
  // block). The branch then compares the operands itself: one instruction for
  // a 64-bit CMP and B.cond instead of a 0/1 value and BNEZ.
  ValueId FusedCondition(const Block& block) const {
    const ValueId v = block.condition;
    if (v == kInvalid || block.nodes.empty()) return kInvalid;
    const Node& last = block.nodes.back();
    if (last.op != Op::kCondition || last.output != v) return kInvalid;
    const LazyFlags* flags = Lazy(last.inputs[0]);
    if (!flags || flags->tagged || !LazyConditionSupported(*flags, last.immediate)) return kInvalid;
    for (const auto& e : block.successors)
      for (ValueId a : e.arguments)
        if (a == v) return kInvalid;
    if (block.dynamic_target == v || block.runtime_operand == v) return kInvalid;
    return v;
  }
  // Branches to `label` when condition `cc` of `flags` holds, like
  // LazyCondition (which must support it); t0 and t1 are scratch.
  void LazyBranch(const LazyFlags& flags, unsigned cc, const A::Label& label) {
    CHECK(LazyConditionSupported(flags, cc));
    const unsigned test = cc >> 1;
    const bool wide = flags.recipe.wide;
    const bool sub = flags.recipe.op == FlagsOp::kSub;
    const bool zero_or_sign = test == 0 || test == 2;
    const bool odd = cc & 1;
    // On a value that is the result (zero or sign; a 32-bit result has its
    // upper half clear, so its sign is extended first).
    auto on_result = [&](R r) {
      if (test == 0) {
        odd ? as_.Bnez(r, label) : as_.Beqz(r, label);
        return;
      }
      if (!wide) {
        as_.AddiW(A::t0, r, 0);
        r = A::t0;
      }
      odd ? as_.Bge(r, A::zero, label) : as_.Blt(r, A::zero, label);
    };
    R a = FlagsOperand(flags.a, A::t0);
    if ((flags.recipe.result_form || flags.recipe.op == FlagsOp::kLogical) && zero_or_sign) {
      on_result(a);
      return;
    }
    R b = FlagsOperand(flags.b, A::t1);
    if (flags.recipe.result_form) {
      as_.AddD(A::t0, a, b);
      a = A::t0;
    }
    if (zero_or_sign) {
      if (test == 0 && sub && wide) {
        odd ? as_.Bne(a, b, label) : as_.Beq(a, b, label);
        return;
      }
      if (sub)
        wide ? as_.SubD(A::t0, a, b) : as_.SubW(A::t0, a, b);
      else
        wide ? as_.AddD(A::t0, a, b) : as_.AddW(A::t0, a, b);
      // A 32-bit result of SUB.W/ADD.W is sign-extended already.
      if (test == 0)
        odd ? as_.Bnez(A::t0, label) : as_.Beqz(A::t0, label);
      else
        odd ? as_.Bge(A::t0, A::zero, label) : as_.Blt(A::t0, A::zero, label);
      return;
    }
    const bool is_signed = test >= 5;
    if (!wide) {
      if (is_signed) {
        as_.AddiW(A::t0, a, 0);
        as_.AddiW(A::t1, b, 0);
      } else {
        as_.BstrpickD(A::t0, a, 31, 0);
        as_.BstrpickD(A::t1, b, 31, 0);
      }
      a = A::t0;
      b = A::t1;
    }
    // CS, GE: !(a < b); HI, GT: b < a; odd codes invert.
    const bool swapped = test == 4 || test == 6;
    const bool less = swapped ? !odd : odd;
    R x = swapped ? b : a, y = swapped ? a : b;
    if (is_signed)
      less ? as_.Blt(x, y, label) : as_.Bge(x, y, label);
    else
      less ? as_.Bltu(x, y, label) : as_.Bgeu(x, y, label);
  }
  // Condition `cc` (below 14) of a lazy value from its operands, into dst,
  // without LBT: false for the combinations left to EmitFlagsValue (VS and
  // VC, and add and logical recipes beyond EQ, NE, MI and PL). Reads every
  // operand before writing dst; t0 and t1 are scratch.
  bool LazyCondition(const LazyFlags& flags, unsigned cc, R dst) {
    const unsigned test = cc >> 1;
    const bool wide = flags.recipe.wide;
    const bool sub = flags.recipe.op == FlagsOp::kSub;
    const bool zero_or_sign = test == 0 || test == 2;
    if (test == 3 || (!sub && !zero_or_sign)) return false;
    R a = FlagsOperand(flags.a, A::t0);
    // A result (result form or logical) decides EQ, NE, MI and PL alone. A
    // 32-bit result has its upper half clear.
    // NE: 0 <u value.
    if ((flags.recipe.result_form || flags.recipe.op == FlagsOp::kLogical) && zero_or_sign) {
      if (test == 0) {
        (cc & 1) ? as_.Sltu(dst, A::zero, a) : as_.Sltui(dst, a, 1);
        return true;
      }
      as_.SrliD(dst, a, wide ? 63 : 31);
      if (cc & 1) as_.Xori(dst, dst, 1);
      return true;
    }
    R b = FlagsOperand(flags.b, A::t1);
    if (flags.recipe.result_form) {
      // The first operand: result + second (sub).
      as_.AddD(A::t0, a, b);
      a = A::t0;
    }
    if (zero_or_sign) {
      // The low 32 bits of a 32-bit result, sign-extended: zero exactly when
      // the result is, negative exactly when N is set.
      if (sub)
        wide ? as_.SubD(dst, a, b) : as_.SubW(dst, a, b);
      else
        wide ? as_.AddD(dst, a, b) : as_.AddW(dst, a, b);
      if (test == 0) {
        (cc & 1) ? as_.Sltu(dst, A::zero, dst) : as_.Sltui(dst, dst, 1);
        return true;
      }
      as_.SrliD(dst, dst, 63);
      if (cc & 1) as_.Xori(dst, dst, 1);
      return true;
    }
    // Unsigned (CS, CC, HI, LS) or signed (GE, LT, GT, LE) comparison of the
    // operands, extended from 32 bits the matching way.
    const bool is_signed = test >= 5;
    if (!wide) {
      if (is_signed) {
        as_.AddiW(A::t0, a, 0);
        as_.AddiW(A::t1, b, 0);
      } else {
        as_.BstrpickD(A::t0, a, 31, 0);
        as_.BstrpickD(A::t1, b, 31, 0);
      }
      a = A::t0;
      b = A::t1;
    }
    // CS: !(a < b); HI: b < a; GE: !(a < b); GT: b < a. Odd codes invert.
    const bool swapped = test == 4 || test == 6;
    const bool inverted = (test == 1 || test == 5) != bool(cc & 1);
    if (is_signed)
      as_.Slt(dst, swapped ? b : a, swapped ? a : b);
    else
      as_.Sltu(dst, swapped ? b : a, swapped ? a : b);
    if (swapped ? (cc & 1) : inverted) as_.Xori(dst, dst, 1);
    return true;
  }
  // NZCV (N:3, Z:2, C:1, V:0) of a kFlags location into t0, with the LBT
  // sequence of Flags; t1 is scratch. A tagged value holds NZCV itself unless
  // it holds kFlagsTag. Operands are read before anything that could change
  // them: callers run this before their other copies.
  void EmitFlagsValue(const ValueLocation& loc) {
    FlagsOperands flags;
    CHECK(DecodeFlagsLocation(loc, &flags));
    A::Label* done = nullptr;
    if (flags.tagged) {
      Read(flags.tag, A::t0);
      as_.SrliD(A::t1, A::t0, 4);
      done = as_.MakeLabel();
      as_.Beqz(A::t1, *done);
    }
    auto read = [&](const ValueLocation& o, R scratch) {
      if (o.kind == LocationKind::kGpr) return Physical(o.index);
      Read(o, scratch);
      return scratch;
    };
    R a = read(flags.a, A::t1);
    const bool wide = flags.recipe.wide;
    if (flags.recipe.op == FlagsOp::kLogical) {
      if (!wide) {
        as_.BstrpickD(A::t1, a, 31, 0);
        a = A::t1;
      }
      as_.SrliD(A::t0, a, wide ? 63 : 31);
      as_.SlliD(A::t0, A::t0, 3);
      as_.Sltui(A::t1, a, 1);
      as_.SlliD(A::t1, A::t1, 2);
      as_.Or(A::t0, A::t0, A::t1);
    } else {
      const bool sub = flags.recipe.op == FlagsOp::kSub;
      R b = read(flags.b, A::t0);
      if (flags.recipe.result_form) {
        if (sub)
          as_.AddD(A::t1, a, b);
        else
          as_.SubD(A::t1, a, b);
        a = A::t1;
      }
      if (wide)
        sub ? as_.X86SubD(a, b) : as_.X86AddD(a, b);
      else
        sub ? as_.ArmSubW(a, b, 14) : as_.ArmAddW(a, b, 14);
      as_.ArmMfFlag(A::t0, 0x39);
      as_.BstrpickD(A::t0, A::t0, 31, 28);
      if (sub) as_.Xori(A::t0, A::t0, CPUState::kFlagCarry);
    }
    if (done) as_.Bind(done);
    hardware_flags_ = kInvalid;
  }
  void Flags(const Node& n, R dst) {
    const bool logical = n.op == Op::kLogicalFlags, sub = n.op == Op::kSubFlags;
    if (logical) {
      Read(*plan_.locations[n.inputs[0]], A::t0);
      if (n.width == 32) as_.BstrpickD(A::t0, A::t0, 31, 0);
      as_.SrliD(A::t1, A::t0, n.width - 1);
      as_.SlliD(A::t1, A::t1, 3);
      as_.Sltui(A::t0, A::t0, 1);
      as_.SlliD(A::t0, A::t0, 2);
      as_.Or(dst, A::t0, A::t1);
      return;
    }
    if (n.width == 32 ? lbt_arm_ : lbt_x86_) {
      R lhs = Input(n.inputs[0], A::t0), rhs = Input(n.inputs[1], A::t1);
      if (n.width == 32) {
        if (sub)
          as_.ArmSubW(lhs, rhs, 14);
        else
          as_.ArmAddW(lhs, rhs, 14);
      } else {
        if (sub)
          as_.X86SubD(lhs, rhs);
        else
          as_.X86AddD(lhs, rhs);
      }
      as_.ArmMfFlag(dst, 0x39);
      as_.BstrpickD(dst, dst, 31, 28);
      if (sub) as_.Xori(dst, dst, CPUState::kFlagCarry);
      hardware_flags_ = n.output;
      hardware_flags_pc_ = n.pc;
      hardware_subtract_ = sub;
      return;
    }
    Read(*plan_.locations[n.inputs[0]], A::t0);
    Read(*plan_.locations[n.inputs[1]], A::t1);
    // Baseline hosts need no LBT state. These private activation temporaries
    // never overlap allocated spills and are dead before recovery/edge copies.
    const int base = plan_.spill_bytes;
    if (n.width == 32) {
      as_.BstrpickD(A::t0, A::t0, 31, 0);
      as_.BstrpickD(A::t1, A::t1, 31, 0);
    }
    as_.StD(A::t0, A::sp, base);
    as_.StD(A::t1, A::sp, base + 8);
    if (sub)
      as_.SubD(A::t0, A::t0, A::t1);
    else
      as_.AddD(A::t0, A::t0, A::t1);
    if (n.width == 32) as_.BstrpickD(A::t0, A::t0, 31, 0);
    as_.StD(A::t0, A::sp, base + 16);
    as_.SrliD(A::t1, A::t0, n.width - 1);
    as_.SlliD(A::t1, A::t1, 3);
    as_.Sltui(A::t0, A::t0, 1);
    as_.SlliD(A::t0, A::t0, 2);
    as_.Or(A::t1, A::t1, A::t0);
    as_.StD(A::t1, A::sp, base + 24);
    as_.LdD(A::t0, A::sp, base + (sub ? 0 : 16));
    as_.LdD(A::t1, A::sp, base + (sub ? 8 : 0));
    as_.Sltu(A::t0, A::t0, A::t1);
    if (sub) as_.Xori(A::t0, A::t0, 1);
    as_.SlliD(A::t0, A::t0, 1);
    as_.LdD(A::t1, A::sp, base + 24);
    as_.Or(A::t1, A::t1, A::t0);
    as_.StD(A::t1, A::sp, base + 24);
    as_.LdD(A::t0, A::sp, base);
    as_.LdD(A::t1, A::sp, base + 16);
    as_.Xor(A::t0, A::t0, A::t1);
    as_.StD(A::t0, A::sp, base + 16);
    as_.LdD(A::t0, A::sp, base);
    as_.LdD(A::t1, A::sp, base + 8);
    as_.Xor(A::t1, A::t0, A::t1);
    as_.LdD(A::t0, A::sp, base + 16);
    if (sub)
      as_.And(A::t0, A::t0, A::t1);
    else
      as_.Andn(A::t0, A::t0, A::t1);
    as_.SrliD(A::t0, A::t0, n.width - 1);
    as_.LdD(A::t1, A::sp, base + 24);
    as_.Or(dst, A::t0, A::t1);
  }
  void RecoveryPoint(const Node& n) {
    auto record = LowerRecovery(region_,
                                n.snapshot,
                                plan_.locations,
                                1,
                                as_.pc(),
                                as_.pc() + 4,
                                {32, 32, frame_},
                                /*verified=*/true);
    CHECK(record);
    UseHomes(*record, n.snapshot);
    FaultRecovery(*record);
  }
  // A recovery point that only a host fault at the next instruction reaches:
  // a cold stub, or with enable_data_recovery possibly a record in the code
  // object's table (EmitFaultPoints).
  void FaultRecovery(const RecoveryRecord& record) {
    if (!data_recovery_) {
      auto* label = as_.MakeLabel();
      recoveries_.push_back({label, record});
      as_.SetRecoveryPoint(label);
      return;
    }
    fault_points_.push_back({as_.pc(), record});
  }
  // enable_data_recovery: one fault-only point keeps its stub, which is
  // smaller than a table, its link and the tail. More points get the table
  // (optimizing_translator/recovery_table.h), whose recovery targets are the
  // shared tail tagged with bit 0: the signal handler writes the guest state
  // and sets s7 to the guest PC, and the tail finishes like Exit().
  void EmitFaultPoints() {
    if (fault_points_.empty()) return;
    costs_.Area(CodeArea::kRecovery);
    if (fault_points_.size() == 1) {
      costs_.Piece();
      const auto& point = fault_points_[0];
      code_->AddRelocation(0, RelocationType::RelocRecoveryPoint, point.pc, as_.pc());
      Materialize(point.record.slots);
      Exit(point.record.guest_pc, false);
      return;
    }
    std::vector<RecoveryTableEntry> entries;
    entries.reserve(fault_points_.size());
    for (const auto& point : fault_points_)
      entries.push_back({point.pc,
                         static_cast<int64_t>(point.record.guest_pc - region_.source_begin),
                         point.record.slots});
    std::vector<uint8_t> table;
    CHECK(EncodeRecoveryTable(entries, {32, 32, frame_}, &table));
    costs_.Piece();
    const uint32_t table_offset = as_.pc();
    as_.EmitSequence(table.data(), table.size());
    while (as_.pc() % 4) as_.Emit8(0);
    as_.Emit32(table_offset);
    as_.Emit32(table.size());
    as_.Emit32(as_.pc() + 4);
    const uint32_t tail = as_.pc();
    for (const auto& point : fault_points_)
      code_->AddRelocation(0, RelocationType::RelocRecoveryPoint, point.pc, tail | 1);
    ScopedEmissionCost cost(costs_, CodeCost::kDispatch);
    FoldHostFpFlags();
    RestoreFpEnvironment();
    if (frame_) as_.AddiD(A::sp, A::sp, frame_);
    Reference(
        A::t0, kEntryExitGeneratedCode, CodeReferenceKind::kHostAddress, kEntryExitGeneratedCode);
    as_.Jirl(A::zero, A::t0, 0);
  }
  void VectorMemory(const Node& n, const std::optional<ValueLocation>& output) {
    const bool load = n.op == Op::kVectorLoad;
    const bool direct = params_.enable_fp_memory_direct && unaligned_vector_load_;
    // Accesses are at base + disp + offset, offset 0 or 8.
    R base = A::t0;
    int32_t disp = 0;
    if (pc_relative_ && opt::PcRelativeAccess(region_, n)) {
      const int64_t offset = PcOffset(Definition(n.inputs[0]));
      if (direct && !load && n.access_bytes == 16)
        // VSTELM.D: a multiple of 8 in [-1024, 1016].
        std::tie(base, disp) = PcAddress(offset, 8, A::t0, -1024, 1016, 8);
      else
        std::tie(base, disp) = PcAddress(offset, n.access_bytes > 8 ? 8 : 0, A::t0);
    } else {
      const R address = Input(n.inputs[0], A::t0);
      as_.BstrpickD(A::t0, address, 55, 0);
    }
    if (load && n.access_bytes == 16 && unaligned_vector_load_) {
      // VLD completes the entire destination only after its memory access.
      // Thus a fault preserves even a coalesced pre-access register without
      // staging two scalar halves. Stores retain their partial-write contract.
      const V dst =
          output && output->kind == LocationKind::kVector ? VectorPhysical(output->index) : A::vr0;
      RecoveryPoint(n);
      as_.Vld(dst, base, disp);
      if (output && output->kind == LocationKind::kSpill) WriteVector(*output, dst);
      return;
    }
    bool delayed_commit = false;
    if (load && n.access_bytes > 8 && output) {
      for (unsigned slot = 0; slot < kStateSlots; ++slot) {
        const auto id = region_.snapshots[n.snapshot].values[slot];
        if (plan_.locations[id] && SameLocation(*plan_.locations[id], *output))
          delayed_commit = true;
      }
    }
    const V vector = load ? (output && output->kind == LocationKind::kVector && !delayed_commit
                                 ? VectorPhysical(output->index)
                                 : A::vr0)
                          : VectorInput(n.inputs[1], A::vr0);
    // fp_memory_direct (UAL hosts only, like VLD above): a D load goes into the
    // vector register itself and clears its upper half; S, D and Q stores
    // write from it. Each access still faults before writing anything, and Q
    // stores keep their two recovery points.
    // Use two individually recoverable scalar accesses for Q. The memory
    // contract, including partial stores across a fault, matches the IR oracle.
    // A coalesced Q destination is committed only after BOTH accesses finish;
    // the dedicated scratch vector preserves its pre-access recovery source.
    for (unsigned offset = 0; offset < n.access_bytes; offset += 8) {
      const unsigned bytes = std::min(8u, unsigned(n.access_bytes));
      if (direct && load && n.access_bytes == 8) {
        RecoveryPoint(n);
        as_.FldD(vector, base, disp);
        // lazy_fp_upper: the stale upper half may stay.
        if (!DirtyBits(n.output)) as_.Vinsgr2vrD(vector, A::zero, 1);
        continue;
      }
      // lazy_fp_upper: an S load straight into its register, which keeps
      // stale bits above the low 32.
      if (direct && load && n.access_bytes == 4 && DirtyBits(n.output)) {
        RecoveryPoint(n);
        as_.FldS(vector, base, disp);
        continue;
      }
      if (direct && !load && (bytes == 4 || bytes == 8)) {
        RecoveryPoint(n);
        if (bytes == 4)
          as_.FstS(vector, base, disp);
        else if (offset)
          as_.VstelmD(vector, base, disp + offset, 1);
        else
          as_.FstD(vector, base, disp);
        continue;
      }
      if (!load) {
        if (offset) {
          as_.VbsrlV(A::vr1, vector, 8);
          as_.Movfr2grD(A::t1, A::vr1);
        } else
          as_.Movfr2grD(A::t1, vector);
      }
      RecoveryPoint(n);
      switch (std::min(8u, unsigned(n.access_bytes))) {
        case 1:
          if (load)
            as_.LdBU(A::t1, base, disp + offset);
          else
            as_.StB(A::t1, base, disp + offset);
          break;
        case 2:
          if (load)
            as_.LdHU(A::t1, base, disp + offset);
          else
            as_.StH(A::t1, base, disp + offset);
          break;
        case 4:
          if (load)
            as_.LdWU(A::t1, base, disp + offset);
          else
            as_.StW(A::t1, base, disp + offset);
          break;
        case 8:
          if (load)
            as_.LdD(A::t1, base, disp + offset);
          else
            as_.StD(A::t1, base, disp + offset);
          break;
      }
      if (load) {
        if (!offset) as_.VxorV(vector, vector, vector);
        as_.Vinsgr2vrD(vector, A::t1, offset / 8);
      }
    }
    if (load && output && (output->kind == LocationKind::kSpill || delayed_commit))
      WriteVector(*output, vector);
  }
  void VectorValue(const Node& n, const ValueLocation& output) {
    if (n.op == Op::kVectorExtract) {
      const V input = VectorInput(n.inputs[0], A::vr0);
      const unsigned bit = n.shift * n.immediate;
      const R dst = output.kind == LocationKind::kGpr ? Physical(output.index) : A::t0;
      if (bit >= 64) {
        as_.VbsrlV(A::vr1, input, 8);
        as_.Movfr2grD(dst, A::vr1);
      } else
        as_.Movfr2grD(dst, input);
      if (n.immediate != 64) as_.BstrpickD(dst, dst, bit % 64 + n.immediate - 1, bit % 64);
      if (output.kind == LocationKind::kSpill) Write(output, dst);
      return;
    }
    const V dst = output.kind == LocationKind::kVector ? VectorPhysical(output.index) : A::vr0;
    if (n.op == Op::kVectorBroadcast) {
      const V input = VectorInput(n.inputs[0], A::vr1);
      switch (n.immediate) {
        case 8:
          as_.VreplveiB(dst, input, n.shift);
          break;
        case 16:
          as_.VreplveiH(dst, input, n.shift);
          break;
        case 32:
          as_.VreplveiW(dst, input, n.shift);
          break;
        case 64:
          as_.VreplveiD(dst, input, n.shift);
          break;
      }
      if (n.width == 64) as_.Vinsgr2vrD(dst, A::zero, 1);
    } else if (n.op == Op::kVectorInsert) {
      ReadVector(*plan_.locations[n.inputs[0]], dst);
      R input = Input(n.inputs[1], A::t0);
      switch (n.immediate) {
        case 8:
          as_.Vinsgr2vrB(dst, input, n.shift);
          break;
        case 16:
          as_.Vinsgr2vrH(dst, input, n.shift);
          break;
        case 32:
          as_.Vinsgr2vrW(dst, input, n.shift);
          break;
        case 64:
          as_.Vinsgr2vrD(dst, input, n.shift);
          break;
      }
    } else {
      R input = Input(n.inputs[0], A::t0);
      switch (n.immediate) {
        case 8:
          as_.Vreplgr2vrB(dst, input);
          break;
        case 16:
          as_.Vreplgr2vrH(dst, input);
          break;
        case 32:
          as_.Vreplgr2vrW(dst, input);
          break;
        case 64:
          as_.Vreplgr2vrD(dst, input);
          break;
      }
      if (n.width == 64) as_.Vinsgr2vrD(dst, A::zero, 1);
    }
    if (output.kind == LocationKind::kSpill) WriteVector(output, dst);
  }
  void VectorQc(const Node& n, V mask, unsigned active_bits) {
    if (plan_.locations[n.fpsr_out]) {
      // Reduce only architecturally active elements. Inactive scalar/high lanes
      // may saturate in LSX but must never set the guest cumulative QC bit.
      as_.Movfr2grD(A::t0, mask);
      if (active_bits < 64) as_.BstrpickD(A::t0, A::t0, active_bits - 1, 0);
      if (active_bits == 128) {
        as_.VbsrlV(mask, mask, 8);
        as_.Movfr2grD(A::t1, mask);
        as_.Or(A::t0, A::t0, A::t1);
      }
      as_.Sltu(A::t0, A::zero, A::t0);
      as_.SlliD(A::t0, A::t0, 27);
      Read(*plan_.locations[n.fpsr_in], A::t1);
      as_.Or(A::t0, A::t0, A::t1);
      Write(*plan_.locations[n.fpsr_out], A::t0);
    }
  }
  void VectorAlu(const Node& n, const std::optional<ValueLocation>& output) {
    using O = VectorOperation;
    using Binary = void (A::*)(V, V, V);
    using Immediate = void (A::*)(V, V, uint32_t);
    using Unary = void (A::*)(V, V);
    const O op = n.vector_op;
    const unsigned size = n.immediate == 8 ? 0 : n.immediate == 16 ? 1 : n.immediate == 32 ? 2 : 3;
    const V lhs = VectorInput(n.inputs[0], A::vr0);
    const V rhs = VectorBinary(op) ? VectorInput(n.inputs[1], A::vr1) : lhs;
    const V old = VectorAccumulate(op) ? VectorInput(n.inputs[2], A::vr2) : lhs;
    const V dst =
        output && output->kind == LocationKind::kVector ? VectorPhysical(output->index) : A::vr3;
    constexpr Binary add[]{&A::VaddB, &A::VaddH, &A::VaddW, &A::VaddD};
    constexpr Binary sub[]{&A::VsubB, &A::VsubH, &A::VsubW, &A::VsubD};
    constexpr Binary mul[]{&A::VmulB, &A::VmulH, &A::VmulW, &A::VmulD};
    constexpr Binary eq[]{&A::VseqB, &A::VseqH, &A::VseqW, &A::VseqD};
    constexpr Binary lt[]{&A::VsltB, &A::VsltH, &A::VsltW, &A::VsltD};
    constexpr Binary le[]{&A::VsleB, &A::VsleH, &A::VsleW, &A::VsleD};
    constexpr Binary ltu[]{&A::VsltBu, &A::VsltHu, &A::VsltWu, &A::VsltDu};
    constexpr Binary leu[]{&A::VsleBu, &A::VsleHu, &A::VsleWu, &A::VsleDu};
    constexpr Binary smax[]{&A::VmaxB, &A::VmaxH, &A::VmaxW, &A::VmaxD};
    constexpr Binary smin[]{&A::VminB, &A::VminH, &A::VminW, &A::VminD};
    constexpr Binary umax[]{&A::VmaxBu, &A::VmaxHu, &A::VmaxWu, &A::VmaxDu};
    constexpr Binary umin[]{&A::VminBu, &A::VminHu, &A::VminWu, &A::VminDu};
    constexpr Immediate shl[]{&A::VslliB, &A::VslliH, &A::VslliW, &A::VslliD};
    constexpr Immediate lsr[]{&A::VsrliB, &A::VsrliH, &A::VsrliW, &A::VsrliD};
    constexpr Immediate asr[]{&A::VsraiB, &A::VsraiH, &A::VsraiW, &A::VsraiD};
    constexpr Immediate rlsr[]{&A::VsrlriB, &A::VsrlriH, &A::VsrlriW, &A::VsrlriD};
    constexpr Immediate rasr[]{&A::VsrariB, &A::VsrariH, &A::VsrariW, &A::VsrariD};
    constexpr Unary clz[]{&A::VclzB, &A::VclzH, &A::VclzW};
    auto constant = [&](V out, uint64_t value, unsigned lane_size = 4) {
      as_.LiOptimized(A::t0, value);
      switch (lane_size == 4 ? size : lane_size) {
        case 0:
          as_.Vreplgr2vrB(out, A::t0);
          break;
        case 1:
          as_.Vreplgr2vrH(out, A::t0);
          break;
        case 2:
          as_.Vreplgr2vrW(out, A::t0);
          break;
        case 3:
          as_.Vreplgr2vrD(out, A::t0);
          break;
      }
    };
    if (VectorAes(op)) {
      V result = dst;
      if (op == O::kAesSubShift || op == O::kAesInvSubShift) {
        const unsigned inverse = op == O::kAesInvSubShift;
        as_.VandiB(A::vr0, lhs, 15);
        as_.VxorV(dst, dst, dst);
        const auto table = reinterpret_cast<uint64_t>(kAesTables[inverse].data());
        Reference(A::t0, table, CodeReferenceKind::kHostAddress, table);
        for (unsigned row = 0; row < 16; ++row) {
          const V input = VectorInput(n.inputs[0], A::vr1);
          as_.VsrliB(A::vr1, input, 4);
          as_.VseqiB(A::vr1, A::vr1, row);
          as_.Vld(A::vr2, A::t0, row * 16);
          as_.VshufB(A::vr2, A::vr2, A::vr2, A::vr0);
          as_.VandV(A::vr2, A::vr2, A::vr1);
          as_.VorV(dst, dst, A::vr2);
        }
        const auto rows = reinterpret_cast<uint64_t>(kAesRows[inverse]);
        Reference(A::t0, rows, CodeReferenceKind::kHostAddress, rows);
        as_.Vld(A::vr0, A::t0, 0);
        as_.VshufB(dst, dst, dst, A::vr0);
      } else {
        result = A::vr0;
        as_.VorV(A::vr0, lhs, lhs);
        auto xtime = [&](V value) {
          as_.VsraiB(A::vr3, value, 7);
          as_.VandiB(A::vr3, A::vr3, 0x1b);
          as_.VaddB(value, value, value);
          as_.VxorV(value, value, A::vr3);
        };
        if (op == O::kAesInvMix) {
          as_.Vshuf4iB(A::vr1, A::vr0, 0x4e);
          as_.VxorV(A::vr1, A::vr1, A::vr0);
          xtime(A::vr1);
          xtime(A::vr1);
          as_.VxorV(A::vr0, A::vr0, A::vr1);
        }
        as_.Vshuf4iB(A::vr1, A::vr0, 0x39);
        as_.Vshuf4iB(A::vr2, A::vr0, 0x4e);
        as_.Vshuf4iB(A::vr3, A::vr0, 0x93);
        as_.VxorV(A::vr2, A::vr2, A::vr3);
        as_.VxorV(A::vr1, A::vr1, A::vr0);
        as_.VxorV(A::vr2, A::vr2, A::vr1);
        xtime(A::vr1);
        as_.VxorV(A::vr0, A::vr0, A::vr2);
        as_.VxorV(A::vr0, A::vr0, A::vr1);
        if (output && output->kind == LocationKind::kVector) as_.VorV(dst, result, result);
      }
      if (output && output->kind == LocationKind::kSpill) WriteVector(*output, result);
      return;
    }
    if (op == O::kPmul || op == O::kPmull || op == O::kPmull2) {
      const bool wide = op != O::kPmul, high = op == O::kPmull2;
      if (n.immediate == 64) {
        // Carryless 64x64 ->128, with a fixed 64-iteration native loop.
        // Operand bits select no branches or memory addresses. Only the four
        // reserved vector scratch registers and t0 are used.
        if (high)
          as_.VbsrlV(A::vr0, lhs, 8);
        else
          as_.VorV(A::vr0, lhs, lhs);
        as_.Vinsgr2vrD(A::vr0, A::zero, 1);
        as_.VreplveiD(A::vr1, rhs, high ? 1 : 0);
        as_.VxorV(dst, dst, dst);
        as_.LiOptimized(A::t0, 64);
        auto* loop = as_.MakeLabel();
        as_.Bind(loop);
        as_.VslliD(A::vr2, A::vr1, 63);
        as_.VsraiD(A::vr2, A::vr2, 63);
        as_.VandV(A::vr2, A::vr0, A::vr2);
        as_.VxorV(dst, dst, A::vr2);
        as_.VsrliD(A::vr2, A::vr0, 63);
        as_.VbsllV(A::vr2, A::vr2, 8);
        as_.VslliD(A::vr0, A::vr0, 1);
        as_.VorV(A::vr0, A::vr0, A::vr2);
        as_.VsrliD(A::vr1, A::vr1, 1);
        as_.AddiD(A::t0, A::t0, -1);
        as_.Bnez(A::t0, *loop);
      } else {
        if (high) {
          as_.VbsrlV(A::vr0, lhs, 8);
          as_.VbsrlV(A::vr1, rhs, 8);
        } else {
          as_.VorV(A::vr0, lhs, lhs);
          as_.VorV(A::vr1, rhs, rhs);
        }
        if (wide) {
          as_.VsllwilHuBu(A::vr0, A::vr0, 0);
          as_.VsllwilHuBu(A::vr1, A::vr1, 0);
        }
        as_.VxorV(dst, dst, dst);
        for (unsigned bit = 0; bit < 8; ++bit) {
          as_.VandiB(A::vr2, A::vr1, 1);
          (as_.*mul[wide ? 1 : 0])(A::vr2, A::vr0, A::vr2);
          as_.VxorV(dst, dst, A::vr2);
          if (bit != 7) {
            (as_.*shl[wide ? 1 : 0])(A::vr0, A::vr0, 1);
            (as_.*lsr[wide ? 1 : 0])(A::vr1, A::vr1, 1);
          }
        }
        if (n.width == 64) as_.Vinsgr2vrD(dst, A::zero, 1);
      }
      if (output && output->kind == LocationKind::kSpill) WriteVector(*output, dst);
      return;
    }
    if (VectorPairLong(op) || VectorLongSum(op)) {
      constexpr Binary signed_pair[]{&A::VhaddwHB, &A::VhaddwWH, &A::VhaddwDW};
      constexpr Binary unsigned_pair[]{&A::VhaddwHuBu, &A::VhaddwWuHu, &A::VhaddwDuWu};
      const bool uns = op == O::kUaddlp || op == O::kUadalp || op == O::kUaddlv;
      (as_.*(uns ? unsigned_pair[size] : signed_pair[size]))(dst, lhs, lhs);
      if (VectorAccumulate(op)) (as_.*add[size + 1])(dst, old, dst);
      if (VectorLongSum(op)) {
        for (unsigned bytes = n.width / 16; bytes >= n.immediate / 4; bytes /= 2) {
          as_.VbsrlV(A::vr2, dst, bytes);
          (as_.*add[size + 1])(dst, dst, A::vr2);
        }
        as_.Movfr2grD(A::t0, dst);
        if (n.immediate < 32) as_.BstrpickD(A::t0, A::t0, n.immediate * 2 - 1, 0);
        as_.VxorV(dst, dst, dst);
        as_.Vinsgr2vrD(dst, A::t0, 0);
      } else if (n.width == 64)
        as_.Vinsgr2vrD(dst, A::zero, 1);
      if (output && output->kind == LocationKind::kSpill) WriteVector(*output, dst);
      return;
    }
    if (VectorWiden(op) || VectorNarrow(op)) {
      if (VectorWiden(op)) {
        constexpr Immediate signed_wide[]{&A::VsllwilHB, &A::VsllwilWH, &A::VsllwilDW};
        constexpr Immediate unsigned_wide[]{&A::VsllwilHuBu, &A::VsllwilWuHu, &A::VsllwilDuWu};
        auto widen = [&](V out, V in) {
          if (VectorHighHalf(op)) {
            as_.VbsrlV(out, in, 8);
            in = out;
          }
          (as_.*(VectorUnsignedWide(op) ? unsigned_wide[size] : signed_wide[size]))(out, in, 0);
        };
        if (VectorWideInput(op))
          as_.VorV(A::vr0, lhs, lhs);
        else
          widen(A::vr0, lhs);
        if (VectorBinary(op)) widen(A::vr1, rhs);
        switch (WideAction(op)) {
          case VectorWideAction::Shift:
            (as_.*shl[size + 1])(dst, A::vr0, n.shift);
            break;
          case VectorWideAction::Add:
            (as_.*add[size + 1])(dst, A::vr0, A::vr1);
            break;
          case VectorWideAction::Sub:
            (as_.*sub[size + 1])(dst, A::vr0, A::vr1);
            break;
          case VectorWideAction::Mul:
          case VectorWideAction::Mla:
          case VectorWideAction::Mls:
            (as_.*mul[size + 1])(dst, A::vr0, A::vr1);
            if (VectorAccumulate(op))
              (as_.*(WideAction(op) == VectorWideAction::Mla ? add[size + 1] : sub[size + 1]))(
                  dst, old, dst);
            break;
          case VectorWideAction::Abs:
          case VectorWideAction::AbsAcc:
            (as_.*(VectorUnsignedWide(op) ? umax[size + 1] : smax[size + 1]))(dst, A::vr0, A::vr1);
            (as_.*(VectorUnsignedWide(op) ? umin[size + 1] : smin[size + 1]))(
                A::vr1, A::vr0, A::vr1);
            (as_.*sub[size + 1])(dst, dst, A::vr1);
            if (VectorAccumulate(op)) (as_.*add[size + 1])(dst, old, dst);
            break;
          default:
            UNREACHABLE();
        }
      } else {
        constexpr Binary pick[]{&A::VpickevB, &A::VpickevH, &A::VpickevW};
        const bool sat = VectorSaturatingNarrow(op), uns = VectorNarrowUnsignedInput(op);
        V source = lhs;
        if (VectorHighNarrow(op)) {
          const bool subop =
              op == O::kSubhn || op == O::kSubhn2 || op == O::kRsubhn || op == O::kRsubhn2;
          (as_.*(subop ? sub[size + 1] : add[size + 1]))(A::vr0, lhs, rhs);
          source = A::vr0;
        }
        if (n.shift) {
          const auto shift = VectorNarrowRounding(op)
                                 ? (sat && !uns ? rasr[size + 1] : rlsr[size + 1])
                                 : (sat && !uns ? asr[size + 1] : lsr[size + 1]);
          (as_.*shift)(A::vr0, source, n.shift);
        } else
          as_.VorV(A::vr0, source, source);
        if (sat) {
          const bool unsigned_out = VectorNarrowUnsignedOutput(op);
          if (uns)
            as_.VorV(dst, A::vr0, A::vr0);
          else {
            constant(A::vr1, unsigned_out ? 0 : -(uint64_t{1} << (n.immediate - 1)), size + 1);
            (as_.*smax[size + 1])(dst, A::vr0, A::vr1);
          }
          constant(A::vr1, (uint64_t{1} << (n.immediate - !unsigned_out)) - 1, size + 1);
          (as_.*(uns ? umin[size + 1] : smin[size + 1]))(dst, dst, A::vr1);
          (as_.*eq[size + 1])(A::vr1, A::vr0, dst);
          as_.VnorV(A::vr1, A::vr1, A::vr1);
          (as_.*pick[size])(dst, dst, dst);
        } else
          (as_.*pick[size])(dst, A::vr0, A::vr0);
        if (VectorHighHalf(op))
          as_.VpickevD(dst, dst, old);
        else if (n.width < 64) {
          as_.Movfr2grD(A::t0, dst);
          as_.BstrpickD(A::t0, A::t0, n.width - 1, 0);
          as_.VxorV(dst, dst, dst);
          as_.Vinsgr2vrD(dst, A::t0, 0);
        } else
          as_.Vinsgr2vrD(dst, A::zero, 1);
        if (sat) VectorQc(n, A::vr1, n.width < 64 ? n.immediate * 2 : 128);
      }
      if (output && output->kind == LocationKind::kSpill) WriteVector(*output, dst);
      return;
    }
    switch (op) {
      case O::kSqshlImmediate:
      case O::kUqshlImmediate:
      case O::kSqshluImmediate: {
        (as_.*shl[size])(dst, lhs, n.shift);
        (as_.*(op == O::kSqshlImmediate ? asr[size] : lsr[size]))(A::vr2, dst, n.shift);
        (as_.*eq[size])(A::vr2, A::vr2, lhs);
        as_.VnorV(A::vr2, A::vr2, A::vr2);
        if (op == O::kUqshlImmediate)
          constant(A::vr0, UINT64_MAX);
        else {
          (as_.*asr[size])(A::vr1, lhs, n.immediate - 1);
          if (op == O::kSqshluImmediate) {
            as_.VorV(A::vr2, A::vr2, A::vr1);
            as_.VnorV(A::vr0, A::vr1, A::vr1);
          } else {
            constant(A::vr0, (uint64_t{1} << (n.immediate - 1)) - 1);
            as_.VxorV(A::vr0, A::vr0, A::vr1);
          }
        }
        as_.VbitselV(dst, dst, A::vr0, A::vr2);
        break;
      }
      case O::kSqrshl:
      case O::kSqshl:
      case O::kUqrshl:
      case O::kUqshl:
      case O::kSshl:
      case O::kUshl:
      case O::kSrshl:
      case O::kUrshl: {
        constexpr Binary vl[]{&A::VsllB, &A::VsllH, &A::VsllW, &A::VsllD};
        constexpr Binary vr[]{&A::VsrlB, &A::VsrlH, &A::VsrlW, &A::VsrlD};
        constexpr Binary va[]{&A::VsraB, &A::VsraH, &A::VsraW, &A::VsraD};
        const bool arithmetic =
            op == O::kSshl || op == O::kSrshl || op == O::kSqshl || op == O::kSqrshl;
        const bool rounding =
            op == O::kSrshl || op == O::kUrshl || op == O::kSqrshl || op == O::kUqrshl;
        V data = lhs;
        // ARM uses a signed low byte, whereas LSX masks the count modulo width.
        (as_.*shl[size])(A::vr2, rhs, n.immediate - 8);
        (as_.*asr[size])(A::vr2, A::vr2, n.immediate - 8);
        if (VectorSaturatingVariableShift(op)) {
          // Compute the saturating left half before the nonsaturating right half.
          // Reload consumed inputs through their allocated locations; no live guest
          // register is borrowed as scratch, including when both inputs spill.
          constant(A::vr1, n.immediate - 1);
          (as_.*umin[size])(A::vr1, A::vr2, A::vr1);
          (as_.*vl[size])(dst, data, A::vr1);
          (as_.*(arithmetic ? va[size] : vr[size]))(A::vr1, dst, A::vr1);
          (as_.*eq[size])(A::vr1, A::vr1, data);
          as_.VnorV(A::vr1, A::vr1, A::vr1);
          constant(A::vr0, n.immediate);
          (as_.*ltu[size])(A::vr2, A::vr2, A::vr0);
          as_.VnorV(A::vr2, A::vr2, A::vr2);
          as_.VorV(A::vr1, A::vr1, A::vr2);
          data = VectorInput(n.inputs[0], A::vr0);
          as_.VxorV(A::vr2, A::vr2, A::vr2);
          (as_.*eq[size])(A::vr2, data, A::vr2);
          as_.VnorV(A::vr2, A::vr2, A::vr2);
          as_.VandV(A::vr1, A::vr1, A::vr2);
          V counts = VectorInput(n.inputs[1], A::vr2);
          (as_.*shl[size])(A::vr2, counts, n.immediate - 8);
          (as_.*asr[size])(A::vr2, A::vr2, n.immediate - 8);
          (as_.*asr[size])(A::vr2, A::vr2, n.immediate - 1);
          as_.VnorV(A::vr2, A::vr2, A::vr2);
          as_.VandV(A::vr1, A::vr1, A::vr2);
          if (arithmetic) {
            (as_.*asr[size])(A::vr2, data, n.immediate - 1);
            constant(A::vr0, (uint64_t{1} << (n.immediate - 1)) - 1);
            as_.VxorV(A::vr0, A::vr0, A::vr2);
          } else
            constant(A::vr0, UINT64_MAX);
          as_.VbitselV(dst, dst, A::vr0, A::vr1);
          VectorQc(n, A::vr1, n.width);
          counts = VectorInput(n.inputs[1], A::vr1);
          (as_.*shl[size])(A::vr2, counts, n.immediate - 8);
          (as_.*asr[size])(A::vr2, A::vr2, n.immediate - 8);
          (as_.*asr[size])(A::vr1, A::vr2, n.immediate - 1);
          as_.VnorV(A::vr1, A::vr1, A::vr1);
          as_.VandV(dst, dst, A::vr1);
          data = VectorInput(n.inputs[0], A::vr0);
        } else {
          (as_.*vl[size])(dst, lhs, A::vr2);
          constant(A::vr1, n.immediate);
          (as_.*ltu[size])(A::vr1, A::vr2, A::vr1);
          as_.VandV(dst, dst, A::vr1);
        }
        as_.VxorV(A::vr1, A::vr1, A::vr1);
        (as_.*sub[size])(A::vr2, A::vr1, A::vr2);
        if (rounding) {
          constant(A::vr1, 1);
          (as_.*sub[size])(A::vr2, A::vr2, A::vr1);
          constant(A::vr1, n.immediate - 1);
          (as_.*umin[size])(A::vr1, A::vr2, A::vr1);
          (as_.*(arithmetic ? va[size] : vr[size]))(A::vr1, data, A::vr1);
          // ceil(truncated shifted input / 2) retains the rounding bit even at
          // a count equal to width, without overflowing a 64-bit element.
          (as_.*(arithmetic ? rasr[size] : rlsr[size]))(A::vr1, A::vr1, 1);
        } else {
          if (arithmetic) {
            constant(A::vr1, n.immediate - 1);
            (as_.*umin[size])(A::vr1, A::vr2, A::vr1);
            (as_.*va[size])(A::vr1, data, A::vr1);
          } else
            (as_.*vr[size])(A::vr1, data, A::vr2);
          // lhs is consumed; vr0 is now available even for a spilled source.
          constant(A::vr0, 1);
          (as_.*sub[size])(A::vr2, A::vr2, A::vr0);
        }
        constant(A::vr0, arithmetic ? 128 : n.immediate - (rounding ? 0 : 1));
        (as_.*ltu[size])(A::vr0, A::vr2, A::vr0);
        as_.VandV(A::vr1, A::vr1, A::vr0);
        as_.VorV(dst, dst, A::vr1);
        break;
      }
      case O::kShadd:
      case O::kSrhadd:
        (as_.*asr[size])(A::vr2, lhs, 1);
        (as_.*asr[size])(A::vr3, rhs, 1);
        (as_.*add[size])(dst, A::vr2, A::vr3);
        if (op == O::kShadd)
          as_.VandV(A::vr2, lhs, rhs);
        else
          as_.VorV(A::vr2, lhs, rhs);
        (as_.*shl[size])(A::vr2, A::vr2, n.immediate - 1);
        (as_.*lsr[size])(A::vr2, A::vr2, n.immediate - 1);
        (as_.*add[size])(dst, dst, A::vr2);
        break;
      case O::kUhadd:
      case O::kUrhadd: {
        constexpr Binary ua[]{&A::VavgBu, &A::VavgHu, &A::VavgWu};
        constexpr Binary ur[]{&A::VavgrBu, &A::VavgrHu, &A::VavgrWu};
        (as_.*(op == O::kUhadd ? ua[size] : ur[size]))(dst, lhs, rhs);
        break;
      }
      case O::kShsub:
      case O::kUhsub:
        (as_.*(op == O::kShsub ? asr[size] : lsr[size]))(A::vr2, lhs, 1);
        (as_.*(op == O::kShsub ? asr[size] : lsr[size]))(A::vr3, rhs, 1);
        (as_.*sub[size])(dst, A::vr2, A::vr3);
        as_.VnorV(A::vr2, lhs, lhs);
        as_.VandV(A::vr2, A::vr2, rhs);
        (as_.*shl[size])(A::vr2, A::vr2, n.immediate - 1);
        (as_.*lsr[size])(A::vr2, A::vr2, n.immediate - 1);
        (as_.*sub[size])(dst, dst, A::vr2);
        break;
      case O::kSabd:
      case O::kUabd:
      case O::kSaba:
      case O::kUaba: {
        constexpr Binary sa[]{&A::VabsdB, &A::VabsdH, &A::VabsdW};
        constexpr Binary ua[]{&A::VabsdBu, &A::VabsdHu, &A::VabsdWu};
        (as_.*(op == O::kSabd || op == O::kSaba ? sa[size] : ua[size]))(dst, lhs, rhs);
        if (VectorAccumulate(op)) (as_.*add[size])(dst, old, dst);
        break;
      }
      case O::kAddp:
      case O::kSmaxp:
      case O::kSminp:
      case O::kUmaxp:
      case O::kUminp: {
        constexpr Binary even[]{&A::VpickevB, &A::VpickevH, &A::VpickevW, &A::VpickevD};
        constexpr Binary odd[]{&A::VpickodB, &A::VpickodH, &A::VpickodW, &A::VpickodD};
        (as_.*even[size])(A::vr2, rhs, lhs);
        (as_.*odd[size])(A::vr3, rhs, lhs);
        (as_.*(op == O::kAddp    ? add[size]
               : op == O::kSmaxp ? smax[size]
               : op == O::kSminp ? smin[size]
               : op == O::kUmaxp ? umax[size]
                                 : umin[size]))(dst, A::vr2, A::vr3);
        if (n.width == 64) as_.VpickevW(dst, dst, dst);
        break;
      }
      case O::kAddv:
      case O::kSmaxv:
      case O::kSminv:
      case O::kUmaxv:
      case O::kUminv: {
        as_.VorV(dst, lhs, lhs);
        const auto reduce = op == O::kAddv    ? add[size]
                            : op == O::kSmaxv ? smax[size]
                            : op == O::kSminv ? smin[size]
                            : op == O::kUmaxv ? umax[size]
                                              : umin[size];
        for (unsigned bytes = n.width / 16; bytes >= n.immediate / 8; bytes /= 2) {
          as_.VbsrlV(A::vr2, dst, bytes);
          (as_.*reduce)(dst, dst, A::vr2);
        }
        break;
      }
      case O::kSqadd:
      case O::kUqadd:
      case O::kSqsub:
      case O::kUqsub: {
        constexpr Binary sadd[]{&A::VsaddB, &A::VsaddH, &A::VsaddW, &A::VsaddD};
        constexpr Binary uadd[]{&A::VsaddBu, &A::VsaddHu, &A::VsaddWu, &A::VsaddDu};
        constexpr Binary ssub[]{&A::VssubB, &A::VssubH, &A::VssubW, &A::VssubD};
        constexpr Binary usub[]{&A::VssubBu, &A::VssubHu, &A::VssubWu, &A::VssubDu};
        const bool plus = op == O::kSqadd || op == O::kUqadd;
        const auto sat = op == O::kSqadd   ? sadd[size]
                         : op == O::kUqadd ? uadd[size]
                         : op == O::kSqsub ? ssub[size]
                                           : usub[size];
        (as_.*sat)(dst, lhs, rhs);
        (as_.*(plus ? add[size] : sub[size]))(A::vr2, lhs, rhs);
        (as_.*eq[size])(A::vr2, A::vr2, dst);
        as_.VnorV(A::vr2, A::vr2, A::vr2);
        break;
      }
      case O::kSdot:
      case O::kUdot: {
        as_.VorV(dst, old, old);
        V first = lhs, second = rhs;
        // Keep one home/spilled source in the now-free accumulator scratch.
        // Only if both sources spill must one be reloaded for each byte.
        if (lhs == A::vr0) {
          as_.VorV(A::vr2, lhs, lhs);
          first = A::vr2;
        } else if (rhs == A::vr1) {
          as_.VorV(A::vr2, rhs, rhs);
          second = A::vr2;
        }
        for (unsigned byte = 0; byte < 4; ++byte) {
          V source = second == A::vr1 ? VectorInput(n.inputs[1], A::vr1) : second;
          as_.VslliW(A::vr0, first, 24 - 8 * byte);
          as_.VslliW(A::vr1, source, 24 - 8 * byte);
          if (op == O::kUdot) {
            as_.VsrliW(A::vr0, A::vr0, 24);
            as_.VsrliW(A::vr1, A::vr1, 24);
          } else {
            as_.VsraiW(A::vr0, A::vr0, 24);
            as_.VsraiW(A::vr1, A::vr1, 24);
          }
          // Word accumulation: signed byte products can overflow a halfword sum.
          as_.VmaddW(dst, A::vr0, A::vr1);
        }
        break;
      }
      case O::kTable:
        as_.VshufB(dst, rhs, lhs, old);
        constant(A::vr0, n.shift);
        as_.VsltBu(A::vr2, old, A::vr0);
        as_.VandV(dst, dst, A::vr2);
        break;
      case O::kSqdmulh:
      case O::kSqrdmulh: {
        // Full product high/low halves avoid widening every lane. Rounded
        // unsigned low-half shift retains the carry into the doubled high half.
        (as_.*mul[size])(A::vr2, lhs, rhs);
        (as_.*(size == 1 ? &A::VmuhH : &A::VmuhW))(dst, lhs, rhs);
        (as_.*shl[size])(dst, dst, 1);
        (as_.*(op == O::kSqrdmulh ? rlsr[size] : lsr[size]))(A::vr2, A::vr2, n.immediate - 1);
        (as_.*add[size])(dst, dst, A::vr2);
        // Only min * min saturates; it wraps to min and needs one decrement.
        constant(A::vr2, uint64_t{1} << (n.immediate - 1));
        (as_.*eq[size])(A::vr0, lhs, A::vr2);
        (as_.*eq[size])(A::vr1, rhs, A::vr2);
        as_.VandV(A::vr2, A::vr0, A::vr1);
        (as_.*add[size])(dst, dst, A::vr2);
        break;
      }
      case O::kSqneg: {
        constexpr Binary sat[]{&A::VssubB, &A::VssubH, &A::VssubW, &A::VssubD};
        as_.VxorV(A::vr1, A::vr1, A::vr1);
        (as_.*sat[size])(dst, A::vr1, lhs);
        (as_.*sub[size])(A::vr2, A::vr1, lhs);
        (as_.*eq[size])(A::vr2, A::vr2, dst);
        as_.VnorV(A::vr2, A::vr2, A::vr2);
        break;
      }
      case O::kSqabs:
        (as_.*asr[size])(A::vr2, lhs, n.immediate - 1);
        as_.VxorV(dst, lhs, A::vr2);
        (as_.*sub[size])(dst, dst, A::vr2);
        constant(A::vr2, uint64_t{1} << (n.immediate - 1));
        (as_.*eq[size])(A::vr2, dst, A::vr2);
        (as_.*add[size])(dst, dst, A::vr2);
        break;
      case O::kSuqadd:
        constant(A::vr1, (uint64_t{1} << (n.immediate - 1)) - 1);
        (as_.*sub[size])(A::vr3, A::vr1, old);
        (as_.*ltu[size])(A::vr1, A::vr3, lhs);
        (as_.*add[size])(dst, old, lhs);
        constant(A::vr0, (uint64_t{1} << (n.immediate - 1)) - 1);
        as_.VbitselV(dst, dst, A::vr0, A::vr1);
        as_.VorV(A::vr2, A::vr1, A::vr1);
        break;
      case O::kUsqadd:
        (as_.*asr[size])(A::vr1, lhs, n.immediate - 1);
        (as_.*add[size])(dst, old, lhs);
        (as_.*ltu[size])(A::vr0, dst, old);
        (as_.*ltu[size])(A::vr2, old, dst);
        as_.VbitselV(A::vr2, A::vr0, A::vr2, A::vr1);
        as_.VnorV(A::vr0, A::vr1, A::vr1);
        as_.VbitselV(dst, dst, A::vr0, A::vr2);
        break;
      case O::kAdd:
        (as_.*add[size])(dst, lhs, rhs);
        break;
      case O::kSub:
        (as_.*sub[size])(dst, lhs, rhs);
        break;
      case O::kMul:
        (as_.*mul[size])(dst, lhs, rhs);
        break;
      case O::kEq:
        (as_.*eq[size])(dst, lhs, rhs);
        break;
      case O::kGt:
        (as_.*lt[size])(dst, rhs, lhs);
        break;
      case O::kGe:
        (as_.*le[size])(dst, rhs, lhs);
        break;
      case O::kHi:
        (as_.*ltu[size])(dst, rhs, lhs);
        break;
      case O::kHs:
        (as_.*leu[size])(dst, rhs, lhs);
        break;
      case O::kSmax:
        (as_.*smax[size])(dst, lhs, rhs);
        break;
      case O::kSmin:
        (as_.*smin[size])(dst, lhs, rhs);
        break;
      case O::kUmax:
        (as_.*umax[size])(dst, lhs, rhs);
        break;
      case O::kUmin:
        (as_.*umin[size])(dst, lhs, rhs);
        break;
      case O::kMla:
      case O::kMls:
        (as_.*mul[size])(A::vr3, lhs, rhs);
        (as_.*(op == O::kMla ? add[size] : sub[size]))(dst, old, A::vr3);
        break;
      case O::kAnd:
        as_.VandV(dst, lhs, rhs);
        break;
      case O::kOr:
        as_.VorV(dst, lhs, rhs);
        break;
      case O::kXor:
        as_.VxorV(dst, lhs, rhs);
        break;
      case O::kBic:
      case O::kOrn:
        as_.VnorV(A::vr3, rhs, rhs);
        if (op == O::kBic)
          as_.VandV(dst, lhs, A::vr3);
        else
          as_.VorV(dst, lhs, A::vr3);
        break;
      case O::kBsl:
        as_.VbitselV(dst, rhs, lhs, old);
        break;
      case O::kBit:
        as_.VbitselV(dst, old, lhs, rhs);
        break;
      case O::kBif:
        as_.VbitselV(dst, lhs, old, rhs);
        break;
      case O::kNot:
        as_.VnorV(dst, lhs, lhs);
        break;
      case O::kNeg:
        as_.VxorV(A::vr2, A::vr2, A::vr2);
        (as_.*sub[size])(dst, A::vr2, lhs);
        break;
      case O::kAbs:
        (as_.*asr[size])(A::vr2, lhs, n.immediate - 1);
        as_.VxorV(dst, lhs, A::vr2);
        (as_.*sub[size])(dst, dst, A::vr2);
        break;
      case O::kTest:
        as_.VxorV(A::vr2, A::vr2, A::vr2);
        as_.VandV(dst, lhs, rhs);
        (as_.*eq[size])(dst, dst, A::vr2);
        as_.VnorV(dst, dst, dst);
        break;
      case O::kEqz:
      case O::kGtz:
      case O::kGez:
      case O::kLtz:
      case O::kLez:
        as_.VxorV(A::vr2, A::vr2, A::vr2);
        if (op == O::kEqz) (as_.*eq[size])(dst, lhs, A::vr2);
        if (op == O::kGtz) (as_.*lt[size])(dst, A::vr2, lhs);
        if (op == O::kGez) (as_.*le[size])(dst, A::vr2, lhs);
        if (op == O::kLtz) (as_.*lt[size])(dst, lhs, A::vr2);
        if (op == O::kLez) (as_.*le[size])(dst, lhs, A::vr2);
        break;
      case O::kCnt:
        as_.VpcntB(dst, lhs);
        break;
      case O::kClz:
        (as_.*clz[size])(dst, lhs);
        break;
      case O::kCls:
        (as_.*asr[size])(A::vr2, lhs, n.immediate - 1);
        as_.VxorV(dst, lhs, A::vr2);
        (as_.*clz[size])(dst, dst);
        constant(A::vr2, 1);
        (as_.*sub[size])(dst, dst, A::vr2);
        break;
      case O::kRbit:
        as_.VbsrlV(A::vr3, lhs, 8);
        as_.Movfr2grD(A::t1, A::vr3);
        as_.Movfr2grD(A::t0, lhs);
        as_.Bitrev8B(A::t0, A::t0);
        as_.Bitrev8B(A::t1, A::t1);
        as_.VxorV(dst, dst, dst);
        as_.Vinsgr2vrD(dst, A::t0, 0);
        as_.Vinsgr2vrD(dst, A::t1, 1);
        break;
      case O::kShl:
        (as_.*shl[size])(dst, lhs, n.shift);
        break;
      case O::kLsr:
      case O::kLsra:
      case O::kAsr:
      case O::kAsra:
      case O::kRlsr:
      case O::kRlsra:
      case O::kRasr:
      case O::kRasra: {
        const bool arithmetic =
            op == O::kAsr || op == O::kAsra || op == O::kRasr || op == O::kRasra;
        const bool rounding =
            op == O::kRlsr || op == O::kRlsra || op == O::kRasr || op == O::kRasra;
        if (n.shift == n.immediate) {
          if (arithmetic && !rounding)
            (as_.*asr[size])(dst, lhs, n.immediate - 1);
          else if (!arithmetic && rounding)
            (as_.*lsr[size])(dst, lhs, n.immediate - 1);
          else
            as_.VxorV(dst, dst, dst);
        } else
          (as_.*(arithmetic ? (rounding ? rasr[size] : asr[size])
                            : (rounding ? rlsr[size] : lsr[size])))(dst, lhs, n.shift);
        if (VectorAccumulate(op)) (as_.*add[size])(dst, old, dst);
        break;
      }
      case O::kSli:
      case O::kSri: {
        const uint64_t mask = n.immediate == 64 ? UINT64_MAX : (uint64_t{1} << n.immediate) - 1;
        if (op == O::kSli) {
          constant(A::vr3, (uint64_t{1} << n.shift) - 1);
          as_.VandV(A::vr3, old, A::vr3);
          // old may occupy vr2; only after masking is it safe to reuse that scratch.
          (as_.*shl[size])(A::vr2, lhs, n.shift);
          as_.VorV(dst, A::vr3, A::vr2);
        } else if (n.shift == n.immediate)
          as_.VorV(dst, old, old);
        else {
          constant(A::vr3, mask << (n.immediate - n.shift));
          as_.VandV(A::vr3, old, A::vr3);
          (as_.*lsr[size])(A::vr2, lhs, n.shift);
          as_.VorV(dst, A::vr3, A::vr2);
        }
        break;
      }
      case O::kZip1:
      case O::kZip2:
      case O::kUzp1:
      case O::kUzp2:
      case O::kTrn1:
      case O::kTrn2:
      case O::kExt:
      case O::kReverse: {
        const unsigned bytes = n.immediate / 8, lanes = n.width / n.immediate;
        uint64_t masks[2]{};
        for (unsigned i = 0; i < n.width / 8; ++i) {
          const unsigned lane = i / bytes;
          unsigned source = 0, index = 0;
          if (op == O::kZip1 || op == O::kZip2) {
            source = lane & 1;
            index = lane / 2 + (op == O::kZip2 ? lanes / 2 : 0);
          } else if (op == O::kUzp1 || op == O::kUzp2) {
            source = lane / (lanes / 2);
            index = (lane % (lanes / 2)) * 2 + (op == O::kUzp2);
          } else if (op == O::kTrn1 || op == O::kTrn2) {
            source = lane & 1;
            index = (lane / 2) * 2 + (op == O::kTrn2);
          } else if (op == O::kExt) {
            source = (i + n.shift) / (n.width / 8);
            index = (i + n.shift) % (n.width / 8);
          } else {
            const unsigned group = n.shift / bytes;
            index = (lane / group) * group + group - 1 - lane % group;
          }
          const unsigned selector = source * 16 + index * bytes + i % bytes;
          masks[i / 8] |= uint64_t{selector} << ((i % 8) * 8);
        }
        as_.LiOptimized(A::t0, masks[0]);
        as_.LiOptimized(A::t1, masks[1]);
        as_.VxorV(A::vr3, A::vr3, A::vr3);
        as_.Vinsgr2vrD(A::vr3, A::t0, 0);
        as_.Vinsgr2vrD(A::vr3, A::t1, 1);
        as_.VshufB(dst, rhs, lhs, A::vr3);
        break;
      }
      case O::kRshrn:
      case O::kRshrn2:
      case O::kSabal:
      case O::kSabal2:
      case O::kSabdl:
      case O::kSabdl2:
      case O::kSaddl:
      case O::kSaddl2:
      case O::kSaddw:
      case O::kSaddw2:
      case O::kShrn:
      case O::kShrn2:
      case O::kSmlal:
      case O::kSmlal2:
      case O::kSmlsl:
      case O::kSmlsl2:
      case O::kSmull:
      case O::kSmull2:
      case O::kSshll:
      case O::kSshll2:
      case O::kSsubl:
      case O::kSsubl2:
      case O::kSsubw:
      case O::kSsubw2:
      case O::kUabal:
      case O::kUabal2:
      case O::kUabdl:
      case O::kUabdl2:
      case O::kUaddl:
      case O::kUaddl2:
      case O::kUaddw:
      case O::kUaddw2:
      case O::kUmlal:
      case O::kUmlal2:
      case O::kUmlsl:
      case O::kUmlsl2:
      case O::kUmull:
      case O::kUmull2:
      case O::kUshll:
      case O::kUshll2:
      case O::kUsubl:
      case O::kUsubl2:
      case O::kUsubw:
      case O::kUsubw2:
      case O::kXtn:
      case O::kXtn2:
      case O::kSqrshrn:
      case O::kSqrshrn2:
      case O::kSqrshrun:
      case O::kSqrshrun2:
      case O::kSqshrn:
      case O::kSqshrn2:
      case O::kSqshrun:
      case O::kSqshrun2:
      case O::kSqxtn:
      case O::kSqxtn2:
      case O::kSqxtun:
      case O::kSqxtun2:
      case O::kUqrshrn:
      case O::kUqrshrn2:
      case O::kUqshrn:
      case O::kUqshrn2:
      case O::kUqxtn:
      case O::kUqxtn2:
      case O::kAddhn:
      case O::kAddhn2:
      case O::kRaddhn:
      case O::kRaddhn2:
      case O::kRsubhn:
      case O::kRsubhn2:
      case O::kSadalp:
      case O::kSaddlp:
      case O::kSaddlv:
      case O::kSubhn:
      case O::kSubhn2:
      case O::kUadalp:
      case O::kUaddlp:
      case O::kUaddlv:
      case O::kPmul:
      case O::kPmull:
      case O::kPmull2:
      case O::kAesSubShift:
      case O::kAesInvSubShift:
      case O::kAesMix:
      case O::kAesInvMix:
      case O::kNone:
      case O::kCount:
        UNREACHABLE();
    }
    if (VectorSaturates(op) && !VectorSaturatingVariableShift(op)) VectorQc(n, A::vr2, n.width);
    const unsigned output_width = VectorReduction(op) ? n.immediate : n.width;
    if (output_width < 64) {
      as_.Movfr2grD(A::t0, dst);
      as_.BstrpickD(A::t0, A::t0, output_width - 1, 0);
      as_.VxorV(dst, dst, dst);
      as_.Vinsgr2vrD(dst, A::t0, 0);
    } else if (output_width == 64)
      as_.Vinsgr2vrD(dst, A::zero, 1);
    if (output && output->kind == LocationKind::kSpill) WriteVector(*output, dst);
  }
  ValueId known_fpcr_ = kInvalid;
  // The region owns host FCSR: saved/set at entry, Flags folded and restored
  // at every exit. See NeedsHardwareFpEnvironment.
  bool hardware_fp_ = false;
  // enable_chained_fp_mode: no host FCSR save/set at entry or restore at
  // exits. MSR FPCR still sets the new mode, which then stays as the guest
  // mode of the updated FPCR home. Lazy Flag folding is unchanged.
  bool chained_fp_mode_ = false;
  // enable_eager_fp_environment: FCSR always matches the current FPCR value
  // inside the region, so blocks skip the per-block FPCR comparison.
  bool eager_fp_environment_ = false;
  bool lazy_fpsr_ = false;
  // Lazy FPSR is on for the process, so some regions fold host Flags.
  bool lazy_fpsr_enabled_ = false;
  // DeferredFpsrFlags() (for every region, lazy or not): host Flags hold guest
  // exceptions not yet in the FPSR home, possibly also bits already there.
  // Lazy exits do not fold them; nothing in generated code may lose them
  // except where guest FPSR is replaced. See SettleHostFpFlags.
  bool deferred_fpsr_ = false;
  bool settle_at_entry_ = false;
  // NativeFz(): under FZ alone, covered FP operations run natively behind
  // input guards (see FzGuardInputs) and host Flags stay guest exceptions.
  bool native_fz_ = false;
  // Set while re-emitting a native lowering for FZ: no special-FPCR branch.
  bool fz_mode_ = false;
  // enable_fpcr_flag: kFpcrFlag holds the native-FP check for the current
  // FPCR. Written only by the FP prologue and MSR FPCR; the unified backend
  // never allocates $s6 and every call it makes preserves it (LP64D
  // callee-saved; the generated-code trampolines and host-call recovery
  // setjmp save and restore $s0-$s8). Each region entry recomputes it, so
  // Lite regions' use of $s0-$s6 as guest caches cannot leak in.
  static constexpr R kFpcrFlag = A::s6;
  bool fpcr_flag_ = false;
  void SetFpcrFlag(R fpcr) {
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    // FPCR bits 24/25 (FZ/DN) rotate to 0/1, bits 0..2 (FIZ/AH/NEP) to 8..10.
    as_.RotriW(kFpcrFlag, fpcr, 24);
    as_.Andi(kFpcrFlag, kFpcrFlag, 0x703);
  }
  // Branches away unless FPCR.{FZ,DN,FIZ,AH,NEP} are all clear: to the node's
  // cold special-FPCR fallback when one is being emitted, else to `slow`. AH
  // also changes FABS/FNEG of NaNs, so bitwise forms use the same check.
  void BranchIfSpecialFpcr(const Node& n, A::Label* slow) {
    if (fz_mode_) return;  // FZ alone: EmitSpecialFallback guarded the inputs.
    A::Label* target = special_fpcr_target_ ? special_fpcr_target_ : slow;
    if (fpcr_flag_) {
      as_.Bnez(kFpcrFlag, *target);
      return;
    }
    const R control = Input(n.fpcr_in, A::t1);
    as_.RotriW(A::t0, control, 24);
    as_.Andi(A::t0, A::t0, 0x703);
    as_.Bnez(A::t0, *target);
  }
  // enable_fp_special_fallback state. FIZ/AH/NEP change results for ordinary
  // values (and NEP the upper lanes of scalar results), which the guarded
  // lowering does not model; only FZ and DN, which act on subnormals and
  // NaNs alone, may use it. Those operands and results already leave the
  // guarded lowering for the exact leaf.
  bool special_fallback_ = false;
  A::Label* special_fpcr_target_ = nullptr;
  // enable_fz_guard_sharing: how the FZ guard of one input is emitted.
  //   skip    the value is never subnormal under FZ (FzNormalValues)
  //   record  guard it alone and store "failed" in bit `bit` of kFpcrFlag
  //   bit     (without record) an earlier guard in this block stored it there
  struct FzInputPlan {
    uint8_t bit = 0;
    bool record = false, skip = false;
  };
  struct FpSpecialSite {
    const Node* node;
    A::Label* special;
    A::Label* slow;
    A::Label* resume;
    std::array<FzInputPlan, 3> fz{};
  };
  bool fz_share_ = false;
  std::vector<bool> fz_normal_;
  // Guards stored in this block: bits kFzFirstBit.. of kFpcrFlag, above the
  // FPCR bits that SetFpcrFlag keeps (0x703), which it clears at each region
  // entry. Only cold FZ paths write them, so outside FZ kFpcrFlag is unchanged.
  static constexpr unsigned kFzFirstBit = 16, kFzLastBit = 63;
  struct FzStored {
    ValueId value;
    unsigned kind;
    unsigned bytes;
    unsigned bit;
  };
  std::vector<FzStored> fz_stored_;
  unsigned fz_next_bit_ = kFzFirstBit;
  // FP-node input uses of each value still ahead in the current block: a
  // guard is stored only for a value that is used again.
  std::map<ValueId, unsigned> fz_uses_;
  std::vector<FpSpecialSite> fp_special_sites_;
  // Guarded pre-native lowerings; each sends special values to `slow`.
  bool GuardedFloat(const Node& n, A::Label& done, A::Label* slow) {
    return ScalarToIntFast(n, done, slow) || ScalarMinMaxFast(n, slow) ||
           VectorFloatFast(n, slow) || ScalarFloatFast(n, slow);
  }
  void EmitSpecialFallback(const FpSpecialSite& site) {
    const Node& n = *site.node;
    as_.Bind(site.special);
    // lazy_fp_upper: the lowerings below may read whole input registers; a
    // cleared upper part is valid for the hot path that resumes, too.
    for (ValueId v : n.inputs)
      if (unsigned bits = DirtyBits(v)) ClearUpper(VectorPhysical(plan_.locations[v]->index), bits);
    // t0 = the rotated special-FPCR bits under `mask`.
    auto special_bits = [&](uint32_t mask) {
      if (fpcr_flag_) {
        as_.Andi(A::t0, kFpcrFlag, mask);
      } else {
        const R control = Input(n.fpcr_in, A::t1);
        as_.RotriW(A::t0, control, 24);
        as_.Andi(A::t0, A::t0, mask);
      }
    };
    // Cold code: assume nothing about the FP environment or cached operand
    // classes established along the hot path.
    known_fpcr_ = kInvalid;
    cached_fp_pair_ = {kInvalid, kInvalid, 0};
    if (native_fz_) {
      // FZ alone: the hot path's own native lowering behind FZ guards, or
      // the exact leaf. Unlike the guarded lowering, neither leaves host
      // Flags that are not guest exceptions, which are therefore folded.
      auto* other = as_.MakeLabel();
      special_bits(FpFlagsDropMask(true));
      as_.Bnez(A::t0, *other);
      if (FzGuardInputs(n, site.slow, fz_share_ ? &site.fz : nullptr)) {
        fz_mode_ = true;
        const bool native = NativeCompare(n, site.slow) || NativeConvert(n, site.slow) ||
                            NativePairwise(n, site.slow) || NativeFloat(n, site.slow);
        fz_mode_ = false;
        CHECK(native);
        FzFlushResult(n);
        as_.B(*site.resume);
      } else {
        as_.B(*site.slow);
      }
      as_.Bind(other);
      known_fpcr_ = kInvalid;
      cached_fp_pair_ = {kInvalid, kInvalid, 0};
    }
    special_bits(0x700);
    as_.Bnez(A::t0, *site.slow);
    if (!GuardedFloat(n, *site.resume, site.slow)) as_.B(*site.slow);
    as_.B(*site.resume);
  }
  // enable_native_fz. Under FPCR.FZ (AH=0) ARM flushes subnormal inputs to
  // zero (IDC) and results that are tiny before rounding to a signed zero
  // (UFC, no IXC); LoongArch has no such mode. Native code is exact anyway
  // when no input is subnormal and no result can be tiny, which the guards
  // below establish before anything executes: inputs of a product or
  // quotient (single 2^-51..2^51, double 2^-485..2^485) keep it at least
  // 2^-102 (2^-970), and keep every fused product a multiple of the smallest
  // subnormal, so a tiny sum or fused result is exact: FzFlushResult flushes
  // it in place. A failing guard takes the exact path with host FCSR intact.
  // |x| - 1 of each lane of `value` into `dst`: zero wraps to all ones, so
  // one unsigned compare against `bound - 1` finds 0 < |x| < bound.
  void FzMagnitudeMinusOne(V dst, ValueId value, unsigned width) {
    const auto& loc = *plan_.locations[value];
    V x = A::vr0;
    if (loc.kind == LocationKind::kVector)
      x = VectorPhysical(loc.index);
    else
      ReadVector(loc, A::vr0);
    width == 32 ? as_.VbitclriW(dst, x, 31) : as_.VbitclriD(dst, x, 63);
    width == 32 ? as_.VsubiWu(dst, dst, 1) : as_.VsubiDu(dst, dst, 1);
  }
  void FzSplat(V dst, uint64_t bits, unsigned width) {
    as_.LiOptimized(A::t0, bits);
    width == 32 ? as_.Vreplgr2vrW(dst, A::t0) : as_.Vreplgr2vrD(dst, A::t0);
  }
  // Guard kinds; each maps |x| - 1 shifted right to a 5-bit immediate test,
  // conservatively (a value near a bound may take the exact path):
  //   kNormal  not subnormal                         (exponent field != 0)
  //   kFactor  at least 2^-46 (single), 2^-478 (double), or zero
  //   kNarrow  at least 2^-94 as a double, or zero    (narrowing stays normal)
  //   kDivisor kNormal, and below 2^49 (single), 2^449 (double), not zero
  enum class FzGuard { kNormal, kFactor, kNarrow, kDivisor };
  // `values` share `kind`; ORs their failing lanes into vr3 (`first` sets it).
  void FzGuardGroup(const std::vector<ValueId>& values, unsigned width, FzGuard kind, bool first) {
    const bool single = width == 32;
    for (unsigned i = 0; i < values.size(); ++i) {
      FzMagnitudeMinusOne(i ? A::vr4 : A::vr1, values[i], width);
      if (i) single ? as_.VminWu(A::vr1, A::vr1, A::vr4) : as_.VminDu(A::vr1, A::vr1, A::vr4);
    }
    const V bad = first ? A::vr3 : A::vr2;
    if (kind == FzGuard::kNormal || kind == FzGuard::kDivisor) {
      single ? as_.VsrliW(bad, A::vr1, 23) : as_.VsrliD(bad, A::vr1, 52);
      single ? as_.VseqiW(bad, bad, 0) : as_.VseqiD(bad, bad, 0);
    } else {
      const unsigned shift = single ? 26 : 57;
      const unsigned bound = kind == FzGuard::kNarrow ? 29 : single ? 10 : 17;
      single ? as_.VsrliW(bad, A::vr1, shift) : as_.VsrliD(bad, A::vr1, shift);
      single ? as_.VsltiWu(bad, bad, bound) : as_.VsltiDu(bad, bad, bound);
    }
    if (kind == FzGuard::kDivisor) {
      // Passing lanes satisfy (|x| - 1) >> s <= b; zero wraps and fails.
      single ? as_.VsrliW(A::vr4, A::vr1, 26) : as_.VsrliD(A::vr4, A::vr1, 58);
      single ? as_.VsleiWu(A::vr4, A::vr4, 21) : as_.VsleiDu(A::vr4, A::vr4, 22);
      as_.VnorV(A::vr4, A::vr4, A::vr4);
      as_.VorV(bad, bad, A::vr4);
    }
    if (!first) as_.VorV(A::vr3, A::vr3, A::vr2);
  }
  void BranchIfAnyLane(V lanes, unsigned bytes, A::Label& target, bool zero = false) {
    if (bytes >= 16) {
      as_.VsetnezV(0, lanes);
      as_.Movcf2gr(A::t0, 0);
    } else if (bytes == 8) {
      as_.Movfr2grD(A::t0, lanes);
    } else {
      as_.Movfr2grS(A::t0, lanes);
    }
    zero ? as_.Beqz(A::t0, target) : as_.Bnez(A::t0, target);
  }
  unsigned FzActiveBytes(const Node& n) {
    const auto& f = n.fp;
    if (f.pair || f.reduction) return 16;
    return std::min(16u, unsigned(f.lanes) * n.width / 8);
  }
  struct FzGuardSpec {
    unsigned input;
    FzGuard kind;
    unsigned bytes;
  };
  // The input guards of a covered operation; false if it is not covered.
  bool FzGuardSpecs(const Node& n, std::vector<FzGuardSpec>* specs) {
    const auto& f = n.fp;
    if (n.width != 32 && n.width != 64) return false;
    const unsigned active = FzActiveBytes(n);
    auto guard = [&](unsigned i, FzGuard kind) {
      if (n.inputs[i] == kInvalid) return;
      // An indexed operand is a whole register; one of its lanes is used.
      specs->push_back({i, kind, i == 1 && f.indexed ? 16u : active});
    };
    switch (f.operation) {
      case FpOperation::kAbs:
      case FpOperation::kNeg:
      case FpOperation::kFromInt:
        return true;
      case FpOperation::kAdd:
      case FpOperation::kSub:
      case FpOperation::kMax:
      case FpOperation::kMin:
      case FpOperation::kMaxNum:
      case FpOperation::kMinNum:
      case FpOperation::kSqrt:
      case FpOperation::kToInt:
      case FpOperation::kCompareFlags:
        guard(0, FzGuard::kNormal);
        guard(1, FzGuard::kNormal);
        return true;
      case FpOperation::kMul:
        guard(0, FzGuard::kFactor);
        guard(1, FzGuard::kFactor);
        return true;
      case FpOperation::kFma:
      case FpOperation::kFms:
        guard(0, FzGuard::kFactor);
        guard(1, FzGuard::kFactor);
        guard(2, FzGuard::kNormal);
        return true;
      case FpOperation::kDiv:
        guard(0, FzGuard::kFactor);
        guard(1, FzGuard::kDivisor);
        return true;
      case FpOperation::kConvert:
        // Vector FCVTL/FCVTN (enable_native_fp_vconvert) have no FZ lowering.
        if (f.lanes != 1) return false;
        if (n.width == 64 && f.output_width == 32) {
          guard(0, FzGuard::kNarrow);
          return true;
        }
        if (n.width == 32 && f.output_width == 64) {
          guard(0, FzGuard::kNormal);
          return true;
        }
        return false;
      default:
        return false;
    }
  }
  // enable_fz_guard_sharing, called in emission order for every special-FPCR
  // site of the current block. Every such site starts with its special-FPCR
  // branch (BranchIfSpecialFpcr comes first in each native lowering), so
  // under FZ its cold guards run each time the block passes the node, before
  // any later node of the block: a stored outcome always belongs to the
  // current execution of the block. A passing guard of a kind also covers the
  // weaker kNormal, and fewer bytes of the same value.
  void PlanFzGuards(const Node& n, std::array<FzInputPlan, 3>* plans) {
    for (ValueId v : n.inputs)
      if (v != kInvalid && fz_uses_[v]) --fz_uses_[v];
    std::vector<FzGuardSpec> specs;
    if (!FzGuardSpecs(n, &specs)) return;
    for (const auto& s : specs) {
      const ValueId v = n.inputs[s.input];
      auto& plan = (*plans)[s.input];
      if (s.kind == FzGuard::kNormal && v < fz_normal_.size() && fz_normal_[v]) {
        plan.skip = true;
        continue;
      }
      auto covers = [&](const FzStored& stored) {
        return stored.value == v && stored.bytes >= s.bytes &&
               (stored.kind == unsigned(s.kind) ||
                (s.kind == FzGuard::kNormal && stored.kind == unsigned(FzGuard::kFactor)));
      };
      auto it = std::find_if(fz_stored_.begin(), fz_stored_.end(), covers);
      if (it != fz_stored_.end()) {
        plan.bit = it->bit;
        continue;
      }
      // Store only for a value used again later in the block; a value used
      // once is cheaper in the grouped guard. A second use by this same node
      // (FMUL v, v) finds the entry above and tests the bit after recording.
      if (!fz_uses_[v] || fz_next_bit_ > kFzLastBit) continue;  // Plain guard.
      plan.bit = fz_next_bit_++;
      plan.record = true;
      fz_stored_.push_back({v, unsigned(s.kind), s.bytes, plan.bit});
    }
  }
  // Guards the inputs of a covered operation; false if it is not covered.
  // With `plans` (enable_fz_guard_sharing) recorded guards run first and all
  // store their outcome before any branch, so a failing input never leaves a
  // later stored guard of this node unwritten; then stored bits are tested,
  // then the remaining inputs are guarded as before.
  bool FzGuardInputs(const Node& n,
                     A::Label* slow,
                     const std::array<FzInputPlan, 3>* plans = nullptr) {
    std::vector<FzGuardSpec> specs;
    if (!FzGuardSpecs(n, &specs)) return false;
    struct Group {
      FzGuard kind;
      unsigned bytes;
      std::vector<ValueId> values;
    };
    std::vector<Group> groups;
    unsigned record_low = 64, record_high = 0;
    std::vector<unsigned> tested;
    for (const auto& s : specs) {
      const ValueId v = n.inputs[s.input];
      const FzInputPlan* plan = plans ? &(*plans)[s.input] : nullptr;
      if (plan && plan->skip) continue;
      if (plan && plan->record) {
        FzGuardGroup({v}, n.width, s.kind, true);
        if (s.bytes >= 16) {
          as_.VsetnezV(0, A::vr3);
          as_.Movcf2gr(A::t0, 0);
        } else {
          s.bytes == 8 ? as_.Movfr2grD(A::t0, A::vr3) : as_.Movfr2grS(A::t0, A::vr3);
          as_.Sltu(A::t0, A::zero, A::t0);
        }
        as_.BstrinsD(kFpcrFlag, A::t0, plan->bit, plan->bit);
        record_low = std::min(record_low, unsigned(plan->bit));
        record_high = std::max(record_high, unsigned(plan->bit));
        continue;
      }
      if (plan && plan->bit) {
        tested.push_back(plan->bit);
        continue;
      }
      bool merged = false;
      for (auto& g : groups)
        if (g.kind == s.kind && g.bytes == s.bytes) {
          if (std::find(g.values.begin(), g.values.end(), v) == g.values.end())
            g.values.push_back(v);
          merged = true;
          break;
        }
      if (!merged) groups.push_back({s.kind, s.bytes, {v}});
    }
    // Recorded bits of one node are consecutive (PlanFzGuards).
    if (record_low <= record_high) {
      as_.BstrpickD(A::t0, kFpcrFlag, record_high, record_low);
      as_.Bnez(A::t0, *slow);
    }
    for (unsigned bit : tested) {
      as_.BstrpickD(A::t0, kFpcrFlag, bit, bit);
      as_.Bnez(A::t0, *slow);
    }
    // One branch per distinct number of checked bytes.
    for (unsigned bytes : {4u, 8u, 16u}) {
      bool first = true;
      for (const auto& g : groups)
        if (g.bytes == bytes) {
          FzGuardGroup(g.values, n.width, g.kind, first);
          first = false;
        }
      if (!first) BranchIfAnyLane(A::vr3, bytes, *slow);
    }
    return true;
  }
  // After a guarded add, subtract or fused multiply-add: a subnormal result
  // is exact; ARM flushes it to zero with its sign and sets UFC.
  void FzFlushResult(const Node& n) {
    const auto op = n.fp.operation;
    if (op != FpOperation::kAdd && op != FpOperation::kSub && op != FpOperation::kFma &&
        op != FpOperation::kFms)
      return;
    const auto& out = plan_.locations[n.output];
    if (!out) return;
    const bool single = n.width == 32;
    V x = A::vr0;
    if (out->kind == LocationKind::kVector)
      x = VectorPhysical(out->index);
    else
      ReadVector(*out, A::vr0);
    single ? as_.VbitclriW(A::vr1, x, 31) : as_.VbitclriD(A::vr1, x, 63);
    single ? as_.VsubiWu(A::vr1, A::vr1, 1) : as_.VsubiDu(A::vr1, A::vr1, 1);
    // Exponent field 0 after the decrement: subnormal or exactly the
    // smallest normal; the out-of-line part keeps only subnormal lanes.
    single ? as_.VsrliW(A::vr3, A::vr1, 23) : as_.VsrliD(A::vr3, A::vr1, 52);
    single ? as_.VseqiW(A::vr3, A::vr3, 0) : as_.VseqiD(A::vr3, A::vr3, 0);
    auto* done = as_.MakeLabel();
    BranchIfAnyLane(A::vr3, FzActiveBytes(n), *done, true);
    FzSplat(A::vr2, (single ? 0x00800000 : 0x0010000000000000) - 1, n.width);
    single ? as_.VsltWu(A::vr3, A::vr1, A::vr2) : as_.VsltDu(A::vr3, A::vr1, A::vr2);
    BranchIfAnyLane(A::vr3, FzActiveBytes(n), *done, true);
    single ? as_.VsrliW(A::vr1, x, 31) : as_.VsrliD(A::vr1, x, 63);
    single ? as_.VslliW(A::vr1, A::vr1, 31) : as_.VslliD(A::vr1, A::vr1, 63);
    as_.VbitselV(A::vr2, x, A::vr1, A::vr3);
    if (out->kind == LocationKind::kVector)
      as_.VorV(x, A::vr2, A::vr2);
    else
      WriteVector(*out, A::vr2);
    if (!lazy_fpsr_ && plan_.locations[n.fpsr_out]) {
      Read(*plan_.locations[n.fpsr_out], A::t0);
      as_.Ori(A::t0, A::t0, 0x8);  // UFC
      Write(*plan_.locations[n.fpsr_out], A::t0);
    } else {
      as_.Movfcsr2gr(A::t0);
      as_.LiOptimized(A::t1, uint64_t{1} << 17);  // Host Flag U, folded as UFC.
      as_.Or(A::t0, A::t0, A::t1);
      as_.Movgr2fcsr(A::t0);
    }
    as_.Bind(done);
  }
  // Lazy FPSR: OR host FCSR Flags (I U O Z V, bits 16..20) into the guest FPSR
  // home (IOC DZC OFC UFC IXC). Must follow Materialize on every region exit.
  // Deferred Flags stay pending for the next consumer instead.
  void FoldHostFpFlags() {
    if (!lazy_fpsr_ || deferred_fpsr_) return;
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    A::Label* folded = nullptr;
    if (special_fallback_) {
      // A special FPCR (constant in lazy regions) sent every FP node down an
      // eager-FPSR path, the guarded lowering or the exact leaf, so guest
      // FPSR is already exact. Host Flags may also hold bits of attempts the
      // guarded lowering abandoned for the exact leaf: drop them, do not fold.
      auto* fold = as_.MakeLabel();
      folded = as_.MakeLabel();
      // With native FZ, FZ alone kept the Flags guest-accurate: fold them.
      if (fpcr_flag_) {
        if (native_fz_) {
          as_.Andi(A::t0, kFpcrFlag, FpFlagsDropMask(true));
          as_.Beqz(A::t0, *fold);
        } else {
          as_.Beqz(kFpcrFlag, *fold);
        }
      } else {
        LoadHome(kFpcrSlot, A::t0);
        as_.RotriW(A::t0, A::t0, 24);
        as_.Andi(A::t0, A::t0, FpFlagsDropMask(native_fz_));
        as_.Beqz(A::t0, *fold);
      }
      as_.Movgr2fcsrStatus(A::zero);
      as_.B(*folded);
      as_.Bind(fold);
    }
    as_.Movfcsr2gr(A::t0);
    as_.BitrevW(A::t0, A::t0);
    as_.BstrpickD(A::t0, A::t0, 15, 11);
    as_.LdWU(A::t1, A::s8, Home(kFpsrSlot));
    as_.Or(A::t1, A::t1, A::t0);
    as_.StW(A::t1, A::s8, Home(kFpsrSlot));
    if (folded) as_.Bind(folded);
  }
  // DeferredFpsrFlags(): fold pending host Flags into the FPSR home in
  // ThreadState and clear them. Under a special FPCR home (FZ/DN/FIZ/AH/NEP)
  // drop them instead: FP work then keeps FPSR exact itself, and guarded
  // attempts abandoned for the exact leaf may have left bits. Every change of
  // FPCR settles first, so Flags never outlive the FPCR they were raised under.
  // The trampolines and the Lite backend use the same sequence. Uses t0/t1.
  void SettleHostFpFlags() {
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    auto* done = as_.MakeLabel();
    auto* clear = as_.MakeLabel();
    as_.Movfcsr2gr(A::t0);
    as_.BstrpickD(A::t1, A::t0, 20, 16);
    as_.Beqz(A::t1, *done);
    LoadHome(kFpcrSlot, A::t1);
    as_.RotriW(A::t1, A::t1, 24);
    as_.Andi(A::t1, A::t1, FpFlagsDropMask(native_fz_));
    as_.Bnez(A::t1, *clear);
    as_.BitrevW(A::t0, A::t0);
    as_.BstrpickD(A::t0, A::t0, 15, 11);
    LoadHome(kFpsrSlot, A::t1);
    as_.Or(A::t1, A::t1, A::t0);
    StoreHome(kFpsrSlot, A::t1);
    as_.Bind(clear);
    as_.Movgr2fcsrStatus(A::zero);
    as_.Bind(done);
  }
  // t0 holds the canonical ARM FPCR; t0/t1 are dedicated scratch registers.
  void SetFpEnvironment(bool entering = false) {
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    as_.StW(A::t0, A::sp, FpBase() + 256);
    as_.BstrpickD(A::t0, A::t0, 23, 22);
    as_.SlliD(A::t0, A::t0, 1);
    as_.LiOptimized(A::t1, 0x78);
    as_.SrlD(A::t1, A::t1, A::t0);
    as_.Andi(A::t1, A::t1, 3);
    as_.SlliD(A::t1, A::t1, 8);
    auto* ready = as_.MakeLabel();
    if (entering)
      as_.LdD(A::t0, A::sp, FpBase() + 272);
    else
      as_.Movfcsr2gr(A::t0);
    // Cause describes each arithmetic operation; sticky host flags do not
    // affect guest causes. Only rounding and exception enables need matching.
    as_.Andi(A::t0, A::t0, 0x31f);
    as_.Beq(A::t0, A::t1, *ready);
    if (lazy_fpsr_ || deferred_fpsr_) {
      // Keep unfolded native exception Flags; replace only mode and enables.
      as_.Movfcsr2gr(A::t0);
      as_.BstrinsD(A::t0, A::zero, 9, 0);
      as_.Or(A::t1, A::t1, A::t0);
    }
    as_.Movgr2fcsr(A::t1);
    as_.Bind(ready);
  }
  void EnsureFpEnvironment(ValueId fpcr) {
    if (!hardware_fp_ || known_fpcr_ == fpcr) return;
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    auto* unchanged = as_.MakeLabel();
    Read(*plan_.locations[fpcr], A::t0);
    as_.LdWU(A::t1, A::sp, FpBase() + 256);
    as_.Beq(A::t0, A::t1, *unchanged);
    SetFpEnvironment();
    as_.Bind(unchanged);
  }
  void RestoreFpEnvironment() {
    if (!hardware_fp_) return;
    ScopedEmissionCost cost(costs_, CodeCost::kFpEnvironment);
    as_.Vld(A::vr4, A::sp, FpBase() + 288);
    if (cache_fp_pair_) as_.Vld(A::vr5, A::sp, FpBase() + 304);
    // enable_chained_fp_mode: the guest rounding mode of the current FPCR
    // stays for the next region; trampolines restore the host mode.
    if (chained_fp_mode_) return;
    as_.LdD(A::t0, A::sp, FpBase() + 272);
    auto* restored = as_.MakeLabel();
    as_.Movfcsr2gr(A::t1);
    // FCSR writes serialize the FP pipeline (~22 cycles on 3A6000). Only the
    // rounding mode and exception enables affect later host code; sticky Flags
    // and per-operation Cause are never imported as guest state (guest FPSR is
    // tracked separately), so differences confined to them need no write.
    as_.Xor(A::t1, A::t1, A::t0);
    as_.Andi(A::t1, A::t1, 0x31f);
    as_.Beqz(A::t1, *restored);
    as_.Movgr2fcsr(A::t0);
    as_.Bind(restored);
  }
  struct FpBody {
    FpDescriptor descriptor;
    unsigned width;
    A::Label* label;
  };
  std::vector<FpBody> fp_bodies_;
  // Validate and resolve each semantic body once per region, not once per
  // call site. This also memoizes a budget/validation miss for local fallback.
  struct FpBinding {
    FpDescriptor descriptor;
    unsigned width;
    uint64_t key, address;
  };
  std::vector<FpBinding> fp_bindings_;
  std::pair<uint64_t, uint64_t> SharedFpBinding(const Node& n) {
    if (!params_.enable_shared_fp_helpers) return {0, 0};
    for (const auto& binding : fp_bindings_)
      if (binding.descriptor == n.fp && binding.width == n.width)
        return {binding.key, binding.address};
    unsigned calls = 0;
    if (params_.enable_fp_helper_cost_model) {
      bool eligible = HasVectorFloatFast(n.fp, n.width) || HasScalarMinMaxFast(n.fp, n.width);
      eligible &= !params_.symbolic_references || params_.fp_helper_sharing_context;
      if (eligible) {
        const uint8_t slow_classes =
            opt::kFpAny &
            ~(opt::kFpNormal | (HasVectorFloatFast(n.fp, n.width) ? opt::kFpZero : 0));
        for (const auto& block : region_.blocks) {
          for (const auto& candidate : block.nodes) {
            if (candidate.op != Op::kFloat || candidate.fp != n.fp || candidate.width != n.width)
              continue;
            ++calls;
            // A provably exceptional input makes this body hot, even though
            // the opcode generally has a fast path. Keep its local direct call.
            for (unsigned i = 0; i < (n.fp.operation == FpOperation::kFma ? 3u : 2u); ++i)
              if (fp_classes_ &&
                  fp_classes_->Within(candidate.inputs[i], n.width, n.fp.lanes, slow_classes))
                eligible = false;
          }
        }
      }
      if (!eligible || !calls || calls > 16) {
        fp_bindings_.push_back({n.fp, n.width, 0, 0});
        return {0, 0};
      }
    }
    auto key = opt::EncodeFpHelperKey({n.fp, n.width, hardware_fp_});
    if (key && params_.enable_fp_helper_cost_model &&
        !ShouldShareFpHelper(*key, region_.source_begin, calls, params_.fp_helper_sharing_context))
      key.reset();
    const uint64_t address = key && !params_.symbolic_references ? ResolveSharedFpHelper(*key) : 0;
    fp_bindings_.push_back({n.fp, n.width, key.value_or(0), address});
    return {key.value_or(0), address};
  }

  int FpBase() const { return plan_.spill_bytes + 32; }
  void EmitFpBody(const FpBody& body) {
    as_.Bind(body.label);
    EmitFpLeaf(as_,
               body.descriptor,
               body.width,
               hardware_fp_,
               A::sp,
               FpBase(),
               [&](R reg, uint64_t address) {
                 Reference(reg, address, CodeReferenceKind::kHostAddress, address);
               });
  }
  // Whether a value of `block` defined before `n` lives in register `reg` past
  // `n` (or at it, with `include_current`). The per-block index is built on
  // the first query: scanning every value of the region per query made the
  // cold paths of a large function-level unit quadratic (libijkffext.so).
  bool PreserveRegister(unsigned reg,
                        Type type,
                        const Node& n,
                        const Block& block,
                        bool include_current) const {
    const int point = &n - block.nodes.data();
    if (register_lives_.empty()) BuildRegisterLives();
    const auto& lives = register_lives_[&block - region_.blocks.data()];
    auto found = lives.find({type, reg});
    if (found == lives.end()) return false;
    const auto& definitions = found->second.definitions;
    const auto before = std::lower_bound(definitions.begin(), definitions.end(), point);
    if (before == definitions.begin()) return false;
    const int last_use = found->second.last_use[before - definitions.begin() - 1];
    return include_current ? last_use >= point : last_use > point;
  }
  // For each block and (type, register): the definitions of the values held
  // there in ascending order, with the running maximum of their last uses.
  struct RegisterLives {
    std::vector<int32_t> definitions;
    std::vector<int> last_use;
  };
  void BuildRegisterLives() const {
    std::vector<std::map<std::pair<Type, unsigned>, std::vector<std::pair<int32_t, int>>>> values(
        region_.blocks.size());
    for (ValueId id = 0; id < region_.values.size(); ++id) {
      const auto& value = region_.values[id];
      if (!plan_.locations[id]) continue;
      const auto& loc = *plan_.locations[id];
      if (loc.kind != (value.type == Type::kV128 ? LocationKind::kVector : LocationKind::kGpr))
        continue;
      values[value.block][{value.type, unsigned(loc.index)}].push_back(
          {value.definition, plan_.last_use[id]});
    }
    register_lives_.resize(region_.blocks.size());
    for (size_t b = 0; b < values.size(); ++b)
      for (auto& [key, list] : values[b]) {
        std::sort(list.begin(), list.end());
        auto& lives = register_lives_[b][key];
        int last_use = INT_MIN;
        for (const auto& [definition, use] : list) {
          last_use = std::max(last_use, use);
          lives.definitions.push_back(definition);
          lives.last_use.push_back(last_use);
        }
      }
  }
  // A non-faulting scalar fast path owns only dedicated scratch registers.
  // Normal finite operands and a result safely above the subnormal boundary
  // have identical ARM/LoongArch arithmetic under the translated rounding mode.
  // All exceptional classifications retain the exact shared semantic body.
  bool ScalarFloatFast(const Node& n, A::Label* slow) {
    const auto& f = n.fp;
    const bool fused = f.operation == FpOperation::kFma;
    if (f.lanes != 1 || f.absolute || f.zero || f.pair || f.general || f.from_general ||
        f.reduction || f.conditional || f.negate_addend || (n.width != 32 && n.width != 64) ||
        (!fused && f.operation != FpOperation::kMul && f.operation != FpOperation::kAdd &&
         f.operation != FpOperation::kSub))
      return false;
    const unsigned frac = n.width == 32 ? 23 : 52;
    const unsigned max_exp = n.width == 32 ? 255 : 2047;
    auto normal = [&](V reg, unsigned margin) {
      if (margin == 1) {
        if (n.width == 32)
          as_.VfclassS(A::vr3, reg);
        else
          as_.VfclassD(A::vr3, reg);
        as_.Movfr2grD(A::t0, A::vr3);
        as_.Andi(A::t0, A::t0, 0x157);
        as_.Bnez(A::t0, *slow);
        return;
      }
      auto* zero = as_.MakeLabel();
      as_.Movfr2grD(A::t0, reg);
      if (margin == 1) {
        as_.BstrpickD(A::t0, A::t0, n.width - 2, 0);
        as_.Beqz(A::t0, *zero);
      }
      as_.BstrpickD(A::t0, A::t0, n.width - 2, frac);
      as_.AddiD(A::t0, A::t0, -int(margin));
      as_.Sltui(A::t0, A::t0, max_exp - margin);
      as_.Beqz(A::t0, *slow);
      as_.Bind(zero);
    };
    ReadVector(*plan_.locations[n.inputs[0]], A::vr0);
    ReadVector(*plan_.locations[n.inputs[1]], A::vr1);
    if (f.indexed) as_.VbsrlV(A::vr1, A::vr1, f.element * (n.width / 8));
    normal(A::vr0, 1);
    normal(A::vr1, 1);
    if (fused) {
      ReadVector(*plan_.locations[n.inputs[2]], A::vr2);
      normal(A::vr2, 1);
    }
    EnsureFpEnvironment(n.fpcr_in);
    if (fused) {
      if (n.width == 32)
        as_.FmaddS(A::vr3, A::vr0, A::vr1, A::vr2);
      else
        as_.FmaddD(A::vr3, A::vr0, A::vr1, A::vr2);
    } else if (f.operation == FpOperation::kMul) {
      if (n.width == 32)
        as_.FmulS(A::vr3, A::vr0, A::vr1);
      else
        as_.FmulD(A::vr3, A::vr0, A::vr1);
    } else if (f.operation == FpOperation::kAdd) {
      if (n.width == 32)
        as_.FaddS(A::vr3, A::vr0, A::vr1);
      else
        as_.FaddD(A::vr3, A::vr0, A::vr1);
    } else {
      if (n.width == 32)
        as_.FsubS(A::vr3, A::vr0, A::vr1);
      else
        as_.FsubD(A::vr3, A::vr0, A::vr1);
    }
    as_.Movfcsr2gr(A::t1);
    // No architectural state has been committed. The cold body clears host
    // causes before retrying. Exclude the lowest normal exponent to cover
    // tininess before rounding; exact signed zeros need no repair.
    auto* zero_result = as_.MakeLabel();
    auto* checked_result = as_.MakeLabel();
    as_.Movfr2grD(A::t0, A::vr3);
    as_.BstrpickD(A::t0, A::t0, n.width - 2, 0);
    as_.Beqz(A::t0, *zero_result);
    normal(A::vr3, 2);
    as_.B(*checked_result);
    as_.Bind(zero_result);
    as_.BstrpickD(A::t0, A::t1, 25, 25);
    as_.Bnez(A::t0, *slow);
    as_.Bind(checked_result);
    if (plan_.locations[n.output]) {
      as_.Movfr2grD(A::t0, A::vr3);
      if (n.width == 32) as_.BstrpickD(A::t0, A::t0, 31, 0);
      as_.VxorV(A::vr0, A::vr0, A::vr0);
      as_.Vinsgr2vrD(A::vr0, A::t0, 0);
      WriteVector(*plan_.locations[n.output], A::vr0);
    }
    if (plan_.locations[n.fpsr_out]) {
      as_.BitrevW(A::t1, A::t1);
      as_.BstrpickD(A::t1, A::t1, 7, 3);
      const R previous = Input(n.fpsr_in, A::t0);
      const auto& location = *plan_.locations[n.fpsr_out];
      const R status = location.kind == LocationKind::kGpr ? Physical(location.index) : A::t1;
      as_.Or(status, A::t1, previous);
      Write(location, status);
    }
    return true;
  }
  bool ScalarToIntFast(const Node& n, A::Label& done, A::Label* slow) {
    const auto& f = n.fp;
    if (f.operation != FpOperation::kToInt || !f.general || f.lanes != 1 || n.width != 32 ||
        f.int_width != 32 || f.rounding != 3 || f.fractional)
      return false;
    const V input = VectorInput(n.inputs[0], A::vr0);
    const auto& output = plan_.locations[n.output];
    if (output && output->kind != LocationKind::kGpr) return false;
    {
      auto* fractional = as_.MakeLabel();
      as_.Movfr2grD(A::t0, input);
      as_.BstrpickD(A::t0, A::t0, f.uns ? 31 : 30, 0);
      as_.LiOptimized(A::t1, 0x4b000000);  // 2^23: all bounded S values are integral.
      as_.SubD(A::t0, A::t0, A::t1);
      as_.LiOptimized(A::t1, (f.uns ? 0x4f800000u : 0x4f000000u) - 0x4b000000u);
      as_.Bgeu(A::t0, A::t1, *fractional);
      // Preserve the shifted encoding across a possible FP environment update.
      if (output) as_.Movgr2frD(A::vr2, A::t0);
      EnsureFpEnvironment(n.fpcr_in);
      if (plan_.locations[n.fpsr_out])
        Copy(*plan_.locations[n.fpsr_in], *plan_.locations[n.fpsr_out]);
      if (output) {
        const R result = Physical(output->index);
        as_.Movfr2grD(A::t0, A::vr2);
        as_.SrliD(A::t1, A::t0, 23);
        as_.BstrpickD(A::t0, A::t0, 22, 0);
        as_.LiOptimized(result, 0x800000);
        as_.Or(result, result, A::t0);
        as_.SllD(result, result, A::t1);
        if (!f.uns) {
          auto* positive = as_.MakeLabel();
          as_.Movfr2grD(A::t0, input);
          as_.BstrpickD(A::t0, A::t0, 31, 31);
          as_.Beqz(A::t0, *positive);
          as_.SubD(result, A::zero, result);
          as_.BstrpickD(result, result, 31, 0);
          as_.Bind(positive);
        }
      }
      as_.B(done);
      as_.Bind(fractional);
    }
    as_.Movfr2grD(A::t0, input);
    as_.BstrpickD(A::t0, A::t0, f.uns ? 31 : 30, 0);
    as_.LiOptimized(A::t1, 0x3f800000);
    as_.SubD(A::t0, A::t0, A::t1);
    as_.LiOptimized(A::t1, (f.uns ? 0x4f800000u : 0x4f000000u) - 0x3f800000u);
    as_.Bgeu(A::t0, A::t1, *slow);
    if (!output || output->kind == LocationKind::kGpr) {
      // The exact-integer range above has already branched away, so these
      // bounded operands have exponent 0..22. Only discarded fraction bits
      // can raise IXC. No host FP conversion or FCSR read is required.
      const bool preserve = output || known_fpcr_ != n.fpcr_in;
      if (preserve) as_.Movgr2frD(A::vr2, A::t0);
      EnsureFpEnvironment(n.fpcr_in);
      if (preserve) as_.Movfr2grD(A::t0, A::vr2);
      if (plan_.locations[n.fpsr_out]) {
        as_.SrliD(A::t1, A::t0, 23);
        as_.AddiD(A::t1, A::t1, 41);
        as_.SllD(A::t0, A::t0, A::t1);
        as_.Sltu(A::t0, A::zero, A::t0);
        as_.SlliD(A::t0, A::t0, 4);
        const R previous = Input(n.fpsr_in, A::t1);
        const auto& location = *plan_.locations[n.fpsr_out];
        const R status = location.kind == LocationKind::kGpr ? Physical(location.index) : A::t1;
        as_.Or(status, A::t0, previous);
        Write(location, status);
      }
      if (output) {
        const R result = Physical(output->index);
        as_.Movfr2grD(A::t0, A::vr2);
        as_.SrliD(A::t1, A::t0, 23);
        as_.AddiD(A::t1, A::t1, -23);
        as_.SubD(A::t1, A::zero, A::t1);
        as_.BstrpickD(A::t0, A::t0, 22, 0);
        as_.LiOptimized(result, 0x800000);
        as_.Or(result, result, A::t0);
        as_.SrlD(result, result, A::t1);
        if (!f.uns) {
          auto* positive = as_.MakeLabel();
          as_.Movfr2grD(A::t0, input);
          as_.BstrpickD(A::t0, A::t0, 31, 31);
          as_.Beqz(A::t0, *positive);
          as_.SubD(result, A::zero, result);
          as_.BstrpickD(result, result, 31, 0);
          as_.Bind(positive);
        }
      }
    }
    return true;
  }
  // Normal finite min/max never rounds or changes FPSR. Keep NaNs, infinities,
  // signed zeros and denormals on the exact path, including ARM DN/FZ rules.
  bool ScalarMinMaxFast(const Node& n, A::Label* slow) {
    const auto& f = n.fp;
    const bool minimum = f.operation == FpOperation::kMin || f.operation == FpOperation::kMinNum;
    if (!HasScalarMinMaxFast(f, n.width)) return false;
    const unsigned frac = n.width == 32 ? 23 : 52;
    const unsigned max_exp = n.width == 32 ? 255 : 2047;
    ReadVector(*plan_.locations[n.inputs[0]], A::vr0);
    ReadVector(*plan_.locations[n.inputs[1]], A::vr1);
    for (unsigned i = 0; i < 2; ++i) {
      if (fp_classes_ && fp_classes_->Within(n.inputs[i], n.width, 1, opt::kFpNormal)) continue;
      const V source = i ? A::vr1 : A::vr0;
      as_.Movfr2grD(A::t0, source);
      as_.BstrpickD(A::t0, A::t0, n.width - 2, frac);
      as_.AddiD(A::t0, A::t0, -1);
      as_.Sltui(A::t0, A::t0, max_exp - 1);
      as_.Beqz(A::t0, *slow);
    }
    EnsureFpEnvironment(n.fpcr_in);
    // Normalize the complete ARM destination after the host scalar operation.
    if (minimum) {
      if (n.width == 32)
        as_.FminS(A::vr3, A::vr0, A::vr1);
      else
        as_.FminD(A::vr3, A::vr0, A::vr1);
    } else {
      if (n.width == 32)
        as_.FmaxS(A::vr3, A::vr0, A::vr1);
      else
        as_.FmaxD(A::vr3, A::vr0, A::vr1);
    }
    as_.Movfr2grD(A::t0, A::vr3);
    if (n.width == 32) as_.BstrpickD(A::t0, A::t0, 31, 0);
    as_.VxorV(A::vr3, A::vr3, A::vr3);
    as_.Vinsgr2vrD(A::vr3, A::t0, 0);
    if (plan_.locations[n.output]) WriteVector(*plan_.locations[n.output], A::vr3);
    if (plan_.locations[n.fpsr_out]) {
      const R previous = Input(n.fpsr_in, A::t0);
      Write(*plan_.locations[n.fpsr_out], previous);
    }
    return true;
  }
  bool VectorFloatFast(const Node& n, A::Label* slow) {
    const auto& f = n.fp;
    const bool fused = f.operation == FpOperation::kFma;
    if (!HasVectorFloatFast(f, n.width)) return false;
    const unsigned count = fused ? 3 : 2;
    std::array<V, 3> operands{A::vr0, A::vr0, A::vr0};
    for (unsigned i = 0; i < count; ++i) {
      const auto& loc = *plan_.locations[n.inputs[i]];
      // Dedicated scratch operands are loaded after classification. Allocated
      // registers and their recovery locations remain untouched on a slow exit.
      operands[i] = loc.kind == LocationKind::kVector ? VectorPhysical(loc.index)
                                                      : std::array<V, 3>{A::vr0, A::vr1, A::vr2}[i];
    }
    const bool single = n.width == 32;
    const unsigned shift = single ? 24 : 53;
    const uint64_t max_exp = single ? 255 : 2047;
    auto splat = [&](V dst, uint64_t bits) {
      as_.LiOptimized(A::t0, bits);
      if (single)
        as_.Vreplgr2vrW(dst, A::t0);
      else
        as_.Vreplgr2vrD(dst, A::t0);
    };
    auto any = [&](V source) {
      as_.VsetnezV(0, source);
      as_.Movcf2gr(A::t0, 0);
      as_.Bnez(A::t0, *slow);
    };
    auto classify = [&](V dst, unsigned index) {
      const auto& loc = *plan_.locations[n.inputs[index]];
      V value = operands[index];
      if (loc.kind != LocationKind::kVector) {
        ReadVector(loc, A::vr1);
        value = A::vr1;
      }
      if (single)
        as_.VfclassS(dst, value);
      else
        as_.VfclassD(dst, value);
    };
    // Cache the actual classification, including invalid inputs, rather than
    // a success assumption. SSA operands cannot change. The precise native
    // leaf bodies preserve vr5 even when an earlier operation took the slow
    // path. Block entry resets the compile-time key, covering joins/backedges.
    std::array<bool, 3> proven{};
    bool proven_inputs = true;
    for (unsigned i = 0; i < count; ++i) {
      proven[i] = fp_classes_ && fp_classes_->Within(n.inputs[i], n.width, 128 / n.width,
                                                     opt::kFpNormal | opt::kFpZero);
      proven_inputs &= proven[i];
    }
    if (!proven_inputs) {
      if (proven[0] && proven[1]) {
        // Only the FMA addend is unknown. Keep its runtime classification and
        // every result/FP environment guard; no pair cache is needed here.
        classify(A::vr4, 2);
      } else if (cache_fp_pair_) {
        const std::array<uint32_t, 3> pair{n.inputs[0], n.inputs[1], n.width};
        if (cached_fp_pair_ != pair) {
          classify(A::vr5, proven[0] ? 1 : 0);
          if (!proven[0] && !proven[1] && n.inputs[1] != n.inputs[0]) {
            classify(A::vr0, 1);
            as_.VorV(A::vr5, A::vr5, A::vr0);
          }
          cached_fp_pair_ = pair;
        }
        if (fused && !proven[2] && n.inputs[2] != n.inputs[0] && n.inputs[2] != n.inputs[1]) {
          classify(A::vr0, 2);
          as_.VorV(A::vr4, A::vr5, A::vr0);
        } else
          as_.VorV(A::vr4, A::vr5, A::vr5);
      } else {
        bool classified = false;
        for (unsigned i = 0; i < count; ++i) {
          if (proven[i] ||
              (i && (n.inputs[i] == n.inputs[0] || (i == 2 && n.inputs[i] == n.inputs[1]))))
            continue;
          classify(classified ? A::vr0 : A::vr4, i);
          if (classified) as_.VorV(A::vr4, A::vr4, A::vr0);
          classified = true;
        }
      }
      // FCLASS bits 0,1,2,4,6,8 identify NaNs, infinities and subnormals.
      splat(A::vr2, 0x157);
      as_.VandV(A::vr4, A::vr4, A::vr2);
      any(A::vr4);
    }
    // Guarding inactive/indexed lanes too is conservative; the precise path
    // remains responsible for unusual values in those unused lanes.
    for (unsigned i = 0; i < count; ++i)
      if (plan_.locations[n.inputs[i]]->kind != LocationKind::kVector)
        ReadVector(*plan_.locations[n.inputs[i]], operands[i]);
    V lhs = operands[0], rhs = operands[1], addend = operands[2];
    if (f.indexed) {
      if (single)
        as_.VreplveiW(A::vr1, rhs, f.element);
      else
        as_.VreplveiD(A::vr1, rhs, f.element);
      rhs = A::vr1;
    }
    if (f.lanes * n.width == 64) {
      as_.VbsllV(A::vr0, lhs, 8);
      as_.VbsrlV(A::vr0, A::vr0, 8);
      lhs = A::vr0;
      as_.VbsllV(A::vr1, rhs, 8);
      as_.VbsrlV(A::vr1, A::vr1, 8);
      rhs = A::vr1;
      if (fused) {
        as_.VbsllV(A::vr2, addend, 8);
        as_.VbsrlV(A::vr2, A::vr2, 8);
        addend = A::vr2;
      }
    }
    EnsureFpEnvironment(n.fpcr_in);
    if (fused) {
      if (single)
        as_.VfmaddS(A::vr3, lhs, rhs, addend);
      else
        as_.VfmaddD(A::vr3, lhs, rhs, addend);
    } else if (f.operation == FpOperation::kMul) {
      if (single)
        as_.VfmulS(A::vr3, lhs, rhs);
      else
        as_.VfmulD(A::vr3, lhs, rhs);
    } else if (f.operation == FpOperation::kAdd) {
      if (single)
        as_.VfaddS(A::vr3, lhs, rhs);
      else
        as_.VfaddD(A::vr3, lhs, rhs);
    } else {
      if (single)
        as_.VfsubS(A::vr3, lhs, rhs);
      else
        as_.VfsubD(A::vr3, lhs, rhs);
    }
    // Exact arithmetic with FZ disabled cannot need ARM tininess repair.
    // Otherwise retain the conservative zero/tiny/non-finite result check.
    auto* result_checked = as_.MakeLabel();
    auto* guard_result = as_.MakeLabel();
    as_.Movfcsr2gr(A::t0);
    as_.BstrpickD(A::t1, A::t0, 25, 24);
    as_.Bnez(A::t1, *guard_result);
    const R control = Input(n.fpcr_in, A::t1);
    as_.BstrpickD(A::t1, control, 24, 24);
    as_.Beqz(A::t1, *result_checked);
    as_.Bind(guard_result);
    // Keep causes in t0 on the exact, non-FZ path. Only the uncommon result
    // classification needs scratch t0 and consequently a private spill.
    as_.StW(A::t0, A::sp, FpBase() + 280);
    as_.BstrpickD(A::t1, A::t0, 25, 25);
    as_.Bnez(A::t1, *slow);
    if (single)
      as_.VslliW(A::vr0, A::vr3, 1);
    else
      as_.VslliD(A::vr0, A::vr3, 1);
    as_.VxorV(A::vr1, A::vr1, A::vr1);
    if (single)
      as_.VseqW(A::vr1, A::vr0, A::vr1);
    else
      as_.VseqD(A::vr1, A::vr0, A::vr1);
    splat(A::vr2, uint64_t{2} << shift);
    splat(A::vr4, (max_exp - 2) << shift);
    if (single) {
      as_.VsubW(A::vr0, A::vr0, A::vr2);
      as_.VsleWu(A::vr0, A::vr4, A::vr0);
    } else {
      as_.VsubD(A::vr0, A::vr0, A::vr2);
      as_.VsleDu(A::vr0, A::vr4, A::vr0);
    }
    as_.VxorV(A::vr0, A::vr0, A::vr1);
    any(A::vr0);
    as_.LdWU(A::t0, A::sp, FpBase() + 280);
    as_.Bind(result_checked);
    if (f.lanes * n.width == 64) {
      as_.VbsllV(A::vr3, A::vr3, 8);
      as_.VbsrlV(A::vr3, A::vr3, 8);
    }
    if (plan_.locations[n.output]) WriteVector(*plan_.locations[n.output], A::vr3);
    if (plan_.locations[n.fpsr_out]) {
      as_.BitrevW(A::t1, A::t0);
      as_.BstrpickD(A::t1, A::t1, 7, 3);
      const R previous = Input(n.fpsr_in, A::t0);
      const auto& location = *plan_.locations[n.fpsr_out];
      const R status = location.kind == LocationKind::kGpr ? Physical(location.index) : A::t1;
      as_.Or(status, A::t1, previous);
      Write(location, status);
    }
    return true;
  }
  struct FpCallSite {
    const Node* node;
    const Block* block;
    A::Label* slow;
    A::Label* resume;
  };
  std::vector<FpCallSite> fp_call_sites_;
  // enable_native_fp: plain LoongArch instructions for ARM FP arithmetic.
  // With FPCR.{FZ,DN,AH,FIZ,NEP} clear and the rounding mode mapped to FCSR,
  // host results, NaN propagation and IOC/DZC/OFC/IXC are bit-identical to ARM
  // (tests/translation-gap-20261110/fp-diff, 41 opcodes x 786k inputs). Only
  // the documented deviations take the exact path: an FMA NaN addend (covers
  // inf*0+qNaN) and a NaN input of non-NM FMAX/FMIN. FPSR.UFC follows host
  // tininess-after-rounding detection. Nothing is committed before a guard.
  // FCMP/FCMPE (and #0.0 forms) to NZCV with three host compares; validated
  // with the same differential test. N=lt, Z=eq, C=!lt, V=unordered. The
  // unordered compare runs last so its Cause gives ARM's IOC rule: quiet for
  // FCMP (sNaN only), signaling for FCMPE (any NaN).
  bool NativeCompare(const Node& n, A::Label* slow) {
    if (!params_.enable_native_fp || !NativeCompareShape(n)) return false;
    const auto& f = n.fp;
    const bool single = n.width == 32;
    BranchIfSpecialFpcr(n, slow);
    // Compares do not round; no FCSR mode change is required.
    const V a = VectorInput(n.inputs[0], A::vr0);
    V b = A::vr1;
    if (f.zero)
      as_.VxorV(b, b, b);
    else
      b = VectorInput(n.inputs[1], A::vr1);
    // Build NZCV in t1, never in the output register: it may share a register
    // with the dying FPSR input that is read below.
    const auto& output = plan_.locations[n.output];
    const R out = A::t1;
    single ? as_.FcmpCltS(a, b) : as_.FcmpCltD(a, b);
    as_.Movcf2gr(A::t0);
    as_.AlslD(out, A::t0, A::t0, 1);  // 3 * lt
    as_.SlliD(out, out, 1);           // 6 * lt
    as_.AddiD(out, out, 2);           // lt ? 8 : 2
    single ? as_.FcmpCeqS(a, b) : as_.FcmpCeqD(a, b);
    as_.Movcf2gr(A::t0);
    as_.AlslD(out, A::t0, out, 2);  // | Z
    if (f.exact)
      single ? as_.FcmpSunS(a, b) : as_.FcmpSunD(a, b);
    else
      single ? as_.FcmpCunS(a, b) : as_.FcmpCunD(a, b);
    as_.Movcf2gr(A::t0);
    as_.Or(out, out, A::t0);  // | V
    const bool status = plan_.locations[n.fpsr_out].has_value() && !lazy_fpsr_;
    if (plan_.locations[n.fpsr_out] && lazy_fpsr_)
      Copy(*plan_.locations[n.fpsr_in], *plan_.locations[n.fpsr_out]);
    bool merged = false;
    if (status) {
      as_.Movfcsr2gr(A::t0);
      as_.BitrevW(A::t0, A::t0);
      as_.BstrpickD(A::t0, A::t0, 7, 3);
      const auto& previous = *plan_.locations[n.fpsr_in];
      if (previous.kind == LocationKind::kGpr) {
        as_.Or(A::t0, A::t0, Physical(previous.index));
        merged = true;
      }
    }
    if (output) Write(*output, out);
    if (status) {
      // A non-register FPSR input cannot alias the output register.
      if (!merged) as_.Or(A::t0, A::t0, Input(n.fpsr_in, A::t1));
      Write(*plan_.locations[n.fpsr_out], A::t0);
    }
    return true;
  }
  // Differential-tested against qemu (fcvtzs/scvtf/fcvt forms) and checked
  // against the exact path by NativeFpTest. ftint saturates and returns 0 for
  // NaN exactly like ARM; Cause I/V match IXC/IOC.
  bool NativeConvert(const Node& n, A::Label* slow) {
    if (!params_.enable_native_fp || !NativeConvertShape(n,
                                                         params_.enable_native_fp_fixed,
                                                         params_.enable_native_ucvtf64,
                                                         params_.enable_native_ties_away))
      return false;
    const auto& f = n.fp;
    const bool ties_away = f.operation == FpOperation::kToInt && f.rounding == 4;
    BranchIfSpecialFpcr(n, slow);
    EnsureFpEnvironment(n.fpcr_in);
    if (ties_away) TiesAwayGuards(n, slow);
    const bool status = plan_.locations[n.fpsr_out].has_value();
    const auto& output = plan_.locations[n.output];
    // Results stay in vr3 until FPSR is written: the GPR output, the FPSR
    // output and the dying integer/FPSR inputs may share registers.
    const V d = A::vr3;
    unsigned result_width = 0;  // FP/SIMD result width; 0 for a GPR integer result.
    const bool double_lanes = n.width == 64;
    static constexpr unsigned kMode[] = {3, 1, 0, 2};  // N, P, M, Z -> rne, rp, rm, rz
    // Ties-away truncates the biased value.
    const unsigned mode = kMode[f.rounding < 4 ? f.rounding : 3];
    const bool simd = (f.operation == FpOperation::kToInt && !f.general) ||
                      (f.operation == FpOperation::kFromInt && !f.from_general);
    const bool half_vector = simd && f.lanes > 1 && f.lanes * n.width == 64;
    // Non-lazy FPSR: Cause of the conversion itself, captured before an exact
    // scaling or doubling (which would leave Cause empty) into t1.
    bool cause_captured = false;
    auto capture_cause = [&] {
      if (status && !lazy_fpsr_ && !cause_captured) {
        as_.Movfcsr2gr(A::t1);
        cause_captured = true;
      }
    };
    auto replicate = [&](V dst, uint64_t bits) {
      as_.LiOptimized(A::t0, bits);
      double_lanes ? as_.Vreplgr2vrD(dst, A::t0) : as_.Vreplgr2vrW(dst, A::t0);
    };
    // enable_native_fp_fixed, FCVTZS/FCVTZU #fbits: x * 2^fbits is exact
    // unless it overflows, which needs |x| >= 2^64; such lanes take the exact
    // path. NaN and infinity convert like ARM's (0 or saturated, IOC). The
    // scaled value is returned in vr2 (vector ops on lanes that are zero or
    // ignored raise nothing; `scalar` uses the low element only).
    auto scale_to_fixed = [&](V in, bool scalar) -> V {
      double_lanes ? as_.VbitclriD(A::vr1, in, 63) : as_.VbitclriW(A::vr1, in, 31);
      replicate(A::vr2, double_lanes ? 0x43f0000000000000ull : 0x5f800000u);  // 2^64
      if (scalar) {
        double_lanes ? as_.FcmpCleD(A::vr2, A::vr1) : as_.FcmpCleS(A::vr2, A::vr1);
        as_.Movcf2gr(A::t0);
      } else {
        double_lanes ? as_.VfcmpCleD(A::vr1, A::vr2, A::vr1)
                     : as_.VfcmpCleS(A::vr1, A::vr2, A::vr1);
        as_.VsetnezV(0, A::vr1);
        as_.Movcf2gr(A::t0, 0);
      }
      as_.Bnez(A::t0, *slow);
      replicate(
          A::vr2,
          double_lanes ? uint64_t(1023 + f.fractional) << 52 : uint64_t(127 + f.fractional) << 23);
      scalar ? (double_lanes ? as_.FmulD(A::vr2, in, A::vr2) : as_.FmulS(A::vr2, in, A::vr2))
             : (double_lanes ? as_.VfmulD(A::vr2, in, A::vr2) : as_.VfmulS(A::vr2, in, A::vr2));
      return A::vr2;
    };
    // enable_native_fp_fixed, SCVTF/UCVTF #fbits: the converted (rounded)
    // value times 2^-fbits is exact: a nonzero integer stays >= 2^-64.
    auto scale_from_fixed = [&](bool scalar) {
      if (!f.fractional) return;
      capture_cause();
      replicate(
          A::vr1,
          double_lanes ? uint64_t(1023 - f.fractional) << 52 : uint64_t(127 - f.fractional) << 23);
      scalar ? (double_lanes ? as_.FmulD(d, d, A::vr1) : as_.FmulS(d, d, A::vr1))
             : (double_lanes ? as_.VfmulD(d, d, A::vr1) : as_.VfmulS(d, d, A::vr1));
    };
    if (simd) {
      V in = VectorInput(n.inputs[0], A::vr0);
      if (half_vector) {
        as_.VbsllV(A::vr0, in, 8);
        as_.VbsrlV(A::vr0, A::vr0, 8);
        in = A::vr0;
      } else if (f.lanes == 1) {
        // Scalar SIMD form through a vector instruction: other lanes would
        // raise their own exceptions, so convert only the low element.
        as_.VbsllV(A::vr0, in, 16 - n.width / 8);
        as_.VbsrlV(A::vr0, A::vr0, 16 - n.width / 8);
        in = A::vr0;
      }
      if (f.operation == FpOperation::kToInt) {
        if (f.fractional) in = scale_to_fixed(in, false);
        if (f.uns) {
          // LSX raises invalid for (-1, 0); ARM gives 0 with only inexact.
          // Any negative lane (including -0) takes the exact path.
          double_lanes ? as_.VsrliD(A::vr1, in, 63) : as_.VsrliW(A::vr1, in, 31);
          as_.VsetnezV(0, A::vr1);
          as_.Movcf2gr(A::t0, 0);
          as_.Bnez(A::t0, *slow);
          if (ties_away) in = TiesAwayBias(in, !double_lanes, false);
          as_.VftintrzUnsigned(double_lanes, d, in);
        } else {
          if (ties_away) in = TiesAwayBias(in, !double_lanes, false);
          as_.VftintRounded(mode, double_lanes, d, in);
        }
      } else {
        if (f.uns)
          double_lanes ? as_.VffintDLu(d, in) : as_.VffintSWu(d, in);
        else
          double_lanes ? as_.VffintDL(d, in) : as_.VffintSW(d, in);
        scale_from_fixed(false);
      }
      result_width = f.lanes == 1 ? n.width : half_vector ? 1 : 128;
    } else if (f.operation == FpOperation::kToInt) {
      V in = VectorInput(n.inputs[0], A::vr0);
      if (f.fractional) in = scale_to_fixed(in, true);
      if (f.uns) {
        // Negative inputs (including -0) take the exact path; see above.
        as_.Movfr2grD(A::t0, in);
        if (double_lanes)
          as_.SrliD(A::t0, A::t0, 63);
        else
          as_.BstrpickD(A::t0, A::t0, 31, 31);
        as_.Bnez(A::t0, *slow);
        // Convert only the scalar element; other lanes would raise flags.
        as_.VbsllV(A::vr0, in, 16 - n.width / 8);
        as_.VbsrlV(A::vr0, A::vr0, 16 - n.width / 8);
        in = ties_away ? TiesAwayBias(A::vr0, !double_lanes, false) : A::vr0;
        as_.VftintrzUnsigned(double_lanes, d, in);
      } else {
        // A scalar addition: the other lanes are not cleared.
        if (ties_away) in = TiesAwayBias(in, !double_lanes, true);
        as_.FtintRounded(mode, f.int_width == 64, double_lanes, d, in);
      }
    } else if (f.operation == FpOperation::kFromInt) {
      // from_general operands are W/X values lifted into a V128 value.
      const V in = VectorInput(n.inputs[0], A::vr0);
      const bool single = n.width == 32;
      if (f.uns && f.int_width == 64) {
        // enable_native_ucvtf64.
        if (!single) {
          as_.VbsllV(A::vr0, in, 8);
          as_.VbsrlV(A::vr0, A::vr0, 8);
          as_.VffintDLu(d, A::vr0);
        } else {
          // Values >= 2^63: (x >> 1 | x & 1) keeps the sticky bit, so its
          // conversion rounds like x's, and doubling it back is exact.
          auto* large = as_.MakeLabel();
          auto* converted = as_.MakeLabel();
          as_.Movfr2grD(A::t0, in);
          as_.SrliD(A::t1, A::t0, 63);
          as_.Bnez(A::t1, *large);
          as_.Movgr2frD(A::vr0, A::t0);
          as_.FfintSL(d, A::vr0);
          if (status && !lazy_fpsr_) as_.Movfcsr2gr(A::t1);
          as_.B(*converted);
          as_.Bind(large);
          as_.Andi(A::t1, A::t0, 1);
          as_.SrliD(A::t0, A::t0, 1);
          as_.Or(A::t0, A::t0, A::t1);
          as_.Movgr2frD(A::vr0, A::t0);
          as_.FfintSL(d, A::vr0);
          if (status && !lazy_fpsr_) as_.Movfcsr2gr(A::t1);
          as_.FaddS(d, d, d);
          as_.Bind(converted);
          cause_captured = status && !lazy_fpsr_;
        }
      } else if (f.uns) {
        as_.Movfr2grD(A::t0, in);
        as_.BstrpickD(A::t0, A::t0, 31, 0);
        as_.Movgr2frD(A::vr0, A::t0);
        single ? as_.FfintSL(d, A::vr0) : as_.FfintDL(d, A::vr0);
      } else if (f.int_width == 64) {
        single ? as_.FfintSL(d, in) : as_.FfintDL(d, in);
      } else {
        single ? as_.FfintSW(d, in) : as_.FfintDW(d, in);
      }
      scale_from_fixed(true);
      result_width = n.width;
    } else {
      const V in = VectorInput(n.inputs[0], A::vr0);
      if (n.width == 32)
        as_.FcvtDS(d, in);
      else
        as_.FcvtSD(d, in);
      result_width = f.output_width;
    }
    if (status) {
      if (lazy_fpsr_) {
        Copy(*plan_.locations[n.fpsr_in], *plan_.locations[n.fpsr_out]);
      } else {
        if (!cause_captured) as_.Movfcsr2gr(A::t1);
        as_.BitrevW(A::t1, A::t1);
        as_.BstrpickD(A::t1, A::t1, 7, 3);
        const R previous = Input(n.fpsr_in, A::t0);
        const auto& location = *plan_.locations[n.fpsr_out];
        const R fpsr = location.kind == LocationKind::kGpr ? Physical(location.index) : A::t1;
        as_.Or(fpsr, A::t1, previous);
        Write(location, fpsr);
      }
    }
    if (output) {
      if (!result_width) {
        const R out = output->kind == LocationKind::kGpr ? Physical(output->index) : A::t0;
        as_.Movfr2grD(out, d);
        if (f.int_width == 32) as_.BstrpickD(out, out, 31, 0);
        if (output->kind != LocationKind::kGpr) Write(*output, out);
      } else if (result_width == 32) {
        WriteLowVector(*output, d, 32);
      } else if (result_width == 64 || result_width == 1) {
        WriteLowVector(*output, d, 64);  // scalar D or a 64-bit vector
      } else {
        WriteVector(*output, d);
      }
    }
    return true;
  }
  bool NativePairwise(const Node& n, A::Label* slow) {
    if (!params_.enable_native_fp || !NativePairShape(n)) return false;
    const auto& f = n.fp;
    BranchIfSpecialFpcr(n, slow);
    EnsureFpEnvironment(n.fpcr_in);
    const bool single = n.width == 32;
    const auto op = f.operation;
    const bool nan_guard = op == FpOperation::kMax || op == FpOperation::kMin;
    auto vector_op = [&](V dst, V a, V b) {
      if (op == FpOperation::kAdd)
        single ? as_.VfaddS(dst, a, b) : as_.VfaddD(dst, a, b);
      else if (op == FpOperation::kMax || op == FpOperation::kMaxNum)
        single ? as_.VfmaxS(dst, a, b) : as_.VfmaxD(dst, a, b);
      else
        single ? as_.VfminS(dst, a, b) : as_.VfminD(dst, a, b);
    };
    auto scalar_op = [&](V dst, V a, V b) {
      if (op == FpOperation::kAdd)
        single ? as_.FaddS(dst, a, b) : as_.FaddD(dst, a, b);
      else if (op == FpOperation::kMax || op == FpOperation::kMaxNum)
        single ? as_.FmaxS(dst, a, b) : as_.FmaxD(dst, a, b);
      else
        single ? as_.FminS(dst, a, b) : as_.FminD(dst, a, b);
    };
    auto vector_guard = [&](V a, V b) {
      if (!nan_guard) return;
      single ? as_.VfcmpCunS(A::vr4, a, b) : as_.VfcmpCunD(A::vr4, a, b);
      as_.VsetnezV(0, A::vr4);
      as_.Movcf2gr(A::t0, 0);
      as_.Bnez(A::t0, *slow);
    };
    const bool status = plan_.locations[n.fpsr_out].has_value() && !lazy_fpsr_;
    const V d = A::vr3;
    const V a = VectorInput(n.inputs[0], A::vr0);
    unsigned zero_from = 128;  // Result bits above this are zero.
    if (f.reduction) {
      // max(max(e0,e1), max(e2,e3)); duplicated lanes raise identical flags.
      as_.VpickevW(A::vr1, a, a);
      as_.VpickodW(A::vr2, a, a);
      vector_guard(A::vr1, A::vr2);
      vector_op(A::vr1, A::vr1, A::vr2);
      if (status) as_.Movfcsr2gr(A::t1);
      as_.VbsrlV(A::vr2, A::vr1, 4);
      scalar_op(d, A::vr1, A::vr2);
      zero_from = 32;
    } else if (f.lanes == 1) {
      // Scalar pair of the low two lanes.
      as_.VbsrlV(A::vr1, a, n.width / 8);
      if (nan_guard) {
        single ? as_.FcmpCunS(a, A::vr1) : as_.FcmpCunD(a, A::vr1);
        as_.Movcf2gr(A::t0);
        as_.Bnez(A::t0, *slow);
      }
      scalar_op(d, a, A::vr1);
      zero_from = n.width;
    } else {
      const V b = VectorInput(n.inputs[1], A::vr1);
      if (single && f.lanes == 2) {
        // 2S: [n0,n1,m0,m1] -> [n0+n1, m0+m1], upper half zero.
        as_.VilvlD(A::vr2, b, a);
        as_.VpickevW(A::vr0, A::vr2, A::vr2);
        as_.VpickodW(A::vr1, A::vr2, A::vr2);
        zero_from = 64;
      } else if (single) {
        as_.VpickevW(A::vr2, b, a);
        as_.VpickodW(A::vr1, b, a);
        as_.VorV(A::vr0, A::vr2, A::vr2);
      } else {
        as_.VpickevD(A::vr2, b, a);
        as_.VpickodD(A::vr1, b, a);
        as_.VorV(A::vr0, A::vr2, A::vr2);
      }
      vector_guard(A::vr0, A::vr1);
      vector_op(d, A::vr0, A::vr1);
    }
    // Union of the Causes of every host FP operation above (eager FPSR).
    if (status) {
      if (f.reduction) {
        as_.Movfcsr2gr(A::t0);
        as_.Or(A::t1, A::t1, A::t0);
      } else {
        as_.Movfcsr2gr(A::t1);
      }
    }
    if (const auto& output = plan_.locations[n.output]) {
      if (zero_from == 32 || zero_from == 64)
        WriteLowVector(*output, d, zero_from);
      else
        WriteVector(*output, d);
    }
    if (plan_.locations[n.fpsr_out]) {
      if (lazy_fpsr_) {
        Copy(*plan_.locations[n.fpsr_in], *plan_.locations[n.fpsr_out]);
      } else {
        as_.BitrevW(A::t1, A::t1);
        as_.BstrpickD(A::t1, A::t1, 7, 3);
        const R previous = Input(n.fpsr_in, A::t0);
        const auto& location = *plan_.locations[n.fpsr_out];
        const R fpsr = location.kind == LocationKind::kGpr ? Physical(location.index) : A::t1;
        as_.Or(fpsr, A::t1, previous);
        Write(location, fpsr);
      }
    }
    return true;
  }
  bool NativeFloat(const Node& n, A::Label* slow) {
    if (!params_.enable_native_fp || !NativeFloatShape(n)) return false;
    const auto& f = n.fp;
    const auto op = f.operation;
    switch (op) {
      case FpOperation::kAdd:
      case FpOperation::kSub:
      case FpOperation::kMul:
      case FpOperation::kDiv:
      case FpOperation::kSqrt:
      case FpOperation::kMaxNum:
      case FpOperation::kMinNum:
      case FpOperation::kMax:
      case FpOperation::kMin:
      case FpOperation::kFma:
      case FpOperation::kFms:
      case FpOperation::kAbs:
      case FpOperation::kNeg:
        break;
      default:
        return false;
    }
    const bool unary =
        op == FpOperation::kSqrt || op == FpOperation::kAbs || op == FpOperation::kNeg;
    const bool bitwise = op == FpOperation::kAbs || op == FpOperation::kNeg;
    const bool fused = op == FpOperation::kFma || op == FpOperation::kFms;
    if (f.indexed && unary) return false;
    const bool single = n.width == 32;
    const bool vector = f.lanes > 1;
    const bool half_vector = vector && f.lanes * n.width == 64;
    if (vector && f.lanes * n.width != 128 && !half_vector) return false;
    BranchIfSpecialFpcr(n, slow);
    if (!bitwise) EnsureFpEnvironment(n.fpcr_in);
    const unsigned count = unary ? 1 : fused ? 3 : 2;
    std::array<V, 3> in{A::vr0, A::vr1, A::vr2};
    for (unsigned i = 0; i < count; ++i) in[i] = VectorInput(n.inputs[i], in[i]);
    if (f.indexed) {
      if (vector) {
        if (single)
          as_.VreplveiW(A::vr1, in[1], f.element);
        else
          as_.VreplveiD(A::vr1, in[1], f.element);
      } else {
        as_.VbsrlV(A::vr1, in[1], f.element * (n.width / 8));
      }
      in[1] = A::vr1;
    }
    if (half_vector) {
      // ARM ignores the upper 64 bits; clear them so they raise no flags.
      static constexpr V kScratch[3] = {A::vr0, A::vr1, A::vr2};
      for (unsigned i = 0; i < count; ++i) {
        as_.VbsllV(kScratch[i], in[i], 8);
        as_.VbsrlV(kScratch[i], kScratch[i], 8);
        in[i] = kScratch[i];
      }
    }
    V a = in[0], b = in[1], c = in[2];
    // Documented deviations go to the exact path before anything is written.
    // enable_fast_nan accepts the host NaN of an FMA with a NaN addend.
    if (op == FpOperation::kMax || op == FpOperation::kMin || (fused && !params_.enable_fast_nan)) {
      const V x = fused ? c : a, y = fused ? c : b;
      if (vector) {
        if (single)
          as_.VfcmpCunS(A::vr4, x, y);
        else
          as_.VfcmpCunD(A::vr4, x, y);
        as_.VsetnezV(0, A::vr4);
        as_.Movcf2gr(A::t0, 0);
      } else {
        if (single)
          as_.FcmpCunS(x, y);
        else
          as_.FcmpCunD(x, y);
        as_.Movcf2gr(A::t0);
      }
      as_.Bnez(A::t0, *slow);
    }
    // FMSUB/FMLS/FNMADD/FNMSUB: ARM applies FPNeg to the operands (NaN sign
    // included) before one fused multiply-add, so a sign flip is exact.
    if (op == FpOperation::kFms) {
      single ? as_.VbitreviW(A::vr0, a, 31) : as_.VbitreviD(A::vr0, a, 63);
      a = A::vr0;
    }
    if (fused && f.negate_addend) {
      single ? as_.VbitreviW(A::vr2, c, 31) : as_.VbitreviD(A::vr2, c, 63);
      c = A::vr2;
    }
    // Every guard has run; a full vector result may target its register, and
    // so may a scalar one that keeps a stale upper part (lazy_fp_upper).
    const bool lazy_result = !vector && !fz_mode_ && DirtyBits(n.output);
    const V d = vector && !half_vector ? VectorResult(n.output, A::vr3)
                : lazy_result          ? VectorPhysical(plan_.locations[n.output]->index)
                                       : A::vr3;
    switch (op) {
      case FpOperation::kAdd:
        vector ? (single ? as_.VfaddS(d, a, b) : as_.VfaddD(d, a, b))
               : (single ? as_.FaddS(d, a, b) : as_.FaddD(d, a, b));
        break;
      case FpOperation::kSub:
        vector ? (single ? as_.VfsubS(d, a, b) : as_.VfsubD(d, a, b))
               : (single ? as_.FsubS(d, a, b) : as_.FsubD(d, a, b));
        break;
      case FpOperation::kMul:
        vector ? (single ? as_.VfmulS(d, a, b) : as_.VfmulD(d, a, b))
               : (single ? as_.FmulS(d, a, b) : as_.FmulD(d, a, b));
        break;
      case FpOperation::kDiv:
        vector ? (single ? as_.VfdivS(d, a, b) : as_.VfdivD(d, a, b))
               : (single ? as_.FdivS(d, a, b) : as_.FdivD(d, a, b));
        break;
      case FpOperation::kSqrt:
        vector ? (single ? as_.VfsqrtS(d, a) : as_.VfsqrtD(d, a))
               : (single ? as_.FsqrtS(d, a) : as_.FsqrtD(d, a));
        break;
      case FpOperation::kMaxNum:
      case FpOperation::kMax:
        vector ? (single ? as_.VfmaxS(d, a, b) : as_.VfmaxD(d, a, b))
               : (single ? as_.FmaxS(d, a, b) : as_.FmaxD(d, a, b));
        break;
      case FpOperation::kMinNum:
      case FpOperation::kMin:
        vector ? (single ? as_.VfminS(d, a, b) : as_.VfminD(d, a, b))
               : (single ? as_.FminS(d, a, b) : as_.FminD(d, a, b));
        break;
      case FpOperation::kFma:
      case FpOperation::kFms:
        vector ? (single ? as_.VfmaddS(d, a, b, c) : as_.VfmaddD(d, a, b, c))
               : (single ? as_.FmaddS(d, a, b, c) : as_.FmaddD(d, a, b, c));
        break;
      case FpOperation::kAbs:
        single ? as_.VbitclriW(d, a, 31) : as_.VbitclriD(d, a, 63);
        break;
      case FpOperation::kNeg:
        single ? as_.VbitreviW(d, a, 31) : as_.VbitreviD(d, a, 63);
        break;
      default:
        UNREACHABLE();
    }
    // Cause[28:24] belongs to this single operation; capture it immediately.
    // Lazy FPSR leaves it in host Flags for the region exit instead.
    if (!bitwise && !lazy_fpsr_ && plan_.locations[n.fpsr_out]) as_.Movfcsr2gr(A::t1);
    NativeFloatResult(n, d, vector, half_vector, bitwise);
    return true;
  }
  // Writes the result `d` of a native FP node and, unless `bitwise`, folds the
  // host Cause the caller captured in t1 into FPSR (or leaves it to lazy FPSR).
  void NativeFloatResult(const Node& n, V d, bool vector, bool half_vector, bool bitwise) {
    if (const auto& output = plan_.locations[n.output]) {
      if (!vector && !fz_mode_ && DirtyBits(n.output)) {
        // lazy_fp_upper: the low bits are the result, the rest may stay.
        const V dst = VectorPhysical(output->index);
        if (d != dst) as_.VorV(dst, d, d);
      } else if (!vector) {
        WriteLowVector(*output, d, n.width);
      } else if (half_vector && params_.enable_fp_result_insert) {
        WriteLowVector(*output, d, 64);
      } else {
        if (half_vector) {
          as_.VbsllV(d, d, 8);
          as_.VbsrlV(d, d, 8);
        }
        WriteVector(*output, d);
      }
    }
    if (plan_.locations[n.fpsr_out]) {
      if (bitwise || lazy_fpsr_) {
        Copy(*plan_.locations[n.fpsr_in], *plan_.locations[n.fpsr_out]);
      } else {
        as_.BitrevW(A::t1, A::t1);
        as_.BstrpickD(A::t1, A::t1, 7, 3);
        const R previous = Input(n.fpsr_in, A::t0);
        const auto& location = *plan_.locations[n.fpsr_out];
        const R status = location.kind == LocationKind::kGpr ? Physical(location.index) : A::t1;
        as_.Or(status, A::t1, previous);
        Write(location, status);
      }
    }
  }
  // enable_native_fp_step: FRECPS and FRSQRTS. ARM (FPRecipStepFused,
  // FPRSqrtStepFused) negates the first operand, NaN sign included, then
  // rounds 2 - a*b, or (3 - a*b)/2, once. That is one FMA of -a, or of the
  // exactly halved -a/2 against 1.5, except where ARM returns 2.0 or 1.5 for
  // 0 * infinity (either order, any signs, no exception). FRSQRTS also needs
  // -a/2 exact: `a` zero, infinite, NaN or normal with a biased exponent of 2
  // or more. Other lanes, and with exact NaN handling NaN operands of FRSQRTS
  // (halving quiets an sNaN `a` first, changing which NaN wins), take the
  // exact path before any host FP operation runs. FRECPS keeps ARM's NaN
  // selection: its addend is never NaN.
  //
  // enable_fast_estimate: FRECPE/FRSQRTE as the host's full-precision
  // reciprocal and reciprocal square root. Zero, infinity, negative and NaN
  // inputs match ARM's results (and DZC/IOC); ordinary results are more
  // accurate than ARM's 8-bit estimate, so their bits differ, and FPSR may
  // additionally show IXC (and UFC/OFC near the range limits).
  bool NativeReciprocal(const Node& n, A::Label* slow) {
    if (!params_.enable_native_fp ||
        !NativeReciprocalShape(n, params_.enable_native_fp_step, params_.enable_fast_estimate))
      return false;
    const auto& f = n.fp;
    const auto op = f.operation;
    const bool step = op == FpOperation::kRecps || op == FpOperation::kRsqrts;
    const bool rsqrt = op == FpOperation::kRsqrts || op == FpOperation::kRsqrte;
    const bool single = n.width == 32;
    const bool vector = f.lanes > 1;
    const bool half_vector = vector && f.lanes * n.width == 64;
    BranchIfSpecialFpcr(n, slow);
    EnsureFpEnvironment(n.fpcr_in);
    V a = VectorInput(n.inputs[0], A::vr0);
    V b = step ? VectorInput(n.inputs[1], A::vr1) : a;
    if (half_vector) {
      // ARM ignores the upper 64 bits. Steps clear them (0 * 0 + c raises
      // nothing); estimates repeat the low half, whose flags are the guest's
      // anyway, since a reciprocal of zero raises DZC.
      if (step) {
        as_.VbsllV(A::vr0, a, 8);
        as_.VbsrlV(A::vr0, A::vr0, 8);
      } else {
        as_.VreplveiD(A::vr0, a, 0);
      }
      if (step) {
        as_.VbsllV(A::vr1, b, 8);
        as_.VbsrlV(A::vr1, A::vr1, 8);
        b = A::vr1;
      }
      a = A::vr0;
    }
    if (!step) {
      const V d = vector && !half_vector ? VectorResult(n.output, A::vr3) : A::vr3;
      if (vector)
        rsqrt ? (single ? as_.VfrsqrtS(d, a) : as_.VfrsqrtD(d, a))
              : (single ? as_.VfrecipS(d, a) : as_.VfrecipD(d, a));
      else
        rsqrt ? (single ? as_.FrsqrtS(d, a) : as_.FrsqrtD(d, a))
              : (single ? as_.FrecipS(d, a) : as_.FrecipD(d, a));
      if (!lazy_fpsr_ && plan_.locations[n.fpsr_out]) as_.Movfcsr2gr(A::t1);
      NativeFloatResult(n, d, vector, half_vector, false);
      return true;
    }
    {
      // vr2 = lanes needing the exact path. FCLASS bits: 2 -inf, 5 -0,
      // 6 +inf, 9 +0. After c |= c >> 4 bit 2 means infinite and bit 5
      // zero; 0 * infinity is bit 2 of c & c >> 3 for the operands' union.
      single ? as_.VfclassS(A::vr2, a) : as_.VfclassD(A::vr2, a);
      single ? as_.VfclassS(A::vr4, b) : as_.VfclassD(A::vr4, b);
      as_.VorV(A::vr2, A::vr2, A::vr4);
      as_.VsrliW(A::vr4, A::vr2, 4);
      as_.VorV(A::vr2, A::vr2, A::vr4);
      as_.VsrliW(A::vr4, A::vr2, 3);
      as_.VandV(A::vr2, A::vr2, A::vr4);
      as_.VandiB(A::vr2, A::vr2, 4);
      if (op == FpOperation::kRsqrts) {
        // Nonzero `a` with a biased exponent below 2 (vr3 is free until the
        // result is computed).
        if (single) {
          as_.VslliW(A::vr4, a, 1);
          as_.VseqiW(A::vr3, A::vr4, 0);
          as_.VsrliW(A::vr4, A::vr4, 24);
          as_.VsltiWu(A::vr4, A::vr4, 2);
        } else {
          as_.VslliD(A::vr4, a, 1);
          as_.VseqiD(A::vr3, A::vr4, 0);
          as_.VsrliD(A::vr4, A::vr4, 53);
          as_.VsltiDu(A::vr4, A::vr4, 2);
        }
        as_.VandnV(A::vr4, A::vr3, A::vr4);
        as_.VorV(A::vr2, A::vr2, A::vr4);
        if (!params_.enable_fast_nan && vector) {
          single ? as_.VfcmpCunS(A::vr4, a, b) : as_.VfcmpCunD(A::vr4, a, b);
          as_.VorV(A::vr2, A::vr2, A::vr4);
        }
      }
      if (vector) {
        // Cleared upper lanes of a 64-bit vector are +0 and pass.
        as_.VsetnezV(0, A::vr2);
        as_.Movcf2gr(A::t0, 0);
      } else {
        // Scalars: only lane 0 counts (FCLASS raises nothing for the rest).
        as_.Movfr2grD(A::t0, A::vr2);
        if (single) as_.BstrpickD(A::t0, A::t0, 31, 0);
        if (op == FpOperation::kRsqrts && !params_.enable_fast_nan) {
          single ? as_.FcmpCunS(a, b) : as_.FcmpCunD(a, b);
          as_.Movcf2gr(A::t1);
          as_.Or(A::t0, A::t0, A::t1);
        }
      }
      as_.Bnez(A::t0, *slow);
    }
    // vr4 = -a (then -a/2 for FRSQRTS), vr2 = the addend.
    single ? as_.VbitreviW(A::vr4, a, 31) : as_.VbitreviD(A::vr4, a, 63);
    const uint64_t addend = op == FpOperation::kRsqrts
                                ? (single ? 0x3fc00000u : 0x3ff8000000000000ull)
                                : (single ? 0x40000000u : 0x4000000000000000ull);
    as_.LiOptimized(A::t0, addend);
    single ? as_.Vreplgr2vrW(A::vr2, A::t0) : as_.Vreplgr2vrD(A::vr2, A::t0);
    if (op == FpOperation::kRsqrts) {
      // `a` is dead from here on; vr0 is at most its scratch copy.
      as_.LiOptimized(A::t0, single ? 0x3f000000u : 0x3fe0000000000000ull);
      single ? as_.Vreplgr2vrW(A::vr0, A::t0) : as_.Vreplgr2vrD(A::vr0, A::t0);
      vector ? (single ? as_.VfmulS(A::vr4, A::vr4, A::vr0) : as_.VfmulD(A::vr4, A::vr4, A::vr0))
             : (single ? as_.FmulS(A::vr4, A::vr4, A::vr0) : as_.FmulD(A::vr4, A::vr4, A::vr0));
    }
    // Every guard has run; a full vector result may target its register.
    const V d = vector && !half_vector ? VectorResult(n.output, A::vr3) : A::vr3;
    vector ? (single ? as_.VfmaddS(d, A::vr4, b, A::vr2) : as_.VfmaddD(d, A::vr4, b, A::vr2))
           : (single ? as_.FmaddS(d, A::vr4, b, A::vr2) : as_.FmaddD(d, A::vr4, b, A::vr2));
    if (!lazy_fpsr_ && plan_.locations[n.fpsr_out]) as_.Movfcsr2gr(A::t1);
    NativeFloatResult(n, d, vector, half_vector, false);
    return true;
  }
  // The exact path unless the guest's IXC is set: in the FPSR value, or,
  // with lazy or deferred Flags, pending in host Flags (both are guest
  // exceptions there). IXC is sticky, so one more inexact cannot change it.
  void BranchUnlessInexactKnown(const Node& n, A::Label* slow) {
    auto* inexact_known = as_.MakeLabel();
    const R fpsr = Input(n.fpsr_in, A::t0);
    as_.Andi(A::t0, fpsr, 0x10);  // IXC
    if (lazy_fpsr_ || deferred_fpsr_) {
      as_.Bnez(A::t0, *inexact_known);
      as_.Movfcsr2gr(A::t0);
      as_.BstrpickD(A::t0, A::t0, 16, 16);  // Host Flag I
    }
    as_.Beqz(A::t0, *slow);
    as_.Bind(inexact_known);
  }
  // The exact path unless FPCR.RMode is RN, in which host FCSR then rounds.
  void BranchUnlessRoundToNearest(const Node& n, A::Label* slow) {
    const R control = Input(n.fpcr_in, A::t0);
    as_.BstrpickD(A::t0, control, 23, 22);
    as_.Bnez(A::t0, *slow);
  }
  // enable_native_ties_away, before FCVTAS/FCVTAU: see TiesAwayBias.
  void TiesAwayGuards(const Node& n, A::Label* slow) {
    BranchUnlessRoundToNearest(n, slow);
    BranchUnlessInexactKnown(n, slow);
  }
  // enable_native_ties_away: ARM's ties-away rounding (FRINTA, FCVTAS,
  // FCVTAU) has no LoongArch mode. Truncating x + copysign(c, x), with c the
  // largest value below 0.5 (0x3fdfffffffffffff, or 0x3effffff for single)
  // and the sum rounded to nearest even, rounds every finite x to the nearest
  // integer with ties away from zero. A tie k + 0.5 sums to k + 1 - (0.5 - c),
  // which rounds to k + 1 (exactly halfway below 1, where 1 is even; nearer
  // above), and a value below a tie stays below k + 1. Integers, values
  // without a fraction, infinities and zeros keep their value and sign; a
  // NaN is quieted with IOC for sNaN, as ARM's. The sum also raises IXC where
  // ARM need not, so the callers require IXC to be set already and RMode RN
  // (BranchUnlessInexactKnown, BranchUnlessRoundToNearest). Returns vr2;
  // `scalar` adds the low element only (the other lanes are not cleared).
  V TiesAwayBias(V in, bool single, bool scalar) {
    single ? as_.VsrliW(A::vr2, in, 31) : as_.VsrliD(A::vr2, in, 63);
    single ? as_.VslliW(A::vr2, A::vr2, 31) : as_.VslliD(A::vr2, A::vr2, 63);
    as_.LiOptimized(A::t0, single ? 0x3effffffu : 0x3fdfffffffffffffull);
    single ? as_.Vreplgr2vrW(A::vr1, A::t0) : as_.Vreplgr2vrD(A::vr1, A::t0);
    as_.VorV(A::vr2, A::vr2, A::vr1);
    if (scalar)
      single ? as_.FaddS(A::vr2, in, A::vr2) : as_.FaddD(A::vr2, in, A::vr2);
    else
      single ? as_.VfaddS(A::vr2, in, A::vr2) : as_.VfaddD(A::vr2, in, A::vr2);
    return A::vr2;
  }
  // enable_native_fp_round: FRINTN/P/M/Z (vfrintr{ne,p,m,z}), FRINTI and
  // FRINTX (vfrint in the guest mode, which host FCSR holds here). The values
  // and IOC (sNaN) match ARM, but LoongArch also raises inexact, which only
  // FRINTX does on ARM. Every other form therefore runs natively only when
  // the guest's IXC is already set: in the FPSR value, or, with lazy or
  // deferred Flags, pending in host Flags (both are guest exceptions there).
  // IXC is sticky, so one more inexact cannot change it; otherwise the exact
  // path runs.
  bool NativeRound(const Node& n, A::Label* slow) {
    if (!params_.enable_native_fp ||
        !NativeRoundShape(n, params_.enable_native_fp_round, params_.enable_native_ties_away))
      return false;
    const auto& f = n.fp;
    const bool single = n.width == 32;
    const bool vector = f.lanes > 1;
    const bool half_vector = vector && f.lanes * n.width == 64;
    BranchIfSpecialFpcr(n, slow);
    // FRINTA: the IXC test below covers the bias as well.
    if (f.rounding == 4) BranchUnlessRoundToNearest(n, slow);
    EnsureFpEnvironment(n.fpcr_in);
    if (!f.exact) BranchUnlessInexactKnown(n, slow);
    V in = VectorInput(n.inputs[0], A::vr0);
    if (!vector || half_vector) {
      // Ignored lanes become +0, which rounds without exceptions.
      const unsigned keep = vector ? 8 : n.width / 8;
      as_.VbsllV(A::vr0, in, 16 - keep);
      as_.VbsrlV(A::vr0, A::vr0, 16 - keep);
      in = A::vr0;
    }
    const V d = vector && !half_vector ? VectorResult(n.output, A::vr3) : A::vr3;
    switch (f.rounding) {
      case 4:
        // Ignored lanes become c, which truncates to +0.
        in = TiesAwayBias(in, single, false);
        // Non-lazy FPSR: Cause holds the latest instruction's exceptions only,
        // and an sNaN's IOC comes from the addition (merged below).
        if (!lazy_fpsr_ && plan_.locations[n.fpsr_out]) as_.Movfcsr2gr(A::t1);
        single ? as_.VfrintrzS(d, in) : as_.VfrintrzD(d, in);
        break;
      case 0:
        single ? as_.VfrintrneS(d, in) : as_.VfrintrneD(d, in);
        break;
      case 1:
        single ? as_.VfrintrpS(d, in) : as_.VfrintrpD(d, in);
        break;
      case 2:
        single ? as_.VfrintrmS(d, in) : as_.VfrintrmD(d, in);
        break;
      case 3:
        single ? as_.VfrintrzS(d, in) : as_.VfrintrzD(d, in);
        break;
      default:
        single ? as_.VfrintS(d, in) : as_.VfrintD(d, in);
        break;
    }
    if (!lazy_fpsr_ && plan_.locations[n.fpsr_out]) {
      if (f.rounding == 4) {
        as_.Movfcsr2gr(A::t0);
        as_.Or(A::t1, A::t1, A::t0);
      } else {
        as_.Movfcsr2gr(A::t1);
      }
    }
    NativeFloatResult(n, d, vector, half_vector, false);
    return true;
  }
  // enable_native_fp_vconvert. FCVTN narrows its source into both halves
  // (the same exceptions twice) and keeps the low one; FCVTN2 packs that half
  // above the low half of the old destination (inputs[2]).
  bool NativeVectorConvert(const Node& n, A::Label* slow) {
    if (!params_.enable_native_fp ||
        !NativeVectorConvertShape(n, params_.enable_native_fp_vconvert))
      return false;
    const auto& f = n.fp;
    BranchIfSpecialFpcr(n, slow);
    EnsureFpEnvironment(n.fpcr_in);
    const V src = VectorInput(n.inputs[0], A::vr0);
    const bool status = !lazy_fpsr_ && plan_.locations[n.fpsr_out];
    if (n.width == 32) {
      const V d = VectorResult(n.output, A::vr3);
      f.high ? as_.VfcvthDS(d, src) : as_.VfcvtlDS(d, src);
      if (status) as_.Movfcsr2gr(A::t1);
      NativeFloatResult(n, d, true, false, false);
    } else if (!f.high) {
      as_.VfcvtSD(A::vr3, src, src);
      if (status) as_.Movfcsr2gr(A::t1);
      NativeFloatResult(n, A::vr3, true, true, false);  // Low half, upper cleared.
    } else {
      as_.VfcvtSD(A::vr2, src, src);
      if (status) as_.Movfcsr2gr(A::t1);
      const V old = VectorInput(n.inputs[2], A::vr1);
      const V d = VectorResult(n.output, A::vr3);
      as_.VpackevD(d, A::vr2, old);
      NativeFloatResult(n, d, true, false, false);
    }
    return true;
  }
  void Float(const Node& n, const Block& block) {
    auto* done = as_.MakeLabel();
    auto* slow = as_.MakeLabel();
    auto* special = special_fallback_ ? as_.MakeLabel() : nullptr;
    special_fpcr_target_ = special;
    const bool native = NativeCompare(n, slow) || NativeConvert(n, slow) ||
                        NativePairwise(n, slow) || NativeFloat(n, slow) ||
                        NativeReciprocal(n, slow) || NativeRound(n, slow) ||
                        NativeVectorConvert(n, slow);
    special_fpcr_target_ = nullptr;
    if (native && special) {
      FpSpecialSite site{&n, special, slow, done};
      if (fz_share_) PlanFzGuards(n, &site.fz);
      fp_special_sites_.push_back(site);
    }
    const bool fast = native || GuardedFloat(n, *done, slow);
    if (!fast) as_.B(*slow);
    // Successful arithmetic falls through into the next guest operation.
    // Staging/caller saves and precise helper dispatch live in the cold area.
    as_.Bind(done);
    fp_call_sites_.push_back({&n, &block, slow, done});
    known_fpcr_ = n.fpcr_in;
    // Native FP code and the exact leaves (generated bodies, shared helpers and
    // the C++ they call) never execute LBT instructions, so the eflags of an
    // earlier flag-setting node survive. FCMP results are distinct SSA values
    // and never match hardware_flags_.
    if (!params_.enable_lbt_across_fp) hardware_flags_ = kInvalid;
  }
  // t0 = FPCR special-mode bits of `n`'s FPCR, for an exact-leaf call.
  void LeafSpecialBits(const Node& n) {
    if (fpcr_flag_) {
      as_.Andi(A::t0, kFpcrFlag, 0x703);
    } else {
      const R control = Input(n.fpcr_in, A::t1);
      as_.RotriW(A::t0, control, 24);
      as_.Andi(A::t0, A::t0, 0x703);
    }
  }
  void FloatSlow(const Node& n, const Block& block) {
    const int base = FpBase();
    // Exact leaves report their own exceptions through FPSR SSA; their host
    // helper operations must not add Flags that a later exit would fold.
    // Deferred Flags need no save in non-lazy regions: a leaf rewrites FCSR
    // (mode only) only when its rounding differs from FCSR, and with chained
    // FP mode that happens only after an MSR FPCR in the region, which
    // settled pending Flags at entry and cleared later ones. The FCSR write
    // of a restore serializes the FP pipeline: hot leaves cost up to 25%.
    // enable_native_fz folds host Flags under FZ alone, which the leaf must
    // then not touch either; ordinary FPCRs skip this save and its restore.
    A::Label* fcsr_saved = nullptr;
    if (!lazy_fpsr_ && native_fz_) {
      fcsr_saved = as_.MakeLabel();
      LeafSpecialBits(n);
      as_.Beqz(A::t0, *fcsr_saved);
    }
    if (lazy_fpsr_ || fcsr_saved) {
      as_.Movfcsr2gr(A::t0);
      as_.StD(A::t0, A::sp, base + 320);
    }
    if (fcsr_saved) as_.Bind(fcsr_saved);
    // Stage sources before overwriting any allocated register: destination may
    // alias any guest operand and both outputs can be independently dead/spilled.
    for (unsigned i = 0; i < 3; ++i) {
      ReadVector(*plan_.locations[n.inputs[i]], A::vr0);
      // lazy_fp_upper: the leaf sees whole operands.
      if (unsigned bits = DirtyBits(n.inputs[i])) ClearUpper(A::vr0, bits);
      as_.Vst(A::vr0, A::sp, base + 192 + i * 16);
    }
    Read(*plan_.locations[n.fpcr_in], A::t0);
    as_.StW(A::t0, A::sp, base + 256);
    Read(*plan_.locations[n.fpsr_in], A::t0);
    as_.StW(A::t0, A::sp, base + 264);
    // Source staging is complete. Preserve only values needed after this call;
    // dead inputs and as-yet uncomputed outputs do not own a live register.
    std::array<bool, 7> scalar_live{};
    std::array<bool, 8> vector_live{};
    for (unsigned i = 0; i < 7; ++i) {
      scalar_live[i] =
          PreserveRegister(kRegisters[8 + i].GetPhysicalIndex(), Type::kI64, n, block, false);
      if (scalar_live[i]) as_.StD(kRegisters[8 + i], A::sp, base + i * 8);
    }
    for (unsigned i = 0; i < 8; ++i) {
      vector_live[i] =
          PreserveRegister(kVectorRegisters[i].GetPhysicalIndex(), Type::kV128, n, block, false);
      if (vector_live[i]) as_.Vst(kVectorRegisters[i], A::sp, base + 64 + i * 16);
    }
    as_.StD(A::ra, A::sp, base + 280);
    // Symbolic AOT compilation records only the stable key; no executable leaf
    // is generated until the target process binds this unit.
    const auto [key, helper] = SharedFpBinding(n);
    if (key && (params_.symbolic_references || helper)) {
      // a7 is otherwise preserved by precise FP leaves. Save its allocated
      // value in the unused 8-byte gap before the vector-save area.
      as_.StD(A::a7, A::sp, base + 56);
      as_.AddiD(A::a7, A::sp, base);
      Reference(A::t0, helper, CodeReferenceKind::kSharedFpHelper, key);
      as_.Jirl(A::ra, A::t0, 0);
      as_.LdD(A::a7, A::sp, base + 56);
    } else {
      auto it = std::find_if(fp_bodies_.begin(), fp_bodies_.end(), [&](const auto& b) {
        return b.descriptor == n.fp && b.width == n.width;
      });
      A::Label* label;
      if (it == fp_bodies_.end()) {
        label = as_.MakeLabel();
        fp_bodies_.push_back({n.fp, n.width, label});
      } else
        label = it->label;
      as_.Bl(*label);
    }
    as_.LdD(A::ra, A::sp, base + 280);
    for (unsigned i = 0; i < 7; ++i)
      if (scalar_live[i]) as_.LdD(kRegisters[8 + i], A::sp, base + i * 8);
    for (unsigned i = 0; i < 8; ++i)
      if (vector_live[i]) as_.Vld(kVectorRegisters[i], A::sp, base + 64 + i * 16);
    if (lazy_fpsr_) {
      as_.LdD(A::t0, A::sp, base + 320);
      as_.Movgr2fcsr(A::t0);
    } else if (fcsr_saved) {
      auto* restored = as_.MakeLabel();
      as_.LdWU(A::t0, A::sp, base + 256);  // The staged FPCR.
      as_.RotriW(A::t0, A::t0, 24);
      as_.Andi(A::t0, A::t0, 0x703);
      as_.Beqz(A::t0, *restored);
      as_.LdD(A::t0, A::sp, base + 320);
      as_.Movgr2fcsr(A::t0);
      as_.Bind(restored);
    }
    if (plan_.locations[n.output]) {
      if (n.fp.general) {
        as_.LdD(A::t0, A::sp, base + 240);
        Write(*plan_.locations[n.output], A::t0);
      } else {
        as_.Vld(A::vr0, A::sp, base + 240);
        WriteVector(*plan_.locations[n.output], A::vr0);
      }
    }
    if (plan_.locations[n.fpsr_out]) {
      as_.LdWU(A::t0, A::sp, base + 264);
      Write(*plan_.locations[n.fpsr_out], A::t0);
    }
  }

  void Atomic(const Node& n, const Block& block, const std::optional<ValueLocation>& output) {
    const unsigned base =
        plan_.spill_bytes + 32 + (HasFloatingPoint(region_) ? kFpScratchBytes : 0);
    // This lowering owns t2..t8 temporarily. Save their current SSA values in
    // the activation and rewrite the recovery recipe before clobbering them.
    auto locations = plan_.locations;
    std::array<bool, 7> scalar_live{};
    const unsigned clobbered = n.access_bytes < 4 ? 0x7f : n.immediate == 0 ? 0x0b : 0x0a;
    for (unsigned i = 0; i < 7; ++i) {
      if (!(clobbered & (1u << i))) continue;
      const auto reg = kRegisters[8 + i];
      scalar_live[i] = PreserveRegister(reg.GetPhysicalIndex(), Type::kI64, n, block, true);
      if (!scalar_live[i]) continue;
      as_.StD(reg, A::sp, base + 8 * i);
      for (auto& loc : locations)
        if (loc && loc->kind == LocationKind::kGpr && loc->index == reg.GetPhysicalIndex())
          *loc = {LocationKind::kSpill, Type::kI64, base + 8 * i, {}};
    }
    auto record = LowerRecovery(region_,
                                n.snapshot,
                                locations,
                                1,
                                as_.pc(),
                                as_.pc() + 4,
                                {32, 32, frame_},
                                /*verified=*/true);
    CHECK(record);
    UseHomes(*record, n.snapshot);
    auto* recover = as_.MakeLabel();
    recoveries_.push_back({recover, *record});
    Read(*locations[n.inputs[0]], A::t0);
    as_.BstrpickD(A::t0, A::t0, 55, 0);
    Read(*locations[n.inputs[1]], A::t1);
    if (n.access_bytes < 4 || n.immediate == 0) Read(*locations[n.inputs[2]], A::t2);
    // An unaligned atomic must not be changed into a containing-word access.
    // Exit with its pre-instruction state for the established fault path.
    if (n.access_bytes > 1) {
      as_.Andi(A::t3, A::t0, n.access_bytes - 1);
      as_.Bnez(A::t3, *recover);
    }
    auto* retry = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    const bool cas = n.immediate == 0;
    const bool hardware_barrier = n.access_bytes >= 4 && !cas;
    // AM*_DB already orders both sides of the atomic access. LL/SC paths
    // retain full read/write ordering, without requiring access completion.
    if (!hardware_barrier) as_.Dbar(0x10);
    if (hardware_barrier) {
      if (n.immediate == 3) {
        as_.LiOptimized(A::t3, UINT64_MAX);
        as_.Xor(A::t1, A::t1, A::t3);
      }
      as_.SetRecoveryPoint(recover);
      const bool w = n.access_bytes == 4;
      switch (n.immediate) {
        case 1:
          w ? as_.AmswapDbW(A::t5, A::t1, A::t0) : as_.AmswapDbD(A::t5, A::t1, A::t0);
          break;
        case 2:
          w ? as_.AmaddDbW(A::t5, A::t1, A::t0) : as_.AmaddDbD(A::t5, A::t1, A::t0);
          break;
        case 3:
          w ? as_.AmandDbW(A::t5, A::t1, A::t0) : as_.AmandDbD(A::t5, A::t1, A::t0);
          break;
        case 4:
          w ? as_.AmxorDbW(A::t5, A::t1, A::t0) : as_.AmxorDbD(A::t5, A::t1, A::t0);
          break;
        case 5:
          w ? as_.AmorDbW(A::t5, A::t1, A::t0) : as_.AmorDbD(A::t5, A::t1, A::t0);
          break;
      }
      if (w) as_.BstrpickD(A::t5, A::t5, 31, 0);
    } else if (n.access_bytes < 4) {
      as_.LiOptimized(A::t7, n.access_bytes == 1 ? 255 : 65535);
      as_.And(A::t1, A::t1, A::t7);
      as_.And(A::t2, A::t2, A::t7);
      as_.Andi(A::t8, A::t0, 3);
      as_.SlliD(A::t8, A::t8, 3);
      as_.LiOptimized(A::t3, ~UINT64_C(3));
      as_.And(A::t0, A::t0, A::t3);
      as_.Bind(retry);
      as_.SetRecoveryPoint(recover);
      as_.LlW(A::t4, A::t0);
      as_.BstrpickD(A::t4, A::t4, 31, 0);
      as_.SrlW(A::t5, A::t4, A::t8);
      as_.And(A::t5, A::t5, A::t7);
      if (cas) {
        as_.Bne(A::t5, A::t1, *done);
        as_.Move(A::t6, A::t2);
      } else if (n.immediate == 1)
        as_.Move(A::t6, A::t1);
      else if (n.immediate == 2)
        as_.AddD(A::t6, A::t5, A::t1);
      else if (n.immediate == 3)
        as_.Andn(A::t6, A::t5, A::t1);
      else if (n.immediate == 4)
        as_.Xor(A::t6, A::t5, A::t1);
      else
        as_.Or(A::t6, A::t5, A::t1);
      as_.And(A::t6, A::t6, A::t7);
      as_.SllW(A::t6, A::t6, A::t8);
      as_.SllW(A::t3, A::t7, A::t8);
      as_.Andn(A::t3, A::t4, A::t3);
      as_.Or(A::t3, A::t3, A::t6);
      as_.SetRecoveryPoint(recover);
      as_.ScW(A::t3, A::t0);
      as_.Beqz(A::t3, *retry);
    } else {
      if (n.access_bytes == 4) {
        as_.BstrpickD(A::t1, A::t1, 31, 0);
        as_.BstrpickD(A::t2, A::t2, 31, 0);
      }
      as_.Bind(retry);
      as_.SetRecoveryPoint(recover);
      if (n.access_bytes == 4) {
        as_.LlW(A::t5, A::t0);
        as_.BstrpickD(A::t5, A::t5, 31, 0);
      } else
        as_.LlD(A::t5, A::t0);
      as_.Bne(A::t5, A::t1, *done);
      as_.Move(A::t3, A::t2);
      as_.SetRecoveryPoint(recover);
      if (n.access_bytes == 4)
        as_.ScW(A::t3, A::t0);
      else
        as_.ScD(A::t3, A::t0);
      as_.Beqz(A::t3, *retry);
    }
    as_.Bind(done);
    if (!hardware_barrier) as_.Dbar(0x10);
    as_.Move(A::t1, A::t5);
    for (unsigned i = 0; i < 7; ++i)
      if (scalar_live[i]) as_.LdD(kRegisters[8 + i], A::sp, base + 8 * i);
    if (output) Write(*output, A::t1);
  }

  void ExclusiveStore(const Node& n,
                      const Block& block,
                      const std::optional<ValueLocation>& output) {
    const unsigned base =
        plan_.spill_bytes + 32 + (HasFloatingPoint(region_) ? kFpScratchBytes : 0);
    auto locations = plan_.locations;
    std::array<bool, 7> scalar_live{};
    const unsigned clobbered = n.access_bytes < 4 ? 0x7f : n.access_bytes == 16 ? 0x3f : 0x2a;
    for (unsigned i = 0; i < 7; ++i) {
      if (!(clobbered & (1u << i))) continue;
      const auto reg = kRegisters[8 + i];
      scalar_live[i] = PreserveRegister(reg.GetPhysicalIndex(), Type::kI64, n, block, true);
      if (!scalar_live[i]) continue;
      as_.StD(reg, A::sp, base + 8 * i);
      for (auto& loc : locations)
        if (loc && loc->kind == LocationKind::kGpr && loc->index == reg.GetPhysicalIndex())
          *loc = {LocationKind::kSpill, Type::kI64, base + 8 * i, {}};
    }
    auto record = LowerRecovery(region_,
                                n.snapshot,
                                locations,
                                1,
                                as_.pc(),
                                as_.pc() + 4,
                                {32, 32, frame_},
                                /*verified=*/true);
    CHECK(record);
    UseHomes(*record, n.snapshot);
    auto* recover = as_.MakeLabel();
    recoveries_.push_back({recover, *record});
    auto* fail = as_.MakeLabel();
    auto* done = as_.MakeLabel();
    auto* retry = as_.MakeLabel();
    Read(*locations[n.inputs[0]], A::t0);
    Read(*locations[n.reservation_in[0]], A::t1);
    as_.Bne(A::t0, A::t1, *fail);
    as_.BstrpickD(A::t0, A::t0, 55, 0);
    if (n.access_bytes > 1) {
      as_.Andi(A::t3, A::t0, n.access_bytes - 1);
      as_.Bnez(A::t3, *recover);
    }
    Read(*locations[n.reservation_in[1]], A::t1);
    if (n.access_bytes == 16) Read(*locations[n.reservation_in[2]], A::t2);
    Read(*locations[n.inputs[1]], A::t3);
    if (n.access_bytes == 16) Read(*locations[n.inputs[2]], A::t4);
    // An acquire/full barrier in this block already orders the release if
    // only pure computations have occurred since it. Keep the post-store
    // full barrier for transitions to legacy code and RCsc store/load pairs.
    if (!memory_ordered_) as_.Dbar(0x10);
    if (n.access_bytes < 4) {
      as_.LiOptimized(A::t7, n.access_bytes == 1 ? 255 : 65535);
      as_.And(A::t1, A::t1, A::t7);
      as_.And(A::t3, A::t3, A::t7);
      as_.Andi(A::t8, A::t0, 3);
      as_.SlliD(A::t8, A::t8, 3);
      as_.LiOptimized(A::t2, ~UINT64_C(3));
      as_.And(A::t0, A::t0, A::t2);
      as_.Bind(retry);
      as_.SetRecoveryPoint(recover);
      as_.LlW(A::t5, A::t0);
      as_.BstrpickD(A::t5, A::t5, 31, 0);
      as_.SrlW(A::t6, A::t5, A::t8);
      as_.And(A::t6, A::t6, A::t7);
      as_.Bne(A::t6, A::t1, *fail);
      as_.SllW(A::t4, A::t3, A::t8);
      as_.SllW(A::t2, A::t7, A::t8);
      as_.Andn(A::t2, A::t5, A::t2);
      as_.Or(A::t2, A::t2, A::t4);
      as_.SetRecoveryPoint(recover);
      as_.ScW(A::t2, A::t0);
      as_.Beqz(A::t2, *retry);
    } else {
      if (n.access_bytes == 4) {
        as_.BstrpickD(A::t1, A::t1, 31, 0);
        as_.BstrpickD(A::t3, A::t3, 31, 0);
      }
      as_.Bind(retry);
      as_.SetRecoveryPoint(recover);
      if (n.access_bytes == 4) {
        as_.LlW(A::t5, A::t0);
        as_.BstrpickD(A::t5, A::t5, 31, 0);
      } else
        as_.LlD(A::t5, A::t0);
      if (n.access_bytes == 16) {
        as_.SetRecoveryPoint(recover);
        as_.LdD(A::t6, A::t0, 8);
        as_.Bne(A::t6, A::t2, *fail);
      }
      as_.Bne(A::t5, A::t1, *fail);
      as_.Move(A::t7, A::t3);
      as_.SetRecoveryPoint(recover);
      if (n.access_bytes == 16)
        as_.ScQ(A::t7, A::t4, A::t0);
      else if (n.access_bytes == 8)
        as_.ScD(A::t7, A::t0);
      else
        as_.ScW(A::t7, A::t0);
      as_.Beqz(A::t7, *retry);
    }
    as_.Dbar(0x10);
    as_.Move(A::t1, A::zero);
    as_.B(*done);
    as_.Bind(fail);
    as_.LiOptimized(A::t1, 1);
    as_.Bind(done);
    for (unsigned i = 0; i < 7; ++i)
      if (scalar_live[i]) as_.LdD(kRegisters[8 + i], A::sp, base + 8 * i);
    if (output) Write(*output, A::t1);
  }
  void EmitMachine(const opt::MachineInstruction& m) {
    using O = opt::MachineInstruction::Opcode;
    if (m.opcode == O::kRematerialize || !plan_.locations[m.output]) return;
    const auto& output = *plan_.locations[m.output];
    const R dst = output.kind == LocationKind::kGpr ? Physical(output.index) : A::t0;
    const R lhs = Input(m.inputs[0], A::t0);
    const R rhs = m.inputs[1] == kInvalid ? A::zero : Input(m.inputs[1], A::t1);
    switch (m.opcode) {
      case O::kAddD:
        as_.AddD(dst, lhs, rhs);
        break;
      case O::kAddiD:
        as_.AddiD(dst, lhs, std::bit_cast<int64_t>(m.immediate));
        break;
      case O::kSubD:
        as_.SubD(dst, lhs, rhs);
        break;
      case O::kMulD:
        as_.MulD(dst, lhs, rhs);
        break;
      case O::kAnd:
        as_.And(dst, lhs, rhs);
        break;
      case O::kAndi:
        as_.Andi(dst, lhs, m.immediate);
        break;
      case O::kOr:
        as_.Or(dst, lhs, rhs);
        break;
      case O::kOri:
        as_.Ori(dst, lhs, m.immediate);
        break;
      case O::kXor:
        as_.Xor(dst, lhs, rhs);
        break;
      case O::kXori:
        as_.Xori(dst, lhs, m.immediate);
        break;
      case O::kBstrpickD:
        as_.BstrpickD(dst, lhs, m.immediate, 0);
        break;
      case O::kSlliD:
        as_.SlliD(dst, lhs, m.immediate);
        break;
      case O::kSrliD:
        as_.SrliD(dst, lhs, m.immediate);
        break;
      case O::kSraiD:
        as_.SraiD(dst, lhs, m.immediate);
        break;
      default:
        UNREACHABLE();
    }
    if (m.zero_extend_word) as_.BstrpickD(dst, dst, 31, 0);
    if (output.kind != LocationKind::kGpr) Write(output, dst);
  }
  void Emit(const Node& n, const Block& block) {
    // lazy_flags: computed where read (Condition, EmitFlagsValue), or by the
    // block's branch.
    if (n.output != kInvalid && (Lazy(n.output) || n.output == fused_condition_)) return;
    const bool memory = HasMemoryEffect(n.op);
    if (n.op == Op::kConstant || (!memory && !plan_.locations[n.output] &&
                                  (n.fpsr_out == kInvalid || !plan_.locations[n.fpsr_out])))
      return;
    if (n.op == Op::kFloat) {
      Float(n, block);
      return;
    }
    auto output = n.output == kInvalid ? std::optional<ValueLocation>{} : plan_.locations[n.output];
    if (n.op == Op::kStoreExclusive) {
      ExclusiveStore(n, block, output);
      // A failed reservation can bypass the success barrier.
      memory_ordered_ = false;
      return;
    }
    if (n.op == Op::kAlignmentCheck) {
      Read(*plan_.locations[n.inputs[0]], A::t0);
      as_.Andi(A::t0, A::t0, n.access_bytes - 1);
      auto record = LowerRecovery(region_,
                                  n.snapshot,
                                  plan_.locations,
                                  1,
                                  as_.pc(),
                                  as_.pc() + 4,
                                  {32, 32, frame_},
                                  /*verified=*/true);
      CHECK(record);
      UseHomes(*record, n.snapshot);
      auto* label = as_.MakeLabel();
      recoveries_.push_back({label, *record});
      as_.Bnez(A::t0, *label);
      return;
    }
    if (n.op == Op::kAtomic) {
      Atomic(n, block, output);
      memory_ordered_ = true;
      return;
    }
    if (n.op == Op::kVectorAlu) {
      VectorAlu(n, output);
      return;
    }
    if (n.op == Op::kVectorLoad || n.op == Op::kVectorStore) {
      VectorMemory(n, output);
      memory_ordered_ = false;
      return;
    }
    if (n.op == Op::kVectorInsert || n.op == Op::kVectorExtract || n.op == Op::kVectorSplat ||
        n.op == Op::kVectorBroadcast) {
      VectorValue(n, *output);
      return;
    }
    R dst = output && output->kind == LocationKind::kGpr ? Physical(output->index) : A::t0;
    if (n.op == Op::kWriteFpcr || n.op == Op::kWriteFpsr) {
      Read(*plan_.locations[n.inputs[0]], dst);
      if (n.op == Op::kWriteFpcr) {
        // EffectiveFpcr(): RES0 bits 31 and 30 hold an ignored FZ and DN,
        // never guest data.
        as_.BstrinsD(dst, A::zero, 31, 30);
        if (params_.enable_fz_ignore) {
          as_.BstrpickD(A::t1, dst, 24, 24);
          as_.BstrinsD(dst, A::zero, 24, 24);
          as_.BstrinsD(dst, A::t1, 31, 31);
        }
        if (params_.enable_fast_nan) {
          as_.BstrpickD(A::t1, dst, 25, 25);
          as_.BstrinsD(dst, A::zero, 25, 25);
          as_.BstrinsD(dst, A::t1, 30, 30);
        }
      }
      // Later native FP operations test the flag for this new FPCR value.
      if (n.op == Op::kWriteFpcr && fpcr_flag_) SetFpcrFlag(dst);
      // Guarded attempts abandoned under a special FPCR can leave host Flags
      // that guest FPSR lacks. Lazy regions never contain MSR FPCR when the
      // fallback is on, so no unfolded bits are lost; a later lazy region,
      // possibly back under an ordinary FPCR, must not fold stale bits.
      // Deferred Flags of earlier regions were settled at this region's
      // entry; since then only eager (already folded) bits were added.
      if (n.op == Op::kWriteFpcr && special_fallback_) as_.Movgr2fcsrStatus(A::zero);
      // The written value replaces guest FPSR, so host bits are stale: ones a
      // lazy region raised before it, deferred ones, and, in any region, ones
      // an earlier lazy exit already folded, which a later lazy exit would
      // otherwise fold again after, e.g., feclearexcept().
      if (n.op == Op::kWriteFpsr && lazy_fpsr_enabled_) as_.Movgr2fcsrStatus(A::zero);
    } else if (n.op == Op::kBarrier) {
      if (n.shift == 2)
        as_.Ibar(0);
      else
        // DSB requires completion. DMB and the ordered-memory operations
        // represented by it require ordering only; keep all read/write pairs.
        as_.Dbar(n.shift == 1 ? 0x10 : 0);
      if (n.shift != 2) memory_ordered_ = true;
    } else if (memory) {
      memory_ordered_ = false;
      R base = A::t0;
      int32_t disp = 0;
      if (pc_relative_ && opt::PcRelativeAccess(region_, n)) {
        std::tie(base, disp) = PcAddress(PcOffset(Definition(n.inputs[0])), 0, A::t0);
      } else {
        const R address = Input(n.inputs[0], A::t0);
        as_.BstrpickD(
            A::t0, address, 55, 0);  // Existing ARM64 TBI policy, after full address addition.
      }
      const R stored = n.op == Op::kStore ? Input(n.inputs[1], A::t1) : A::t1;
      // Parameters may be dirty after direct internal edge transfer. Their
      // allocated locations, kept live through the snapshot, are authoritative.
      const auto& allocation = plan_.locations;
      auto record = LowerRecovery(region_,
                                  n.snapshot,
                                  allocation,
                                  1,
                                  as_.pc(),
                                  as_.pc() + 4,
                                  {32, 32, frame_},
                                  /*verified=*/true);
      CHECK(record);
      UseHomes(*record, n.snapshot);
      FaultRecovery(*record);
      if (n.op == Op::kLoad) {
        // t1 is disjoint from address t0 and all allocated values.
        dst = output && output->kind == LocationKind::kGpr ? Physical(output->index) : A::t1;
        switch (n.access_bytes) {
          case 1:
            as_.LdBU(dst, base, disp);
            if (n.signed_load) {
              as_.SlliD(dst, dst, 56);
              as_.SraiD(dst, dst, 56);
            }
            break;
          case 2:
            as_.LdHU(dst, base, disp);
            if (n.signed_load) {
              as_.SlliD(dst, dst, 48);
              as_.SraiD(dst, dst, 48);
            }
            break;
          case 4:
            if (n.signed_load)
              as_.LdW(dst, base, disp);
            else
              as_.LdWU(dst, base, disp);
            break;
          case 8:
            as_.LdD(dst, base, disp);
            break;
        }
      } else {
        switch (n.access_bytes) {
          case 1:
            as_.StB(stored, base, disp);
            break;
          case 2:
            as_.StH(stored, base, disp);
            break;
          case 4:
            as_.StW(stored, base, disp);
            break;
          case 8:
            as_.StD(stored, base, disp);
            break;
        }
      }
    } else if (n.op == Op::kCrc32) {
      const R crc = Input(n.inputs[0], A::t0), message = Input(n.inputs[1], A::t1);
      using Crc = void (A::*)(R, R, R);
      constexpr Crc ieee[]{&A::CrcWBW, &A::CrcWHW, &A::CrcWWW, &A::CrcWDW};
      constexpr Crc castagnoli[]{&A::CrccWBW, &A::CrccWHW, &A::CrccWWW, &A::CrccWDW};
      const unsigned size = n.access_bytes == 8   ? 3
                            : n.access_bytes == 4 ? 2
                            : n.access_bytes == 2 ? 1
                                                  : 0;
      (as_.*(n.immediate ? castagnoli[size] : ieee[size]))(dst, message, crc);
      // Common W-result publication below removes LoongArch sign extension.
    } else if (n.op == Op::kPcAddress && pc_relative_) {
      const int64_t offset = PcOffset(n);
      const auto [base, disp] = PcAddress(offset, 0, dst);
      if (base != dst || disp) as_.AddiD(dst, base, disp);
      if (output && output->kind == LocationKind::kGpr) pc_bases_.push_back({n.output, offset});
    } else if (n.op == Op::kPcAddress) {
      const int64_t delta = static_cast<int64_t>(n.pc - region_.source_begin + n.immediate);
      const int64_t base = static_cast<int64_t>(n.pc - region_.source_begin);
      if (!n.shift && delta >= -2048 && delta <= 2047) {
        as_.AddiD(dst, A::s7, delta);
      } else {
        // Inlined callee code lies outside the source window.
        if (base >= -2048 && base <= 2047) {
          as_.AddiD(dst, A::s7, base);
        } else {
          as_.LiOptimized(A::t1, base);
          as_.AddD(dst, A::s7, A::t1);
        }
        if (n.shift) {
          as_.SrliD(dst, dst, 12);
          as_.SlliD(dst, dst, 12);
        }
        as_.LiOptimized(A::t1, n.immediate);
        as_.AddD(dst, dst, A::t1);
      }
    } else if (n.op == Op::kReverseBits || n.op == Op::kReverseBytes ||
               n.op == Op::kCountLeadingZeros || n.op == Op::kCountLeadingSigns) {
      R input = Input(n.inputs[0], A::t0);
      if (n.op == Op::kReverseBits) {
        if (n.width == 64)
          as_.BitrevD(dst, input);
        else
          as_.BitrevW(dst, input);
      } else if (n.op == Op::kReverseBytes) {
        if (n.immediate == 16) as_.Revb4H(dst, input);
        if (n.immediate == 32) as_.Revb2W(dst, input);
        if (n.immediate == 64) as_.RevbD(dst, input);
      } else {
        if (n.op == Op::kCountLeadingSigns) {
          if (n.width == 64)
            as_.SraiD(A::t1, input, 63);
          else {
            as_.SlliD(A::t1, input, 32);
            as_.SraiD(A::t1, A::t1, 63);
          }
          as_.Xor(A::t0, input, A::t1);
          input = A::t0;
        }
        if (n.width == 64)
          as_.ClzD(dst, input);
        else
          as_.ClzW(dst, input);
        if (n.op == Op::kCountLeadingSigns) as_.AddiD(dst, dst, -1);
      }
    } else if (n.op == Op::kSignedDivide || n.op == Op::kUnsignedDivide) {
      Read(*plan_.locations[n.inputs[0]], A::t0);
      Read(*plan_.locations[n.inputs[1]], A::t1);
      const bool sign = n.op == Op::kSignedDivide;
      if (n.width == 32) {
        if (sign) {
          as_.SlliD(A::t0, A::t0, 32);
          as_.SraiD(A::t0, A::t0, 32);
          as_.SlliD(A::t1, A::t1, 32);
          as_.SraiD(A::t1, A::t1, 32);
        } else {
          as_.BstrpickD(A::t0, A::t0, 31, 0);
          as_.BstrpickD(A::t1, A::t1, 31, 0);
        }
      }
      auto* zero = as_.MakeLabel();
      auto* done = as_.MakeLabel();
      as_.Beq(A::t1, A::zero, *zero);
      if (sign && n.width == 64) {
        // Bypass every divisor -1, including INT64_MIN / -1. No third
        // scratch register or host overflow behavior is required.
        auto* divide = as_.MakeLabel();
        as_.AddiD(A::t1, A::t1, 1);
        as_.Bne(A::t1, A::zero, *divide);
        as_.SubD(dst, A::zero, A::t0);
        as_.B(*done);
        as_.Bind(divide);
        as_.AddiD(A::t1, A::t1, -1);
      }
      if (sign)
        as_.DivD(dst, A::t0, A::t1);
      else
        as_.DivDU(dst, A::t0, A::t1);
      as_.B(*done);
      as_.Bind(zero);
      as_.Move(dst, A::zero);
      as_.Bind(done);
    } else if (n.op == Op::kAddFlags || n.op == Op::kSubFlags || n.op == Op::kLogicalFlags) {
      Flags(n, dst);
    } else if (n.op == Op::kCondition) {
      Condition(n, dst);
    } else if (n.op == Op::kSelect) {
      // Scratch registers are not allocated, and the output cannot alias a
      // live input. Load only the selected value, including spill/home cases.
      Read(*plan_.locations[n.inputs[0]], A::t0);
      auto* no = as_.MakeLabel();
      auto* done = as_.MakeLabel();
      as_.Beq(A::t0, A::zero, *no);
      Read(*plan_.locations[n.inputs[1]], dst);
      as_.B(*done);
      as_.Bind(no);
      Read(*plan_.locations[n.inputs[2]], dst);
      as_.Bind(done);
    } else if (n.op == Op::kInsert16) {
      Read(*plan_.locations[n.inputs[0]], A::t0);
      as_.LiOptimized(A::t1, ~(uint64_t{0xffff} << n.shift));
      as_.And(A::t0, A::t0, A::t1);
      as_.LiOptimized(A::t1, n.immediate);
      as_.Or(dst, A::t0, A::t1);
    } else if (n.op == Op::kNot || n.op == Op::kSignExtend) {
      R input = Input(n.inputs[0], A::t0);
      if (n.op == Op::kNot) {
        as_.LiOptimized(A::t1, UINT64_MAX);
        as_.Xor(dst, input, A::t1);
      } else if (n.immediate == 64)
        as_.Move(dst, input);
      else {
        as_.SlliD(dst, input, 64 - n.immediate);
        as_.SraiD(dst, dst, 64 - n.immediate);
      }
    } else {
      R lhs = Input(n.inputs[0], A::t0);
      const auto& right = *plan_.locations[n.inputs[1]];
      const bool immediate = right.kind == LocationKind::kConstant;
      const int64_t delta = static_cast<int64_t>(n.op == Op::kSub ? uint64_t{0} - right.constant.low
                                                                  : right.constant.low);
      if ((n.op == Op::kAdd || n.op == Op::kSub) && immediate && delta >= -2048 && delta <= 2047) {
        as_.AddiD(dst, lhs, delta);
      } else if (n.op == Op::kAnd && immediate && right.constant.low &&
                 right.constant.low != UINT64_MAX &&
                 !(right.constant.low & (right.constant.low + 1))) {
        as_.BstrpickD(dst, lhs, 63 - std::countl_zero(right.constant.low), 0);
      } else if ((n.op == Op::kAnd || n.op == Op::kOr || n.op == Op::kXor) && immediate &&
                 right.constant.low < 4096) {
        if (n.op == Op::kAnd) as_.Andi(dst, lhs, right.constant.low);
        if (n.op == Op::kOr) as_.Ori(dst, lhs, right.constant.low);
        if (n.op == Op::kXor) as_.Xori(dst, lhs, right.constant.low);
      } else if (n.op == Op::kShl || n.op == Op::kLsr || n.op == Op::kAsr || n.op == Op::kRor) {
        if (immediate) {
          unsigned amount = right.constant.low & (n.width - 1);
          if (n.width == 64) {
            if (n.op == Op::kShl) as_.SlliD(dst, lhs, amount);
            if (n.op == Op::kLsr) as_.SrliD(dst, lhs, amount);
            if (n.op == Op::kAsr) as_.SraiD(dst, lhs, amount);
            if (n.op == Op::kRor) {
              as_.LiOptimized(A::t1, amount);
              as_.RotrD(dst, lhs, A::t1);
            }
          } else {
            if (n.op == Op::kShl) as_.SlliD(dst, lhs, amount);
            if (n.op == Op::kLsr) {
              as_.BstrpickD(dst, lhs, 31, 0);
              as_.SrliD(dst, dst, amount);
            }
            if (n.op == Op::kAsr) {
              as_.SlliD(dst, lhs, 32);
              as_.SraiD(dst, dst, 32 + amount);
            }
            if (n.op == Op::kRor) as_.RotriW(dst, lhs, amount);
          }
        } else {
          R rhs = Input(n.inputs[1], A::t1);
          if (n.width == 64) {
            if (n.op == Op::kShl) as_.SllD(dst, lhs, rhs);
            if (n.op == Op::kLsr) as_.SrlD(dst, lhs, rhs);
            if (n.op == Op::kAsr) as_.SraD(dst, lhs, rhs);
            if (n.op == Op::kRor) as_.RotrD(dst, lhs, rhs);
          } else {
            if (n.op == Op::kShl) as_.SllW(dst, lhs, rhs);
            if (n.op == Op::kLsr) as_.SrlW(dst, lhs, rhs);
            if (n.op == Op::kAsr) as_.SraW(dst, lhs, rhs);
            if (n.op == Op::kRor) as_.RotrW(dst, lhs, rhs);
          }
        }
      } else {
        R rhs = Input(n.inputs[1], A::t1);
        switch (n.op) {
          case Op::kAdd:
            as_.AddD(dst, lhs, rhs);
            break;
          case Op::kSub:
            as_.SubD(dst, lhs, rhs);
            break;
          case Op::kAnd:
            as_.And(dst, lhs, rhs);
            break;
          case Op::kOr:
            as_.Or(dst, lhs, rhs);
            break;
          case Op::kXor:
            as_.Xor(dst, lhs, rhs);
            break;
          case Op::kMul:
            as_.MulD(dst, lhs, rhs);
            break;
          case Op::kMulHighSigned:
            as_.MulhD(dst, lhs, rhs);
            break;
          case Op::kMulHighUnsigned:
            as_.MulhDU(dst, lhs, rhs);
            break;
          case Op::kUlt:
            if (n.width == 32) {
              Read(*plan_.locations[n.inputs[0]], A::t0);
              Read(*plan_.locations[n.inputs[1]], A::t1);
              as_.BstrpickD(A::t0, A::t0, 31, 0);
              as_.BstrpickD(A::t1, A::t1, 31, 0);
              lhs = A::t0;
              rhs = A::t1;
            }
            as_.Sltu(dst, lhs, rhs);
            break;
          case Op::kEqual:
            as_.Xor(dst, lhs, rhs);
            if (n.width == 32) as_.BstrpickD(dst, dst, 31, 0);
            as_.Sltu(dst, A::zero, dst);
            as_.Xori(dst, dst, 1);
            break;
          default:
            UNREACHABLE();
        }
      }
    }
    if (output) {
      // narrow_results: NZCV and Booleans are below 2^32 already.
      const bool narrow =
          params_.enable_narrow_results &&
          (n.op == Op::kAddFlags || n.op == Op::kSubFlags || n.op == Op::kLogicalFlags ||
           n.op == Op::kCondition || n.op == Op::kEqual || n.op == Op::kUlt);
      if (n.width == 32 && !narrow) as_.BstrpickD(dst, dst, 31, 0);
      if (output->kind == LocationKind::kSpill) as_.StD(dst, A::sp, output->index);
    }
    if (n.op == Op::kWriteFpcr && eager_fp_environment_) {
      // The output is published; t0/t1 are scratch. Establish host FCSR and
      // the cached FPCR for the new value now, keeping the invariant that
      // lets every block start with known_fpcr_ = its FPCR parameter.
      if (dst != A::t0) as_.Move(A::t0, dst);
      SetFpEnvironment();
      known_fpcr_ = n.output;
    }
  }
  const Region& region_;
  const NativeAllocation& plan_;
  const opt::MachineIR* machine_;
  std::optional<opt::FpClassFacts> fp_classes_;
  MachineCode* code_;
  const LiteTranslateParams& params_;
  A as_;
  EmissionCostTracker costs_;
  uint32_t frame_;
  // PreserveRegister's index per block, empty until its first query.
  mutable std::vector<std::map<std::pair<Type, unsigned>, RegisterLives>> register_lives_;
  bool lbt_arm_ = false, lbt_x86_ = false;
  bool memory_ordered_ = false;
  bool cache_fp_pair_ = false;
  bool unaligned_vector_load_ = false;
  std::array<uint32_t, 3> cached_fp_pair_{kInvalid, kInvalid, 0};
  ValueId hardware_flags_ = kInvalid;
  uint64_t hardware_flags_pc_ = 0;
  bool hardware_subtract_ = false;
  // lazy_flags: the current block's condition, when the branch that ends the
  // block compares the operands itself (FusedCondition).
  ValueId fused_condition_ = kInvalid;
  std::vector<A::Label*> labels_;
  std::vector<Recovery> recoveries_;
  bool data_recovery_ = false;
  // lazy_fp_upper: per value, DirtyBits.
  std::vector<uint8_t> dirty_;
  // pc_relative_addresses (PcAddress).
  bool pc_relative_ = false;
  // The index of the node being emitted in its block.
  unsigned node_index_ = 0;
  // pc_relative_addresses: the current block's kPcAddress values emitted
  // into GPRs, with their offsets from s7.
  std::vector<std::pair<ValueId, int64_t>> pc_bases_;
  // enable_data_recovery: the fault-only recovery points, as host offset of
  // the access and its record (EmitFaultPoints).
  struct FaultPoint {
    uint32_t pc;
    RecoveryRecord record;
  };
  std::vector<FaultPoint> fault_points_;
  struct SideExit {
    A::Label* label;
    unsigned block, edge;
  };
  struct PendingExit {
    A::Label* label;
    uint64_t pc;
    std::array<ValueLocation, kStateSlots> values;
  };
  std::vector<SideExit> side_exits_;
  std::vector<PendingExit> pending_exits_;
};
}  // namespace
namespace {
struct SharedFpEntry {
  uint64_t key, address;
  uint32_t bytes;
  SharedFpEntry* next;
};
std::atomic<SharedFpEntry*> shared_fp_entries{};
std::atomic<uint64_t> shared_fp_installed_bytes{};
constexpr uint64_t kSharedFpCodeBudget = 64 * 1024 * 1024;
struct FpPlanningEntry {
  FpHelperSharingContext::Entry value;
  FpPlanningEntry* next;
};
std::atomic<FpPlanningEntry*> fp_planning_entries{};
std::atomic<unsigned> fp_planning_count{};
static_assert(std::atomic<FpPlanningEntry*>::is_always_lock_free);
// JIT adds seven instructions per shared call. AOT adds five instructions
// plus an eight-byte binding. Charge 28 bytes in either case, with 64 bytes
// reserved for metadata/alignment, and require at least 75% body savings.
bool WorthSharing(unsigned bytes, unsigned calls) {
  return calls && calls <= 16 && bytes >= 512 && uint64_t(calls) * 28 + 64 <= bytes / 4;
}
uint32_t MeasureFpHelper(uint64_t key) {
  const auto descriptor = opt::DecodeFpHelperKey(key);
  if (!descriptor || (!HasVectorFloatFast(descriptor->operation, descriptor->width) &&
                      !HasScalarMinMaxFast(descriptor->operation, descriptor->width)))
    return 0;
  MachineCode code;
  A as(&code);
  // Eligible leaves have no address-dependent tables. No executable allocation.
  EmitFpLeaf(as, descriptor->operation, descriptor->width, descriptor->hardware_environment, A::a7,
             0, [&](R reg, uint64_t address) { as.Li(reg, address); });
  as.Finalize();
  return code.install_size();
}
static_assert(std::atomic<SharedFpEntry*>::is_always_lock_free);
static_assert(std::atomic<uint64_t>::is_always_lock_free);
uint64_t FindSharedFp(SharedFpEntry* entry, uint64_t key) {
  for (; entry; entry = entry->next)
    if (entry->key == key) return entry->address;
  return 0;
}
}  // namespace
bool ShouldShareFpHelper(uint64_t key, uint64_t pc, unsigned calls,
                         FpHelperSharingContext* context) {
  if (!calls || calls > 16) return false;
  if (context) {
    for (const auto& e : context->entries)
      if (e.key == key) return e.first_pc != pc && WorthSharing(e.body_bytes, calls);
    if (context->entries.size() >= kFpPlanningEntries) return false;
    const auto bytes = MeasureFpHelper(key);
    if (!WorthSharing(bytes, calls)) return false;
    context->entries.push_back({key, pc, bytes});
    return false;
  }
  auto* head = fp_planning_entries.load(std::memory_order_acquire);
  for (auto* p = head; p; p = p->next)
    if (p->value.key == key)
      return p->value.first_pc != pc && WorthSharing(p->value.body_bytes, calls);
  // Immutable entries and bounded lock-free publication remain usable after
  // fork. A reservation interrupted by fork may waste capacity, never block.
  unsigned count = fp_planning_count.load(std::memory_order_relaxed);
  do {
    if (count >= kFpPlanningEntries) return false;
  } while (!fp_planning_count.compare_exchange_weak(count, count + 1, std::memory_order_relaxed));
  const auto bytes = MeasureFpHelper(key);
  if (!WorthSharing(bytes, calls)) {
    fp_planning_count.fetch_sub(1, std::memory_order_relaxed);
    return false;
  }
  auto* candidate = new FpPlanningEntry{{key, pc, bytes}, nullptr};
  for (;;) {
    head = fp_planning_entries.load(std::memory_order_acquire);
    for (auto* p = head; p; p = p->next) {
      if (p->value.key != key) continue;
      delete candidate;
      fp_planning_count.fetch_sub(1, std::memory_order_relaxed);
      return p->value.first_pc != pc && WorthSharing(p->value.body_bytes, calls);
    }
    candidate->next = head;
    if (fp_planning_entries.compare_exchange_weak(head, candidate, std::memory_order_acq_rel,
                                                  std::memory_order_acquire))
      return false;
  }
}
bool IsValidSharedFpHelperKey(uint64_t key) { return opt::DecodeFpHelperKey(key).has_value(); }
uint64_t ResolveSharedFpHelper(uint64_t key) {
  auto* head = shared_fp_entries.load(std::memory_order_acquire);
  if (auto address = FindSharedFp(head, key)) return address;
  auto descriptor = opt::DecodeFpHelperKey(key);
  if (!descriptor || !(getauxval(AT_HWCAP) & HWCAP_LOONGARCH_LSX)) return 0;
  MachineCode code;
  A as(&code);
  EmitFpLeaf(as, descriptor->operation, descriptor->width, descriptor->hardware_environment, A::a7,
             0, [&](R reg, uint64_t address) { as.LiOptimized(reg, address); });
  as.Finalize();
  const uint32_t size = code.install_size();
  // CodePool aligns each entry to 64 bytes; reserve that storage as well.
  const uint64_t charged_size = (uint64_t(size) + 63) & ~uint64_t{63};
  uint64_t used = shared_fp_installed_bytes.load(std::memory_order_relaxed);
  do {
    if (!size || used > kSharedFpCodeBudget || charged_size > kSharedFpCodeBudget - used) return 0;
  } while (!shared_fp_installed_bytes.compare_exchange_weak(used, used + charged_size,
                                                            std::memory_order_relaxed));
  // Only the existing code-pool lock is used, so guest fork's established
  // PrepareForFork ordering remains sufficient. There is no new inherited
  // cache mutex or half-published descriptor that can strand a fork child.
  const uint64_t address = reinterpret_cast<uintptr_t>(GetDefaultCodePoolInstance()->Add(&code));
  if (!address) {
    shared_fp_installed_bytes.fetch_sub(charged_size, std::memory_order_relaxed);
    return 0;  // Never publish a failed installation as a reusable body.
  }
  auto* candidate = new SharedFpEntry{key, address, size, nullptr};
  for (;;) {
    head = shared_fp_entries.load(std::memory_order_acquire);
    if (auto existing = FindSharedFp(head, key)) {
      // A concurrent translation won. Code-pool storage is monotonic; this
      // unused body remains charged to the hard budget, never freed under users.
      delete candidate;
      return existing;
    }
    candidate->next = head;
    if (shared_fp_entries.compare_exchange_weak(head, candidate, std::memory_order_acq_rel,
                                                std::memory_order_acquire))
      return address;
  }
}
SharedFpHelperStats GetSharedFpHelperStats() {
  SharedFpHelperStats result;
  for (auto* p = shared_fp_entries.load(std::memory_order_acquire); p; p = p->next) {
    ++result.entries;
    result.published_bytes += p->bytes;
  }
  result.installed_bytes = shared_fp_installed_bytes.load(std::memory_order_relaxed);
  for (auto* p = fp_planning_entries.load(std::memory_order_acquire); p; p = p->next)
    result.planning_bytes += sizeof(FpPlanningEntry);
  return result;
}

// enable_call_inlining: the callee of the BL `word` at `call` if it is a
// small forward-only leaf outside [start, end) (see opt::InlineCallee).
// Collection follows forward branches and stops at a RET that no earlier
// branch jumps past. JIT only: reads live guest code.
std::optional<opt::InlineCallee> InlinableCallee(uint32_t word,
                                                 GuestAddr call,
                                                 GuestAddr start,
                                                 GuestAddr end,
                                                 const LiteTranslateParams& p) {
  constexpr unsigned kMaxCalleeWords = 32;
  if (!p.enable_call_inlining || !p.inlined_code || !p.code_readable || p.source ||
      p.symbolic_references || (word & 0xfc000000u) != 0x94000000u)
    return std::nullopt;
  const int64_t offset = int64_t(uint64_t(word & 0x3ffffffu) << 38) >> 36;
  opt::InlineCallee callee{.call_pc = call, .pc = call + offset};
  GuestAddr ahead = 0;  // The furthest forward branch target so far.
  for (GuestAddr pc = callee.pc; callee.words.size() < kMaxCalleeWords; pc += 4) {
    if (!p.code_readable(pc, 4)) return std::nullopt;
    const uint32_t w = *ToHostAddr<const uint32_t>(pc);
    if (!opt::MayInlineCalleeWord(w) || !opt::SupportsArm64(w, pc) ||
        opt::IsArm64RuntimeBoundary(w))
      return std::nullopt;
    callee.words.push_back(w);
    if (w == 0xd65f03c0u) {  // RET
      if (ahead > pc) continue;
      const GuestAddr callee_end = pc + 4;
      if (callee.pc < end && callee_end > start) return std::nullopt;
      return callee;
    }
    const uint32_t register_branch = w & 0xfffffc1fu;
    if (register_branch == 0xd61f0000u || register_branch == 0xd63f0000u ||
        register_branch == 0xd65f0000u || (w & 0xfc000000u) == 0x94000000u)
      return std::nullopt;  // BR/BLR, RET other than x30, BL.
    if (auto target = DirectBranchTarget(w, pc)) {
      if (*target <= pc) return std::nullopt;  // Loops stay out.
      ahead = std::max(ahead, *target);
    }
  }
  return std::nullopt;
}

bool UnifiedNativeSupports(uint32_t word, GuestAddr pc) {
  return opt::SupportsArm64(word, pc);
}

bool UnifiedNativeRuntimeBoundary(uint32_t word) {
  return opt::IsArm64RuntimeBoundary(word);
}

std::tuple<bool, GuestAddr> TryUnifiedNative(GuestAddr start,
                                             MachineCode* code,
                                             const LiteTranslateParams& p) {
  if (!p.enable_unified_native || !p.enable_reg_mapping || !p.enable_integer_ir ||
      p.enable_self_profiling || !p.enable_guest_memory || !p.enable_recovery_snapshots ||
      start % 4 || p.end_pc <= start)
    return {false, start};
  TranslationStageTimer decode(p.metrics ? &p.metrics->decode_ns : nullptr);
  std::vector<uint32_t> words;
  // Merge adjacent supported code into one allocation/recovery region. If a
  // larger candidate is unsuitable, preserve the established 64-word path.
  // enable_wide_hot_regions doubles the window; its fallback is the classic
  // 128-word build, which keeps its own 64-word fallback.
  const unsigned kNativeRegionBudget = p.enable_wide_hot_regions ? 256 : 128;
  const unsigned fallback_words = p.enable_wide_hot_regions ? 128 : 64;
  // A function-level unit takes the caller's whole window and entries; the
  // window loop below does not run. Its safety bound is box64's block limit.
  constexpr uint64_t kMaxUnitWords = 32768;
  const bool unit = p.unit_entries != nullptr;
  if (unit) {
    if (p.inlined_code || p.end_pc - start > kMaxUnitWords * 4) return {false, start};
    for (auto pc = start; pc + 4 <= p.end_pc; pc += 4) {
      uint32_t word;
      if (p.source) {
        auto read = p.source->ReadInstruction(pc);
        if (!read) return {false, start};
        word = *read;
      } else {
        word = *ToHostAddr<const uint32_t>(pc);
      }
      if (!opt::SupportsArm64(word, pc)) return {false, pc};
      words.push_back(word);
    }
  }
  const auto end = unit ? start : std::min<uint64_t>(p.end_pc, start + kNativeRegionBudget * 4);
  auto smaller = [&]() {
    decode.End();
    auto limited = p;
    limited.end_pc = std::min<uint64_t>(p.end_pc, start + fallback_words * 4);
    limited.enable_wide_hot_regions = false;
    return TryUnifiedNative(start, code, limited);
  };
  // enable_region_tails: a RET/BR/BLR or an unconditional branch out of the
  // window no longer ends collection while an earlier forward branch still
  // targets code ahead in the window (an early-return path such as
  // `cbz w9, 1f; ...; ret; 1: ...; ret`). Otherwise that target is a region
  // exit and every execution of it pays a separate region entry and exit.
  // `first_stop` keeps the classic end: anything that goes wrong past it
  // (unreadable or unsupported words, a failed build) falls back to it.
  // Only loop-free code is extended. There region transitions dominate (a
  // small leaf function and its early return); in a loop nest the tail is
  // cold, yet its exit block, where all state is live, couples the loops'
  // copy-connected values and costs them registers (sparse: +8-20%).
  uint64_t pending_target = 0;
  size_t first_stop = 0;
  // Inlined calls, and the classic end at the first of them.
  constexpr size_t kMaxCallees = 4;
  std::vector<opt::InlineCallee> callees;
  size_t callee_words = 0, first_call = 0;
  bool past_stop = false;
  bool loop = false;
  for (auto pc = start; pc + 4 <= end; pc += 4) {
    // Inlined callees share the instruction budget.
    if (words.size() + callee_words >= kNativeRegionBudget) break;
    uint32_t word;
    if (p.source) {
      auto read = p.source->ReadInstruction(pc);
      if (!read) {
        if (past_stop) break;
        if (words.size() >= fallback_words) return smaller();
        return {false, start};
      }
      word = *read;
    } else
      word = *ToHostAddr<const uint32_t>(pc);
    // A supported prefix must not split an otherwise intact Lite region at an
    // unsupported operation. This is a coverage gate, not legacy execution
    // counted as native coverage. Reconsider partial regions only with a cost
    // model that accounts for the added dispatch/state boundaries.
    if (!opt::SupportsArm64(word, pc)) {
      if (past_stop) break;
      if (words.size() >= fallback_words) return smaller();
      return {false, start};
    }
    words.push_back(word);
    if (opt::IsArm64RuntimeBoundary(word)) break;
    if (p.enable_region_tails)
      if (auto target = DirectBranchTarget(word, pc)) {
        if (*target <= pc) loop = true;
        if (*target > pc && *target < end) pending_target = std::max(pending_target, *target);
      }
    bool stop = false;
    const uint32_t register_branch = word & 0xfffffc1fu;
    if (register_branch == 0xd61f0000u || register_branch == 0xd63f0000u ||
        register_branch == 0xd65f0000u)
      stop = true;
    if ((word & 0x7c000000u) == 0x14000000u) {
      const uint64_t imm = word & 0x3ffffffu;
      const uint64_t target = pc + ((imm ^ 0x2000000u) - 0x2000000u) * 4;
      if (target <= pc || target >= end) stop = true;
    }
    // enable_call_inlining: a BL to an inlinable leaf no longer ends the
    // region; its copy returns to the next instruction inside it.
    if (stop && !past_stop && callees.size() < kMaxCallees)
      if (auto callee = InlinableCallee(word, pc, start, end, p);
          callee && words.size() + callee_words + callee->words.size() <= kNativeRegionBudget) {
        if (callees.empty()) first_call = words.size();
        callee_words += callee->words.size();
        callees.push_back(std::move(*callee));
        stop = false;
      }
    if (!stop) continue;
    if (!past_stop) first_stop = words.size();
    if (!p.enable_region_tails || loop || pending_target <= pc) break;
    past_stop = true;
  }
  if (past_stop && pending_target >= start + words.size() * 4) {
    // The pending target was never reached: keep the classic region.
    words.resize(first_stop);
  }
  if (words.empty()) return {false, start};
  // Callees past a shrunken end are gone with their calls.
  std::erase_if(callees, [&](const auto& c) { return c.call_pc >= start + words.size() * 4; });
  auto built = unit ? opt::BuildArm64Region(words, start, words.size(), {}, *p.unit_entries)
                    : opt::BuildArm64Region(words, start, kNativeRegionBudget, callees);
  if (unit && !built.region) return {false, start};
  if (!built.region && !callees.empty()) {
    // Keep the region that ended at the first call before inlining.
    words.resize(std::min(words.size(), first_call));
    callees.clear();
    past_stop = false;
    built = opt::BuildArm64Region(words, start, kNativeRegionBudget);
  }
  if (!built.region && past_stop && words.size() > first_stop) {
    words.resize(first_stop);
    built = opt::BuildArm64Region(words, start, kNativeRegionBudget);
  }
  if (!built.region) {
    if (words.size() > fallback_words) return smaller();
    return {false, start};
  }
  decode.End();
  TranslationStageTimer allocate(p.metrics ? &p.metrics->optimize_ns : nullptr);
  // The optimizer is transactional. A rejected/budget-limited attempt leaves
  // the verified baseline region available for ordinary native generation.
  if (p.enable_region_optimization) {
    // A function-level unit is compiled ahead of time, and can be a hundred
    // times larger than a hot region: a budget to match.
    opt::OptimizationOptions options;
    if (unit) {
      options.max_visits = 50'000'000;
      options.max_values = 1u << 22;
    }
    opt::OptimizeRegion(*built.region, options);
  }
  // Transactional like the optimizer: a rejected attempt keeps the region.
  if (p.enable_sink_pure_nodes) opt::SinkPureNodes(*built.region);
  // pc_relative_addresses: Machine IR lowers addresses on its own.
  if (p.enable_pc_relative_addresses && !p.enable_machine_ir)
    opt::FoldPcRelativeAddresses(*built.region);
  if (p.enable_machine_ir && p.enable_machine_scheduling)
    opt::ScheduleLoongArchIntegers(*built.region);
  auto machine =
      p.enable_machine_ir ? opt::LowerLoongArch(*built.region) : std::optional<opt::MachineIR>{};
  if (machine && opt::VerifyMachineIR(*built.region, *machine)) return {false, start};
  std::vector<unsigned> registers;
  for (auto reg : kRegisters) registers.push_back(reg.GetPhysicalIndex());
  if (p.enable_callee_saved_gprs)
    for (auto reg : kCalleeSavedRegisters) registers.push_back(reg.GetPhysicalIndex());
  const opt::NativeAllocationOptions allocation_options{
      .coalesce_spill_slots = p.enable_spill_slot_coalescing,
      .loop_frequency = p.enable_loop_frequency_allocation,
      .george_coalescing = p.enable_george_coalescing,
      .scalable = p.enable_scalable_allocation,
      .home_values = p.enable_home_values,
      .home_residency = p.enable_home_residency,
      .call_return_frequency = p.enable_call_return_frequency,
      .trivial_parameters = p.enable_trivial_parameters,
      // lazy_flags: computing NZCV where it is read takes the LBT lowering.
      .lazy_flags = p.enable_lazy_flags && p.enable_lbt && !machine && LbtHost(p),
      // Emitter::PcAddress.
      .pc_relative_addresses = p.enable_pc_relative_addresses && !machine};
  if (machine)
    for (const auto& block : machine->blocks)
      for (const auto& instruction : block)
        for (auto reg : registers)
          if (instruction.scratch_gpr & (uint32_t{1} << reg)) return {false, start};
  std::array<unsigned, kVectorRegisters.size()> vector_registers;
  for (unsigned i = 0; i < vector_registers.size(); ++i)
    vector_registers[i] = kVectorRegisters[i].GetPhysicalIndex();
  const bool has_vector_nodes =
      std::any_of(built.region->values.begin(), built.region->values.end(), [](const auto& v) {
        return v.type == Type::kV128 && v.definition >= 0;
      });
  const unsigned long hwcap = p.target_hwcap ? *p.target_hwcap : getauxval(AT_HWCAP);
  // Vector stores may read only parameters, without defining a V128 SSA result.
  bool needs_lsx = has_vector_nodes;
  for (const auto& b : built.region->blocks)
    for (const auto& n : b.nodes)
      needs_lsx |= n.op == Op::kVectorStore || n.op == Op::kVectorExtract || n.op == Op::kFloat;
  if (needs_lsx && !(hwcap & HWCAP_LOONGARCH_LSX)) return {false, start};
  for (const auto& b : built.region->blocks)
    for (const auto& n : b.nodes) {
      if (n.op == Op::kCrc32 && !(hwcap & HWCAP_LOONGARCH_CRC32)) return {false, start};
      if (n.op == Op::kAtomic && n.immediate != 0 && n.access_bytes >= 4 &&
          !(hwcap & HWCAP_LOONGARCH_LAM))
        return {false, start};
    }

  for (const auto& b : built.region->blocks)
    for (const auto& n : b.nodes)
      if (n.op == Op::kStoreExclusive && n.access_bytes == 16 && !(hwcap & (1UL << 15)))
        return {false, start};

  auto allocation =
      opt::AllocateNative(*built.region, registers, vector_registers, allocation_options);
  if (allocation && p.enable_live_range_splitting) {
    auto split_region = *built.region;
    auto splits = opt::SplitNativeLiveRanges(split_region, *allocation);
    if (splits && *splits) {
      auto split_allocation =
          opt::AllocateNative(split_region, registers, vector_registers, allocation_options);
      if (split_allocation && FrameBytes(split_region, *split_allocation) <= 2032) {
        *built.region = std::move(split_region);
        allocation = std::move(split_allocation);
        if (p.enable_machine_ir) machine = opt::LowerLoongArch(*built.region);
      }
    }
  }
  if (!allocation || FrameBytes(*built.region, *allocation) > 2032) {
    allocate.End();
    if (unit) return {false, start};
    if (!callees.empty()) {
      // The larger inlined region did not fit; the plain one may.
      auto plain = p;
      plain.enable_call_inlining = false;
      return TryUnifiedNative(start, code, plain);
    }
    if (words.size() > fallback_words) return smaller();
    return {false, start};
  }
  allocate.End();
  TranslationStageTimer emit(p.metrics ? &p.metrics->emit_ns : nullptr);
  const auto mark = code->mark();
  std::optional<TranslationDiagnostics> diagnostics;
  if (p.enable_compact_branches && p.diagnostics) diagnostics = *p.diagnostics;
  if (!Emitter(*built.region, *allocation, code, p, machine ? &*machine : nullptr).Run()) {
    // compact_branches: a forward branch was out of range without its
    // relaxation slot (code above 128 KiB). Emit the region again with slots.
    code->Rewind(mark);
    if (diagnostics) *p.diagnostics = std::move(*diagnostics);
    auto slots = p;
    slots.enable_compact_branches = false;
    CHECK(Emitter(*built.region, *allocation, code, slots, machine ? &*machine : nullptr).Run());
  }
  if (p.metrics) {
    ++p.metrics->unified_native_regions;
    p.metrics->unified_native_instructions += words.size();
    p.metrics->unified_native_spills += allocation->spilled_values;
  }
  // Only a published translation may depend on them.
  for (const auto& callee : callees)
    p.inlined_code->push_back({callee.pc, callee.pc + callee.words.size() * 4});
  return {true, start + words.size() * 4};
}

namespace {
unsigned HomeBytes(unsigned slot) {
  if (slot == kFpcrSlot || slot == kFpsrSlot) return 4;
  if (slot == kNzcvSlot) return 2;
  return SlotType(slot) == Type::kV128 ? 16 : 8;
}

// The host signal handler's half of a data-driven recovery point: what the
// cold stub did with Materialize() and Exit(). Reads every guest slot from
// where the record says the region keeps it in the interrupted context, then
// writes them all to their ThreadState homes (sources first, like the stub's
// parallel copy), and advances s7, which holds the code's guest base, to the
// guest PC. The tail resumes with FP environment restoration and the exit.
uintptr_t RecoverFromTable(uintptr_t tail, uintptr_t fault, void* context, ThreadState* state) {
  RecoveryTableEntry entry;
  if (!state || !LookupRecoveryAtTail(tail, fault, &entry)) return 0;
  auto& machine = static_cast<ucontext_t*>(context)->uc_mcontext;
  if (machine.sc_regs[31] != reinterpret_cast<uintptr_t>(state)) return 0;  // s8
  // Vector registers: the low 128 bits from the LASX or LSX context, only the
  // low 64 from an FPU-only one. The kernel ends the list with a zero magic.
  const uint8_t* vectors = nullptr;
  unsigned stride = 0;
  const auto* block = reinterpret_cast<const uint8_t*>(machine.sc_extcontext);
  for (unsigned i = 0; i < 16; ++i) {
    sctx_info info;
    memcpy(&info, block, sizeof(info));
    if (!info.magic || info.size < sizeof(info)) break;
    const uint8_t* data = block + sizeof(info);
    if (info.magic == LASX_CTX_MAGIC) {
      vectors = data;
      stride = 4;
    } else if (info.magic == LSX_CTX_MAGIC && stride < 4) {
      vectors = data;
      stride = 2;
    } else if (info.magic == FPU_CTX_MAGIC && !stride) {
      vectors = data;
      stride = 1;
    }
    block += info.size;
  }
  std::array<Bits, kStateSlots> values;
  const auto* homes = reinterpret_cast<uint8_t*>(state);
  bool readable = true;
  auto read = [&](const ValueLocation& loc) {
    const bool vector = loc.type == Type::kV128;
    Bits value{};
    switch (loc.kind) {
      case LocationKind::kHome:
        memcpy(&value, homes + Home(loc.index), HomeBytes(loc.index));
        break;
      case LocationKind::kGpr:
        value.low = machine.sc_regs[loc.index];
        break;
      case LocationKind::kVector: {
        // lazy_fp_upper: a scalar result needs only its low bits.
        const unsigned bytes = vector && !loc.constant.low ? 16 : 8;
        if (!vectors || (bytes == 16 && stride < 2)) readable = false;
        if (readable) memcpy(&value, vectors + loc.index * stride * 8, bytes);
        if (vector) value = VectorLocationValue(loc, value);
        break;
      }
      case LocationKind::kSpill:
        memcpy(
            &value, reinterpret_cast<const void*>(machine.sc_regs[3] + loc.index), vector ? 16 : 8);
        break;
      case LocationKind::kConstant:
        value = loc.constant;
        break;
      case LocationKind::kFlags: {
        // berberis.lazy_flags: NZCV from its operands, or from its tag.
        FlagsOperands flags;
        if (!DecodeFlagsLocation(loc, &flags)) {
          readable = false;
          break;
        }
        value.low = kFlagsTag;
        if (flags.tagged)
          value.low =
              flags.tag.kind == LocationKind::kGpr
                  ? machine.sc_regs[flags.tag.index]
                  : *reinterpret_cast<const uint64_t*>(machine.sc_regs[3] + flags.tag.index);
        if (value.low != kFlagsTag) break;
        // Operands are plain I64 locations (DecodeFlagsLocation).
        auto operand = [&](const ValueLocation& o) -> uint64_t {
          switch (o.kind) {
            case LocationKind::kHome:
              return *reinterpret_cast<const uint64_t*>(homes + Home(o.index));
            case LocationKind::kGpr:
              return machine.sc_regs[o.index];
            case LocationKind::kVector: {
              uint64_t low = 0;
              if (!vectors) readable = false;
              if (vectors) memcpy(&low, vectors + o.index * stride * 8, 8);
              return low;
            }
            case LocationKind::kSpill:
              return *reinterpret_cast<const uint64_t*>(machine.sc_regs[3] + o.index);
            case LocationKind::kConstant:
              return o.constant.low;
            case LocationKind::kFlags:
              break;
          }
          readable = false;
          return 0;
        };
        value.low = EvaluateFlags(flags.recipe, operand(flags.a), operand(flags.b));
        break;
      }
    }
    if (!vector) value.high = 0;
    return value;
  };
  for (unsigned slot = 0; slot < kStateSlots; ++slot) {
    values[slot] = read(entry.slots[slot]);
    if (!readable) return 0;
  }
  for (unsigned slot = 0; slot < kStateSlots; ++slot)
    memcpy(reinterpret_cast<uint8_t*>(state) + Home(slot), &values[slot], HomeBytes(slot));
  machine.sc_regs[30] += entry.guest_offset;  // s7
  return tail;
}
}  // namespace

void EnableDataRecovery() {
  SetDataRecoveryHandler(&RecoverFromTable);
}

bool ValidDataRecoveryTail(std::span<const uint8_t> code, uint32_t tail_offset) {
  return ValidateRecoveryTail(code, tail_offset);
}
}  // namespace berberis
