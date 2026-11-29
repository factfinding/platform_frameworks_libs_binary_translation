/*
 * Copyright (C) 2023 The Android Open Source Project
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

#ifndef BERBERIS_LITE_TRANSLATOR_LITE_TRANSLATE_REGION_H_
#define BERBERIS_LITE_TRANSLATOR_LITE_TRANSLATE_REGION_H_

#include <tuple>
#include <utility>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/config.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/lite_translator/guest_code_view.h"
#include "berberis/lite_translator/translation_metrics.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/runtime_library.h"

namespace berberis {

struct TranslationDiagnostics;
struct FpHelperSharingContext;

struct LiteTranslateParams {
  // When provided, all decode/analysis/emission passes read this immutable
  // snapshot. Omission retains the existing live-memory JIT adapter.
  std::optional<GuestCodeView> source;
  // Explicit execution-target features for standalone compilation. The legacy
  // JIT adapter may omit this to select the current host's capabilities.
  std::optional<uint64_t> target_hwcap;
  // Emit address placeholders and CodeReferences without consulting the global
  // dispatch directory. The artifact builder resolves runtime-image provenance.
  bool symbolic_references = false;
  GuestAddr end_pc = GetGuestAddrRangeEnd();
  bool allow_dispatch = true;
  bool enable_reg_mapping = true;
  bool enable_guest_memory = true;
  // LoongArch LBT flag computation, additionally gated by host HWCAP.
  // Disable for software-path differential tests and performance comparisons.
  bool enable_lbt = true;
  // Reuse arithmetic flags in mapped regions with known entry edges.
  // Architectural flags still write through. Disable for differential checks.
  bool enable_lbt_conditions = true;
  // Extend flag reuse only through audited, flag-preserving integer lowerings.
  bool enable_lbt_flag_spans = true;
  // Branchless cheap select/alias forms in the mapped tier; independently testable.
  bool enable_branchless_select = true;
  bool enable_self_profiling = false;
  // Experimental integer IR spans; the runtime opts in only for hot upgrades.
  bool enable_integer_ir = false;
  // Private validation only until full instruction/effect coverage is accepted.
  bool enable_unified_native = false;
  // Experimental generic RegionIR optimization, separately keyed in AOT/JIT artifacts.
  bool enable_region_optimization = false;
  bool enable_machine_ir = false;
  bool enable_machine_scheduling = false;
  // Proven input classes remove redundant FP guards; precise fallbacks remain.
  bool enable_fp_class_analysis = true;
  bool enable_live_range_splitting = false;
  bool enable_shared_fp_helpers = true;
  // Restrict sharing to large guarded leaves reused by distinct regions.
  // Disable only for explicit forced-sharing tests/experiments.
  bool enable_fp_helper_cost_model = true;
  // Use plain LoongArch FP instructions for ARM FP arithmetic when FPCR has
  // FZ/DN/AH/FIZ/NEP clear. Results, NaN propagation and IOC/DZC/OFC/IXC are
  // bit-identical (differential test: tests/translation-gap-20261110/fp-diff);
  // FMA with a NaN addend and non-NM FMAX/FMIN with a NaN input keep the exact
  // path. FPSR.UFC follows host tininess-after-rounding detection.
  bool enable_native_fp = false;
  // With enable_native_fp: native FP ops leave their exceptions in host FCSR
  // Flags and region exits fold them into guest FPSR once, instead of reading
  // FCSR after every operation (which serializes the FP pipeline). Invariant:
  // host Flags never contain bits absent from guest FPSR at region entry.
  bool enable_lazy_fpsr = false;
  // With enable_native_fp: clear the upper bits of scalar results with a zero
  // idiom plus VEXTRINS instead of an FPR->GPR->vector round trip, and compute
  // full vector results straight into their register. On 3A6000 a dependent
  // fadd.s chain drops from 10 to 4 cycles per link (fadd.d 5 -> 4).
  bool enable_fp_result_insert = false;
  // Keep the LBT flag owner across FP nodes. Neither native FP code nor the
  // exact-path leaves touch LBT eflags, so a B.cond after FP work can still
  // read the hardware flags of an earlier SUBS/ADDS/CMP.
  bool enable_lbt_across_fp = false;
  // With enable_native_fp: evaluate "FPCR has FZ/DN/FIZ/AH/NEP set" once in
  // the FP prologue and after each MSR FPCR, into $s6 (never allocated by the
  // unified backend; callee-saved across every helper and runtime call), so
  // each native FP operation tests it with one BNEZ instead of three
  // instructions on the FPCR value.
  bool enable_fpcr_flag = false;
  // With enable_native_fp: when FPCR has only FZ and/or DN set, a native FP
  // operation branches to a cold copy of the guarded pre-native lowering
  // (special operands and results still take the exact leaf) instead of the
  // exact leaf for every operation. Guest code that enables flush-to-zero
  // (audio, imaging, physics; Geekbench 7) otherwise runs 5-40x slower than
  // without native FP. Lazy-FPSR regions drop, rather than fold, host Flags
  // at exits taken with a special FPCR, and MSR FPCR clears host Flags.
  bool enable_fp_special_fallback = false;
  // Unified backend register allocation: give copy-connected spilled values
  // (typically one guest register's block parameters across a loop nest) one
  // shared stack slot, so CFG edges between them need no load/store pair.
  bool enable_spill_slot_coalescing = false;
  // Unified backend register allocation: add the callee-saved $s0..$s5 to the
  // 15 allocatable GPRs. Values in them survive helper calls without saves.
  bool enable_callee_saved_gprs = false;
  // Unified backend register allocation: weigh uses, call spans and edge
  // copies by a static loop-depth frequency estimate, so the copies on the
  // hottest (innermost) edges are coalesced first and steer register choice.
  bool enable_loop_frequency_allocation = false;
  // Unified backend register allocation: when the Briggs test rejects a
  // copy merge, accept it if the George test passes.
  bool enable_george_coalescing = false;
  // Unified backend register allocation: compute the same allocation with
  // scalable data structures (NativeAllocationOptions::scalable). The emitted
  // code is identical, so this is not part of the codegen schema. On by
  // default; berberis.scalable_allocation=0 selects the original algorithm.
  bool enable_scalable_allocation = true;
  // Unified backend: before allocation, move pure integer computations
  // after the last use of an operand that dies before their result is used
  // (post-index writebacks, SUBS counters), so both can share a register.
  bool enable_sink_pure_nodes = false;
  // Unified backend FP regions: re-establish host FCSR at MSR FPCR instead
  // of comparing the guest FPCR against the cached value at the first FP
  // operation of every block.
  bool enable_eager_fp_environment = false;
  // Unified backend region formation: keep collecting past a RET/BR/BLR or
  // an unconditional branch out while an earlier forward branch targets code
  // ahead (early-return tails), instead of exiting to a separate region.
  bool enable_region_tails = false;
  // Unified backend with native FP: a region whose only FP operations are
  // FABS/FNEG does not own host FCSR (no save/set at entry, no Flag folding
  // or restore at exits).
  bool enable_bitwise_fp_skip_fcsr = false;
  // Unified regions keep host FCSR in the guest rounding mode across region
  // transitions instead of saving, setting and restoring it at each entry
  // and exit. Requires berberis_chained_fp_mode in the trampolines.
  bool enable_chained_fp_mode = kChainedFpModeDefault;
  // Host FCSR Flags carry guest exceptions across region transitions: lazy
  // regions no longer fold them into guest FPSR at every exit. Pending Flags
  // are folded, or dropped under a special FPCR (where they are not guest
  // state), and cleared only where guest FPSR is read or replaced, where FPCR
  // changes, and when generated code enters C++. Effective only as
  // DeferredFpsrFlags(); requires kDeferredFpsrFlagsOn in the trampolines.
  bool enable_deferred_fpsr_flags = false;
  // Unified regions inline small forward-only leaf callees of direct BLs
  // (no calls, no x30 writes), removing the call and return transitions.
  // Needs inlined_code and code_readable; without them nothing is inlined.
  bool enable_call_inlining = false;
  // With the special-FPCR fallback: when FPCR has FZ and no other special
  // bit, native FP operations still run natively. Inputs that ARM would flush
  // (subnormals), or that could make a product or quotient tiny, go to the
  // exact path before anything executes; a subnormal sum or fused result is
  // exact, so it is flushed in place with UFC. Host Flags then stay guest
  // exceptions under FZ, so consumers fold rather than drop them. Effective
  // only as NativeFz(); requires kNativeFzOn in the trampolines.
  bool enable_native_fz = false;
  // With NativeFz() and the FPCR flag register: FZ input guards are not
  // repeated. Inputs produced by the region's own FP arithmetic are never
  // subnormal under FZ, so they skip the subnormal guard; within a block the
  // first guard of a value records its outcome in a bit of the FPCR flag
  // register and later uses of the value test that bit. Off in regions that
  // write FPCR. Effective only as FzGuardSharing().
  bool enable_fz_guard_sharing = false;
  // berberis.fz_ignore: MSR FPCR stores FZ in RES0 bit 31 of cpu.cached_fpcr
  // (EffectiveFpcr), so FZ is recorded but no tier flushes. MRS FPCR always
  // shows bit 31 as FZ again (ArchitecturalFpcr), whatever this setting.
  bool enable_fz_ignore = false;
  // berberis.fast_nan: NaN results may differ from Arm's in payload and IOC
  // only. MSR FPCR stores DN in RES0 bit 30 (EffectiveFpcr), so no tier
  // applies Default NaN; native FMA skips its NaN-addend guard (Arm returns
  // the addend's NaN, also for inf*0+qNaN; the host may not). Non-NM
  // FMAX/FMIN keep their exact NaN handling, which differs in value.
  bool enable_fast_nan = false;
  // berberis.native_fp_step: native FRECPS (2 - a*b) and FRSQRTS ((3 - a*b)/2)
  // with ARM's single rounding. Lanes ARM treats specially (0 * infinity) and
  // FRSQRTS multiplicands that cannot be halved exactly take the exact path,
  // as do NaN operands of FRSQRTS unless enable_fast_nan. Exact otherwise.
  bool enable_native_fp_step = false;
  // berberis.fast_estimate: FRECPE/FRSQRTE return the host's full-precision
  // 1/x and 1/sqrt(x) (LoongArch has no 8-bit estimate in the base ISA)
  // instead of ARM's table estimate. Special inputs give ARM's results; FPSR
  // may also show IXC, and UFC for results in the subnormal range.
  bool enable_fast_estimate = false;
  // berberis.native_fp_round: FRINTN/P/M/Z/I as vfrintrne/rp/rm/rz/vfrint and
  // FRINTX as vfrint. LoongArch raises inexact where ARM's FRINT (other than
  // FRINTX) does not, so those run natively only once the guest's IXC is
  // already set (FPSR, or pending host Flags), where it cannot change.
  // FRINTA (ties away) keeps the exact path unless enable_native_ties_away.
  // Exact.
  bool enable_native_fp_round = false;
  // berberis.native_fp_fixed: fixed-point SCVTF/UCVTF (convert, then an exact
  // scaling by 2^-fbits) and FCVTZS/FCVTZU (exact scaling by 2^fbits, then
  // truncation; lanes whose scaled value could overflow take the exact
  // path). Exact.
  bool enable_native_fp_fixed = false;
  // berberis.native_ucvtf64: scalar UCVTF from a 64-bit integer (X register or
  // D element). Values below 2^63 convert as signed; larger ones are halved
  // with a sticky bit, converted and doubled, one rounding as on ARM. Exact.
  bool enable_native_ucvtf64 = false;
  // berberis.native_fp_vconvert: FCVTL/FCVTL2 and FCVTN/FCVTN2 between S and
  // D as vfcvtl/vfcvth.d.s and vfcvt.s.d (guest rounding, ARM's NaN results,
  // like the scalar FCVT lowering; UFC as documented for native FP).
  bool enable_native_fp_vconvert = false;
  // berberis.wide_hot_regions (second-tier plan P0.5): gear-up regions span
  // up to 256 guest instructions, and the unified native window 256 words,
  // instead of 128; a failed wide build falls back to the classic window.
  // First gear (self-profiling) is unchanged.
  bool enable_wide_hot_regions = false;
  // Second-tier P1 (berberis.aot_function_units): the AOT compiler builds
  // function-level units (unit_entries) bounded by .eh_frame_hdr, written in
  // the v2 artifact format with an entry table; consumers look up any entry.
  bool enable_aot_function_units = false;
  // berberis.data_recovery: a memory access of the unified native backend
  // recovers from a fault through its code object's recovery table, which the
  // host signal handler applies (optimizing_translator/recovery_table.h),
  // instead of a cold stub per access that writes the guest state back. Stubs
  // remain where generated code itself branches to the recovery (alignment
  // checks, atomics, exclusive stores).
  bool enable_data_recovery = false;
  // berberis.home_values (second-tier P1.4): values still equal to their
  // architectural register's home (unchanged parameters such as LR or
  // callee-saved registers a function only passes through) stay there when
  // spilled, and region exits, edges and recovery records do not write them
  // back (NativeAllocationOptions::home_values).
  bool enable_home_values = false;
  // berberis.home_residency (second-tier P1.4): a GPR or vector value that
  // region exits and entries would move more often than its uses need stays
  // in its home (NativeAllocationOptions::home_residency).
  bool enable_home_residency = false;
  // berberis.call_return_frequency (second-tier P1.4): block frequencies
  // treat a call that comes back at an entry of the region as an edge to it,
  // so loops around calls in function-level units count as loops
  // (NativeAllocationOptions::call_return_frequency).
  bool enable_call_return_frequency = false;
  // berberis.forward_exit_no_poll (second-tier P3): a direct region exit to a
  // guest PC above the start of its block skips the pending-signal check, as
  // forward edges inside a region do. Every cycle of executed blocks contains
  // an edge to a start at or below its own, and those still check.
  bool enable_forward_exit_no_poll = false;
  // berberis.trivial_parameters (second-tier allocation): the parameters of a
  // block entered by one edge share their arguments' locations
  // (NativeAllocationOptions::trivial_parameters).
  bool enable_trivial_parameters = false;
  // berberis.compact_branches: a forward conditional branch of the unified
  // backend reserves no second word for relaxation (an ori $zero, $zero, 0
  // after every side exit and forward branch). Code in which a branch then
  // misses its target is emitted again with the slots.
  bool enable_compact_branches = false;
  // berberis.narrow_results: the unified backend does not zero-extend the
  // 32-bit results of flag, condition and comparison nodes (NZCV, 0 or 1).
  bool enable_narrow_results = false;
  // berberis.fp_memory_direct: on hosts with unaligned access (UAL), the
  // unified backend loads D registers with FLD.D and clears the upper half
  // with VINSGR2VR.D, and stores S, D and Q registers with FST.S, FST.D and
  // VSTELM.D, instead of moving each doubleword through a GPR (a GPR-to-vector
  // move takes 3 cycles on 3A6000, FLD.D plus the clear one less).
  bool enable_fp_memory_direct = false;
  // berberis.lazy_flags: NZCV values that the unified backend computes only
  // where it needs the number (region exits, edges into blocks that keep it,
  // the signal handler), not at each flag-setting instruction; conditions
  // compare the operands (NativeAllocationOptions::lazy_flags). Needs LBT.
  bool enable_lazy_flags = false;
  // berberis.loop_alignment: the unified backend starts each loop header on a
  // 16-byte boundary (at most three NOPs before it).
  bool enable_loop_alignment = false;
  // berberis.dead_parameters: edges of the unified backend copy nothing into
  // a block parameter that its block never reads (kept in its home: the home
  // keeps its old value, which nothing reads either).
  bool enable_dead_parameters = false;
  // berberis.lazy_fp_upper: a scalar FP result of the unified backend (the
  // NativeFloat operations, and S and D loads with fp_memory_direct) whose
  // every use reads at most its low 32 or 64 bits is left in its vector
  // register without clearing the rest. Exits, edges and recovery clear it
  // where the whole register becomes guest state. Needs native_fp.
  bool enable_lazy_fp_upper = false;
  // berberis.known_zero_upper (with lazy_fp_upper): a block parameter may also
  // keep a stale upper part when an argument is a value known to be zero
  // above the parameter's valid bits (a scalar result kept whole, an S/D
  // load, a 64-bit MOVI/FMOV splat, a zero), so a loop-carried sum that
  // starts at such a value is not cleared in the loop.
  bool enable_known_zero_upper = false;
  // berberis.unread_destination (with lazy_fp_upper): the old value of an FP
  // node's destination register, an input of every FP node that the scalar
  // operations do not read, no longer counts as a reader of all 128 bits. It
  // had kept every value that an FP operation overwrites, and every
  // loop-carried sum, from keeping a stale upper part.
  bool enable_unread_destination = false;
  // berberis.pc_relative_addresses: the unified backend computes ADRP pages
  // at translation time, folds constant additions into PC-relative values
  // (opt::FoldPcRelativeAddresses), and addresses loads and stores of such
  // values from the region's guest PC register or another PC-relative value
  // in a register, with the displacement in the access and no sanitizing.
  // Relies on generated code running only at guest PCs with the page offset
  // it was translated for.
  bool enable_pc_relative_addresses = false;
  // berberis.native_ties_away: ARM's ties-away rounding (FRINTA with
  // native_fp_round, FCVTAS and FCVTAU) as the truncation of
  // x + copysign(0.5 - ulp/2, x) added in round-to-nearest. Like the other
  // FRINT forms it runs natively only when the guest's IXC is set already and
  // FPCR.RMode is RN; otherwise the exact path. Exact.
  bool enable_native_ties_away = false;
  // Not serialized. Receives the [begin, end) guest ranges that were inlined;
  // the caller publishes them as code dependencies of the translation, so
  // invalidating them also invalidates it. Set only on the foreground JIT
  // path, never for AOT or the persistent cache, whose records would carry
  // code from outside their validated source window.
  std::vector<std::pair<GuestAddr, GuestAddr>>* inlined_code = nullptr;
  // A function-level unit (second-tier P1, offline AOT): when set, the unified
  // backend compiles the whole window [start, end_pc) as one region, without
  // the hot-region window policy (it does not stop at returns or branches out),
  // entered also at these PCs (sorted, unique, inside the window, not start).
  // Its MachineCode gets one entry point per entry, the first at start. Every
  // failure returns false; an unsupported instruction returns its PC so the
  // caller can split the window there.
  const std::vector<GuestAddr>* unit_entries = nullptr;
  // Not serialized. Whether guest code at [pc, pc + size) may be read now.
  bool (*code_readable)(GuestAddr pc, size_t size) = nullptr;
  // Per-artifact planning state, not serialized. Null uses bounded JIT history;
  // symbolic translation without an explicit context conservatively stays local.
  FpHelperSharingContext* fp_helper_sharing_context = nullptr;
  // Value-numbered pure integer spans with liveness and bounded allocation.
  bool enable_value_ir = true;
  // Mixed integer/memory/FP lifetimes, forward joins and simple backedges,
  // with architectural checkpoints and bounded allocation.
  bool enable_extended_value_ir = true;
  // General dataflow improvements, independently disabled for attribution.
  bool enable_value_cse = true;
  bool enable_value_splitting = true;
  bool enable_loop_joins = true;
  bool enable_fp_bridges = true;
  bool enable_fast_value_analysis = true;
  bool enable_expanded_value_ops = true;
  bool enable_unified_fp_values = true;
  bool enable_fp_value_preservation = true;
  bool enable_value_edge_moves = true;
  bool enable_compact_dispatch = true;
  // Pure integer SIMD dataflow inside IR spans.
  // Independent control for differential tests; ignored unless integer IR is on.
  bool enable_simd_ir = true;
  // Ordered FP effect nodes reuse the existing lowering without fast-math.
  bool enable_fp_ir = true;
  // Audited full-width FP spans share control state and defer cached results.
  bool enable_fp_spans = true;
  // Reuse successful normal-or-zero input checks until a cached value changes.
  bool enable_fp_guard_reuse = true;
  // Coalesce cached GPR/SIMD writes within audited IR spans in the hot tier.
  bool enable_deferred_writeback = true;
  // Permit ordinary memory IR to retain dirty registers using fault snapshots.
  // Disable to require synchronization before every potentially faulting access.
  bool enable_recovery_snapshots = true;
  // Ordinary integer memory nodes preserve unaffected integer facts.
  bool enable_memory_ir = true;
  // Fold known address operands and reuse identical consecutive addresses.
  bool enable_address_folding = true;
  // Connect conditional forward edges within an analyzed mapped region.
  bool enable_forward_links = false;
  // Collect independently callable hot regions, including call continuations,
  // inside the same validated source window. Each retains its own entry loads.
  bool enable_region_bundles = false;
  // Direct IR and audited legacy effects. Disable to validate against the
  // emitting analyzer; runtime keeps direct analysis enabled.
  bool use_direct_integer_ir_analysis = true;
  // Thread-local RET target -> live dispatch-slot cache. No cached code pointer
  // can bypass invalidation or a pending-signal check. Independent A/B switch.
  // Experimental: measured neutral/regressive on 3A6000; opt in only.
  bool enable_return_cache = false;
  TranslationMetrics* metrics = nullptr;
  // Opt-in compile diagnostics; never serialized as a codegen option.
  TranslationDiagnostics* diagnostics = nullptr;
  uint32_t* counter_location = nullptr;
  uint32_t counter_threshold = config::kGearSwitchThreshold;
  HostCode counter_threshold_callback =
      AsHostCode(berberis::berberis_entry_HandleLiteCounterThresholdReached);
};

// Every backend must agree on this: one region's pending Flags reach the
// next region, whichever backend generated it.
inline bool DeferredFpsrFlags(const LiteTranslateParams& p) {
  return p.enable_deferred_fpsr_flags && p.enable_chained_fp_mode && p.enable_native_fp &&
         p.enable_lazy_fpsr && p.enable_fp_special_fallback;
}

inline bool NativeFz(const LiteTranslateParams& p) {
  return p.enable_native_fz && p.enable_native_fp && p.enable_fp_special_fallback;
}
inline bool FzGuardSharing(const LiteTranslateParams& p) {
  return p.enable_fz_guard_sharing && NativeFz(p) && p.enable_fpcr_flag;
}
// FPCR special-mode bits, rotated right by 24 (FZ 0, DN 1, FIZ/AH/NEP 8-10),
// under which host Flags are not guest exceptions and are dropped.
inline uint32_t FpFlagsDropMask(bool native_fz) {
  return native_fz ? 0x702 : 0x703;
}

std::tuple<bool, GuestAddr> TryLiteTranslateRegion(GuestAddr start_pc,
                                                   MachineCode* machine_code,
                                                   LiteTranslateParams params);

#if defined(__loongarch__)
// The returned end bounds all emitted guest ranges. MachineCode::entry_points
// describes the root and secondary entries; every generated edge still uses
// the normal dispatch/invalidation protocol.
std::tuple<bool, GuestAddr> TryLiteTranslateRegionBundle(GuestAddr start_pc,
                                                         MachineCode* machine_code,
                                                         LiteTranslateParams params);
#endif

}  // namespace berberis

#endif  // BERBERIS_LITE_TRANSLATOR_LITE_TRANSLATE_REGION_H_
