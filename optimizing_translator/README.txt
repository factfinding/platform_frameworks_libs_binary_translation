Unified region IR and recovery foundation (2026-10-31)

Status (2026-11-01)
The integer/vector/FP subset native emitter passed isolated validation; full backend
coverage and application validation remain incomplete. The IR/allocation
library is linked into Lite, but enable_unified_native defaults OFF. Runtime
activation requires the private per-process BERBERIS_UNIFIED_NATIVE=1 test
setting. There is no global property enabling this incomplete implementation.
The user requires full parity with the current ARM64 backend BEFORE switching
any applications. Integer-only success is not authorization to deploy.

The first emitter has per-block linear scan, activation spills, rematerialized
constants and explicit scratch constraints. A bounded region-wide choice of
parameters stays in assigned registers/spills through internal parallel-copy
edges, even through forwarding-only blocks. Only external entry imports homes;
exits, pending signals and faults publish them. Unchanged dirty parameters must
remain live through snapshots/exits. Internal copies handle register, spill and
home cycles using a private activation temporary. This is not full global
interval allocation/coalescing. Native fault stubs
are generated from the virtual snapshots and LowerRecovery locations, then
registered through MachineCode's existing recovery points. The production
FindRecoveryCode/signal redirection and JIT/AOT code ownership protocol are
reused; no C++ verifier or allocating reconstruction runs in a signal handler.

The temporary code_version in compile-time recipes is never published as a
runtime ownership identity. Installed recovery belongs to its MachineCode/code
pool or mapped AOT object under the existing cache/recovery protocol. The
reference Restore API remains useful for testing but is not the native signal
adapter. Unsupported operations remain outside this native emitter.

Data flow
Owned ARM words -> shared decoder -> typed block-argument SSA Region
    -> Verify -> reference Execute
    -> virtual pre-access Snapshot -> allocation locations -> LowerRecovery
    -> validated immutable RecoveryRecord table -> Restore

The frontend accepts MOVN/Z/K; ADD/SUB immediate, shifted and extended register
with or without flags; ADC/SBC/ADCS/SBCS; conditional select and compare;
AND/ORR/EOR/BIC/ORN/EON/ANDS/BICS forms where applicable; immediate
and variable LSL/LSR/ASR/ROR; SBFM/BFM/UBFM and EXTR; W/X MADD/MSUB; ordinary
integer memory with signed/unsigned loads and UXTW/SXTW/X-register index
extension/scaling; B, CBZ/CBNZ, B.cond and TBZ/TBNZ.
Unsupported instructions reject the candidate without emitting any code. In
particular, a supported prefix no longer splits an existing Lite region at
an unsupported tail: that created an observed RLE workload regression.
Callers retain legacy fallback, which is never counted as new-backend coverage.
No opaque operation is implicitly treated as pure.

Every block has parameters for X0..30, SP, V0..31, NZCV, FPCR, FPSR and a memory
effect token. These are deliberately unpruned in this foundation. Values are
locally defined or passed on edges; Verify rejects cross-block references
that bypass edge arguments. Synthetic entry block 0 is separate from the
first real block, so backedges to the region root cannot reset input values.
Edge arguments are transferred in parallel. W results explicitly zero extend.
NZCV is canonical four-bit N:3/Z:2/C:1/V:0 SSA state. The LoongArch adapter
loads/stores its CPUState home as 16 bits, preserving neighboring FP fields.
Arithmetic/logical flags remain typed semantic nodes until native lowering.
On capable targets, LBT produces NZCV directly; enable_lbt and explicit target
HWCAP are honored, including the ARM export capability required by x86-D flags.
Baseline targets use software lowering with private activation temporaries.
ADC/SBC retain explicit SSA carry expressions. Flag nodes and scalar nodes
are pruned backwards from exit
values, branch conditions and every pre-access snapshot. Loads are retained
even when their destination is dead, because the fault remains observable.
Vector and floating-point extensions are described below. FPCR/FPSR are now
explicit SSA state, including software sticky exception results.

Each memory node consumes the preceding memory token and produces another.
Its snapshot records the state BEFORE that guest instruction, including prior
successful operations. A failing load does not publish its result. An earlier
successful store is not undone. The reference Memory contract requires one
scalar callback to return false without committing; it says nothing about
hardware partial writes, SIMD/pair accesses, atomics, ordering, or signals.
Those effects need explicit models before they can be admitted.

Recovery
Snapshots contain ValueIds, not physical register assignments. LowerRecovery
runs after allocation and requires a valid location for every architectural
value. Locations can be architectural homes, GPRs, vector registers, activation
spill bytes, or constants. It cannot prove that an allocator actually put the
value there: the native allocator/emitter must enforce that invariant.

A RecoveryRecord has a format version, owning code version, a half-open host
instruction range and a retry guest PC. Tables must pass validation before
publication. FindRecovery assumes sorted, nonoverlapping validated records.
Restore checks ownership, location types and all bounds before publication;
it reads sources into a local GuestState first, allowing destination/home
aliasing and cycles. No allocation, logging or shared scratch is used there.
The destination update is transactional with respect to validation failure,
NOT a lock-free atomic publication for simultaneous external readers.

The caller must pin the owning immutable code object and recipe throughout
lookup and recovery. This module does not supply code reclamation, signal
nesting control, ucontext decoding, signal mask handling, FP host-environment
restoration, or cache serialization. A code_version is an ownership identity,
not a substitute for a lifetime protocol. Spill storage is per activation.

Remaining gates before any application switch
1. Complete the current backend's supported integer and flag semantics. Extend
   the per-block allocator with parameter pruning and cross-block live values,
   broader machine constraints, and pressure/copy-cycle tests. Snapshot-live
   values must survive clobbers. Do not reuse r21, tp, s8 or Lite reserved regs.
2. Extend the connected native recovery path to real guest signal delivery,
   guest sigreturn, nested signals, helper reentry, multithread and fork tests.
   Existing isolated tests cover real page faults with production recovery
   lookup, activation spills, and pending-signal exits, not this full matrix.
3. Add FP/SIMD semantics and effects, vector partial writes, atomics/exclusives
   and memory ordering. Keep exact NaN, rounding, subnormal, FPCR/FPSR and
   slow-path behavior; connect helper, syscall and indirect-call boundaries.
4. Validate the complete pipeline with JIT and mapped AOT, serialization,
   relocation, invalidation and code lifetime. Initial integer mapped-AOT
   relocation/recovery and flag-incompatibility tests already pass. Broader
   semantics and recovery changes must enter artifact compatibility keys.
5. Run cross-application correctness and performance acceptance with measured
   new-backend coverage. Legacy fallback is not proof of native coverage.
   Keep default OFF and installed applications on the old runtime until all
   gates pass; do not deploy the integer subset.

Validation
Runtime tests: UnifiedNativeTest.*, UnifiedIRTest.*, RecoveryMapTest.*. Existing TEST_MAPPING runs
the entire owning LoongArch test binary. Tests compare supported arithmetic
and CFG semantics against the independent existing ARM interpreter, inject
memory failures, reject malformed graphs/recipes and exercise concurrent
independent activation spill frames. Portable malformed-input checks are in
the accompanying dated test/evidence bundle.

Pending-signal polling in the native subset
Internal non-forward edges poll before transferring arguments. Every cycle
contains such an edge; a forward-only path spans at most 64 guest words, then
reaches a poll or an external exit. This bounds asynchronous deferral without
polling each forward edge. Faulting memory operations retain exact snapshots.
This is not a claim of complete guest signal delivery/sigreturn validation.

Condition predicates also remain semantic IR operations. Within a block, LBT
condition reuse is keyed by the exact SSA flag value and carry convention;
joins reset the key, and selects/software writers cannot alias it. Otherwise
the predicate is evaluated from its allocated canonical NZCV value. Conditional
branches use an already allocated boolean directly, without an extra move.

The emitter lays out a CFG successor in fallthrough order when possible.
Other edge copies are separate control stubs; rare pending-signal publication
is out of line and polled with a normally-not-taken branch. Recovery locations
are captured before any edge copies and do not depend on emission order.
Condition and flag-span reuse switches are honored by the new lowering too.

Integer/control coverage increment (see dated validation artifacts)
The shared IR now models UDIV/SDIV (zero divisor returns zero, signed minimum
/-1 wraps), long/high multiply, RBIT/REV/REV16/REV32/CLZ/CLS, ADR/ADRP,
ordinary pre/post-index writeback, LDP/STP/LDPSW/LDNP/STNP and scalar literals.
NOP and literal PRFM have no architectural effect. Constrained-unpredictable
base/destination writeback overlaps and duplicate pair-load destinations are
explicitly rejected, rather than assigned arbitrary semantics. LDPSW has no
non-temporal encoding. SIMD literals/pairs are described in the later vector increment below.

PC-address nodes derive the guest instruction PC from the current region root;
ADRP masks its page at execution, so relocation need not preserve page offset.
Pair memory uses two ordered scalar effects. Neither load result nor base
writeback is published before both succeed; an already completed first store
is not undone if the second access faults. Both recovery recipes preserve the
pre-instruction registers, while the effect chain preserves the earlier store.

BL/BLR set SSA X30 to PC+4. BR/BLR/RET have an explicit dynamic exit target,
kept live through allocation. It is captured before state publication, including
BLR X30 and spilled targets. The activation is removed before live two-level
TranslationCache dispatch. Pending signals bypass dispatch. Table references
are symbolic for AOT and invalidation replaces live slots normally. This does
not implement guest syscalls, helper-in-region calls, PAC authentication,
nested guest signal delivery, or return-cache optimization. IR semantic v13;
the IR is not persisted and existing build-id/parameter artifact keys remain.

DMB/DSB/ISB are explicit ordered memory-token effects with no scalar result or
fault snapshot. They cannot be removed as dead scalar nodes. Native DMB/DSB
conservatively use DBAR 0; ISB uses IBAR 0, matching existing runtime policy.
Guest IC IVAU invalidation and exclusive/atomic semantics remain separate gates.
MRS/MSR NZCV read/write the canonical SSA flag value; MSR invalidates hardware
condition reuse by value identity rather than mutating an invisible side state.

Vector allocation and memory increment (validation tracked in dated artifacts)
V128 results have their own register bank (vr9..vr23) and 16-byte-aligned spill
bank, disjoint from scalar spills for all blocks. vr0/vr1 are scratch; Lite's
vr4..vr8 and host-preserved vr24..vr31 remain reserved. Parallel copies and
fault/exit materialization now include V0..V31 and preserve both halves.
Scalar FP/SIMD B/H/S/D/Q loads clear unused upper bits; stores read the selected
low bytes. Ordinary offsets, pre/post writeback, indexed, pair and literal
forms have typed effects. V31 is never treated as ZR; equal scalar-base/vector
numbers are not writeback overlap. Q uses two ordered scalar accesses, each
with recovery metadata; a second-half fault defers the register/base update
and does not undo a completed first-half store. Coalescing Q to one LSX load
is a separate optimization requiring equivalent recovery/memory guarantees.
Scalar/vector DUP, INS, UMOV and SMOV use semantic splat/insert/extract nodes.
General-register DUP rejects reserved nonzero index encodings. Partial insertion
consumes the old V128 destination. Narrow splat results clear the upper half.
The emitter rejects vector regions before publication when target LSX is absent.
This does not complete vector arithmetic, structure/lane memory, FP semantics,
helper calls, guest signal delivery or the full backend. Default remains OFF.

Floating-point effects increment (validation tracked in dated artifacts)
FP nodes have three typed V128 operands, an explicit FPCR input and an ordered
FPSR input/output, plus an independent result. Scalar FCVT-to-general and FP
NZCV comparisons have I64 results; numerical vector forms define a complete
V128 (unused bits zero, except the explicitly preserved half in narrowing).
Liveness includes the status result even if the numerical result is dead.
MRS/MSR FPCR/FPSR use explicit SSA state; writes truncate to 32 bits. Verify
rejects stale control/status inputs, exits and memory snapshots. Homes are
loaded/stored as 32 bits, preserving adjacent CPU state.

Admitted S/D math includes sign ops, SIMD comparisons, add/subtract/multiply,
SIMD FMA/FMS and indexed forms, min/max/number forms and pairwise variants,
sqrt, reciprocal/rsqrt estimates and steps, FRINT modes, FCVT-to-integer with
rounding/saturation, and SIMD signed/unsigned integer-to-FP including fixed
scaling. The shared PreciseFpLane lowerer emits native instructions from semantic
operands, without guest decoding, runtime interpreter calls or guest-home access.
Local routines deduplicate operation shapes. An explicit clobber boundary saves
allocated t2..t8/vr9..vr16 in this activation; it is deliberately conservative
until call-aware liveness shrinks saves. Host FCSR is saved/restored in a separate
activation slot before any later guest access or pending-signal exit. Estimate
table references participate in existing symbolic host-address AOT relocation.
The integer/bit reference Execute rejects FP-arithmetic regions before any effect;
it does NOT approximate them with host C++ float. Native FP validation uses the
independent ARM/QEMU oracle data and checks full FCSR restoration.

Still incomplete: remaining FP-to-integer fixed-point forms, FP16 arithmetic,
round-to-odd conversions, and remaining SIMD/crypto/atomics/system/helper effects,
full signal/reentry lifecycle, global allocation and cross-app performance. The
current common FP correctness path is not a claim of competitive performance.
No application switch is authorized until the entire parity/validation gate passes.

Fused/divide/general integer FP increment (native31b/native32)
Scalar S/D FMADD/FMSUB/FNMADD/FNMSUB use independent Ra and operand sign
changes before arithmetic, preserving ARM NaN and exact-zero semantics. S/D
scalar and 2S/4S/2D division reuse exact NaN/tininess/status handling around
native division. W/X signed/unsigned integer-to-S/D accepts every legal
fixed-point scale. The frontend emits an explicit typed integer bit transfer
into V128; integer source width and FP destination width are independent.
XZR is zero, not SP/V31. Unsigned 64-bit conversions preserve low sticky bits
when halving before signed conversion and exact doubling. Descriptor keys
include integer width/source mode and fused addend negation. IR version is 15.

Independent GNU/LLVM assembly and QEMU execution cover 13 fused/divide forms
with a ternary special-value cube, plus 392 general conversion/scale forms.
Existing 1,863 fused encodings cover every addend register and alias cases.
New runtime tests prove direct native acceptance, complete result/status/FCSR
behavior, subsequent real page-fault recovery and mapped-AOT relocation.
See dated validation records for exact counts and artifacts; full backend
parity, complete guest signals and performance remain unfinished. Default OFF.

Precision and FP NZCV increment (native33/native34b)
Scalar H/S/D precision changes and vector H/S, S/D narrowing/widening have
explicit input/output widths and high-half semantics. Narrow high-half forms
consume the old destination. D->H converts directly, avoiding double rounding
through S; H widening and half narrowing reuse generalized exact bit lowering.
The same mathematical lowerer serves the legacy path without invoking it at
runtime from unified code. AHP/DN/FZ/FZ16/rounding have independent QEMU checks;
all H bit patterns are exhausted for widening under 64 control combinations.

S/D FCMP/FCMPE/FCCMP/FCCMPE produce canonical I64 NZCV and independent ordered
FPSR. Compare's descriptor exact flag denotes signaling-on-any-NaN. A conditional
compare receives a typed bit-transfer of the SSA predicate as its third V128
operand; a false predicate bypasses classification and preserves FPSR. FCSEL
is a pure bit selection, lowered through vector extraction, integer condition
selection and zeroing vector transfer. Numeric/flag/status snapshots and AOT
relocation cover the new operations. IR version is 17. Full guest signal
lifecycle and whole-backend functionality/performance remain incomplete.

Native37b functionality increment (semantic version 20; still default OFF):
- FCVTZS/FCVTZU S/D to W/X and SIMD fixed-point destinations use exact integer
  exponent/significand scaling, truncation and range checks. Host FP scaling is
  intentionally avoided so conversion does not invent overflow/inexact flags.
- Scalar H/S/D and general-register S/D FMOV, high D lane transfers, and all
  scalar/vector FP immediates are pure typed bit operations. Min/max reductions
  retain the architectural pairwise tree and one ordered FPSR result.
- LD/ST1..4 structure, lane and LD1R..4R replicate forms expand to explicit typed
  memory and vector operations. All destination vectors/base writeback publish
  after the final access; every fault snapshot retains pre-instruction registers.
  Stores before a fault remain committed. Register lists wrap modulo 32.
- Native37b validates 832 fixed-point forms against QEMU, 12 FP reductions,
  6,804 independently assembled structure-memory encodings and 512 actual access
  faults with dirty/spilled vectors. These are functionality checks, not full
  backend coverage or cross-app performance acceptance. Remaining integer SIMD,
  crypto, atomic/exclusive semantics, runtime/guest signal boundaries and global
  allocation/performance gates must be completed before any application switch.
