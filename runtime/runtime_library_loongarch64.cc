/*
 * Copyright (C) 2026 The Android Open Source Project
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

#include "berberis/runtime_primitives/runtime_library.h"

#include <ucontext.h>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"
#include "berberis/runtime_primitives/translation_cache.h"

extern "C" void berberis_HandleInterpret(berberis::ThreadState* state);
extern "C" void berberis_HandleNotTranslated(berberis::ThreadState* state);
extern "C" const void* berberis_GetDispatchAddress(berberis::ThreadState* state);
extern "C" void berberis_HandleLiteCounterThresholdReached(berberis::ThreadState* state);
extern "C" void berberis_HandleLiteRuntime(berberis::ThreadState* state,
                                           uint64_t operand,
                                           berberis::LiteRuntimeOperation operation);

// Inline assembly needs an unmangled entry for the C++ host-call dispatcher.
__attribute__((used, __visibility__("hidden"))) extern "C" void berberis_RunHostCallFromGuest(
    berberis::ThreadState* state) {
  berberis::RunHostCallFromGuest(state);
}

// Generated-code ABI:
//   $s8 - ThreadState pointer
//   $s7 - current guest PC
// All other caller-saved registers may be clobbered by a translated region.
// The frame is 96 bytes so $sp remains 16-byte aligned at calls. Regions pop
// their own frames before entering a trampoline, so every trampoline runs on
// berberis_RunGeneratedCode's frame; its slot 88 holds the host FCSR while
// berberis_chained_fp_mode is set.
// clang-format off
// Uses only $t2-$t4: $a1/$a2 (LiteRuntimeAndExit) and $t1 stay intact. Like
// the per-region restore it replaces, a differing mode restores the saved
// FCSR exactly, Flags and Cause included. With kDeferredFpsrFlagsOn, pending
// host Flags (I U O Z V, bits 16..20) are first ORed into guest FPSR (IOC DZC
// OFC UFC IXC), or dropped when FPCR has FZ/DN/FIZ/AH/NEP set (FZ alone
// keeps them with kNativeFzOn), and cleared.
#define RESTORE_HOST_FP_MODE                                            \
      "la.local $t2, berberis_chained_fp_mode\n"                       \
      "ld.bu $t2, $t2, 0\n"                                            \
      "beqz $t2, 3f\n"                                                 \
      "movfcsr2gr $t3, $fcsr0\n"                                       \
      "andi $t4, $t2, 2\n"                                             \
      "beqz $t4, 2f\n"                                                 \
      "bstrpick.d $t4, $t3, 20, 16\n"                                  \
      "beqz $t4, 2f\n"                                                 \
      "andi $t4, $t2, 4\n"                                             \
      "ld.wu $t2, $s8, %[Fpcr]\n"                                      \
      "rotri.w $t2, $t2, 24\n"                                         \
      "andi $t2, $t2, 0x703\n"                                         \
      "beqz $t4, 6f\n"                                                 \
      "andi $t2, $t2, 0x702\n"                                         \
      "6:\n"                                                           \
      "bnez $t2, 1f\n"                                                 \
      "bitrev.w $t4, $t3\n"                                            \
      "bstrpick.d $t4, $t4, 15, 11\n"                                  \
      "ld.wu $t2, $s8, %[Fpsr]\n"                                      \
      "or $t2, $t2, $t4\n"                                             \
      "st.w $t2, $s8, %[Fpsr]\n"                                       \
      "1:\n"                                                           \
      "movgr2fcsr $fcsr2, $zero\n"                                     \
      "2:\n"                                                           \
      "ld.d $t2, $sp, 88\n"                                            \
      "xor $t4, $t3, $t2\n"                                            \
      "andi $t4, $t4, 0x31f\n"                                         \
      "beqz $t4, 3f\n"                                                 \
      "movgr2fcsr $fcsr0, $t2\n"                                       \
      "3:\n"
// Saves the current (host) FCSR in slot 88 and sets the guest rounding mode
// from cached FPCR with no exception enables, as the unified backend does.
// With kDeferredFpsrFlagsOn, host Flags left by C++ are cleared: generated
// code treats every Flag as a pending guest exception.
// Uses only $t2-$t5: $a1 (the entry) and $t1 (a dispatch target) stay intact.
#define ENTER_GUEST_FP_MODE                                             \
      "la.local $t2, berberis_chained_fp_mode\n"                       \
      "ld.bu $t5, $t2, 0\n"                                            \
      "beqz $t5, 4f\n"                                                 \
      "movfcsr2gr $t4, $fcsr0\n"                                       \
      "st.d $t4, $sp, 88\n"                                            \
      "ld.wu $t2, $s8, %[Fpcr]\n"                                      \
      "bstrpick.d $t2, $t2, 23, 22\n"                                  \
      "slli.d $t2, $t2, 1\n"                                           \
      "addi.d $t3, $zero, 120\n"                                       \
      "srl.d $t3, $t3, $t2\n"                                          \
      "andi $t3, $t3, 3\n"                                             \
      "slli.d $t3, $t3, 8\n"                                           \
      "andi $t2, $t5, 2\n"                                             \
      "beqz $t2, 5f\n"                                                 \
      "bstrpick.d $t2, $t4, 20, 16\n"                                  \
      "5:\n"                                                           \
      "andi $t5, $t4, 0x31f\n"                                         \
      "xor $t5, $t5, $t3\n"                                            \
      "or $t5, $t5, $t2\n"                                             \
      "beqz $t5, 4f\n"                                                 \
      "slli.d $t2, $t2, 16\n"                                          \
      "xor $t4, $t4, $t2\n"                                            \
      "bstrins.d $t4, $zero, 9, 0\n"                                   \
      "or $t4, $t4, $t3\n"                                             \
      "movgr2fcsr $fcsr0, $t4\n"                                       \
      "4:\n"
#define END_GENERATED_CODE(EXIT_INSN)                                   \
  asm(                                                                  \
      RESTORE_HOST_FP_MODE                                              \
      "st.d $s7, $s8, %[InsnAddr]\n"                                   \
      "addi.w $t0, $zero, %[OutsideGeneratedCode]\n"                   \
      "st.b $t0, $s8, %[Residence]\n"                                  \
      "move $a0, $s8\n"                                                \
      "ld.d $ra, $sp, 80\n"                                            \
      "ld.d $fp, $sp, 72\n"                                            \
      "ld.d $s0, $sp, 64\n"                                            \
      "ld.d $s1, $sp, 56\n"                                            \
      "ld.d $s2, $sp, 48\n"                                            \
      "ld.d $s3, $sp, 40\n"                                            \
      "ld.d $s4, $sp, 32\n"                                            \
      "ld.d $s5, $sp, 24\n"                                            \
      "ld.d $s6, $sp, 16\n"                                            \
      "ld.d $s7, $sp, 8\n"                                             \
      "ld.d $s8, $sp, 0\n"                                             \
      "addi.d $sp, $sp, 96\n"                                          \
      EXIT_INSN                                                         \
      ::[InsnAddr] "I"(offsetof(berberis::ThreadState, cpu.insn_addr)), \
      [Residence] "I"(offsetof(berberis::ThreadState, residence)),      \
      [OutsideGeneratedCode] "I"(berberis::kOutsideGeneratedCode),      \
      [Fpcr] "I"(offsetof(berberis::ThreadState, cpu.cached_fpcr)),     \
      [Fpsr] "I"(offsetof(berberis::ThreadState, cpu.emulated_fpsr)))
// clang-format on

namespace berberis {

extern "C" {

// Referenced from the trampolines' inline assembly, which LTO cannot see.
[[gnu::used]] uint8_t berberis_chained_fp_mode = kChainedFpModeDefault;
uint8_t berberis_configured_chained_fp_mode = kChainedFpModeDefault;

[[gnu::naked]] [[gnu::noinline]] void berberis_RunGeneratedCode(ThreadState* state, HostCode code) {
  // $a0 contains state and $a1 contains the generated-code entry.
  // clang-format off
  asm(
      "addi.d $sp, $sp, -96\n"
      "st.d $s8, $sp, 0\n"
      "st.d $s7, $sp, 8\n"
      "st.d $s6, $sp, 16\n"
      "st.d $s5, $sp, 24\n"
      "st.d $s4, $sp, 32\n"
      "st.d $s3, $sp, 40\n"
      "st.d $s2, $sp, 48\n"
      "st.d $s1, $sp, 56\n"
      "st.d $s0, $sp, 64\n"
      "st.d $fp, $sp, 72\n"
      "st.d $ra, $sp, 80\n"
      "move $s8, $a0\n"
      ENTER_GUEST_FP_MODE
      "ld.d $s7, $s8, %[InsnAddr]\n"
      "addi.w $t0, $zero, %[InsideGeneratedCode]\n"
      "st.b $t0, $s8, %[Residence]\n"
      "jr $a1\n"
      ::[InsnAddr] "I"(offsetof(ThreadState, cpu.insn_addr)),
      [Residence] "I"(offsetof(ThreadState, residence)),
      [InsideGeneratedCode] "I"(kInsideGeneratedCode),
      [Fpcr] "I"(offsetof(ThreadState, cpu.cached_fpcr)),
      [Fpsr] "I"(offsetof(ThreadState, cpu.emulated_fpsr)));
  // clang-format on
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_Interpret() {
  // clang-format off
  asm(
      RESTORE_HOST_FP_MODE
      "st.d $s7, $s8, %[InsnAddr]\n"
      "addi.w $t0, $zero, %[OutsideGeneratedCode]\n"
      "st.b $t0, $s8, %[Residence]\n"
      "move $a0, $s8\n"
      "bl berberis_HandleInterpret\n"
      "move $a0, $s8\n"
      "bl berberis_GetDispatchAddress\n"
      "move $t1, $a0\n"
      // C++ may have changed guest FPCR or, deliberately, the host mode.
      ENTER_GUEST_FP_MODE
      "ld.d $s7, $s8, %[InsnAddr]\n"
      "addi.w $t0, $zero, %[InsideGeneratedCode]\n"
      "st.b $t0, $s8, %[Residence]\n"
      "jr $t1\n"
      ::[InsnAddr] "I"(offsetof(ThreadState, cpu.insn_addr)),
      [Residence] "I"(offsetof(ThreadState, residence)),
      [OutsideGeneratedCode] "I"(kOutsideGeneratedCode),
      [InsideGeneratedCode] "I"(kInsideGeneratedCode),
      [Fpcr] "I"(offsetof(ThreadState, cpu.cached_fpcr)),
      [Fpsr] "I"(offsetof(ThreadState, cpu.emulated_fpsr)));
  // clang-format on
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_ExitGeneratedCode() {
  END_GENERATED_CODE("jr $ra\n");
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_LiteRuntimeAndExit() {
  // a1/a2 carry the operand and predecoded operation. END_GENERATED_CODE
  // preserves them while restoring the caller's frame and residence.
  END_GENERATED_CODE("b berberis_HandleLiteRuntime\n");
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_LiteRuntime() {
  // Do not resume inside the old region: the helper may invalidate its code,
  // change architectural registers, deliver a signal, or create a thread.
  // clang-format off
  asm(
      RESTORE_HOST_FP_MODE
      "st.d $s7, $s8, %[InsnAddr]\n"
      "addi.w $t0, $zero, %[OutsideGeneratedCode]\n"
      "st.b $t0, $s8, %[Residence]\n"
      "move $a0, $s8\n"
      "bl berberis_HandleLiteRuntime\n"
      "move $a0, $s8\n"
      "bl berberis_GetDispatchAddress\n"
      "move $t1, $a0\n"
      // C++ may have changed guest FPCR or, deliberately, the host mode.
      ENTER_GUEST_FP_MODE
      "ld.d $s7, $s8, %[InsnAddr]\n"
      "addi.w $t0, $zero, %[InsideGeneratedCode]\n"
      "st.b $t0, $s8, %[Residence]\n"
      "jr $t1\n"
      ::[InsnAddr] "I"(offsetof(ThreadState, cpu.insn_addr)),
      [Residence] "I"(offsetof(ThreadState, residence)),
      [OutsideGeneratedCode] "I"(kOutsideGeneratedCode),
      [InsideGeneratedCode] "I"(kInsideGeneratedCode),
      [Fpcr] "I"(offsetof(ThreadState, cpu.cached_fpcr)),
      [Fpsr] "I"(offsetof(ThreadState, cpu.emulated_fpsr)));
  // clang-format on
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_Stop() {
  END_GENERATED_CODE("jr $ra\n");
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_NoExec() {
  END_GENERATED_CODE("b berberis_HandleNoExec\n");
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_NotTranslated() {
  END_GENERATED_CODE("b berberis_HandleNotTranslated\n");
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_Translating() {
  END_GENERATED_CODE("jr $ra\n");
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_Invalidating() {
  END_GENERATED_CODE("jr $ra\n");
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_Wrapping() {
  END_GENERATED_CODE("jr $ra\n");
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_HandleLiteCounterThresholdReached() {
  END_GENERATED_CODE("b berberis_HandleLiteCounterThresholdReached\n");
}

[[gnu::naked]] [[gnu::noinline]] void berberis_entry_WrappedHostCall() {
  // clang-format off
  asm(
      RESTORE_HOST_FP_MODE
      "st.d $s7, $s8, %[InsnAddr]\n"
      "addi.w $t0, $zero, %[OutsideGeneratedCode]\n"
      "st.b $t0, $s8, %[Residence]\n"
      "move $a0, $s8\n"
      "bl berberis_RunHostCallFromGuest\n"
      "move $a0, $s8\n"
      "bl berberis_GetDispatchAddress\n"
      "move $t1, $a0\n"
      // C++ may have changed guest FPCR or, deliberately, the host mode.
      ENTER_GUEST_FP_MODE
      "ld.d $s7, $s8, %[InsnAddr]\n"
      "addi.w $t0, $zero, %[InsideGeneratedCode]\n"
      "st.b $t0, $s8, %[Residence]\n"
      "jr $t1\n"
      ::[InsnAddr] "I"(offsetof(ThreadState, cpu.insn_addr)),
      [Residence] "I"(offsetof(ThreadState, residence)),
      [OutsideGeneratedCode] "I"(kOutsideGeneratedCode),
      [InsideGeneratedCode] "I"(kInsideGeneratedCode),
      [Fpcr] "I"(offsetof(ThreadState, cpu.cached_fpcr)),
      [Fpsr] "I"(offsetof(ThreadState, cpu.emulated_fpsr)));
  // clang-format on
}

// berberis.leaf_host_calls: one trampoline per audited libc leaf
// (IsMaskNeutralMemoryCall), installed instead of berberis_entry_WrappedHostCall
// for the proxied symbol of that name (FindLeafHostCallEntry). It does what
// RunHostCallFromGuest and the leaf's standard trampoline do, without C++:
// - It passes x0..x2 by the C prototype (memset's int sign-extended) and
//   stores the result as the trampoline does: a pointer or size_t in all of
//   x0, an int in its low 32 bits. One difference: the generated arm64 libc
//   table declares memcmp's size as int32_t, so the trampoline sign-extends
//   w2, while the leaf passes all of x2, the guest's size_t. They agree below
//   2 GiB. The proxied libc forwards memcpy, memset, memcmp and strlen; the
//   other four are guest code today.
// - FCSR keeps the guest mode and any pending Flags. The leaves have no FP or
//   FCSR instructions (tests/leafcall-20261128/leafscan.sh), so this is the
//   same as a transition between two regions, and no Flags need reconciling.
// - During the call insn_addr is the wrapper's PC and the thread is outside
//   generated code, as in berberis_entry_WrappedHostCall: an asynchronous
//   signal stays pending, and the return exits generated code when one is.
// - leaf_host_call_sp holds $sp during the call. The leaves never move $sp or
//   write $s8, so RecoverLeafHostCallFault recognizes a fault inside the call
//   by both and resumes at berberis_entry_LeafHostCallFault.
// Then it dispatches to the guest LR like a region's indirect exit.
struct LeafHostFunctions {
  void* (*memcpy_fn)(void*, const void*, size_t);
  void* (*memmove_fn)(void*, const void*, size_t);
  void* (*memset_fn)(void*, int, size_t);
  int (*memcmp_fn)(const void*, const void*, size_t);
  size_t (*strlen_fn)(const char*);
  size_t (*strnlen_fn)(const char*, size_t);
  int (*strcmp_fn)(const char*, const char*);
  int (*strncmp_fn)(const char*, const char*, size_t);
};
// Read by the trampolines' inline assembly. Relocated before any code runs.
[[gnu::used]]
__attribute__((visibility("hidden"))) LeafHostFunctions berberis_leaf_host_functions = {
    std::memcpy,
    std::memmove,
    std::memset,
    std::memcmp,
    std::strlen,
    ::strnlen,
    std::strcmp,
    std::strncmp};
// TranslationCache::main_table_ptr(), set by FindLeafHostCallEntry before it
// returns a trampoline for registration.
[[gnu::used]] __attribute__((visibility("hidden"))) const void* berberis_leaf_dispatch_table =
    nullptr;
static_assert(offsetof(ThreadState, leaf_host_call_sp) < 2048);
static_assert(offsetof(ThreadState, cpu.x) + 30 * 8 < 2048);

// clang-format off
#define LEAF_HOST_CALL_ENTRY(NAME, CONVERT, STORE)                                 \
  [[gnu::naked]] [[gnu::noinline]] void berberis_entry_LeafHostCall_##NAME() {     \
    asm("st.d $s7, $s8, %[InsnAddr]\n"                                             \
        "addi.w $t0, $zero, %[OutsideGeneratedCode]\n"                             \
        "st.b $t0, $s8, %[Residence]\n"                                            \
        "st.d $sp, $s8, %[LeafSp]\n"                                               \
        "ld.d $a0, $s8, %[X0]\n"                                                   \
        "ld.d $a1, $s8, %[X1]\n"                                                   \
        "ld.d $a2, $s8, %[X2]\n"                                                   \
        CONVERT                                                                    \
        "la.local $t0, berberis_leaf_host_functions\n"                             \
        "ld.d $t0, $t0, %[Function]\n"                                             \
        "jirl $ra, $t0, 0\n"                                                       \
        STORE " $a0, $s8, %[X0]\n"                                                 \
        "b berberis_LeafHostCallReturn\n"                                          \
        ::[InsnAddr] "I"(offsetof(ThreadState, cpu.insn_addr)),                    \
        [Residence] "I"(offsetof(ThreadState, residence)),                         \
        [OutsideGeneratedCode] "I"(kOutsideGeneratedCode),                         \
        [LeafSp] "I"(offsetof(ThreadState, leaf_host_call_sp)),                    \
        [X0] "I"(offsetof(ThreadState, cpu.x)),                                    \
        [X1] "I"(offsetof(ThreadState, cpu.x) + 8),                                \
        [X2] "I"(offsetof(ThreadState, cpu.x) + 16),                               \
        [Function] "I"(offsetof(LeafHostFunctions, NAME##_fn)));                   \
  }
// clang-format on

LEAF_HOST_CALL_ENTRY(memcpy, "", "st.d")
LEAF_HOST_CALL_ENTRY(memmove, "", "st.d")
LEAF_HOST_CALL_ENTRY(memset, "addi.w $a1, $a1, 0\n", "st.d")
LEAF_HOST_CALL_ENTRY(memcmp, "", "st.w")
LEAF_HOST_CALL_ENTRY(strlen, "", "st.d")
LEAF_HOST_CALL_ENTRY(strnlen, "", "st.d")
LEAF_HOST_CALL_ENTRY(strcmp, "", "st.w")
LEAF_HOST_CALL_ENTRY(strncmp, "", "st.w")
#undef LEAF_HOST_CALL_ENTRY

// The leaf trampolines' common tail: IndirectDispatch to LR (without the
// return cache), or an exit from generated code when a signal is pending.
// Hidden, so the trampolines' "b" reaches it directly rather than via the PLT;
// used, because only inline assembly refers to it.
[[gnu::used]] [[gnu::naked]] [[gnu::noinline]] __attribute__((visibility("hidden"))) void
berberis_LeafHostCallReturn() {
  // clang-format off
  asm(
      "st.d $zero, $s8, %[LeafSp]\n"
      "ld.d $s7, $s8, %[X30]\n"
      "ld.bu $t0, $s8, %[PendingSignals]\n"
      "addi.d $t1, $zero, %[PendingSignalsPresent]\n"
      "beq $t0, $t1, 1f\n"
      "la.local $t0, berberis_leaf_dispatch_table\n"
      "ld.d $t0, $t0, 0\n"
      "bstrpick.d $t1, $s7, 47, 24\n"
      "alsl.d $t0, $t1, $t0, 3\n"
      "ld.d $t0, $t0, 0\n"
      "bstrpick.d $t1, $s7, 23, 0\n"
      "alsl.d $t0, $t1, $t0, 3\n"
      "ld.d $t0, $t0, 0\n"
      "addi.w $t1, $zero, %[InsideGeneratedCode]\n"
      "st.b $t1, $s8, %[Residence]\n"
      "jr $t0\n"
      "1:\n"
      "b berberis_entry_ExitGeneratedCode\n"
      ::[LeafSp] "I"(offsetof(ThreadState, leaf_host_call_sp)),
      [X30] "I"(offsetof(ThreadState, cpu.x) + 30 * 8),
      [PendingSignals] "I"(offsetof(ThreadState, pending_signals_status)),
      [PendingSignalsPresent] "I"(kPendingSignalsPresent),
      [Residence] "I"(offsetof(ThreadState, residence)),
      [InsideGeneratedCode] "I"(kInsideGeneratedCode));
  // clang-format on
}

// Where RecoverLeafHostCallFault resumes a faulting leaf: $sp is the
// trampoline's (berberis_RunGeneratedCode's frame) and $s8 the state. x0 keeps
// the guest's value; the guest continues at LR through the C++ loop, which
// also restores the callee-saved registers.
[[gnu::naked]] [[gnu::noinline]] void berberis_entry_LeafHostCallFault() {
  // clang-format off
  asm(
      "st.d $zero, $s8, %[LeafSp]\n"
      "ld.d $s7, $s8, %[X30]\n"
      "b berberis_entry_ExitGeneratedCode\n"
      ::[LeafSp] "I"(offsetof(ThreadState, leaf_host_call_sp)),
      [X30] "I"(offsetof(ThreadState, cpu.x) + 30 * 8));
  // clang-format on
}

}  // extern "C"

HostCode FindLeafHostCallEntry(HostCode function, const char* name) {
  struct Leaf {
    const char* name;
    HostCode function;
    void (*entry)();
  };
  const auto& f = berberis_leaf_host_functions;
  const Leaf leaves[] = {
      {"memcpy", AsHostCode(f.memcpy_fn), berberis_entry_LeafHostCall_memcpy},
      {"memmove", AsHostCode(f.memmove_fn), berberis_entry_LeafHostCall_memmove},
      {"memset", AsHostCode(f.memset_fn), berberis_entry_LeafHostCall_memset},
      {"memcmp", AsHostCode(f.memcmp_fn), berberis_entry_LeafHostCall_memcmp},
      {"strlen", AsHostCode(f.strlen_fn), berberis_entry_LeafHostCall_strlen},
      {"strnlen", AsHostCode(f.strnlen_fn), berberis_entry_LeafHostCall_strnlen},
      {"strcmp", AsHostCode(f.strcmp_fn), berberis_entry_LeafHostCall_strcmp},
      {"strncmp", AsHostCode(f.strncmp_fn), berberis_entry_LeafHostCall_strncmp},
  };
  if (!name) return nullptr;
  for (const Leaf& leaf : leaves) {
    if (leaf.function != function || strcmp(leaf.name, name)) continue;
    berberis_leaf_dispatch_table = TranslationCache::GetInstance()->main_table_ptr();
    return AsHostCode(leaf.entry);
  }
  return nullptr;
}

bool RecoverLeafHostCallFault(ThreadState* state, void* context) {
  if (!state || !state->leaf_host_call_sp) return false;
  auto& mcontext = static_cast<ucontext_t*>(context)->uc_mcontext;
  // $sp (r3) and $s8 (r31) as the trampoline left them: a fault inside the
  // leaf, not one of a handler or other code running meanwhile.
  if (mcontext.sc_regs[3] != state->leaf_host_call_sp ||
      mcontext.sc_regs[31] != reinterpret_cast<uintptr_t>(state)) {
    return false;
  }
  mcontext.sc_pc = reinterpret_cast<uintptr_t>(berberis_entry_LeafHostCallFault);
  return true;
}

}  // namespace berberis
