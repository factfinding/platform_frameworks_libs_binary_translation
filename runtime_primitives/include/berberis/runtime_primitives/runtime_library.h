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

#ifndef BERBERIS_RUNTIME_PRIMITIVES_RUNTIME_LIBRARY_H_
#define BERBERIS_RUNTIME_PRIMITIVES_RUNTIME_LIBRARY_H_

#include <cstdint>

#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/runtime_primitives/host_code.h"

namespace berberis {

extern "C" {

void berberis_RunGeneratedCode(ThreadState* state, HostCode code);
void berberis_entry_Interpret();
void berberis_entry_ExitGeneratedCode();
void berberis_entry_Stop();
void berberis_entry_NoExec();
void berberis_entry_HandleLiteCounterThresholdReached();

#if defined(__loongarch__)
// A runtime boundary finishes the current region before entering C++. Guest
// register caches are write-through and are reloaded by the next region.
void berberis_entry_LiteRuntime();
void berberis_entry_LiteRuntimeAndExit();
// berberis.chained_fp_mode: while generated code runs, host FCSR keeps the
// guest rounding mode, also between regions. berberis_RunGeneratedCode saves
// the host FCSR in its frame and sets the guest mode; every trampoline that
// enters C++ restores the host mode and re-establishes the guest mode, from
// the current guest FPCR, before returning to generated code. Nonzero
// (kChainedFpModeOn) enables it; it must agree with enable_chained_fp_mode of
// all running code. kDeferredFpsrFlagsOn additionally makes every trampoline
// that enters C++ fold pending host Flags into guest FPSR (or drop them under
// a special FPCR) and clear them, and start generated code with no Flags; it
// must be set whenever running code uses DeferredFpsrFlags(). kNativeFzOn
// must match NativeFz() of all running code.
__attribute__((__visibility__("hidden"))) extern uint8_t berberis_chained_fp_mode;
// The value the process configuration gave berberis_chained_fp_mode. Tests
// that run code built with explicit parameters pin the live flag instead.
__attribute__((__visibility__("hidden"))) extern uint8_t berberis_configured_chained_fp_mode;
#endif

// TODO(b/232598137): use status variable instead?
void berberis_entry_NotTranslated();
void berberis_entry_Translating();
void berberis_entry_Invalidating();
void berberis_entry_Wrapping();

static_assert(berberis_entry_NotTranslated != berberis_entry_Translating,
              "code to distinguish entry status got optimized");

__attribute__((__visibility__("hidden"))) void berberis_HandleNoExec(ThreadState* state);

}  // extern "C"

// Default of berberis.chained_fp_mode, shared by LiteTranslateParams and the
// trampoline flag so that code and trampolines always agree by default.
inline constexpr bool kChainedFpModeDefault = false;
// berberis_chained_fp_mode bits.
inline constexpr uint8_t kChainedFpModeOn = 1;
inline constexpr uint8_t kDeferredFpsrFlagsOn = 2;
// With kDeferredFpsrFlagsOn: FPCR.FZ alone keeps host Flags (NativeFz()).
inline constexpr uint8_t kNativeFzOn = 4;

// These constants are initialized by InitHostEntries()
extern HostCodeAddr kEntryInterpret;
extern HostCodeAddr kEntryExitGeneratedCode;
extern HostCodeAddr kEntryStop;
extern HostCodeAddr kEntryNoExec;
extern HostCodeAddr kEntryNotTranslated;
extern HostCodeAddr kEntryTranslating;
extern HostCodeAddr kEntryInvalidating;
extern HostCodeAddr kEntryWrapping;

void InitHostEntries();

enum class LiteRuntimeOperation : uint64_t {
  kSyscall,
  kReadCounter,
  kInvalidateInstructionLine,
};

void InvalidateGuestRange(GuestAddr start, GuestAddr end);

// Don't pull in the dependency on guest_abi to runtime_primitives, since GuestArgumentBuffer is
// used strictly in opaque manner here.
struct GuestArgumentBuffer;

void RunGuestCall(GuestAddr pc, GuestArgumentBuffer* buf);
void ExecuteGuestCall(ThreadState* state);

// region digitalis
// Optional hook for exact host-code targets reached by guest control flow.  It
// is consulted before translating a new PC as well as by berberis_HandleNoExec.
// The pre-translation check is necessary when a host executable mapping shares
// a GuestMapShadow executable page with guest code: page permissions alone
// cannot distinguish the two instruction sets.  Since this runs on every new
// translation, handlers must reject ordinary guest PCs cheaply and only do
// expensive work after an exact target match.
//
// Several handlers can be registered; they are tried in registration order
// until one returns true.  AddHandleNoExecHook registers one more handler and
// is meant for library constructors.  SetHandleNoExecHook replaces all
// registered handlers with `hook` (or with none for nullptr); tests use it to
// install a handler of their own.
using HandleNoExecHook = bool (*)(ThreadState* state);
void AddHandleNoExecHook(HandleNoExecHook hook);
void SetHandleNoExecHook(HandleNoExecHook hook);
bool TryHandleNoExecHook(ThreadState* state);
// endregion

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_RUNTIME_LIBRARY_H_
