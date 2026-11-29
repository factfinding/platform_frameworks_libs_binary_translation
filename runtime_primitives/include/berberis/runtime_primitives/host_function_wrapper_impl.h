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

#ifndef BERBERIS_RUNTIME_PRIMITIVES_HOST_FUNCTION_WRAPPER_IMPL_H_
#define BERBERIS_RUNTIME_PRIMITIVES_HOST_FUNCTION_WRAPPER_IMPL_H_

#include <cstddef>
#include <cstdint>

#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/runtime_primitives/checks.h"
#include "berberis/runtime_primitives/host_code.h"

namespace berberis {

// When guest branches to 'pc', call the host function 'func' via trampoline 'trampoline_func'.
// Trampoline is a helper function invoked as 'trampoline_func(func, process_state)'.
// It extracts guest parameters, applies necessary conversions and calls 'func', then converts
// the return value and writes it back to the guest state.
// 'name' is used for debugging.
using TrampolineFunc = void (*)(HostCode, ThreadState*);

struct NamedTrampolineFunc {
  const char* name;
  TrampolineFunc trampoline;
};

void MakeTrampolineCallable(GuestAddr pc,
                            bool is_host_func,
                            TrampolineFunc trampoline_func,
                            HostCode func,
                            const char* name);

// Interpreter-only hosts dispatch wrapped functions without generated code.
void RunHostCallFromGuest(ThreadState* state);

// LoongArch64 host-call fault boundary.  HandleHostSignal uses this to unwind
// a faulting native proxy without terminating the guest process.
#if defined(__loongarch__)
bool IsHostCallFaultRecoveryActive();
[[noreturn]] void RecoverHostCallFault();
// Signal handlers must pass their original ucontext for audited memory leaves.
[[noreturn]] void RecoverHostCallFault(void* context);

// Freeze the wrapped-call registry across a fork-style guest clone. Finish in
// both parent and child (also on clone failure) before allowing host calls.
void PrepareHostCallsForFork();
void FinishHostCallsFork();
// Host-call mask cache (berberis.host_mask_cache, default off). Tests only.
void SetHostMaskCacheForTesting(bool enabled, bool verify);

// berberis.leaf_host_calls (default off, not keyed): a proxied libc leaf of
// the audited memory list (memcpy, memmove, memset, memcmp, strlen, strnlen,
// strcmp, strncmp) registered under its own name dispatches to a
// berberis_entry_LeafHostCall_* trampoline instead of the C++ boundary. The
// choice is made at registration. Tests: 1 or 0 forces it, -1 restores the
// configuration.
void SetLeafHostCallsForTesting(int enabled);
// For a SIGSEGV/SIGBUS inside the host function of such a trampoline on the
// thread of 'state', points 'context' at the trampoline's recovery, which
// keeps x0 and continues at LR like RecoverHostCallFault. Returns false, and
// leaves 'context' alone, for any other fault.
bool RecoverLeafHostCallFault(ThreadState* state, void* context);

// berberis.host_libm (default off, not keyed; berberis.host_libm.<lower-case
// package> overrides it per app), runtime/arm64/host_libm_loongarch64.cc: the
// guest libm's math functions dispatch to trampolines that call the host
// libm's. Tests: 1 or 0 forces the switch, -1 restores the configuration.
bool HostLibmEnabled();
void SetHostLibmForTesting(int enabled);
// The trampoline for the host libm function 'function' registered under its
// own name, or nullptr (also with the switch off).
HostCode FindHostLibmEntry(HostCode function, const char* name);
// Called by InterceptGuestSymbol for each intercepted guest symbol. For the
// expf stub of a guest libm.so, registers that library's other math functions
// at their guest addresses and returns how many it registered.
size_t ForwardGuestLibm(GuestAddr intercepted, const char* library_name, const char* name);
// The same for the guest libm file 'path' whose expf is at 'intercepted'.
size_t ForwardGuestLibmFile(const char* path, GuestAddr intercepted);
// A defined .dynsym entry of the aarch64 ELF file 'path'.
bool ReadGuestDynamicSymbol(const char* path, const char* name, uint64_t* value, uint64_t* size);
#endif

inline void WrapHostFunctionImpl(HostCode func, TrampolineFunc trampoline_func, const char* name) {
  MakeTrampolineCallable(ToGuestAddr(func), true, trampoline_func, func, name);
}

void* UnwrapHostFunction(GuestAddr pc);

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_HOST_FUNCTION_WRAPPER_IMPL_H_
