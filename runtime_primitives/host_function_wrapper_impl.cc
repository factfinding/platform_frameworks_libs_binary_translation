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

#include "berberis/runtime_primitives/host_function_wrapper_impl.h"

#include <setjmp.h>
#include <ucontext.h>
#include <array>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/host_signal.h"
#include "berberis/base/tracing.h"
#include "berberis/code_gen_lib/gen_adaptor.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/runtime_primitives/checks.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {

#if defined(__loongarch__)
extern "C" void berberis_entry_WrappedHostCall();

namespace {

struct HostCallData {
  TrampolineFunc trampoline;
  HostCode func;
  bool mask_neutral;
};

// Only exact libc implementations with no callbacks or signal-mask effects.
// Do not infer this property from symbol names or extend it to arbitrary Vulkan
// calls. Their standard generated trampolines only marshal scalar/pointer args.
// A fault in these leaves can use the interrupted mask from the signal frame.
// This avoids both a per-call query and a cache of masks across native calls.
bool IsMaskNeutralMemoryCall(HostCode function) {
  return function == AsHostCode(std::memcpy) || function == AsHostCode(std::memmove) ||
         function == AsHostCode(std::memset) || function == AsHostCode(std::memcmp) ||
         function == AsHostCode(std::strlen) || function == AsHostCode(::strnlen) ||
         function == AsHostCode(std::strcmp) || function == AsHostCode(std::strncmp);
}

std::mutex g_host_calls_mutex;
std::map<GuestAddr, HostCallData> g_host_calls;
// Published under the registration lock, before the dispatch entry is exposed.
// Rewrapping an invalidated address must retire every thread's cached tuple.
std::atomic<uint64_t> g_host_calls_generation{1};
struct CachedHostCall {
  GuestAddr pc = 0;
  uint64_t generation = 0;
  HostCallData call{};
};
// Bounded per-thread storage; collisions fall back to the authoritative map.
thread_local std::array<CachedHostCall, 64> g_cached_host_calls;
struct HostCallRecovery {
  sigjmp_buf jump;
  HostSigset mask;
  bool mask_captured;
};
thread_local HostCallRecovery* g_host_call_fault_recovery;

}  // namespace
#endif

void MakeTrampolineCallable(GuestAddr pc,
                            bool is_host_func,
                            TrampolineFunc func,
                            HostCode arg,
                            const char* name) {
  if (!pc) {
    return;
  }

  // Guest address for wrapped host function must be properly aligned, otherwise
  // the guest simply can't encode it to call by immediate. We are unlikely affected,
  // as calling an external symbol by immediate requires text relocation, but
  // we should still issue an error.
  if (!IsProgramCounterProperlyAlignedForArch(pc)) {
    TRACE("address %p of wrapped host function '%s' is not aligned", ToHostAddr<void>(pc), name);
  }
  TranslationCache* cache = TranslationCache::GetInstance();
  GuestCodeEntry* entry = cache->AddAndLockForWrapping(pc);
  if (entry) {
#if defined(__loongarch__)
    {
      std::lock_guard<std::mutex> lock(g_host_calls_mutex);
      g_host_calls.insert_or_assign(
          pc,
          // Proxied libc symbols register their guest stub (pc != arg) with the
          // standard generated marshaller for the listed function. Overrides
          // pass a chain object as arg and never match the list.
          HostCallData{func,
                       arg,
                       IsMaskNeutralMemoryCall(arg) && (!is_host_func || pc == ToGuestAddr(arg))});
      g_host_calls_generation.fetch_add(1, std::memory_order_release);
    }
    cache->SetWrappedAndUnlock(
        pc, entry, is_host_func, {AsHostCodeAddr(AsHostCode(berberis_entry_WrappedHostCall)), 0});
#else
    MachineCode mc;
    GenTrampolineAdaptor(&mc, pc, AsHostCode(func), arg, name);
    cache->SetWrappedAndUnlock(pc,
                               entry,
                               is_host_func,
                               // TODO(b/232598137): Maybe use ColdCodePool?
                               {GetDefaultCodePoolInstance()->Add(&mc), mc.install_size()});
#endif
  }
}

void RunHostCallFromGuest(ThreadState* state) {
#if defined(__loongarch__)
  CPUState& cpu = GetCPUState(*state);
  const GuestAddr pc = GetInsnAddr(cpu);
  // Include higher address bits so separately aligned wrappers do not all
  // alias. The complete PC is checked; the hash is never an identity proof.
  const size_t slot = ((pc >> 2) ^ (pc >> 8) ^ (pc >> 16)) & 63;
  auto& cached = g_cached_host_calls[slot];
  auto generation = g_host_calls_generation.load(std::memory_order_acquire);
  if (pc != cached.pc || generation != cached.generation) {
    std::lock_guard<std::mutex> lock(g_host_calls_mutex);
    auto it = g_host_calls.find(pc);
    CHECK(it != g_host_calls.end());
    cached = {pc, g_host_calls_generation.load(std::memory_order_relaxed), it->second};
  }
  // A nested native-to-guest callback may replace this TLS slot. Keep the
  // selected trampoline and its argument together for this invocation.
  const HostCallData call = cached.call;
  // A synchronous fault in a proxied host function has no generated-code
  // recovery PC.  Establish a per-thread escape point so HandleHostSignal can
  // abort the host transaction without terminating the process.
  HostCallRecovery recovery;
  HostCallRecovery* previous_recovery = g_host_call_fault_recovery;
  // A query (new_set == nullptr) is unfiltered by both bionic and sigchain.
  // Avoid their interposition/TLS path on every native call, but still read
  // the actual mask every time: successful calls may deliberately change it.
  // Keep the public jump-buffer ABI; never patch libc's private buffer layout.
  recovery.mask_captured = !call.mask_neutral;
  if (recovery.mask_captured) RTSigprocmaskSyscallOrDie(SIG_SETMASK, nullptr, &recovery.mask);
  if (sigsetjmp(recovery.jump, 0) != 0) {
    g_host_call_fault_recovery = previous_recovery;
    // The native proxy call was unwound, so it cannot be retried at the guest
    // wrapper address.  Resume its caller and retain x0 as the compatibility
    // result.
    SetInsnAddr(cpu, GetLinkRegister(cpu));
    return;
  }
  g_host_call_fault_recovery = &recovery;
  call.trampoline(call.func, state);
  g_host_call_fault_recovery = previous_recovery;
  SetInsnAddr(cpu, GetLinkRegister(cpu));
#else
  UNUSED(state);
#endif
}

#if defined(__loongarch__)
void PrepareHostCallsForFork() {
  g_host_calls_mutex.lock();
}

void FinishHostCallsFork() {
  g_host_calls_mutex.unlock();
}

bool IsHostCallFaultRecoveryActive() {
  return g_host_call_fault_recovery != nullptr;
}

[[noreturn]] void RecoverHostCallFault() {
  RecoverHostCallFault(nullptr);
}

[[noreturn]] void RecoverHostCallFault(void* context) {
  CHECK(g_host_call_fault_recovery);
  // Restore through the same interposed API as siglongjmp(..., savesigs=1),
  // retaining reserved/claimed signal filtering on this exceptional path.
  HostCallRecovery* recovery = g_host_call_fault_recovery;
  // Unknown/native-callback calls retain the exact entry snapshot. A verified
  // mask-neutral libc leaf instead uses the kernel's pre-handler mask, so no
  // handler-added blocked signals leak through siglongjmp(..., savesigs=0).
  CHECK(recovery->mask_captured || context);
  const HostSigset* mask =
      recovery->mask_captured ? &recovery->mask : &static_cast<ucontext_t*>(context)->uc_sigmask;
  sigprocmask(SIG_SETMASK, mask, nullptr);
  siglongjmp(recovery->jump, 1);
}
#endif

void* UnwrapHostFunction(GuestAddr pc) {
  if (TranslationCache::GetInstance()->IsHostFunctionWrapped(pc)) {
    // Wrapped entry.
    return ToHostAddr<void>(pc);
  }
  return nullptr;
}

}  // namespace berberis
