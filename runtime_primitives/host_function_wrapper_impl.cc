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
#include "berberis/base/config_globals.h"
#include "berberis/base/forever_alloc.h"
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
// runtime_library_loongarch64.cc: the berberis.leaf_host_calls trampoline for
// a listed libc leaf registered under its own name, or nullptr.
HostCode FindLeafHostCallEntry(HostCode function, const char* name);

namespace {

struct HostCallData {
  TrampolineFunc trampoline;
  HostCode func;
  bool mask_neutral;
  // Persistently changes the calling thread's signal mask on success.
  bool changes_mask;
};

// libc entry points that can leave the thread's mask changed after a normal
// return. Temporary changes that are restored before returning (ppoll,
// pselect, pthread_create's internal blocking) do not invalidate the cache.
bool ChangesSignalMask(const char* name) {
  if (!name) return false;
  static constexpr const char* kNames[] = {"sigprocmask", "pthread_sigmask", "sigsuspend",
                                           "sigpause",    "sigblock",        "sigsetmask",
                                           "sighold",     "sigrelse",        "sigset",
                                           "siglongjmp",  "longjmp",         "_longjmp",
                                           "setcontext",  "swapcontext"};
  for (const char* candidate : kNames)
    if (!strcmp(name, candidate)) return true;
  return false;
}

// The last queried mask of this thread, valid while no Berberis path has
// changed the mask since (g_host_signal_mask_generation).
struct CachedHostMask {
  HostSigset mask;
  uint64_t generation;
  bool valid;
};
thread_local CachedHostMask g_cached_host_mask{};
std::atomic<int> g_host_mask_cache_override{-1};  // -1: use configuration.
std::atomic<int> g_host_mask_verify_override{-1};
bool HostMaskCacheEnabled() {
  if (int forced = g_host_mask_cache_override.load(std::memory_order_relaxed); forced >= 0)
    return forced;
  static const bool enabled = [] {
    ConfigStr config("BERBERIS_HOST_MASK_CACHE", "berberis.host_mask_cache");
    return config.get() && !strcmp(config.get(), "1");
  }();
  return enabled;
}
std::atomic<int> g_leaf_host_calls_override{-1};  // -1: use configuration.
bool LeafHostCallsEnabled() {
  if (int forced = g_leaf_host_calls_override.load(std::memory_order_relaxed); forced >= 0)
    return forced;
  static const bool enabled = [] {
    ConfigStr config("BERBERIS_LEAF_HOST_CALLS", "berberis.leaf_host_calls");
    return config.get() && !strcmp(config.get(), "1");
  }();
  return enabled;
}
bool HostMaskCacheVerify() {
  if (int forced = g_host_mask_verify_override.load(std::memory_order_relaxed); forced >= 0)
    return forced;
  static const bool verify = getenv("BERBERIS_VERIFY_HOST_MASK") != nullptr;
  return verify;
}
void QueryHostMask(HostSigset* mask) {
  if (HostMaskCacheEnabled() && g_cached_host_mask.valid &&
      g_cached_host_mask.generation == g_host_signal_mask_generation) {
    *mask = g_cached_host_mask.mask;
    if (HostMaskCacheVerify()) {
      HostSigset actual;
      RTSigprocmaskSyscallOrDie(SIG_SETMASK, nullptr, &actual);
      CHECK(memcmp(&actual, mask, sizeof(actual)) == 0);
    }
    return;
  }
  RTSigprocmaskSyscallOrDie(SIG_SETMASK, nullptr, mask);
  if (HostMaskCacheEnabled()) g_cached_host_mask = {*mask, g_host_signal_mask_generation, true};
}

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

// Never destroyed: guest code keeps calling host functions on other threads
// while exit() runs static destructors.
std::mutex& g_host_calls_mutex = *NewForever<std::mutex>();
auto& g_host_calls = *NewForever<std::map<GuestAddr, HostCallData>>();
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
// Minimal setjmp/longjmp for host-call fault recovery. Saves exactly the
// LP64D callee-saved state of the calling frame (ra, sp, fp, s0-s8, fs0-fs7).
// Like sigsetjmp(..., 0) it does not touch the signal mask; unlike bionic's it
// has no cookie/mangling work, which made sigsetjmp ~25% of a host call.
struct HostCallJmpBuf {
  uint64_t regs[20];
};
extern "C" int berberis_HostCallSetjmp(HostCallJmpBuf* buffer) __attribute__((returns_twice));
extern "C" [[noreturn]] void berberis_HostCallLongjmp(HostCallJmpBuf* buffer);
asm(R"(
  .text
  .p2align 2
  .globl berberis_HostCallSetjmp
  .hidden berberis_HostCallSetjmp
  .type berberis_HostCallSetjmp, @function
berberis_HostCallSetjmp:
  st.d $ra, $a0, 0
  st.d $sp, $a0, 8
  st.d $fp, $a0, 16
  st.d $s0, $a0, 24
  st.d $s1, $a0, 32
  st.d $s2, $a0, 40
  st.d $s3, $a0, 48
  st.d $s4, $a0, 56
  st.d $s5, $a0, 64
  st.d $s6, $a0, 72
  st.d $s7, $a0, 80
  st.d $s8, $a0, 88
  fst.d $fs0, $a0, 96
  fst.d $fs1, $a0, 104
  fst.d $fs2, $a0, 112
  fst.d $fs3, $a0, 120
  fst.d $fs4, $a0, 128
  fst.d $fs5, $a0, 136
  fst.d $fs6, $a0, 144
  fst.d $fs7, $a0, 152
  move $a0, $zero
  jr $ra
  .size berberis_HostCallSetjmp, .-berberis_HostCallSetjmp

  .p2align 2
  .globl berberis_HostCallLongjmp
  .hidden berberis_HostCallLongjmp
  .type berberis_HostCallLongjmp, @function
berberis_HostCallLongjmp:
  fld.d $fs0, $a0, 96
  fld.d $fs1, $a0, 104
  fld.d $fs2, $a0, 112
  fld.d $fs3, $a0, 120
  fld.d $fs4, $a0, 128
  fld.d $fs5, $a0, 136
  fld.d $fs6, $a0, 144
  fld.d $fs7, $a0, 152
  ld.d $ra, $a0, 0
  ld.d $sp, $a0, 8
  ld.d $fp, $a0, 16
  ld.d $s0, $a0, 24
  ld.d $s1, $a0, 32
  ld.d $s2, $a0, 40
  ld.d $s3, $a0, 48
  ld.d $s4, $a0, 56
  ld.d $s5, $a0, 64
  ld.d $s6, $a0, 72
  ld.d $s7, $a0, 80
  ld.d $s8, $a0, 88
  addi.w $a0, $zero, 1
  jr $ra
  .size berberis_HostCallLongjmp, .-berberis_HostCallLongjmp
)");

struct HostCallRecovery {
  HostCallJmpBuf jump;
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
    // Proxied libc symbols register their guest stub (pc != arg) with the
    // standard generated marshaller for the listed function. Overrides pass a
    // chain object as arg and never match the list.
    const bool mask_neutral =
        IsMaskNeutralMemoryCall(arg) && (!is_host_func || pc == ToGuestAddr(arg));
    const bool changes_mask = ChangesSignalMask(name);
    HostCode trampoline = AsHostCode(berberis_entry_WrappedHostCall);
    // berberis.leaf_host_calls: the leaf's own trampoline replaces that
    // marshaller and this boundary when dispatched from generated code. The
    // registry entry below still serves RunHostCallFromGuest.
    if (mask_neutral && !changes_mask && LeafHostCallsEnabled()) {
      if (HostCode leaf = FindLeafHostCallEntry(arg, name)) trampoline = leaf;
    } else if (HostCode libm = FindHostLibmEntry(arg, name)) {
      // berberis.host_libm: a guest libm function, or a proxied libm stub,
      // registered for the host function of its own name.
      trampoline = libm;
    }
    {
      std::lock_guard<std::mutex> lock(g_host_calls_mutex);
      g_host_calls.insert_or_assign(pc, HostCallData{func, arg, mask_neutral, changes_mask});
      g_host_calls_generation.fetch_add(1, std::memory_order_release);
    }
    cache->SetWrappedAndUnlock(pc, entry, is_host_func, {AsHostCodeAddr(trampoline), 0});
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
  // Fully assigned before use; avoid -ftrivial-auto-var-init zeroing per call.
  [[clang::uninitialized]] HostCallRecovery recovery;
  HostCallRecovery* previous_recovery = g_host_call_fault_recovery;
  // A query (new_set == nullptr) is unfiltered by both bionic and sigchain.
  // Avoid their interposition/TLS path on every native call, but still read
  // the actual mask every time: successful calls may deliberately change it.
  // Keep the public jump-buffer ABI; never patch libc's private buffer layout.
  recovery.mask_captured = !call.mask_neutral;
  if (recovery.mask_captured) QueryHostMask(&recovery.mask);
  if (berberis_HostCallSetjmp(&recovery.jump) != 0) {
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
  if (call.changes_mask) NoteHostSignalMaskChange();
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

void SetHostMaskCacheForTesting(bool enabled, bool verify) {
  g_host_mask_cache_override.store(enabled, std::memory_order_relaxed);
  g_host_mask_verify_override.store(verify, std::memory_order_relaxed);
  g_cached_host_mask.valid = false;
}

void SetLeafHostCallsForTesting(int enabled) {
  g_leaf_host_calls_override.store(enabled < 0 ? -1 : enabled != 0, std::memory_order_relaxed);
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
  NoteHostSignalMaskChange();
  berberis_HostCallLongjmp(&recovery->jump);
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
