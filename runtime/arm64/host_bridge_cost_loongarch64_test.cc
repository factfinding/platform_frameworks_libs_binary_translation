// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <setjmp.h>
#include <signal.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "berberis/base/host_signal.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
alignas(16) std::array<uint32_t, 4096> bridge_targets;
GuestAddr BridgePc(size_t i) {
  return ToGuestAddr(&bridge_targets[i]);
}
void Register(size_t i, TrampolineFunc fn) {
  InitHostEntries();
  MakeTrampolineCallable(BridgePc(i), false, fn, nullptr, "bridge-cost-probe");
}
void FaultSignal(int, siginfo_t*, void* context) {
  if (!IsHostCallFaultRecoveryActive()) _exit(111);
  RecoverHostCallFault(context);
}
struct SignalScope {
  sigset_t mask{};
  struct sigaction previous{};
  SignalScope() {
    // These cases describe the default contract with the mask cache off. A
    // device may enable berberis.host_mask_cache persistently; the cache test
    // below opts in explicitly.
    SetHostMaskCacheForTesting(false, false);
    sigprocmask(SIG_SETMASK, nullptr, &mask);
    struct sigaction action{};
    action.sa_sigaction = FaultSignal;
    action.sa_flags = SA_SIGINFO;
    sigemptyset(&action.sa_mask);
    sigaction(SIGSEGV, &action, &previous);
  }
  ~SignalScope() {
    sigaction(SIGSEGV, &previous, nullptr);
    sigprocmask(SIG_SETMASK, &mask, nullptr);
  }
};
void ChangeMask() {
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGUSR1);
  sigprocmask(SIG_BLOCK, &set, nullptr);
  sigemptyset(&set);
  sigaddset(&set, SIGUSR2);
  sigprocmask(SIG_UNBLOCK, &set, nullptr);
}
void NullFault() {
  volatile uintptr_t address = 0;
  *reinterpret_cast<volatile uint8_t*>(address) = 0;
}
void MaskThenFault(HostCode, ThreadState*) {
  ChangeMask();
  NullFault();
}
void NormalMaskChange(HostCode, ThreadState*) {
  ChangeMask();
}
thread_local bool nested_active;
void NestedFault(HostCode, ThreadState* state) {
  auto lr = state->cpu.x[30];
  state->cpu.insn_addr = BridgePc(1);
  state->cpu.x[30] = BridgePc(63);
  RunHostCallFromGuest(state);
  nested_active = IsHostCallFaultRecoveryActive() && state->cpu.insn_addr == BridgePc(63);
  state->cpu.x[30] = lr;
  state->cpu.x[0] += 7;
  NullFault();
}
void EstablishMask() {
  sigset_t set;
  sigemptyset(&set);
  sigaddset(&set, SIGUSR2);
  sigprocmask(SIG_SETMASK, &set, nullptr);
}
void ExpectEntryMask() {
  sigset_t mask;
  ASSERT_EQ(sigprocmask(SIG_SETMASK, nullptr, &mask), 0);
  EXPECT_EQ(sigismember(&mask, SIGUSR2), 1);
  EXPECT_EQ(sigismember(&mask, SIGUSR1), 0);
  EXPECT_EQ(sigismember(&mask, SIGSEGV), 0);
}
TEST(HostBridgeBoundaryTest, FaultRestoresEntryMaskAndNestedRecovery) {
  SignalScope signals;
  EstablishMask();
  Register(1, MaskThenFault);
  Register(2, NestedFault);
  ThreadState state{};
  state.cpu.insn_addr = BridgePc(1);
  state.cpu.x[30] = BridgePc(60);
  state.cpu.x[0] = 13;
  RunHostCallFromGuest(&state);
  EXPECT_EQ(state.cpu.insn_addr, BridgePc(60));
  EXPECT_EQ(state.cpu.x[0], 13u);
  EXPECT_FALSE(IsHostCallFaultRecoveryActive());
  ExpectEntryMask();
  state.cpu.insn_addr = BridgePc(2);
  RunHostCallFromGuest(&state);
  EXPECT_TRUE(nested_active);
  EXPECT_EQ(state.cpu.insn_addr, BridgePc(60));
  EXPECT_EQ(state.cpu.x[0], 20u);
  EXPECT_FALSE(IsHostCallFaultRecoveryActive());
  ExpectEntryMask();
}
TEST(HostBridgeBoundaryTest, NormalReturnPreservesNativeMaskChanges) {
  SignalScope signals;
  EstablishMask();
  Register(3, NormalMaskChange);
  ThreadState state{};
  state.cpu.insn_addr = BridgePc(3);
  state.cpu.x[30] = BridgePc(60);
  RunHostCallFromGuest(&state);
  sigset_t mask;
  ASSERT_EQ(sigprocmask(SIG_SETMASK, nullptr, &mask), 0);
  EXPECT_EQ(sigismember(&mask, SIGUSR1), 1);
  EXPECT_EQ(sigismember(&mask, SIGUSR2), 0);
  EXPECT_FALSE(IsHostCallFaultRecoveryActive());
}

void ChangeThenNestedFault(HostCode, ThreadState* state) {
  ChangeMask();
  auto lr = state->cpu.x[30];
  state->cpu.insn_addr = BridgePc(1);
  state->cpu.x[30] = BridgePc(63);
  RunHostCallFromGuest(state);
  sigset_t mask;
  sigprocmask(SIG_SETMASK, nullptr, &mask);
  nested_active = sigismember(&mask, SIGUSR1) == 1 && sigismember(&mask, SIGUSR2) == 0;
  state->cpu.x[30] = lr;
  NullFault();
}
TEST(HostBridgeBoundaryTest, NestedFaultRestoresDistinctEntryMasks) {
  SignalScope signals;
  EstablishMask();
  Register(1, MaskThenFault);
  Register(4, ChangeThenNestedFault);
  ThreadState state{};
  state.cpu.insn_addr = BridgePc(4);
  state.cpu.x[30] = BridgePc(60);
  nested_active = false;
  RunHostCallFromGuest(&state);
  EXPECT_TRUE(nested_active);
  ExpectEntryMask();
  EXPECT_FALSE(IsHostCallFaultRecoveryActive());
  EXPECT_EQ(state.cpu.insn_addr, BridgePc(60));
}
TEST(HostBridgeBoundaryTest, SuccessMaskChangeBecomesNextFaultEntryMask) {
  SignalScope signals;
  EstablishMask();
  Register(1, MaskThenFault);
  Register(3, NormalMaskChange);
  ThreadState state{};
  state.cpu.insn_addr = BridgePc(3);
  state.cpu.x[30] = BridgePc(60);
  RunHostCallFromGuest(&state);
  state.cpu.insn_addr = BridgePc(1);
  RunHostCallFromGuest(&state);
  sigset_t mask;
  ASSERT_EQ(sigprocmask(SIG_SETMASK, nullptr, &mask), 0);
  EXPECT_EQ(sigismember(&mask, SIGUSR1), 1);
  EXPECT_EQ(sigismember(&mask, SIGUSR2), 0);
  EXPECT_EQ(sigismember(&mask, SIGSEGV), 0);
  EXPECT_FALSE(IsHostCallFaultRecoveryActive());
}

[[gnu::noinline]] void Increment(HostCode, ThreadState* state) {
  ++state->cpu.x[0];
}
void AddArgument(HostCode arg, ThreadState* state) {
  state->cpu.x[0] += reinterpret_cast<uintptr_t>(arg);
}
void Replace(size_t i, uintptr_t value) {
  TranslationCache::GetInstance()->InvalidateGuestRange(BridgePc(i), BridgePc(i) + 4);
  MakeTrampolineCallable(BridgePc(i),
                         false,
                         AddArgument,
                         reinterpret_cast<HostCode>(value),
                         "bridge-reregister-probe");
}
void Invoke(ThreadState& state, size_t i) {
  state.cpu.insn_addr = BridgePc(i);
  RunHostCallFromGuest(&state);
}
// berberis.host_mask_cache: a cached entry mask must never be stale when a
// NULL-fault recovery uses it. Verification mode re-queries the real mask on
// every cache hit and CHECK-fails on a mismatch, so staleness cannot pass.
bool Blocked(int sig) {
  sigset_t mask;
  sigprocmask(SIG_SETMASK, nullptr, &mask);
  return sigismember(&mask, sig) == 1;
}
TEST(HostBridgeBoundaryTest, CachedMaskTracksBerberisGuestAndListedChanges) {
  SignalScope signals;
  EstablishMask();
  SetHostMaskCacheForTesting(true, true);
  InitHostEntries();
  // Fresh addresses: an already wrapped PC keeps its first registration.
  MakeTrampolineCallable(BridgePc(90), false, MaskThenFault, nullptr, "mask-then-fault");
  MakeTrampolineCallable(BridgePc(91), false, Increment, nullptr, "increment");
  MakeTrampolineCallable(BridgePc(92), false, NormalMaskChange, nullptr, "pthread_sigmask");
  ThreadState state{};
  state.cpu.x[30] = BridgePc(60);
  // Cache fill, then a fault restores the cached entry mask.
  Invoke(state, 91);
  Invoke(state, 91);
  Invoke(state, 90);
  EXPECT_EQ(state.cpu.insn_addr, BridgePc(60));
  ExpectEntryMask();
  // A listed libc function changes the mask: the next entry mask is the new one.
  Invoke(state, 92);
  EXPECT_TRUE(Blocked(SIGUSR1));
  EXPECT_FALSE(Blocked(SIGUSR2));
  Invoke(state, 90);
  EXPECT_TRUE(Blocked(SIGUSR1));
  EXPECT_FALSE(Blocked(SIGUSR2));
  // A Berberis-internal change through RTSigprocmaskSyscallOrDie.
  HostSigset set;
  memset(&set, 0, sizeof(set));
  sigaddset(reinterpret_cast<sigset_t*>(&set), SIGUSR1);
  RTSigprocmaskSyscallOrDie(SIG_UNBLOCK, &set, nullptr);
  Invoke(state, 91);
  EXPECT_FALSE(Blocked(SIGUSR1));
  // A forwarded guest rt_sigprocmask reports the change explicitly.
  memset(&set, 0, sizeof(set));
  sigaddset(reinterpret_cast<sigset_t*>(&set), SIGUSR2);
  ASSERT_EQ(syscall(SYS_rt_sigprocmask, SIG_BLOCK, &set, nullptr, _NSIG / 8), 0);
  NoteHostSignalMaskChange();
  Invoke(state, 91);
  Invoke(state, 90);
  ExpectEntryMask();
  EXPECT_FALSE(IsHostCallFaultRecoveryActive());
  SetHostMaskCacheForTesting(false, false);
}
TEST(HostBridgeBoundaryTest, ReregistrationInvalidatesSameAndOtherThreadCaches) {
  InitHostEntries();
  Replace(100, 1);
  ThreadState state{};
  Invoke(state, 100);
  EXPECT_EQ(state.cpu.x[0], 1u);
  std::atomic<unsigned> phase{0};
  std::thread other([&] {
    ThreadState local{};
    Invoke(local, 100);
    EXPECT_EQ(local.cpu.x[0], 1u);
    phase.store(1, std::memory_order_release);
    while (phase.load(std::memory_order_acquire) != 2) std::this_thread::yield();
    Invoke(local, 100);
    EXPECT_EQ(local.cpu.x[0], 8u);
  });
  while (phase.load(std::memory_order_acquire) != 1) std::this_thread::yield();
  Replace(100, 7);
  phase.store(2, std::memory_order_release);
  Invoke(state, 100);
  EXPECT_EQ(state.cpu.x[0], 8u);
  other.join();
}
TEST(HostBridgeBoundaryTest, ManyTargetsCollisionsAndConcurrentRegistration) {
  InitHostEntries();
  for (unsigned i = 128; i < 384; ++i) Replace(i, i);
  std::atomic<bool> start{false};
  std::thread writer([&] {
    while (!start.load()) std::this_thread::yield();
    for (unsigned i = 512; i < 768; ++i) Replace(i, i);
  });
  std::array<std::thread, 4> readers;
  for (auto& reader : readers)
    reader = std::thread([&] {
      ThreadState local{};
      uint64_t expected = 0;
      start.store(true);
      for (unsigned n = 0; n < 8192; ++n) {
        unsigned i = 128 + ((n * 137) % 256);
        Invoke(local, i);
        expected += i;
      }
      EXPECT_EQ(local.cpu.x[0], expected);
    });
  for (auto& reader : readers) reader.join();
  writer.join();
}
TEST(HostBridgeBoundaryTest, ForkKeepsRegistryAndChildReplacementIsLocal) {
  InitHostEntries();
  Replace(101, 3);
  ThreadState state{};
  Invoke(state, 101);
  // Runtime fork hooks already protect the map in the test executable.
  pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    alarm(10);
    Invoke(state, 101);
    if (state.cpu.x[0] != 6) _exit(1);
    Replace(101, 9);
    Invoke(state, 101);
    _exit(state.cpu.x[0] == 15 ? 0 : 2);
  }
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  Invoke(state, 101);
  EXPECT_EQ(state.cpu.x[0], 6u);
}
uint64_t BridgeClock() {
  timespec t{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}
TEST(HostBridgeBoundaryTest, IndependentCostBenchmark) {
  const char* mode = getenv("BERBERIS_BRIDGE_BENCH");
  if (!mode) GTEST_SKIP() << "Opt-in bridge cost decomposition, not a proposed unsafe fast path";
  bool trace = !strcmp(mode, "wrapped");
  for (size_t i = 8; i < 24; ++i) Register(i, Increment);
  const char* labels[] = {
      "direct", "setjmp-no-mask-diagnostic", "setjmp-mask", "wrapped-one", "wrapped-sixteen"};
  for (unsigned round = 0; round < (trace ? 1u : 7u); ++round) {
    for (unsigned sequence = 0; sequence < (trace ? 1u : 5u); ++sequence) {
      unsigned kind = trace ? 3 : (sequence + round) % 5;
      ThreadState state{};
      state.cpu.x[30] = BridgePc(62);
      unsigned count = trace ? 10000 : 300000;
      sigjmp_buf recovery;
      auto before = BridgeClock();
      for (unsigned i = 0; i < count; ++i) {
        if (kind == 0)
          Increment(nullptr, &state);
        else if (kind <= 2) {
          if (sigsetjmp(recovery, kind == 2) != 0) abort();
          Increment(nullptr, &state);
        } else {
          state.cpu.insn_addr = BridgePc(8 + (kind == 4 ? i % 16 : 0));
          RunHostCallFromGuest(&state);
        }
      }
      auto elapsed = BridgeClock() - before;
      ASSERT_EQ(state.cpu.x[0], count);
      printf("BRIDGE_COST {\"mode\":\"%s\",\"round\":%u,\"calls\":%u,\"cpu_ns\":%llu}\n",
             labels[kind],
             round,
             count,
             (unsigned long long)elapsed);
    }
  }
}

void LengthCall(HostCode function, ThreadState* state) {
  auto fn = reinterpret_cast<size_t (*)(const char*)>(const_cast<void*>(function));
  state->cpu.x[0] = fn(ToHostAddr<const char>(state->cpu.x[0]));
}
void CopyCall(HostCode function, ThreadState* state) {
  auto fn = reinterpret_cast<void* (*)(void*, const void*, size_t)>(const_cast<void*>(function));
  state->cpu.x[0] = ToGuestAddr(fn(
      ToHostAddr<void>(state->cpu.x[0]), ToHostAddr<const void>(state->cpu.x[1]), state->cpu.x[2]));
}
// Same work as strlen but not on the audited list, so it keeps the conservative mask query.
__attribute__((noinline)) size_t ConservativeLength(const char* s) { return std::strlen(s); }
void RegisterMemoryLeaf(HostCode function, TrampolineFunc trampoline) {
  InitHostEntries();
  const auto pc = ToGuestAddr(function);
  TranslationCache::GetInstance()->InvalidateGuestRange(pc, pc + 4);
  MakeTrampolineCallable(pc, true, trampoline, function, "audited-memory-leaf-test");
}
TEST(HostBridgeBoundaryTest, MemoryLeafFaultUsesSignalFrameWithoutLeakingHandlerMask) {
  SignalScope signals;
  RegisterMemoryLeaf(AsHostCode(std::strlen), LengthCall);
  RegisterMemoryLeaf(AsHostCode(std::memcpy), CopyCall);
  Register(3, NormalMaskChange);
  for (bool changed : {false, true}) {
    EstablishMask();
    ThreadState state{};
    state.cpu.x[30] = BridgePc(60);
    if (changed) Invoke(state, 3);
    for (HostCode function : {AsHostCode(std::strlen), AsHostCode(std::memcpy)}) {
      state.cpu.insn_addr = ToGuestAddr(function);
      state.cpu.x[0] = 0;
      state.cpu.x[1] = ToGuestAddr("abc");
      state.cpu.x[2] = 4;
      RunHostCallFromGuest(&state);
      EXPECT_EQ(state.cpu.insn_addr, BridgePc(60));
      EXPECT_FALSE(IsHostCallFaultRecoveryActive());
      sigset_t mask;
      ASSERT_EQ(sigprocmask(SIG_SETMASK, nullptr, &mask), 0);
      EXPECT_EQ(sigismember(&mask, SIGUSR1), int(changed));
      EXPECT_EQ(sigismember(&mask, SIGUSR2), int(!changed));
      EXPECT_EQ(sigismember(&mask, SIGSEGV), 0);
    }
  }
  char buffer[8]{};
  ThreadState state{};
  state.cpu.x[30] = BridgePc(60);
  state.cpu.insn_addr = ToGuestAddr(AsHostCode(std::memcpy));
  state.cpu.x[0] = ToGuestAddr(buffer);
  state.cpu.x[1] = ToGuestAddr("abc");
  state.cpu.x[2] = 4;
  RunHostCallFromGuest(&state);
  EXPECT_STREQ(buffer, "abc");
  EXPECT_EQ(state.cpu.x[0], ToGuestAddr(buffer));
  state.cpu.insn_addr = ToGuestAddr(AsHostCode(std::strlen));
  RunHostCallFromGuest(&state);
  EXPECT_EQ(state.cpu.x[0], 3u);
}
// Proxied libc symbols register a guest stub address (pc != host function)
// with the standard marshaller. They must behave exactly like the audited
// direct leaves: correct results, NULL-fault recovery to LR, and no leaked
// handler mask whether or not a preceding call changed the thread mask.
TEST(HostBridgeBoundaryTest, ProxiedMemoryLeafMatchesDirectLeafSemantics) {
  SignalScope signals;
  InitHostEntries();
  MakeTrampolineCallable(BridgePc(70), false, LengthCall, AsHostCode(std::strlen), "strlen");
  MakeTrampolineCallable(BridgePc(71), false, CopyCall, AsHostCode(std::memcpy), "memcpy");
  Register(3, NormalMaskChange);
  for (bool changed : {false, true}) {
    EstablishMask();
    ThreadState state{};
    state.cpu.x[30] = BridgePc(60);
    if (changed) Invoke(state, 3);
    for (size_t target : {size_t{70}, size_t{71}}) {
      state.cpu.insn_addr = BridgePc(target);
      state.cpu.x[0] = 0;
      state.cpu.x[1] = ToGuestAddr("abc");
      state.cpu.x[2] = 4;
      RunHostCallFromGuest(&state);
      EXPECT_EQ(state.cpu.insn_addr, BridgePc(60));
      EXPECT_FALSE(IsHostCallFaultRecoveryActive());
      sigset_t mask;
      ASSERT_EQ(sigprocmask(SIG_SETMASK, nullptr, &mask), 0);
      EXPECT_EQ(sigismember(&mask, SIGUSR1), int(changed));
      EXPECT_EQ(sigismember(&mask, SIGUSR2), int(!changed));
      EXPECT_EQ(sigismember(&mask, SIGSEGV), 0);
    }
  }
  char buffer[8]{};
  ThreadState state{};
  state.cpu.x[30] = BridgePc(60);
  state.cpu.insn_addr = BridgePc(71);
  state.cpu.x[0] = ToGuestAddr(buffer);
  state.cpu.x[1] = ToGuestAddr("abc");
  state.cpu.x[2] = 4;
  RunHostCallFromGuest(&state);
  EXPECT_STREQ(buffer, "abc");
  state.cpu.insn_addr = BridgePc(70);
  RunHostCallFromGuest(&state);
  EXPECT_EQ(state.cpu.x[0], 3u);
}
void NestedMemoryFault(HostCode, ThreadState* state) {
  const auto lr = state->cpu.x[30];
  ChangeMask();
  state->cpu.insn_addr = ToGuestAddr(AsHostCode(std::strlen));
  state->cpu.x[0] = 0;
  state->cpu.x[30] = BridgePc(63);
  RunHostCallFromGuest(state);
  nested_active = IsHostCallFaultRecoveryActive();
  sigset_t mask;
  sigprocmask(SIG_SETMASK, nullptr, &mask);
  nested_active &= sigismember(&mask, SIGUSR1) == 1 && sigismember(&mask, SIGUSR2) == 0;
  state->cpu.x[30] = lr;
  NullFault();
}
TEST(HostBridgeBoundaryTest, MemoryLeafNestedUnderMaskChangingCallRestoresBothBoundaries) {
  SignalScope signals;
  EstablishMask();
  RegisterMemoryLeaf(AsHostCode(std::strlen), LengthCall);
  Register(5, NestedMemoryFault);
  ThreadState state{};
  state.cpu.x[30] = BridgePc(60);
  nested_active = false;
  Invoke(state, 5);
  EXPECT_TRUE(nested_active);
  EXPECT_FALSE(IsHostCallFaultRecoveryActive());
  EXPECT_EQ(state.cpu.insn_addr, BridgePc(60));
  ExpectEntryMask();
}
TEST(HostBridgeBoundaryTest, MemoryLeafCostComparison) {
  if (!getenv("BERBERIS_BRIDGE_BENCH")) GTEST_SKIP() << "Opt-in matched memory-call benchmark";
  RegisterMemoryLeaf(AsHostCode(std::strlen), LengthCall);
  MakeTrampolineCallable(
      BridgePc(6), false, LengthCall, AsHostCode(ConservativeLength), "conservative-leaf");
  for (unsigned round = 0; round < 6; ++round)
    for (unsigned sequence = 0; sequence < 2; ++sequence) {
      const bool leaf = (sequence + round) % 2;
      ThreadState state{};
      state.cpu.x[30] = BridgePc(60);
      constexpr unsigned count = 300000;
      const auto start = BridgeClock();
      for (unsigned i = 0; i < count; ++i) {
        state.cpu.insn_addr = leaf ? ToGuestAddr(AsHostCode(std::strlen)) : BridgePc(6);
        state.cpu.x[0] = ToGuestAddr("memory-leaf");
        RunHostCallFromGuest(&state);
      }
      const auto elapsed = BridgeClock() - start;
      ASSERT_EQ(state.cpu.x[0], 11u);
      printf("MEMORY_LEAF_COST {\"leaf\":%u,\"round\":%u,\"calls\":%u,\"cpu_ns\":%llu}\n",
             unsigned(leaf),
             round,
             count,
             (unsigned long long)elapsed);
    }
}
}  // namespace
}  // namespace berberis
