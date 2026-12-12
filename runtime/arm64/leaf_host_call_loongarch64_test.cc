// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// berberis.leaf_host_calls: the audited libc leaves, registered like the
// proxied libc does, dispatch to their own trampolines. Each case runs from
// generated code (berberis_RunGeneratedCode) through the leaf trampoline and
// through the C++ boundary with the leaf's standard trampoline, and compares.
#include <signal.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>

#include "gtest/gtest.h"

#include "berberis/assembler/machine_code.h"
#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_os_primitives/guest_signal.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/crash_reporter.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"

namespace berberis {

extern "C" void berberis_entry_WrappedHostCall();
extern "C" void berberis_entry_LeafHostCallFault();

namespace {

// Guest PCs: wrappers at 0..15, a return region at 40, the stop at 63.
alignas(16) std::array<uint32_t, 64> g_pcs;
GuestAddr Pc(size_t i) {
  return ToGuestAddr(&g_pcs[i]);
}
constexpr size_t kReturnRegion = 40;
constexpr size_t kStop = 63;
alignas(16) uint8_t g_buffer[256];

// Registers 'function' as the proxied symbol 'name' at Pc(i) with its
// standard trampoline, as proxy_library_builder.cc does, and returns the
// trampoline the translation cache dispatches to.
template <typename Signature>
HostCode Register(size_t i, Signature* function, const char* name, int leaf) {
  InitHostEntries();
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(Pc(i), Pc(i) + 4);
  SetLeafHostCallsForTesting(leaf);
  MakeTrampolineCallable(Pc(i), false, GetTrampolineFunc<Signature>(), AsHostCode(function), name);
  SetLeafHostCallsForTesting(-1);
  return AsHostCode(cache->GetHostCodePtr(Pc(i))->load());
}

void RunThrough(ThreadState& state, HostCode trampoline, size_t wrapper) {
  state.cpu.insn_addr = Pc(wrapper);
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, trampoline);
}

class LeafHostCallTest : public ::testing::Test {
 protected:
  void SetUp() override {
    InitHostEntries();
    ASSERT_TRUE(TranslationCache::GetInstance()->SetStop(Pc(kStop)));
  }
  void TearDown() override { TranslationCache::GetInstance()->TestingClearStop(Pc(kStop)); }
};

TEST_F(LeafHostCallTest, RegistrationNeedsTheSwitchTheListAndTheName) {
  const HostCode boundary = AsHostCode(berberis_entry_WrappedHostCall);
  using Copy = void*(void*, const void*, size_t);
  EXPECT_EQ(Register<Copy>(0, std::memcpy, "memcpy", 0), boundary);
  EXPECT_NE(Register<Copy>(0, std::memcpy, "memcpy", 1), boundary);
  // The function under another name, another function under the name, and a
  // function off the list keep the boundary.
  EXPECT_EQ(Register<Copy>(1, std::memcpy, "memmove", 1), boundary);
  EXPECT_EQ(Register<Copy>(1, std::memmove, "memcpy", 1), boundary);
  EXPECT_EQ(Register<int(const char*)>(2, ::atoi, "atoi", 1), boundary);
  // Each listed leaf has its own trampoline.
  EXPECT_NE(Register<Copy>(1, std::memmove, "memmove", 1),
            Register<Copy>(0, std::memcpy, "memcpy", 1));
}

// One call through both trampolines from the same state and buffer.
template <typename Signature>
void ExpectSameAsBoundary(Signature* function,
                          const char* name,
                          const std::function<void(ThreadState&)>& setup) {
  SCOPED_TRACE(name);
  struct Result {
    std::array<uint64_t, 31> x;
    std::array<uint8_t, sizeof(CPUState::v)> v;
    uint64_t fpsr;
    std::array<uint8_t, sizeof(g_buffer)> buffer;
  } results[2];
  for (int leaf : {0, 1}) {
    const HostCode trampoline = Register<Signature>(0, function, name, leaf);
    ASSERT_EQ(trampoline == AsHostCode(berberis_entry_WrappedHostCall), leaf == 0);
    for (size_t i = 0; i < sizeof(g_buffer); ++i) g_buffer[i] = uint8_t(i * 7 + 3);
    strcpy(reinterpret_cast<char*>(g_buffer + 8), "leaf host call");
    strcpy(reinterpret_cast<char*>(g_buffer + 128), "abcx");
    strcpy(reinterpret_cast<char*>(g_buffer + 160), "abcd");
    ThreadState state{};
    for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x5a5a'0000'0000'1000u + r;
    state.cpu.x[30] = Pc(kStop);
    setup(state);
    RunThrough(state, trampoline, 0);
    EXPECT_EQ(state.cpu.insn_addr, Pc(kStop));
    EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
    EXPECT_EQ(state.leaf_host_call_sp, 0u);
    Result& result = results[leaf];
    memcpy(result.x.data(), state.cpu.x, sizeof(result.x));
    memcpy(result.v.data(), &state.cpu.v, sizeof(result.v));
    result.fpsr = state.cpu.emulated_fpsr;
    memcpy(result.buffer.data(), g_buffer, sizeof(g_buffer));
  }
  for (unsigned r = 0; r < 31; ++r) EXPECT_EQ(results[1].x[r], results[0].x[r]) << "x" << r;
  EXPECT_EQ(results[1].v, results[0].v);
  EXPECT_EQ(results[1].fpsr, results[0].fpsr);
  EXPECT_EQ(results[1].buffer, results[0].buffer);
}

GuestAddr At(size_t offset) {
  return ToGuestAddr(g_buffer + offset);
}

TEST_F(LeafHostCallTest, LeavesMatchTheBoundaryAndTheStandardTrampolines) {
  using Copy = void*(void*, const void*, size_t);
  ExpectSameAsBoundary<Copy>(std::memcpy, "memcpy", [](ThreadState& s) {
    s.cpu.x[0] = At(1);
    s.cpu.x[1] = At(100);
    s.cpu.x[2] = 37;
  });
  ExpectSameAsBoundary<Copy>(std::memmove, "memmove", [](ThreadState& s) {
    s.cpu.x[0] = At(5);
    s.cpu.x[1] = At(2);
    s.cpu.x[2] = 60;
  });
  // The int argument comes from w1: the upper half of x1 is ignored.
  ExpectSameAsBoundary<void*(void*, int, size_t)>(std::memset, "memset", [](ThreadState& s) {
    s.cpu.x[0] = At(3);
    s.cpu.x[1] = 0x1234'5678'ffff'ff9cu;
    s.cpu.x[2] = 29;
  });
  // int results: only w0 is written, the upper half of x0 keeps the pointer's.
  // The proxied libc's trampoline for memcmp (trampolines_arm64_*-inl.h) takes
  // an int32_t size; the leaf passes all of x2 and matches it below 2 GiB.
  for (size_t other : {size_t{64}, size_t{8}}) {
    ExpectSameAsBoundary<int32_t(void*, void*, int32_t)>(
        reinterpret_cast<int32_t (*)(void*, void*, int32_t)>(std::memcmp),
        "memcmp",
        [other](ThreadState& s) {
          s.cpu.x[0] = At(0);
          s.cpu.x[1] = At(other);
          s.cpu.x[2] = 16;
        });
  }
  ExpectSameAsBoundary<size_t(const char*)>(
      std::strlen, "strlen", [](ThreadState& s) { s.cpu.x[0] = At(8); });
  ExpectSameAsBoundary<size_t(const char*, size_t)>(::strnlen, "strnlen", [](ThreadState& s) {
    s.cpu.x[0] = At(8);
    s.cpu.x[1] = 7;
  });
  ExpectSameAsBoundary<int(const char*, const char*)>(std::strcmp, "strcmp", [](ThreadState& s) {
    s.cpu.x[0] = At(128);
    s.cpu.x[1] = At(160);
  });
  for (uint64_t n : {3u, 4u}) {
    ExpectSameAsBoundary<int(const char*, const char*, size_t)>(
        std::strncmp, "strncmp", [n](ThreadState& s) {
          s.cpu.x[0] = At(160);
          s.cpu.x[1] = At(128);
          s.cpu.x[2] = n;
        });
  }
}

// The return dispatches to LR's translation, or leaves generated code with LR
// as the PC when a signal is pending, like the boundary.
TEST_F(LeafHostCallTest, ReturnDispatchesToLrOrExitsWithAPendingSignal) {
  g_pcs[kReturnRegion] = 0xd28000e5;      // movz x5, #7
  g_pcs[kReturnRegion + 1] = 0xd503201f;  // nop (region end)
  LiteTranslateParams p;
  p.allow_dispatch = false;
  p.code_readable = [](GuestAddr, size_t) { return true; };
  p.end_pc = Pc(kReturnRegion + 1);
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(kReturnRegion), &code, p)));
  ScopedExecRegion exec(&code);
  auto* cache = TranslationCache::GetInstance();
  GuestCodeEntry* entry = cache->AddAndLockForTranslation(Pc(kReturnRegion), 0);
  ASSERT_TRUE(entry);
  cache->SetTranslatedAndUnlock(Pc(kReturnRegion),
                                entry,
                                4,
                                GuestCodeEntry::Kind::kLiteTranslated,
                                {exec.GetHostCodeAddr(), uint32_t(code.install_size())});
  using Copy = void*(void*, const void*, size_t);
  for (int leaf : {0, 1}) {
    const HostCode trampoline = Register<Copy>(0, std::memcpy, "memcpy", leaf);
    for (bool pending : {false, true}) {
      SCOPED_TRACE(testing::Message() << "leaf " << leaf << " pending " << pending);
      memset(g_buffer, 0, sizeof(g_buffer));
      memcpy(g_buffer + 64, "copied!", 8);
      ThreadState state{};
      state.cpu.x[0] = At(0);
      state.cpu.x[1] = At(64);
      state.cpu.x[2] = 8;
      state.cpu.x[30] = Pc(kReturnRegion);
      if (pending) state.pending_signals_status.store(kPendingSignalsPresent);
      RunThrough(state, trampoline, 0);
      EXPECT_STREQ(reinterpret_cast<char*>(g_buffer), "copied!");
      EXPECT_EQ(state.cpu.x[0], At(0));
      EXPECT_EQ(state.cpu.x[5], pending ? 0u : 7u);
      EXPECT_EQ(state.cpu.insn_addr, Pc(pending ? kReturnRegion : kReturnRegion + 1));
      EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
      EXPECT_EQ(state.pending_signals_status.load(),
                pending ? kPendingSignalsPresent : kPendingSignalsDisabled);
      EXPECT_EQ(state.leaf_host_call_sp, 0u);
    }
  }
  cache->InvalidateGuestRange(Pc(kReturnRegion), Pc(kReturnRegion + 2));
}

ThreadState* g_fault_state;
int g_leaf_recoveries;
void LeafFault(int, siginfo_t*, void* context) {
  if (RecoverLeafHostCallFault(g_fault_state, context)) {
    ++g_leaf_recoveries;
    return;
  }
  if (!IsHostCallFaultRecoveryActive()) _exit(112);
  RecoverHostCallFault(context);
}

// strlen(nullptr) and memcpy(dst, nullptr, n), the probes HandleHostSignal
// recovers: x0 keeps the guest's value, the guest continues at LR, and the
// handler's mask does not leak.
TEST_F(LeafHostCallTest, NullFaultKeepsX0AndResumesAtLr) {
  struct sigaction action{}, previous{};
  action.sa_sigaction = LeafFault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (int leaf : {0, 1}) {
    SCOPED_TRACE(leaf);
    const HostCode length = Register<size_t(const char*)>(0, std::strlen, "strlen", leaf);
    const HostCode copy =
        Register<void*(void*, const void*, size_t)>(1, std::memcpy, "memcpy", leaf);
    g_leaf_recoveries = 0;
    ThreadState state{};
    g_fault_state = &state;
    state.cpu.x[30] = Pc(kStop);
    state.cpu.x[0] = 0;
    RunThrough(state, length, 0);
    EXPECT_EQ(state.cpu.insn_addr, Pc(kStop));
    EXPECT_EQ(state.cpu.x[0], 0u);
    memset(g_buffer, 0x11, 8);
    state.cpu.x[0] = At(0);
    state.cpu.x[1] = 0;
    state.cpu.x[2] = 8;
    RunThrough(state, copy, 1);
    EXPECT_EQ(state.cpu.insn_addr, Pc(kStop));
    EXPECT_EQ(state.cpu.x[0], At(0));
    EXPECT_EQ(g_buffer[0], 0x11);
    EXPECT_EQ(g_leaf_recoveries, leaf ? 2 : 0);
    EXPECT_EQ(state.leaf_host_call_sp, 0u);
    EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
    sigset_t mask;
    ASSERT_EQ(sigprocmask(SIG_SETMASK, nullptr, &mask), 0);
    EXPECT_EQ(sigismember(&mask, SIGSEGV), 0);
  }
  g_fault_state = nullptr;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
}

int g_reporter_recoveries;
void CrashReporterFault(int sig, siginfo_t* info, void* context) {
  if (RecoverFatalSignal(sig, info, context)) {
    ++g_reporter_recoveries;
    return;
  }
  _exit(113);
}

// While the guest has no SIGSEGV handler of its own, libsigchain dispatches the
// crash reporter, not HandleHostSignal. Its recovery covers a leaf as well as a
// wrapped call (strlen(nullptr) of TapTap's device-info SDK killed the process
// with only the latter), and finds the leaf's state from the current thread.
TEST_F(LeafHostCallTest, CrashReporterRecoversANullFaultOfALeaf) {
  InitBerberis();  // ClaimHostFaultSignals registers the leaf recovery.
  struct sigaction action{}, previous{};
  action.sa_sigaction = CrashReporterFault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  ThreadState& state = *GetCurrentGuestThread()->state();
  const CPUState saved = state.cpu;
  for (int leaf : {0, 1}) {
    SCOPED_TRACE(leaf);
    const HostCode length = Register<size_t(const char*)>(0, std::strlen, "strlen", leaf);
    g_reporter_recoveries = 0;
    state.cpu.x[30] = Pc(kStop);
    state.cpu.x[0] = 0;
    RunThrough(state, length, 0);
    EXPECT_EQ(state.cpu.insn_addr, Pc(kStop));
    EXPECT_EQ(state.cpu.x[0], 0u);
    // A wrapped call's recovery jumps back to its boundary without returning.
    EXPECT_EQ(g_reporter_recoveries, leaf);
    EXPECT_EQ(state.leaf_host_call_sp, 0u);
    EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
  }
  // Outside a leaf call nothing is recovered.
  ucontext_t context{};
  siginfo_t info{};
  info.si_signo = SIGSEGV;
  info.si_code = SEGV_MAPERR;
  EXPECT_FALSE(RecoverLeafHostCallFatalSignal(SIGSEGV, &info, &context));
  state.cpu = saved;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
}

TEST(LeafHostCallRecoveryTest, NeedsTheTrampolinesSpAndState) {
  ThreadState state{};
  ucontext_t context{};
  auto& mcontext = context.uc_mcontext;
  mcontext.sc_regs[3] = 0x7000;
  mcontext.sc_regs[31] = reinterpret_cast<uintptr_t>(&state);
  mcontext.sc_pc = 4;
  EXPECT_FALSE(RecoverLeafHostCallFault(&state, &context));  // No call.
  state.leaf_host_call_sp = 0x7000;
  EXPECT_FALSE(RecoverLeafHostCallFault(nullptr, &context));
  mcontext.sc_regs[3] = 0x6ff0;  // A handler's frame below the trampoline's.
  EXPECT_FALSE(RecoverLeafHostCallFault(&state, &context));
  mcontext.sc_regs[3] = 0x7000;
  mcontext.sc_regs[31] += 8;  // Another state.
  EXPECT_FALSE(RecoverLeafHostCallFault(&state, &context));
  EXPECT_EQ(mcontext.sc_pc, 4u);
  mcontext.sc_regs[31] = reinterpret_cast<uintptr_t>(&state);
  EXPECT_TRUE(RecoverLeafHostCallFault(&state, &context));
  EXPECT_EQ(mcontext.sc_pc, reinterpret_cast<uintptr_t>(berberis_entry_LeafHostCallFault));
}

uint64_t CpuNs() {
  timespec t{};
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
  return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
}

// Opt-in: one strlen per berberis_RunGeneratedCode, both trampolines alternating.
TEST_F(LeafHostCallTest, CostComparison) {
  if (!getenv("BERBERIS_BRIDGE_BENCH")) GTEST_SKIP() << "Opt-in leaf host call benchmark";
  for (unsigned round = 0; round < 6; ++round) {
    for (unsigned sequence = 0; sequence < 2; ++sequence) {
      const int leaf = (sequence + round) % 2;
      const HostCode trampoline = Register<size_t(const char*)>(0, std::strlen, "strlen", leaf);
      ThreadState state{};
      state.cpu.x[30] = Pc(kStop);
      constexpr unsigned kCalls = 300000;
      const uint64_t start = CpuNs();
      for (unsigned i = 0; i < kCalls; ++i) {
        state.cpu.x[0] = ToGuestAddr("memory-leaf");
        RunThrough(state, trampoline, 0);
      }
      const uint64_t elapsed = CpuNs() - start;
      ASSERT_EQ(state.cpu.x[0], 11u);
      printf("LEAF_HOST_CALL_COST {\"leaf\":%d,\"round\":%u,\"calls\":%u,\"cpu_ns\":%llu}\n",
             leaf,
             round,
             kCalls,
             (unsigned long long)elapsed);
    }
  }
}

}  // namespace
}  // namespace berberis
