// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <thread>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/translation_metrics.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
class ReturnCacheTest : public ::testing::TestWithParam<bool> {
 protected:
  struct Unit {
    MachineCode code;
    std::unique_ptr<ScopedExecRegion> exec;
  };
  void SetUp() override {
    InitHostEntries();
    words_.resize(8192, 0xd503201f);
    cache_ = TranslationCache::GetInstance();
    cache_->InvalidateGuestRange(Pc(), Pc(words_.size()));
  }
  void TearDown() override { Clear(); }
  void Clear() {
    cache_->InvalidateGuestRange(Pc(), Pc(words_.size()));
    for (auto stop : stops_) cache_->TestingClearStop(stop);
    stops_.clear();
    units_.clear();
  }
  GuestAddr Pc(size_t i = 0) { return ToGuestAddr(words_.data() + i); }
  void Stop(GuestAddr pc) {
    ASSERT_TRUE(cache_->SetStop(pc));
    stops_.push_back(pc);
  }
  void Compile(size_t start, size_t count, bool enabled, bool compact = true) {
    auto unit = std::make_unique<Unit>();
    LiteTranslateParams p;
    p.end_pc = Pc(start + count);
    p.enable_integer_ir = true;
    p.enable_unified_native = GetParam();
    p.enable_return_cache = enabled;
    p.enable_compact_dispatch = compact;
    TranslationMetrics metrics;
    p.metrics = &metrics;
    auto [ok, end] = TryLiteTranslateRegion(Pc(start), &unit->code, p);
    ASSERT_TRUE(ok);
    if (GetParam()) ASSERT_EQ(metrics.unified_native_regions, 1u);
    ASSERT_EQ(end, Pc(start + count));
    unit->exec = std::make_unique<ScopedExecRegion>(&unit->code);
    auto* entry = cache_->AddAndLockForTranslation(Pc(start), 0);
    ASSERT_NE(entry, nullptr);
    cache_->SetTranslatedAndUnlock(Pc(start),
                                   entry,
                                   count * 4,
                                   GuestCodeEntry::Kind::kLiteTranslated,
                                   {unit->exec->GetHostCodeAddr(), unit->code.install_size()});
    units_.push_back(std::move(unit));
  }
  void Run(ThreadState& state, size_t start = 0) {
    state.cpu.insn_addr = Pc(start);
    SetResidence(state, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(&state, AsHostCode(cache_->GetHostCodePtr(Pc(start))->load()));
  }
  ReturnCacheEntry& Hint(ThreadState& state, GuestAddr /*target*/) { return state.return_cache; }
  // n call sites share one callee. Spacing=64 reproduces the target-index
  // collision pattern that motivated the return-directory cache design.
  void CallLoop(unsigned n, unsigned spacing, bool enabled, bool indirect = false) {
    words_[0] = 0xaa1e03f3;  // mov x19,x30
    unsigned last = 1 + (n - 1) * spacing;
    unsigned tail = last + 2, callee = tail + 4;
    for (unsigned i = 0; i < n; ++i) {
      unsigned at = 1 + i * spacing;
      words_[at] = indirect ? 0xd63f0140 : 0x94000000 | ((callee - at) & 0x3ffffff);  // bl[r]
      if (spacing > 1) {
        unsigned next = i + 1 < n ? at + spacing : tail;
        words_[at + 1] = 0x14000000 | ((next - (at + 1)) & 0x3ffffff);
      }
    }
    if (spacing == 1) tail = last + 1;
    // Keep the callee location independent of the tail adjustment above.
    callee = last + 6;
    for (unsigned i = 0; i < n; ++i) {
      unsigned at = 1 + i * spacing;
      if (!indirect) words_[at] = 0x94000000 | ((callee - at) & 0x3ffffff);
    }
    words_[tail] = 0xf1000694;                                            // subs x20,x20,#1
    words_[tail + 1] = 0x54000001 | (((1 - (tail + 1)) & 0x7ffff) << 5);  // b.ne first
    words_[tail + 2] = 0xaa1303fe;                                        // mov x30,x19
    words_[tail + 3] = 0xd65f03c0;
    words_[callee] = 0x91000400;  // add x0,x0,#1
    words_[callee + 1] = 0xd65f03c0;
    callee_ = Pc(callee);
    Compile(0, 1, enabled);
    for (unsigned i = 0; i < n; ++i) {
      unsigned at = 1 + i * spacing;
      Compile(at, 1, enabled);
      if (spacing > 1) Compile(at + 1, 1, enabled);
    }
    Compile(tail, 2, enabled);
    Compile(tail + 2, 2, enabled);
    Compile(callee, 2, enabled);
    Stop(Pc(8191));
  }
  std::vector<uint32_t> words_;
  std::vector<std::unique_ptr<Unit>> units_;
  std::vector<GuestAddr> stops_;
  TranslationCache* cache_ = nullptr;
  GuestAddr callee_ = 0;
};

TEST_P(ReturnCacheTest, TargetsTagsCollisionsAndThreadsStayIndependent) {
  for (bool compact : {false, true}) {
    words_[0] = 0xd65f00a0;  // ret x5; target is not necessarily x30.
    Compile(0, 1, true, compact);
    ThreadState state{};
    for (GuestAddr pc : {Pc(1024),
                         Pc(1088),
                         Pc(2048),
                         GuestAddr{0},
                         GuestAddr{1} << 24,
                         GuestAddr{0x0000fffffffffffc}}) {
      Stop(pc);
      for (uint64_t tag : {UINT64_C(0), UINT64_C(0xabcd000000000000)}) {
        state.cpu.x[5] = pc | tag;
        state.cpu.x[30] = Pc(4096);
        state.cpu.flags = kFlagsNZCVMask;
        for (unsigned repeat = 0; repeat < 3; ++repeat) {
          Run(state);
          EXPECT_EQ(state.cpu.insn_addr, pc | tag);
          EXPECT_EQ(state.cpu.flags, kFlagsNZCVMask);
          EXPECT_EQ(Hint(state, pc | tag).region, (pc >> 24) & 0xffffff);
          EXPECT_EQ(
              Hint(state, pc | tag).table,
              reinterpret_cast<uintptr_t>(cache_->GetHostCodePtr(pc)) - ((pc & 0xffffff) * 8));
        }
      }
    }
    ThreadState other{};
    EXPECT_EQ(other.return_cache.table, 0u);
    EXPECT_EQ(other.return_cache.region, UINT64_MAX);
    Clear();
  }
}

// Model a host/no-exec target intercepted before guest decoding. This lets the
// test exercise a shared default child table without allocating it first.
constexpr GuestAddr kFreshReturnTarget = 0x123456780000;
bool InterceptFreshReturn(ThreadState* state) {
  return state->cpu.insn_addr == kFreshReturnTarget ||
         state->cpu.insn_addr == kFreshReturnTarget + (uint64_t{1} << 24);
}
TEST_P(ReturnCacheTest, DefaultChildIsNotRetainedAcrossFirstAllocation) {
  const GuestAddr target = kFreshReturnTarget + (uint64_t(GetParam()) << 24);
  words_[0] = 0xd65f00a0;
  Compile(0, 1, true);
  const auto high = (target >> 24) & 0xffffff;
  auto* previous = cache_->main_table_ptr()[high].load();
  ASSERT_EQ(previous[target & 0xffffff].load(), kEntryNotTranslated);
  ThreadState state{};
  state.cpu.x[5] = target;
  SetHandleNoExecHook(InterceptFreshReturn);
  Run(state);
  SetHandleNoExecHook(nullptr);
  EXPECT_EQ(state.cpu.insn_addr, target);
  EXPECT_EQ(state.return_cache.region, UINT64_MAX);
  EXPECT_EQ(state.return_cache.table, 0u);
  EXPECT_EQ(cache_->main_table_ptr()[high].load(), previous);
  Stop(target);
  auto* allocated = cache_->main_table_ptr()[high].load();
  EXPECT_NE(allocated, previous);
  Run(state);
  EXPECT_EQ(state.return_cache.table, reinterpret_cast<uintptr_t>(allocated));
  EXPECT_EQ(state.cpu.insn_addr, target);
}

TEST_P(ReturnCacheTest, CurrentSlotSurvivesReplacementInvalidationAndCodeUnmapping) {
  words_[0] = 0xd65f00a0;
  words_[100] = 0x91001c00;  // add x0,x0,#7
  words_[101] = 0xd65f03c0;
  Compile(0, 1, true);
  Compile(100, 2, true);
  Stop(Pc(500));
  ThreadState state{};
  state.cpu.x[5] = Pc(100);
  state.cpu.x[30] = Pc(500);
  Run(state);
  ASSERT_EQ(state.cpu.x[0], 7u);
  auto slot = Hint(state, Pc(100)).table;
  cache_->InvalidateGuestRange(Pc(100), Pc(102));
  units_[1]->exec.reset();  // Any cached old executable pointer is now invalid.
  Stop(Pc(100));
  Run(state);
  EXPECT_EQ(state.cpu.x[0], 7u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(100));
  cache_->TestingClearStop(Pc(100));
  words_[100] = 0x91002c00;  // add x0,x0,#11
  Compile(100, 2, true);
  Run(state);
  EXPECT_EQ(state.cpu.x[0], 18u);
  EXPECT_EQ(Hint(state, Pc(100)).table, slot);
}

TEST_P(ReturnCacheTest, PendingSignalAndOrdinaryBranchRetainOriginalProtocol) {
  words_[0] = 0xd65f00a0;
  words_[100] = 0x91001c00;
  words_[101] = 0xd65f03c0;
  Compile(0, 1, true);
  Compile(100, 2, true);
  Stop(Pc(500));
  ThreadState state{};
  state.cpu.x[5] = Pc(100);
  state.cpu.x[30] = Pc(500);
  Run(state);
  ASSERT_EQ(state.cpu.x[0], 7u);
  state.pending_signals_status.store(kPendingSignalsPresent);
  Run(state);
  EXPECT_EQ(state.cpu.x[0], 7u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(100));
  EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
  state.pending_signals_status.store(kPendingSignalsEnabled);
  Run(state);
  EXPECT_EQ(state.cpu.x[0], 14u);
  Clear();
  words_[0] = 0xd61f00a0;  // br x5, not RET
  Compile(0, 1, true);
  Stop(Pc(500));
  ThreadState fresh{};
  fresh.cpu.x[5] = Pc(500);
  Run(fresh);
  EXPECT_EQ(Hint(fresh, Pc(500)).table, 0u);
}

TEST_P(ReturnCacheTest, DeepRecursionAndNonlocalReturnDoNotRequireBalancedHints) {
  for (bool enabled : {false, true}) {
    for (bool escape : {false, true}) {
      words_[0] = 0xa9bf7bfd;  // stp x29,x30,[sp,#-16]!
      words_[1] = 0xf1000694;  // subs x20,x20,#1
      words_[2] = 0x54000080;  // b.eq +16 -> 6
      words_[3] = 0x97fffffd;  // bl 0
      words_[4] = 0xa8c17bfd;  // ldp x29,x30,[sp],#16
      words_[5] = 0xd65f03c0;
      words_[6] = 0x91000400;
      words_[7] = escape ? 0x910002bf : 0xa8c17bfd;  // mov sp,x21 / ldp
      words_[8] = escape ? 0xd65f02c0 : 0xd65f03c0;  // ret x22 / ret x30
      Compile(0, 3, enabled);
      Compile(3, 1, enabled);
      Compile(4, 2, enabled);
      Compile(6, 3, enabled);
      Stop(Pc(8191));
      std::vector<uint64_t> stack(2 * 8192 + 16);
      ThreadState state{};
      for (unsigned depth : {1u, 1024u, 8192u, 3u}) {
        state.cpu.sp = ToGuestAddr(stack.data() + stack.size());
        auto original_sp = state.cpu.sp;
        state.cpu.x[0] = 0;
        state.cpu.x[20] = depth;
        state.cpu.x[21] = original_sp;
        state.cpu.x[22] = state.cpu.x[30] = Pc(8191);
        Run(state);
        EXPECT_EQ(state.cpu.x[0], 1u);
        EXPECT_EQ(state.cpu.x[20], 0u);
        EXPECT_EQ(state.cpu.sp, original_sp);
        EXPECT_EQ(state.cpu.insn_addr, Pc(8191));
      }
      Clear();
    }
  }
}

ThreadState* return_interrupted;
volatile sig_atomic_t return_signal_seen;
void InterruptReturnLoop(int) {
  return_signal_seen = 1;
  return_interrupted->pending_signals_status.store(kPendingSignalsPresent);
}
TEST_P(ReturnCacheTest, RealAsyncSignalExitsAndExecutionResumes) {
  CallLoop(1, 1, true);
  ThreadState state{};
  state.cpu.x[20] = 100000000;
  state.cpu.x[30] = Pc(8191);
  return_interrupted = &state;
  return_signal_seen = 0;
  struct sigaction action{}, previous{};
  action.sa_handler = InterruptReturnLoop;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  pthread_t target = pthread_self();
  std::thread sender([target] {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    pthread_kill(target, SIGUSR1);
  });
  Run(state);
  sender.join();
  ASSERT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
  EXPECT_EQ(return_signal_seen, 1);
  EXPECT_GT(state.cpu.x[0], 0u);
  EXPECT_GT(state.cpu.x[20], 0u);
  EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
  // Resume the exact continuation selected by the original signal exit ABI.
  state.pending_signals_status.store(kPendingSignalsEnabled);
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state,
                            AsHostCode(cache_->GetHostCodePtr(state.cpu.insn_addr)->load()));
  EXPECT_EQ(state.cpu.x[0], 100000000u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(8191));
}

std::array<std::pair<uintptr_t, uintptr_t>, 16> return_fault_recovery;
volatile sig_atomic_t return_fault_seen;
void RecoverReturnFault(int sig, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  for (auto [fault, recovery] : return_fault_recovery) {
    if (fault && uc->uc_mcontext.sc_pc == fault) {
      return_fault_seen = 1;
      uc->uc_mcontext.sc_pc = recovery;
      return;
    }
  }
  _exit(128 + sig);
}
TEST_P(ReturnCacheTest, FaultAfterCachedReturnPreservesPreciseStateAndResumes) {
  auto* memory = static_cast<uint64_t*>(
      mmap(nullptr, getpagesize(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(memory, MAP_FAILED);
  *memory = 987;
  for (bool enabled : {false, true}) {
    words_[0] = 0xd65f00a0;
    words_[100] = 0x91001c00;
    words_[101] = 0xf9400022;  // ldr x2,[x1]
    words_[102] = 0xd65f03c0;
    Compile(0, 1, enabled);
    Compile(100, 3, enabled);
    Compile(101, 2, enabled);
    Stop(Pc(500));
    ThreadState state{};
    state.cpu.x[1] = ToGuestAddr(memory);
    state.cpu.x[5] = Pc(100);
    state.cpu.x[30] = Pc(500);
    Run(state);  // Warm the return target, then fault through the cached entry.
    ASSERT_EQ(state.cpu.x[2], 987u);
    return_fault_recovery = {};
    ASSERT_LE(units_[1]->exec->recovery_map().size(), return_fault_recovery.size());
    unsigned index = 0;
    for (auto entry : units_[1]->exec->recovery_map()) return_fault_recovery[index++] = entry;
    ASSERT_GT(index, 0u);
    ASSERT_EQ(mprotect(memory, getpagesize(), PROT_NONE), 0);
    state.cpu.x[0] = 0;
    state.cpu.x[2] = 123;
    return_fault_seen = 0;
    struct sigaction action{}, previous{};
    action.sa_sigaction = RecoverReturnFault;
    action.sa_flags = SA_SIGINFO;
    sigemptyset(&action.sa_mask);
    ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
    Run(state);
    EXPECT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
    EXPECT_EQ(return_fault_seen, 1);
    EXPECT_EQ(state.cpu.insn_addr, Pc(101));
    EXPECT_EQ(state.cpu.x[0], 7u);
    EXPECT_EQ(state.cpu.x[2], 123u);
    EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
    ASSERT_EQ(mprotect(memory, getpagesize(), PROT_READ), 0);
    Run(state, 101);
    EXPECT_EQ(state.cpu.x[0], 7u);
    EXPECT_EQ(state.cpu.x[2], 987u);
    Clear();
  }
  munmap(memory, getpagesize());
}

TEST_P(ReturnCacheTest, ForkRetainsOnlyLiveDirectoryReferences) {
  words_[0] = 0xd65f00a0;
  Compile(0, 1, true);
  Stop(Pc(500));
  ThreadState state{};
  state.cpu.x[5] = Pc(500);
  Run(state);
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (!child) {
    alarm(5);
    Run(state);
    _exit(state.cpu.insn_addr == Pc(500) ? 0 : 1);
  }
  int status;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_EQ(status, 0);
  Run(state);
  EXPECT_EQ(state.cpu.insn_addr, Pc(500));
}

TEST_P(ReturnCacheTest, PerformanceComparison) {
  if (!getenv("BERBERIS_RETURN_BENCH")) GTEST_SKIP() << "Opt-in return-cache benchmark";
  auto clock_ns = [] {
    timespec t{};
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t);
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
  };
  for (auto [sites, spacing, indirect] : {std::tuple{1u, 1u, false},
                                          std::tuple{16u, 1u, false},
                                          std::tuple{16u, 1u, true},
                                          std::tuple{8u, 64u, false}}) {
    for (unsigned round = 0; round < 7; ++round) {
      for (unsigned order = 0; order < 2; ++order) {
        bool enabled = (round + order) % 2;
        CallLoop(sites, spacing, enabled, indirect);
        ASSERT_FALSE(HasFatalFailure());
        uint64_t bytes = 0;
        for (const auto& unit : units_) bytes += unit->code.install_size();
        for (unsigned count : {1000000u / sites, 50000000u / sites}) {
          ThreadState state{};
          state.cpu.x[20] = count;
          state.cpu.x[30] = Pc(8191);
          state.cpu.x[10] = callee_;
          auto before = clock_ns();
          Run(state);
          auto elapsed = clock_ns() - before;
          ASSERT_EQ(state.cpu.x[0], uint64_t(count) * sites);
          ASSERT_EQ(state.cpu.insn_addr, Pc(8191));
          if (count == 50000000u / sites)
            printf(
                "RETURN_BENCH {\"enabled\":%s,\"sites\":%u,\"spacing\":%u,"
                "\"indirect\":%s,\"round\":%u,\"calls\":%llu,\"cpu_ns\":%llu,"
                "\"code_bytes\":%llu}\n",
                enabled ? "true" : "false",
                sites,
                spacing,
                indirect ? "true" : "false",
                round,
                (unsigned long long)(uint64_t(count) * sites),
                (unsigned long long)elapsed,
                (unsigned long long)bytes);
        }
        Clear();
      }
    }
  }
}
INSTANTIATE_TEST_SUITE_P(Backends, ReturnCacheTest, ::testing::Bool());
}  // namespace
}  // namespace berberis
