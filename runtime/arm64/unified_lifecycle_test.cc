// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <pthread.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <thread>
#include <utility>
#include <vector>
#include "../../guest_os_primitives/arm64/guest_context_arch.h"
#include "berberis/guest_abi/guest_call.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_signal.h"
#include "berberis/guest_os_primitives/guest_signal_arch.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/unified_native.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"
#include "berberis/runtime_primitives/interpret_helpers.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "gtest/gtest.h"
namespace berberis {
namespace {
constexpr uint32_t Ret = 0xd65f03c0;
uint32_t Ldr(unsigned rt, unsigned rn, unsigned off) {
  return 0xf9400000 | ((off / 8) << 10) | (rn << 5) | rt;
}
uint32_t Str(unsigned rt, unsigned rn, unsigned off) {
  return 0xf9000000 | ((off / 8) << 10) | (rn << 5) | rt;
}
uint32_t Add(unsigned rd, unsigned rn, unsigned imm) {
  return 0x91000000 | (imm << 10) | (rn << 5) | rd;
}
// Each test gets its own executable guest page. Every entry is explicitly
// published through TryUnifiedNative; global production defaults stay off.
class NativeGuest {
 public:
  explicit NativeGuest(const std::vector<uint32_t>& words) {
    page_ = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    EXPECT_NE(page_, MAP_FAILED);
    if (page_ == MAP_FAILED) return;
    memcpy(page_, words.data(), words.size() * 4);
    pc = ToGuestAddr(page_);
    GuestMapShadow::GetInstance()->SetExecutable(pc, 4096);
    auto* cache = TranslationCache::GetInstance();
    cache->InvalidateGuestRange(pc, pc + 4096);
    LiteTranslateParams p;
    p.enable_unified_native = true;
    p.enable_integer_ir = true;
    p.allow_dispatch = true;
    p.end_pc = pc + words.size() * 4;
    GuestAddr cursor = pc;
    while (cursor < p.end_pc) {
      MachineCode code;
      TranslationMetrics metrics;
      p.metrics = &metrics;
      auto [ok, end] = TryUnifiedNative(cursor, &code, p);
      EXPECT_TRUE(ok);
      EXPECT_GT(end, cursor);
      EXPECT_EQ(metrics.unified_native_regions, 1u);
      if (!ok || end <= cursor) return;
      auto host = GetDefaultCodePoolInstance()->Add(&code);
      auto* entry = cache->AddAndLockForTranslation(cursor, 0);
      EXPECT_NE(entry, nullptr);
      if (!entry) return;
      cache->SetTranslatedAndUnlock(cursor,
                                    entry,
                                    end - cursor,
                                    GuestCodeEntry::Kind::kLiteOptimized,
                                    {host, static_cast<uint32_t>(code.install_size())});
      cursor = end;
    }
    valid = true;
  }
  ~NativeGuest() {
    if (page_ == MAP_FAILED) return;
    TranslationCache::GetInstance()->InvalidateGuestRange(pc, pc + 4096);
    GuestMapShadow::GetInstance()->ClearExecutable(pc, 4096);
    munmap(page_, 4096);
  }
  GuestAddr pc{};
  bool valid = false;

 private:
  void* page_ = MAP_FAILED;
};
void Isolated(const std::function<void()>& body) {
  pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (!pid) {
    alarm(20);
    InitBerberis();
    GetCurrentGuestThread();
    body();
    _exit(::testing::Test::HasFailure() ? 1 : 0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status)) << "child status=" << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
}
Guest_sigaction Action(GuestAddr handler, unsigned long flags = SA_SIGINFO) {
  Guest_sigaction sa{};
  sa.guest_sa_sigaction = handler;
  sa.sa_flags = flags;
  return sa;
}
void Deliver(GuestAddr pc, int signo = SIGUSR1, unsigned long flags = SA_SIGINFO) {
  auto sa = Action(pc, flags);
  Guest_siginfo_t info{};
  info.si_signo = signo;
  ProcessGuestSignal(GetCurrentGuestThread(), &sa, &info);
}
TEST(UnifiedLifecycleTest, EveryNzcvSignalEncodingAndHandlerEdit) {
  for (uint64_t before = 0; before < 16; ++before)
    for (uint64_t after = 0; after < 16; ++after) {
      CPUState cpu{};
      cpu.flags = before;
      GuestContext ctx;
      ctx.Save(&cpu);
      uint64_t saved;
      memcpy(&saved, static_cast<char*>(ctx.ptr()) + 448, 8);
      EXPECT_EQ(saved, before << 28);
      uint64_t edited = (after << 28) | 0x8fffffffULL;
      // Set N explicitly from the requested value, and fill unrelated PSTATE bits.
      edited = (edited & ~0xf0000000ULL) | (after << 28);
      memcpy(static_cast<char*>(ctx.ptr()) + 448, &edited, 8);
      ctx.Restore(&cpu);
      EXPECT_EQ(cpu.flags, after);
    }
}
TEST(UnifiedLifecycleTest, InvalidFpsimdSizeCannotRestorePartialState) {
  CPUState cpu{};
  cpu.v[0] = 123;
  cpu.cached_fpcr = 0x400000;
  GuestContext ctx;
  ctx.Save(&cpu);
  uint32_t size = 16;
  memcpy(static_cast<char*>(ctx.ptr()) + 468, &size, 4);
  uint64_t value = 999;
  memcpy(static_cast<char*>(ctx.ptr()) + 480, &value, 8);
  ctx.Restore(&cpu);
  EXPECT_TRUE(cpu.v[0] == 123);
  EXPECT_EQ(cpu.cached_fpcr, 0x400000u);
}
TEST(UnifiedLifecycleTest, NativeSignalHandlerEditsContextAndReturnsOnAlternateStack) {
  Isolated([] {
    NativeGuest handler({Ldr(3, 2, 448),
                         Str(3, 19, 0),
                         Add(3, 31, 0),
                         Str(3, 19, 8),
                         Str(20, 2, 184),
                         Str(21, 2, 448),
                         Str(22, 2, 480),
                         Ret});
    ASSERT_TRUE(handler.valid);
    auto* thread = GetCurrentGuestThread();
    auto& cpu = thread->state()->cpu;
    CPUState original = cpu;
    std::array<uint64_t, 2> seen{};
    std::vector<uint8_t> alt(65536);
    stack_t stack{.ss_sp = alt.data(), .ss_flags = 0, .ss_size = alt.size()}, old{};
    int error = 0;
    ASSERT_TRUE(thread->SigAltStack(&stack, &old, &error));
    cpu.x[19] = ToGuestAddr(seen.data());
    cpu.x[20] = 0x12345678;
    cpu.x[21] = 0xa0000000;
    cpu.x[22] = 0xfedcba9876543210ULL;
    cpu.flags = 6;
    cpu.v[0] = 0;
    auto sp = cpu.sp;
    auto lr = cpu.x[30];
    Deliver(handler.pc, SIGUSR1, SA_SIGINFO | SA_ONSTACK);
    EXPECT_EQ(seen[0], 0x60000000u);
    EXPECT_GE(seen[1], ToGuestAddr(alt.data()));
    EXPECT_LT(seen[1], ToGuestAddr(alt.data() + alt.size()));
    EXPECT_EQ(cpu.sp, sp);
    EXPECT_EQ(cpu.x[30], lr);
    EXPECT_EQ(cpu.x[0], 0x12345678u);
    EXPECT_EQ(cpu.flags, 10u);
    EXPECT_TRUE(cpu.v[0] == 0xfedcba9876543210ULL);
    ASSERT_TRUE(thread->SigAltStack(&old, nullptr, &error));
    cpu = original;
  });
}
TEST(UnifiedLifecycleTest, QueuedSignalRunsNativeHandlerAndRestoresInterruptedRegisters) {
  Isolated([] {
    NativeGuest handler({Ldr(3, 19, 0), Add(3, 3, 1), Str(3, 19, 0), Ret});
    ASSERT_TRUE(handler.valid);
    auto* thread = GetCurrentGuestThread();
    auto& cpu = thread->state()->cpu;
    uint64_t count = 0;
    cpu.x[19] = ToGuestAddr(&count);
    cpu.flags = 13;
    cpu.x[0] = 99;
    auto sa = Action(handler.pc);
    Guest_sigaction old{};
    int error = 0;
    ASSERT_TRUE(SetGuestSignalHandler(SIGUSR1, &sa, &old, &error));
    thread->TestAndEnablePendingSignals();
    Guest_siginfo_t info{};
    info.si_signo = SIGUSR1;
    info.si_code = SI_USER;
    thread->SetSignalFromHost(info);
    thread->ProcessPendingSignals();
    EXPECT_EQ(count, 1u);
    EXPECT_EQ(cpu.flags, 13u);
    EXPECT_EQ(cpu.x[0], 99u);
    EXPECT_TRUE(SetGuestSignalHandler(SIGUSR1, &old, nullptr, &error));
  });
}
TEST(UnifiedLifecycleTest, RealFaultDeliversNativeHandlerAndResumesEditedGuestPc) {
  Isolated([] {
    // Handler records the precise guest PC and dirty x0, then skips the fault.
    NativeGuest handler({Ldr(3, 2, 440),
                         Str(3, 19, 0),
                         Add(3, 3, 4),
                         Str(3, 2, 440),
                         Ldr(3, 2, 184),
                         Str(3, 19, 8),
                         Ret});
    ASSERT_TRUE(handler.valid);
    NativeGuest body({Add(0, 0, 7), Ldr(1, 1, 0), Add(0, 0, 9), 0xd503201f, 0xd503201f, Ret});
    ASSERT_TRUE(body.valid);
    // Publish the recovery continuation as well: a real signal can resume at
    // any guest instruction, independently of the original region entry.
    auto* cache = TranslationCache::GetInstance();
    LiteTranslateParams p;
    p.enable_unified_native = true;
    p.enable_integer_ir = true;
    p.allow_dispatch = true;
    p.end_pc = body.pc + 24;
    MachineCode code;
    TranslationMetrics m;
    p.metrics = &m;
    auto [ok, end] = TryUnifiedNative(body.pc + 8, &code, p);
    ASSERT_TRUE(ok);
    ASSERT_EQ(m.unified_native_regions, 1u);
    auto host = GetDefaultCodePoolInstance()->Add(&code);
    auto* entry = cache->AddAndLockForTranslation(body.pc + 8, 0);
    ASSERT_NE(entry, nullptr);
    cache->SetTranslatedAndUnlock(body.pc + 8,
                                  entry,
                                  end - body.pc - 8,
                                  GuestCodeEntry::Kind::kLiteOptimized,
                                  {host, static_cast<uint32_t>(code.install_size())});
    auto* thread = GetCurrentGuestThread();
    std::array<uint64_t, 2> seen{};
    thread->state()->cpu.x[19] = ToGuestAddr(seen.data());
    auto sa = Action(handler.pc);
    Guest_sigaction old{};
    int error = 0;
    ASSERT_TRUE(SetGuestSignalHandler(SIGSEGV, &sa, &old, &error));
    void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(bad, MAP_FAILED);
    GuestCall call;
    call.AddArgInt64(100);
    call.AddArgGuestAddr(ToGuestAddr(bad));
    EXPECT_EQ(call.RunResInt64(body.pc), 116u);
    EXPECT_EQ(seen[0], body.pc + 4);
    EXPECT_EQ(seen[1], 107u);
    EXPECT_TRUE(SetGuestSignalHandler(SIGSEGV, &old, nullptr, &error));
    munmap(bad, 4096);
  });
}
// The handler stores the first three words of its siginfo: signo/errno,
// code, and the union word holding si_addr or si_pid/si_uid.
std::vector<uint32_t> SiginfoRecorder() {
  return {
      Ldr(3, 1, 0), Str(3, 19, 0), Ldr(3, 1, 8), Str(3, 19, 8), Ldr(3, 1, 16), Str(3, 19, 16), Ret};
}
// Guest code compares si_pid and si_uid of SIGILL/SIGTRAP/SIGFPE with its own
// ids to tell the signals it sends itself from a debugger's.
TEST(UnifiedLifecycleTest, SignalSentByProcessKeepsSenderIds) {
  Isolated([] {
    NativeGuest handler(SiginfoRecorder());
    ASSERT_TRUE(handler.valid);
    auto* thread = GetCurrentGuestThread();
    auto& cpu = thread->state()->cpu;
    std::array<uint64_t, 3> seen{};
    cpu.x[19] = ToGuestAddr(seen.data());
    cpu.insn_addr = 0x7000123450;
    for (int signo : {SIGILL, SIGTRAP, SIGFPE}) {
      for (int code : {SI_USER, SI_TKILL, SI_QUEUE}) {
        auto sa = Action(handler.pc);
        Guest_sigaction old{};
        int error = 0;
        ASSERT_TRUE(SetGuestSignalHandler(signo, &sa, &old, &error));
        seen = {};
        thread->TestAndEnablePendingSignals();
        siginfo_t info{};
        info.si_signo = signo;
        info.si_code = code;
        info.si_pid = 1234;
        info.si_uid = 5678;
        thread->SetSignalFromHost(info);
        thread->ProcessPendingSignals();
        EXPECT_EQ(static_cast<int>(seen[0]), signo) << signo << " " << code;
        EXPECT_EQ(static_cast<int>(seen[1]), code) << signo << " " << code;
        EXPECT_EQ(seen[2], (uint64_t{5678} << 32) | 1234) << signo << " " << code;
        EXPECT_TRUE(SetGuestSignalHandler(signo, &old, nullptr, &error));
      }
    }
  });
}
TEST(UnifiedLifecycleTest, KernelFaultReportsGuestInstruction) {
  Isolated([] {
    NativeGuest handler(SiginfoRecorder());
    ASSERT_TRUE(handler.valid);
    auto* thread = GetCurrentGuestThread();
    auto& cpu = thread->state()->cpu;
    std::array<uint64_t, 3> seen{};
    cpu.x[19] = ToGuestAddr(seen.data());
    cpu.insn_addr = 0x7000123450;
    for (auto [signo, code] : {std::pair{SIGILL, ILL_ILLOPC},
                               std::pair{SIGTRAP, TRAP_BRKPT},
                               std::pair{SIGFPE, FPE_INTDIV}}) {
      auto sa = Action(handler.pc);
      Guest_sigaction old{};
      int error = 0;
      ASSERT_TRUE(SetGuestSignalHandler(signo, &sa, &old, &error));
      seen = {};
      thread->TestAndEnablePendingSignals();
      siginfo_t info{};
      info.si_signo = signo;
      info.si_code = code;
      info.si_addr = reinterpret_cast<void*>(0x1111);
      thread->SetSignalFromHost(info);
      thread->ProcessPendingSignals();
      EXPECT_EQ(static_cast<int>(seen[1]), code) << signo;
      EXPECT_EQ(seen[2], 0x7000123450u) << signo;
      EXPECT_TRUE(SetGuestSignalHandler(signo, &old, nullptr, &error));
    }
  });
}
// Berberis raises SIGILL itself for an undefined instruction. The guest must
// see it as the kernel reports one: ILL_ILLOPC at the instruction.
TEST(UnifiedLifecycleTest, UndefinedInstructionRaisesIllegalOpcodeAtGuestPc) {
  Isolated([] {
    NativeGuest handler(SiginfoRecorder());
    ASSERT_TRUE(handler.valid);
    auto* thread = GetCurrentGuestThread();
    auto& cpu = thread->state()->cpu;
    std::array<uint64_t, 3> seen{};
    cpu.x[19] = ToGuestAddr(seen.data());
    // UndefinedInsn reads the instruction: use a zero word of the handler's page.
    const GuestAddr pc = handler.pc + 256;
    cpu.insn_addr = pc;
    auto sa = Action(handler.pc);
    Guest_sigaction old{};
    int error = 0;
    ASSERT_TRUE(SetGuestSignalHandler(SIGILL, &sa, &old, &error));
    UndefinedInsn(pc);
    EXPECT_EQ(seen[0], uint64_t{SIGILL});
    EXPECT_EQ(static_cast<int>(seen[1]), ILL_ILLOPC);
    EXPECT_EQ(seen[2], pc);
    EXPECT_TRUE(SetGuestSignalHandler(SIGILL, &old, nullptr, &error));
  });
}
thread_local GuestAddr nested_handler;
thread_local GuestAddr nested_callee;
void ReentryProbe(HostCode, ThreadState* state) {
  auto original = state->cpu;
  Deliver(nested_handler, SIGUSR2, SA_SIGINFO | SA_NODEFER);
  GuestCall call;
  call.AddArgInt64(37);
  uint64_t result = call.RunResInt64(nested_callee);
  state->cpu = original;
  state->cpu.x[0] = result;
}
TEST(UnifiedLifecycleTest, NativeSignalHandlerCallsHostAndReentersNativeGuest) {
  Isolated([] {
    NativeGuest inner({0xd503201f, 0xd503201f, Add(0, 0, 5), Ret});
    ASSERT_TRUE(inner.valid);
    NativeGuest signal({Ldr(3, 19, 0), Add(3, 3, 1), Str(3, 19, 0), Ret});
    ASSERT_TRUE(signal.valid);
    // Save LR around BLR x20; x29 is owned by the virtual call frame.
    NativeGuest outer({0xa9bf7ffe,
                       0xd503201f,
                       0xd503201f,
                       0xd63f0280,
                       0xa8c17ffe,
                       Str(0, 19, 8),
                       0xd503201f,
                       Ret});
    ASSERT_TRUE(outer.valid);
    auto* state = GetCurrentGuestThread()->state();
    std::array<uint64_t, 2> seen{};
    const GuestAddr trampoline = outer.pc + 2048;
    MakeTrampolineCallable(trampoline, true, ReentryProbe, nullptr, "unified-lifecycle-reentry");
    nested_handler = signal.pc;
    nested_callee = inner.pc;
    state->cpu.x[19] = ToGuestAddr(seen.data());
    state->cpu.x[20] = trampoline;
    auto sp = state->cpu.sp;
    Deliver(outer.pc);
    EXPECT_EQ(seen[0], 1u);
    EXPECT_EQ(seen[1], 42u);
    EXPECT_EQ(state->cpu.sp, sp);
  });
}
TEST(UnifiedLifecycleTest, NativeCallsAreIsolatedAcrossThreadsAndFork) {
  Isolated([] {
    NativeGuest body({0xd503201f, 0xd503201f, Add(0, 0, 5), Ret});
    ASSERT_TRUE(body.valid);
    std::atomic<unsigned> failures{0};
    std::vector<std::thread> workers;
    for (unsigned i = 0; i < 4; ++i)
      workers.emplace_back([&, i] {
        for (unsigned n = 0; n < 1000; ++n) {
          GuestCall c;
          c.AddArgInt64(i * 1000 + n);
          if (c.RunResInt64(body.pc) != i * 1000 + n + 5) ++failures;
        }
      });
    for (auto& w : workers) w.join();
    EXPECT_EQ(failures.load(), 0u);
    pid_t pid = CloneGuestThread(GetCurrentGuestThread(), SIGCHLD, 0, 0, 0, 0);
    ASSERT_GE(pid, 0);
    if (!pid) {
      alarm(5);
      GuestCall c;
      c.AddArgInt64(95);
      _exit(c.RunResInt64(body.pc) == 100 ? 0 : 2);
    }
    int status = 0;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
    GuestCall c;
    c.AddArgInt64(95);
    EXPECT_EQ(c.RunResInt64(body.pc), 100u);
  });
}
TEST(UnifiedLifecycleTest, HostSignalInterruptsNativeLoopAndResumesEditedState) {
  Isolated([] {
    NativeGuest handler(
        {Ldr(3, 2, 184), Str(3, 19, 0), Str(31, 2, 192), Ldr(3, 2, 448), Str(3, 19, 8), Ret});
    ASSERT_TRUE(handler.valid);
    // Loop indefinitely until the signal handler clears saved x1. No shared
    // polling variable substitutes for actual host-to-guest signal delivery.
    NativeGuest loop({Add(0, 0, 1), 0xd503201f, 0xb5ffffc1, Ret});
    ASSERT_TRUE(loop.valid);
    auto* thread = GetCurrentGuestThread();
    std::array<uint64_t, 2> seen{};
    thread->state()->cpu.x[19] = ToGuestAddr(seen.data());
    thread->state()->cpu.flags = 10;
    auto sa = Action(handler.pc);
    Guest_sigaction old{};
    int error = 0;
    ASSERT_TRUE(SetGuestSignalHandler(SIGUSR1, &sa, &old, &error));
    const pthread_t main = pthread_self();
    std::thread sender([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      EXPECT_EQ(pthread_kill(main, SIGUSR1), 0);
    });
    GuestCall call;
    call.AddArgInt64(0);
    call.AddArgInt64(1);
    const uint64_t result = call.RunResInt64(loop.pc);
    sender.join();
    EXPECT_GT(seen[0], 0u);
    EXPECT_EQ(result, seen[0] + 1);
    EXPECT_EQ(seen[1], 0xa0000000u);
    EXPECT_TRUE(SetGuestSignalHandler(SIGUSR1, &old, nullptr, &error));
  });
}
}  // namespace
}  // namespace berberis
