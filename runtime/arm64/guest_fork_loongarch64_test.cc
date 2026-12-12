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

#include <sched.h>
#include <signal.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <thread>

#include "gtest/gtest.h"

#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/runtime/execute_guest.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {

class GuestForkTest : public ::testing::Test {
 protected:
  void SetUp() override {
    InitHostEntries();
    thread_ = GuestThread::CreateForTest(CreateThreadState());
    ASSERT_NE(thread_, nullptr);
    cache_ = TranslationCache::GetInstance();
    cache_->InvalidateGuestRange(kPc, kPc + 0x1000);
  }

  void TearDown() override {
    cache_->InvalidateGuestRange(kPc, kPc + 0x1000);
    GuestThread::Destroy(thread_);
  }

  pid_t Clone() { return CloneGuestThread(thread_, SIGCHLD, 0, 0, 0, 0); }

  void ExpectChildSuccess(pid_t pid) {
    ASSERT_GT(pid, 0);
    // Bound even deadlocks before CloneGuestThread returns in the child.
    int status = 0;
    for (int i = 0; i < 300; ++i) {
      pid_t result = waitpid(pid, &status, WNOHANG);
      if (result == pid) {
        ASSERT_TRUE(WIFEXITED(status)) << status;
        EXPECT_EQ(WEXITSTATUS(status), 0);
        return;
      }
      ASSERT_EQ(result, 0);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    kill(pid, SIGKILL);
    waitpid(pid, &status, 0);
    FAIL() << "fork child did not finish within 3 seconds";
  }

  static constexpr GuestAddr kPc = 0x3456'0000;
  GuestThread* thread_ = nullptr;
  TranslationCache* cache_ = nullptr;
};

TEST_F(GuestForkTest, ChildCanTranslateWhileAnotherThreadHeldCacheLock) {
  std::atomic<bool> locked{false};
  std::thread worker([&] {
    cache_->PrepareForFork();
    locked.store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    cache_->FinishFork(false);
  });
  while (!locked.load()) {
    std::this_thread::yield();
  }
  pid_t pid = Clone();
  if (pid == 0) {
    auto* entry = cache_->AddAndLockForTranslation(kPc, 0);
    if (!entry) _exit(1);
    cache_->SetTranslatedAndUnlock(
        kPc, entry, 4, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
    _exit(0);
  }
  worker.join();
  ExpectChildSuccess(pid);
  EXPECT_EQ(cache_->GetHostCodePtr(kPc)->load(), kEntryNotTranslated);
}

void ForkHostCallProbe(HostCode, ThreadState* state) {
  state->cpu.x[0] = 0x1234;
}

TEST_F(GuestForkTest, ChildCanInstallWhileAnotherThreadHeldCodePoolLock) {
  auto* pool = GetDefaultCodePoolInstance();
  std::atomic<bool> locked{false};
  std::thread worker([&] {
    pool->PrepareForFork();
    locked.store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    pool->FinishFork();
  });
  while (!locked.load()) std::this_thread::yield();
  pid_t pid = Clone();
  if (pid == 0) {
    alarm(2);
    MachineCode code;
    constexpr uint32_t nop = 0x03400000;  // ori $zero,$zero,0
    code.AddSequence(&nop, sizeof(nop));
    auto installed = pool->Add(&code);
    _exit(installed != kNullHostCodeAddr ? 0 : 1);
  }
  worker.join();
  ExpectChildSuccess(pid);
  MachineCode parent_code;
  constexpr uint32_t nop = 0x03400000;
  parent_code.AddSequence(&nop, sizeof(nop));
  EXPECT_NE(pool->Add(&parent_code), kNullHostCodeAddr);
}

TEST_F(GuestForkTest, ChildCanCallHostWhileAnotherThreadHeldRegistryLock) {
  constexpr GuestAddr pc = kPc + 0x100;
  MakeTrampolineCallable(pc, true, ForkHostCallProbe, nullptr, "fork-host-call");
  std::atomic<bool> locked{false};
  std::thread worker([&] {
    PrepareHostCallsForFork();
    locked.store(true);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    FinishHostCallsFork();
  });
  while (!locked.load()) {
    std::this_thread::yield();
  }
  pid_t pid = Clone();
  if (pid == 0) {
    auto* state = thread_->state();
    state->cpu.insn_addr = pc;
    state->cpu.x[30] = pc + 4;
    RunHostCallFromGuest(state);
    _exit(state->cpu.x[0] == 0x1234 && state->cpu.insn_addr == pc + 4 ? 0 : 1);
  }
  worker.join();
  ExpectChildSuccess(pid);
  // The parent registry remains usable after releasing its fork lock too.
  thread_->state()->cpu.insn_addr = pc;
  RunHostCallFromGuest(thread_->state());
  EXPECT_EQ(thread_->state()->cpu.x[0], 0x1234u);
}

TEST_F(GuestForkTest, ChildDiscardsUnfinishedWorkAndPreservesFinishedEntries) {
  auto* invalidating = cache_->AddAndLockForTranslation(kPc, 0);
  ASSERT_NE(invalidating, nullptr);
  cache_->InvalidateGuestRange(kPc + 0x800, kPc + 0x804);
  auto* translating = cache_->AddAndLockForTranslation(kPc + 4, 0);
  auto* wrapping = cache_->AddAndLockForWrapping(kPc + 8);
  auto* finished = cache_->AddAndLockForTranslation(kPc + 12, 0);
  auto* wrapped = cache_->AddAndLockForWrapping(kPc + 16);
  ASSERT_NE(translating, nullptr);
  ASSERT_NE(wrapping, nullptr);
  ASSERT_NE(finished, nullptr);
  ASSERT_NE(wrapped, nullptr);
  cache_->SetTranslatedAndUnlock(
      kPc + 12, finished, 4, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
  cache_->SetWrappedAndUnlock(kPc + 16, wrapped, true, {kEntryNoExec, 0});
  ASSERT_EQ(cache_->GetHostCodePtr(kPc)->load(), kEntryInvalidating);

  pid_t pid = Clone();
  if (pid == 0) {
    for (GuestAddr pc : {kPc, kPc + 4, kPc + 8}) {
      if (cache_->GetHostCodePtr(pc)->load() != kEntryNotTranslated) _exit(1);
      auto* entry = cache_->AddAndLockForTranslation(pc, 0);
      if (!entry) _exit(2);
      cache_->SetTranslatedAndUnlock(
          pc, entry, 4, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
    }
    if (cache_->GetHostCodePtr(kPc + 12)->load() != kEntryInterpret) _exit(3);
    if (!cache_->IsHostFunctionWrapped(kPc + 16)) _exit(4);
    _exit(0);
  }
  ExpectChildSuccess(pid);
  // The parent must still be able to finish its original transactions.
  EXPECT_EQ(cache_->GetHostCodePtr(kPc)->load(), kEntryInvalidating);
  EXPECT_EQ(cache_->GetHostCodePtr(kPc + 4)->load(), kEntryTranslating);
  EXPECT_EQ(cache_->GetHostCodePtr(kPc + 8)->load(), kEntryWrapping);
  cache_->SetTranslatedAndUnlock(
      kPc, invalidating, 4, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
  cache_->SetTranslatedAndUnlock(
      kPc + 4, translating, 4, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
  cache_->SetWrappedAndUnlock(kPc + 8, wrapping, true, {kEntryNoExec, 0});
}

TEST_F(GuestForkTest, ChildHasFreshHostIdentityAndGuestTidWrites) {
  int parent_tid = -1;
  int child_tid = -1;
  pid_t parent_pid = getpid();
  pid_t parent_host_tid = gettid();
  pid_t pid = CloneGuestThread(thread_,
                               SIGCHLD | CLONE_PARENT_SETTID | CLONE_CHILD_SETTID,
                               0,
                               ToGuestAddr(&parent_tid),
                               0,
                               ToGuestAddr(&child_tid));
  if (pid == 0) {
    pid_t actual_tid = syscall(__NR_gettid);
    if (gettid() != actual_tid) _exit(1);
    if (getpid() != syscall(__NR_getpid)) _exit(2);
    if (child_tid != actual_tid) _exit(3);
    _exit(0);
  }
  ExpectChildSuccess(pid);
  EXPECT_EQ(parent_tid, pid);
  EXPECT_EQ(child_tid, -1);
  EXPECT_EQ(getpid(), parent_pid);
  EXPECT_EQ(gettid(), parent_host_tid);
}

TEST_F(GuestForkTest, FailedCloneReleasesCacheLockAndPreservesErrno) {
  // CLONE_THREAD without CLONE_SIGHAND/CLONE_VM is rejected by the kernel.
  errno = 0;
  pid_t pid = CloneGuestThread(thread_, CLONE_THREAD | SIGCHLD, 0, 0, 0, 0);
  int saved_errno = errno;
  ASSERT_EQ(pid, -1);
  EXPECT_EQ(saved_errno, EINVAL);
  auto* entry = cache_->AddAndLockForTranslation(kPc, 0);
  ASSERT_NE(entry, nullptr);
  cache_->SetTranslatedAndUnlock(
      kPc, entry, 4, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});

  // A failed clone must release the host-call registry as well as the cache.
  MakeTrampolineCallable(kPc + 0x200, true, ForkHostCallProbe, nullptr, "fork-failure");
  thread_->state()->cpu.insn_addr = kPc + 0x200;
  RunHostCallFromGuest(thread_->state());
  EXPECT_EQ(thread_->state()->cpu.x[0], 0x1234u);
  MachineCode code;
  constexpr uint32_t nop = 0x03400000;
  code.AddSequence(&nop, sizeof(nop));
  EXPECT_NE(GetDefaultCodePoolInstance()->Add(&code), kNullHostCodeAddr);
}

// A CLONE_VM child process (an anti-debugging tracer, for example) can stop
// its parent's threads with ptrace while one of them holds a translator lock.
// It must still run: it interprets what is not translated yet.
alignas(4) uint32_t g_vm_clone_code[] = {
    0xd4000001,  // svc #0 (clone; the child resumes after it)
    0xd2824680,  // movz x0, #0x1234
    0xf9000020,  // str x0, [x1]
    0xd2800000,  // movz x0, #0
    0xd2800ba8,  // movz x8, #93 (exit)
    0xd4000001,  // svc #0
};
alignas(16) uint8_t g_vm_clone_stack[64 * 1024];
uint64_t g_vm_clone_result;

TEST_F(GuestForkTest, VmCloneProcessRunsWhileAnotherThreadHoldsCacheLock) {
  const GuestAddr code = ToGuestAddr(&g_vm_clone_code[0]);
  auto* shadow = GuestMapShadow::GetInstance();
  shadow->SetExecutable(code, sizeof(g_vm_clone_code));
  g_vm_clone_result = 0;
  CPUState& cpu = thread_->state()->cpu;
  cpu.insn_addr = code;
  cpu.x[1] = ToGuestAddr(&g_vm_clone_result);

  std::atomic<bool> locked{false};
  std::atomic<bool> release{false};
  std::thread holder([&] {
    cache_->PrepareForFork();
    locked.store(true);
    while (!release.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    cache_->FinishFork(false);
  });
  while (!locked.load()) std::this_thread::yield();

  // CLONE_SIGHAND: a test thread has no signal action table to copy.
  pid_t pid = CloneGuestThread(thread_,
                               CLONE_VM | CLONE_SIGHAND | SIGCHLD,
                               ToGuestAddr(std::end(g_vm_clone_stack)),
                               0,
                               0,
                               0);
  ASSERT_GT(pid, 0);
  int status = 0;
  pid_t result = 0;
  for (int i = 0; i < 300 && result == 0; ++i) {
    result = waitpid(pid, &status, WNOHANG);
    if (result == 0) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const bool exited_while_locked = result == pid;
  // A child waiting for the lock finishes once it is released.
  release.store(true);
  holder.join();
  if (!exited_while_locked) ASSERT_EQ(waitpid(pid, &status, 0), pid);

  EXPECT_TRUE(exited_while_locked) << "the CLONE_VM child waited for the cache lock";
  ASSERT_TRUE(WIFEXITED(status)) << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
  EXPECT_EQ(g_vm_clone_result, 0x1234u);
  // Interpreted, never translated.
  EXPECT_EQ(cache_->GetHostCodePtr(code + 4)->load(), kEntryNotTranslated);
  shadow->ClearExecutable(code, sizeof(g_vm_clone_code));
}

TEST_F(GuestForkTest, VmCloneProcessFlagIsInheritedByClones) {
  GuestThread* plain = GuestThread::CreateClone(thread_, true);
  ASSERT_NE(plain, nullptr);
  EXPECT_FALSE(plain->in_vm_clone_process());
  GuestThread::Destroy(plain);

  thread_->set_in_vm_clone_process();
  GuestThread* clone = GuestThread::CreateClone(thread_, true);
  ASSERT_NE(clone, nullptr);
  EXPECT_TRUE(clone->in_vm_clone_process());
  GuestThread::Destroy(clone);
}

TEST_F(GuestForkTest, VmCloneProcessForksWithoutWaitingForCacheLock) {
  thread_->set_in_vm_clone_process();
  std::atomic<bool> locked{false};
  std::atomic<bool> release{false};
  std::atomic<bool> released{false};
  std::thread holder([&] {
    cache_->PrepareForFork();
    locked.store(true);
    // Release when told to, or after 3 seconds if the fork waits for the lock.
    for (int i = 0; i < 3000 && !release.load(); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    // Before unlocking, so that a fork that waited for the lock sees it.
    released.store(true);
    cache_->FinishFork(false);
  });
  while (!locked.load()) std::this_thread::yield();
  pid_t pid = Clone();
  if (pid == 0) _exit(0);
  const bool returned_while_locked = !released.load();
  release.store(true);
  holder.join();
  EXPECT_TRUE(returned_while_locked) << "the fork waited for the cache lock";
  ExpectChildSuccess(pid);
}

TEST_F(GuestForkTest, VmCloneProcessInterpretsCodeAnotherThreadIsTranslating) {
  alignas(4) static const uint32_t kCode[] = {
      0xd2824680,  // movz x0, #0x1234
      0xd65f03c0,  // ret
  };
  const GuestAddr pc = ToGuestAddr(&kCode[0]);
  auto* shadow = GuestMapShadow::GetInstance();
  shadow->SetExecutable(pc, sizeof(kCode));
  ASSERT_TRUE(cache_->SetStop(kPc));
  // Another thread started to translate pc and was stopped before finishing.
  auto* entry = cache_->AddAndLockForTranslation(pc, 0);
  ASSERT_NE(entry, nullptr);
  ASSERT_EQ(cache_->GetHostCodePtr(pc)->load(), kEntryTranslating);

  ThreadState* state = thread_->state();
  SetGuestThread(*state, thread_);
  thread_->set_in_vm_clone_process();
  state->cpu.insn_addr = pc;
  state->cpu.x[0] = 0;
  state->cpu.x[30] = kPc;
  std::atomic<bool> done{false};
  std::thread runner([&] {
    ExecuteGuest(state);
    done.store(true);
  });
  for (int i = 0; i < 300 && !done.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const bool finished = done.load();
  // Finish the translation, so that a waiting runner ends as well.
  cache_->SetTranslatedAndUnlock(
      pc, entry, 4, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
  runner.join();

  EXPECT_TRUE(finished) << "ExecuteGuest waited for the other thread's translation";
  EXPECT_EQ(state->cpu.x[0], 0x1234u);
  EXPECT_EQ(state->cpu.insn_addr, kPc);
  cache_->TestingClearStop(kPc);
  shadow->ClearExecutable(pc, sizeof(kCode));
}

}  // namespace
}  // namespace berberis
