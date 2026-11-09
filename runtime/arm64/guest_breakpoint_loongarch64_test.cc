// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <elf.h>
#include <signal.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <sys/wait.h>
#include <unistd.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <thread>

#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/kernel_api/run_guest_syscall.h"
#include "berberis/runtime_primitives/guest_breakpoint.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
struct Arm64Regs {
  uint64_t x[31];
  uint64_t sp, pc, pstate;
};

class GuestBreakpointTest : public ::testing::Test {
 protected:
  void SetUp() override {
    state_ = CreateThreadState();
    thread_ = GuestThread::CreateForTest(state_);
    ASSERT_NE(thread_, nullptr);
    state_->thread = thread_;
    child_ = fork();
    ASSERT_GE(child_, 0);
    if (child_ == 0) {
      alarm(10);
      if (ptrace(PTRACE_TRACEME, 0, nullptr, nullptr)) _exit(10);
      raise(SIGSTOP);
      ThreadState guest{};
      guest.cpu.insn_addr = ToGuestAddr(code_);
      guest.cpu.x[0] = 0x1122334455667788ULL;
      guest.cpu.x[30] = 0x12345678;
      guest.cpu.sp = 0x10000;
      guest.cpu.flags = CPUState::kFlagZero | CPUState::kFlagCarry;
      InterpretInsn(&guest);
      // The tracer advances PC and supplies the value, then the interpreter
      // must use the edited registers without adding another instruction step.
      if (guest.cpu.insn_addr != ToGuestAddr(code_ + 1) || guest.cpu.x[0] != 41 ||
          guest.cpu.flags != (CPUState::kFlagNegative | CPUState::kFlagCarry))
        _exit(11);
      InterpretInsn(&guest);  // ADD X0, X0, #1
      InterpretInsn(&guest);  // second BRK
      if (guest.cpu.insn_addr != ToGuestAddr(code_ + 3) || guest.cpu.x[0] != 42) _exit(12);
      _exit(0);
    }
    ASSERT_TRUE(WaitStop(SIGSTOP));
    ASSERT_EQ(ptrace(PTRACE_CONT, child_, nullptr, nullptr), 0);
    ASSERT_TRUE(WaitStop(SIGTRAP));
  }
  void TearDown() override {
    if (child_ > 0) {
      kill(child_, SIGKILL);
      waitpid(child_, nullptr, 0);
    }
    if (thread_) GuestThread::Destroy(thread_);
  }
  bool WaitStop(int signal) {
    for (int i = 0; i < 500; ++i) {
      int status;
      pid_t result = waitpid(child_, &status, WNOHANG);
      if (result == child_) return WIFSTOPPED(status) && WSTOPSIG(status) == signal;
      if (result < 0) return false;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
  }
  long Request(long request, long addr, void* data, pid_t pid = -1) {
    state_->cpu.x[8] = 117;
    state_->cpu.x[0] = request;
    state_->cpu.x[1] = pid == -1 ? child_ : pid;
    state_->cpu.x[2] = addr;
    state_->cpu.x[3] = reinterpret_cast<uint64_t>(data);
    RunGuestSyscall(state_);
    return static_cast<long>(state_->cpu.x[0]);
  }
  Arm64Regs ReadRegs() {
    Arm64Regs regs{};
    iovec iov{&regs, sizeof(regs)};
    EXPECT_EQ(Request(PTRACE_GETREGSET, NT_PRSTATUS, &iov), 0);
    EXPECT_EQ(iov.iov_len, sizeof(regs));
    return regs;
  }
  // BRK #1; ADD X0, X0, #1; BRK #2; NOP.
  inline static const uint32_t code_[] = {0xd4200020, 0x91000400, 0xd4200040, 0xd503201f};
  ThreadState* state_ = nullptr;
  GuestThread* thread_ = nullptr;
  pid_t child_ = -1;
};

TEST_F(GuestBreakpointTest, ReportsGuestTrapAddressAndRegisters) {
  siginfo_t host{};
  ASSERT_EQ(ptrace(PTRACE_GETSIGINFO, child_, nullptr, &host), 0);
  EXPECT_TRUE(IsGuestBreakpointSignal(host));
  siginfo_t guest{};
  ASSERT_EQ(Request(PTRACE_GETSIGINFO, 0, &guest), 0);
  EXPECT_EQ(guest.si_signo, SIGTRAP);
  EXPECT_EQ(guest.si_code, TRAP_BRKPT);
  EXPECT_EQ(guest.si_errno, 0);
  EXPECT_EQ(guest.si_addr, code_);
  Arm64Regs regs = ReadRegs();
  EXPECT_EQ(regs.pc, ToGuestAddr(code_));
  EXPECT_EQ(regs.x[0], 0x1122334455667788ULL);
  EXPECT_EQ(regs.x[30], 0x12345678U);
  EXPECT_EQ(regs.sp, 0x10000U);
  EXPECT_EQ(regs.pstate, 0x60000000U);
}

TEST_F(GuestBreakpointTest, EditsGuestRegistersAndResumesWithoutChangingHostRegisters) {
  std::array<uint64_t, 64> before{}, after{};
  iovec native{before.data(), sizeof(before)};
  ASSERT_EQ(ptrace(PTRACE_GETREGSET, child_, reinterpret_cast<void*>(NT_PRSTATUS), &native), 0);
  const size_t native_size = native.iov_len;
  Arm64Regs regs = ReadRegs();
  regs.x[0] = 41;
  regs.pc += 4;
  regs.pstate = 0xa0000000;
  iovec iov{&regs, sizeof(regs)};
  ASSERT_EQ(Request(PTRACE_SETREGSET, NT_PRSTATUS, &iov), 0);
  native = {after.data(), sizeof(after)};
  ASSERT_EQ(ptrace(PTRACE_GETREGSET, child_, reinterpret_cast<void*>(NT_PRSTATUS), &native), 0);
  EXPECT_EQ(native.iov_len, native_size);
  EXPECT_EQ(memcmp(before.data(), after.data(), native_size), 0);
  ASSERT_EQ(Request(PTRACE_CONT, 0, nullptr), 0);
  ASSERT_TRUE(WaitStop(SIGTRAP));
  regs = ReadRegs();
  EXPECT_EQ(regs.x[0], 42U);
  EXPECT_EQ(regs.pc, ToGuestAddr(code_ + 2));
  regs.pc += 4;
  iov = {&regs, sizeof(regs)};
  ASSERT_EQ(Request(PTRACE_SETREGSET, NT_PRSTATUS, &iov), 0);
  ASSERT_EQ(Request(PTRACE_CONT, 0, nullptr), 0);
  int status;
  ASSERT_EQ(waitpid(child_, &status, 0), child_);
  child_ = -1;
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST_F(GuestBreakpointTest, InvalidPointersAndUnsupportedRegsetsFailWithoutCorruption) {
  Arm64Regs before = ReadRegs();
  EXPECT_EQ(Request(PTRACE_GETSIGINFO, 0, reinterpret_cast<void*>(1)), -EFAULT);
  EXPECT_EQ(Request(PTRACE_GETREGSET, NT_PRSTATUS, reinterpret_cast<void*>(1)), -EFAULT);
  iovec bad{reinterpret_cast<void*>(1), sizeof(Arm64Regs)};
  EXPECT_EQ(Request(PTRACE_GETREGSET, NT_PRSTATUS, &bad), -EFAULT);
  EXPECT_EQ(Request(PTRACE_SETREGSET, NT_PRSTATUS, &bad), -EFAULT);
  EXPECT_EQ(Request(PTRACE_SETREGSET, NT_FPREGSET, &bad), -EINVAL);
  Arm64Regs after = ReadRegs();
  EXPECT_EQ(memcmp(&before, &after, sizeof(before)), 0);
}

TEST_F(GuestBreakpointTest, PartialRegsetsAndLengths) {
  uint64_t first = 0;
  iovec iov{&first, sizeof(first)};
  ASSERT_EQ(Request(PTRACE_GETREGSET, NT_PRSTATUS, &iov), 0);
  EXPECT_EQ(first, 0x1122334455667788ULL);
  first = 99;
  ASSERT_EQ(Request(PTRACE_SETREGSET, NT_PRSTATUS, &iov), 0);
  EXPECT_EQ(ReadRegs().x[0], 99U);
  iov.iov_len = 7;
  EXPECT_EQ(Request(PTRACE_GETREGSET, NT_PRSTATUS, &iov), -EINVAL);
  Arm64Regs regs{};
  iov = {&regs, 4096};
  EXPECT_EQ(Request(PTRACE_GETREGSET, NT_PRSTATUS, &iov), 0);
  EXPECT_EQ(iov.iov_len, sizeof(regs));
}

TEST_F(GuestBreakpointTest, OrdinaryQueuedSignalIsNotARegisterStop) {
  siginfo_t info{};
  info.si_signo = SIGTRAP;
  info.si_code = SI_QUEUE;
  info.si_pid = getpid();
  info.si_uid = getuid();
  info.si_value.sival_int = 123;
  ASSERT_EQ(ptrace(PTRACE_SETSIGINFO, child_, nullptr, &info), 0);
  siginfo_t actual{};
  ASSERT_EQ(Request(PTRACE_GETSIGINFO, 0, &actual), 0);
  EXPECT_EQ(actual.si_code, SI_QUEUE);
  EXPECT_EQ(actual.si_pid, info.si_pid);
  EXPECT_EQ(actual.si_value.sival_int, 123);
  Arm64Regs regs{};
  iovec iov{&regs, sizeof(regs)};
  EXPECT_EQ(Request(PTRACE_GETREGSET, NT_PRSTATUS, &iov), -EIO);
  EXPECT_EQ(Request(PTRACE_SETREGSET, NT_PRSTATUS, &iov), -EIO);
}

TEST_F(GuestBreakpointTest, InvalidGuestContextDoesNotChangeRegisters) {
  Arm64Regs before = ReadRegs();
  Arm64Regs regs = before;
  iovec iov{&regs, sizeof(regs)};
  regs.pc |= 1;
  EXPECT_EQ(Request(PTRACE_SETREGSET, NT_PRSTATUS, &iov), -EINVAL);
  regs = before;
  regs.pstate |= 1;
  EXPECT_EQ(Request(PTRACE_SETREGSET, NT_PRSTATUS, &iov), -EINVAL);
  Arm64Regs after = ReadRegs();
  EXPECT_EQ(memcmp(&before, &after, sizeof(before)), 0);
}

TEST_F(GuestBreakpointTest, KernelAuthorizationIsRetained) {
  siginfo_t info{};
  EXPECT_EQ(Request(PTRACE_GETSIGINFO, 0, &info, getpid()), -ESRCH);
}

}  // namespace
}  // namespace berberis
