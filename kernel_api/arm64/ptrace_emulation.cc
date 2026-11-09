// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include "ptrace_emulation.h"

#include <elf.h>
#include <signal.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstring>

#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime_primitives/guest_breakpoint.h"

namespace berberis {
namespace {

struct Arm64Regs {
  uint64_t x[31];
  uint64_t sp;
  uint64_t pc;
  uint64_t pstate;
};
static_assert(sizeof(Arm64Regs) == 272);

// PEEK/POKE retain the kernel's tracer authorization and stopped-task checks.
// Do not use /proc/pid/mem (whose permissions differ) to implement ptrace.
bool ReadRemote(pid_t pid, uint64_t address, void* dest, size_t size) {
  auto* bytes = static_cast<char*>(dest);
  while (size) {
    uint64_t aligned = address & ~uint64_t{7};
    uint64_t word;
    if (syscall(__NR_ptrace, PTRACE_PEEKDATA, pid, aligned, &word) < 0) return false;
    size_t offset = address - aligned;
    size_t count = std::min(size, 8 - offset);
    memcpy(bytes, reinterpret_cast<char*>(&word) + offset, count);
    address += count;
    bytes += count;
    size -= count;
  }
  return true;
}

bool WriteRemote(pid_t pid, uint64_t address, const void* src, size_t size) {
  auto* bytes = static_cast<const char*>(src);
  while (size) {
    uint64_t aligned = address & ~uint64_t{7};
    uint64_t word;
    size_t offset = address - aligned;
    size_t count = std::min(size, 8 - offset);
    if (count != 8 && !ReadRemote(pid, aligned, &word, 8)) return false;
    memcpy(reinterpret_cast<char*>(&word) + offset, bytes, count);
    if (syscall(__NR_ptrace, PTRACE_POKEDATA, pid, aligned, word) < 0) return false;
    address += count;
    bytes += count;
    size -= count;
  }
  return true;
}

// User-supplied iovecs and buffers must produce EFAULT, not crash the translator.
bool CopyUser(void* local, void* user, size_t size, bool write) {
  iovec local_iov{local, size};
  iovec user_iov{user, size};
  long result = syscall(write ? __NR_process_vm_writev : __NR_process_vm_readv,
                        getpid(),
                        &local_iov,
                        1,
                        &user_iov,
                        1,
                        0);
  if (result == static_cast<long>(size)) return true;
  errno = EFAULT;
  return false;
}

bool ReadStop(pid_t pid, const siginfo_t& info, GuestBreakpoint* stop, CPUState* cpu) {
  if (!IsGuestBreakpointSignal(info)) {
    errno = EIO;
    return false;
  }
  if (!ReadRemote(pid, reinterpret_cast<uint64_t>(info.si_value.sival_ptr), stop, sizeof(*stop)))
    return false;
  if (stop->magic != kGuestBreakpointMagic || stop->tid != static_cast<uint32_t>(pid) ||
      stop->pid != static_cast<uint32_t>(info.si_pid) || !stop->cpu || (stop->cpu & 15)) {
    errno = EIO;
    return false;
  }
  return ReadRemote(pid, stop->cpu, cpu, sizeof(*cpu));
}

Arm64Regs GetRegs(const CPUState& cpu) {
  Arm64Regs regs{};
  memcpy(regs.x, cpu.x, sizeof(regs.x));
  regs.sp = cpu.sp;
  regs.pc = cpu.insn_addr;
  regs.pstate = ((cpu.flags & CPUState::kFlagNegative) ? 1ULL << 31 : 0) |
                ((cpu.flags & CPUState::kFlagZero) ? 1ULL << 30 : 0) |
                ((cpu.flags & CPUState::kFlagCarry) ? 1ULL << 29 : 0) |
                ((cpu.flags & CPUState::kFlagOverflow) ? 1ULL << 28 : 0);
  return regs;
}

}  // namespace

long PtraceForGuestLoongArch64(long request, long pid, long addr, long data) {
  if (request != PTRACE_GETSIGINFO && request != PTRACE_GETREGSET && request != PTRACE_SETREGSET) {
    return syscall(__NR_ptrace, request, pid, addr, data);
  }
  siginfo_t info{};
  if (syscall(__NR_ptrace, PTRACE_GETSIGINFO, pid, 0, &info) < 0) return -1;
  if (request == PTRACE_GETSIGINFO && !IsGuestBreakpointSignal(info)) {
    return syscall(__NR_ptrace, request, pid, addr, data);
  }
  GuestBreakpoint stop{};
  CPUState cpu{};
  if (!ReadStop(pid, info, &stop, &cpu)) return -1;
  if (request == PTRACE_GETSIGINFO) {
    info = {};
    info.si_signo = SIGTRAP;
    info.si_code = TRAP_BRKPT;
    info.si_addr = reinterpret_cast<void*>(stop.pc);
    return CopyUser(&info, reinterpret_cast<void*>(data), sizeof(info), true) ? 0 : -1;
  }
  // A host regset is not an ARM64 regset. Other note types and stops need their
  // own conversion; in particular never let SETREGSET corrupt native host PC/SP.
  if (addr != NT_PRSTATUS) {
    errno = EINVAL;
    return -1;
  }
  iovec iov{};
  if (!CopyUser(&iov, reinterpret_cast<void*>(data), sizeof(iov), false)) return -1;
  if (iov.iov_len % sizeof(uint64_t)) {
    errno = EINVAL;
    return -1;
  }
  iov.iov_len = std::min(iov.iov_len, sizeof(Arm64Regs));
  Arm64Regs regs = GetRegs(cpu);
  if (request == PTRACE_GETREGSET) {
    if (!CopyUser(&regs, iov.iov_base, iov.iov_len, true)) return -1;
  } else {
    if (!CopyUser(&regs, iov.iov_base, iov.iov_len, false)) return -1;
    if ((regs.pstate & ~0xf0000000ULL) || (regs.pc & 3)) {
      errno = EINVAL;
      return -1;
    }
    memcpy(cpu.x, regs.x, sizeof(regs.x));
    cpu.sp = regs.sp;
    cpu.insn_addr = regs.pc;
    cpu.flags = ((regs.pstate & (1ULL << 31)) ? CPUState::kFlagNegative : 0) |
                ((regs.pstate & (1ULL << 30)) ? CPUState::kFlagZero : 0) |
                ((regs.pstate & (1ULL << 29)) ? CPUState::kFlagCarry : 0) |
                ((regs.pstate & (1ULL << 28)) ? CPUState::kFlagOverflow : 0);
    if (!WriteRemote(pid, stop.cpu, &cpu, sizeof(cpu))) return -1;
  }
  return CopyUser(&iov, reinterpret_cast<void*>(data), sizeof(iov), true) ? 0 : -1;
}

}  // namespace berberis
