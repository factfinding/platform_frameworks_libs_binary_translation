// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_RUNTIME_PRIMITIVES_GUEST_BREAKPOINT_H_
#define BERBERIS_RUNTIME_PRIMITIVES_GUEST_BREAKPOINT_H_

#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdint>

namespace berberis {

// A synchronous guest BRK is transported through a queued host signal. The
// descriptor lives on the stopped thread's host stack until signal delivery
// (or suppression by its tracer) returns. Only this tagged stop exposes guest
// registers; an arbitrary native stop must never expose host registers as ARM64.
inline constexpr int kGuestBreakpointTag = 0x42524b01;
inline constexpr uint64_t kGuestBreakpointMagic = 0x4245524242524b01ULL;
struct GuestBreakpoint {
  uint64_t magic;
  uint64_t cpu;
  uint64_t pc;
  uint32_t tid;
  uint32_t pid;
};

inline bool IsGuestBreakpointSignal(const siginfo_t& info) {
  return info.si_signo == SIGTRAP && info.si_code == SI_QUEUE &&
         info.si_errno == kGuestBreakpointTag;
}

// Berberis raises SIGILL for an undefined guest instruction, and SIGTRAP for
// BRK where the breakpoint above is not used, as a queued signal to the
// current thread with this tag. Like any signal sent by a process, it keeps a
// negative si_code, so it waits for the next pending-signals check instead of
// being treated as a host fault. The guest receives it as the kernel reports
// the fault: with ILL_ILLOPC or TRAP_BRKPT and the instruction as si_addr.
inline constexpr int kGuestFaultTag = 0x42524b02;

inline bool IsGuestFaultSignal(const siginfo_t& info) {
  return (info.si_signo == SIGILL || info.si_signo == SIGTRAP) && info.si_code == SI_QUEUE &&
         info.si_errno == kGuestFaultTag;
}

inline void RaiseGuestFaultSignal(int signal) {
  siginfo_t info{};
  info.si_signo = signal;
  info.si_code = SI_QUEUE;
  info.si_errno = kGuestFaultTag;
  // Raw syscalls: the cached ids are wrong in a CLONE_VM child.
  info.si_pid = static_cast<pid_t>(syscall(__NR_getpid));
  info.si_uid = getuid();
  syscall(__NR_rt_tgsigqueueinfo, info.si_pid, syscall(__NR_gettid), signal, &info);
}

}  // namespace berberis
#endif
