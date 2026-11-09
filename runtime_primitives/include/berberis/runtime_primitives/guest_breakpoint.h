// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_RUNTIME_PRIMITIVES_GUEST_BREAKPOINT_H_
#define BERBERIS_RUNTIME_PRIMITIVES_GUEST_BREAKPOINT_H_

#include <signal.h>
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

}  // namespace berberis
#endif
