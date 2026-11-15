// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_BACKGROUND_H_
#define BERBERIS_RUNTIME_ARM64_AOT_BACKGROUND_H_

#include <string>

namespace berberis::aot {
// AOT compilation is optional work: the JIT keeps running guest code while a
// compiler waits, so compiler children should only use otherwise idle CPU time.
//
// cgroup v2 normalizes CPU weights at every level. Android puts each process in
// its own leaf group (apps/uid_N/pid_M, system/uid_N/pid_M), so a nice value or
// SCHED_IDLE only competes inside the compiler's own leaf: the leaf and each of
// its ancestors still carry full weight against the application groups, and a
// multi-threaded app spreads its single group weight over all of its CPUs.
// Only a cpu.idle group that is a sibling of the top-level application group
// yields to applications.

// Creates `root`/`name`, or reuses it when this UID owns it, and sets cpu.idle.
// Returns its cgroup.procs path, or an empty string when `root` is not cgroup v2,
// the cpu controller is not enabled for its children, or access is denied.
std::string PrepareIdleCgroup(const char* root, const char* name);

// Broker setup, once before any compiler child is forked. Later calls to
// JoinIdleCompilerCgroup() use the returned path; empty means unavailable.
std::string UseIdleCompilerCgroup();

// Async-signal-safe, for a forked child before it drops its UID. Best effort.
bool JoinCgroup(const char* procs);
bool JoinIdleCompilerCgroup();

// In a compiler process: SCHED_IDLE, nice 19 and the idle I/O class. Best effort;
// returns whether the SCHED_IDLE policy was applied.
bool EnterIdleScheduling();
}  // namespace berberis::aot
#endif
