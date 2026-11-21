// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_BACKGROUND_H_
#define BERBERIS_RUNTIME_ARM64_AOT_BACKGROUND_H_

#include <sys/types.h>

#include <cstdint>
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

// Compile budgets and retries. A compiler only runs on idle CPU, so its CPU
// budget bounds the work wasted on an input that cannot finish rather than the
// impact on applications. A fixed budget made every large library (game
// libil2cpp.so, libchrome.so) fail at the same point and start over on each
// retry, so the budget scales with the input and doubles after each failure,
// and retries wait longer after each failure.
inline constexpr uint64_t kMinCompileCpuSeconds = 300;
inline constexpr uint64_t kMaxCompileCpuSeconds = 4 * 3600;

// RLIMIT_CPU for one compile of `source_bytes` of input after `failures` failed
// attempts at the same job, in [kMinCompileCpuSeconds, kMaxCompileCpuSeconds].
uint64_t CompileCpuBudget(uint64_t source_bytes, unsigned failures);
// The same for a version 2 artifact (berberis.aot_function_units), whose
// compile time follows the `executable_bytes` of the range's executable
// segments rather than the size of the input.
uint64_t FunctionUnitCpuBudget(uint64_t executable_bytes, unsigned failures);
// berberis.aot_compile_threads: threads a system worker compiles one version 2
// artifact with, in [1, kMaxCompileThreads], default 4. They inherit the
// worker's idle scheduling; the artifact does not depend on the count.
inline constexpr unsigned kMaxCompileThreads = 8;
unsigned AotCompileThreads();

// Delay before the next attempt after `failures` (>= 1) consecutive failures:
// `first` seconds, times four per further failure, at most `cap` seconds.
uint64_t RetryDelaySeconds(uint64_t first, unsigned failures, uint64_t cap);

// CPU seconds a running compiler child has used, all its threads together;
// 0 when `pid` is gone. Android mounts /proc with hidepid=invisible, so a
// broker outside the readproc group cannot open /proc/PID/stat of a child that
// runs under another UID. Reading the process CPU-time clock has no such check.
uint64_t CompilerCpuSeconds(pid_t pid);

// A worker exits with this status when no root produced a unit
// (AotBuildStats::no_entry_points), e.g. for a Dart AOT snapshot that exports
// only data symbols, or a stub library without exported functions.
inline constexpr int kCompilerNoEntryPointsExit = 3;
inline constexpr char kNoEntryPointsReason[] = "no-entry-points";

// Short reason for a compiler child's wait status: "cpu-budget" for the
// RLIMIT_CPU signal, kNoEntryPointsReason, otherwise "exit N" or "signal N".
std::string DescribeCompilerStatus(int status);

// A failed system job waits 1 h, then 4 h, 16 h, ... up to a week, and each
// retry gets twice the CPU budget.
inline constexpr uint64_t kSystemRetrySeconds = 3600;
inline constexpr uint64_t kSystemRetryCapSeconds = 7 * 24 * 3600;
inline constexpr unsigned kMaxRecordedFailures = 64;

// Contents of a system <key>.fail file:
// "<source id>\n<failures>\n<unix time>\n<reason>\n".
struct CompileFailureRecord {
  std::string source_id;
  unsigned failures = 0;
  uint64_t time = 0;
  std::string reason;
};
std::string FormatCompileFailure(const CompileFailureRecord& record);
// Rejects malformed records and failure counts outside [1, kMaxRecordedFailures].
bool ParseCompileFailure(const std::string& text, CompileFailureRecord* record);

// Whether a system job may run at `now` despite `record`. `has_entry` marks a
// job queued by a consumer lookup, which carries a guest entry address. When a
// job without one found no entry points, only such a job can do better: it
// runs at once, while jobs without an entry never repeat the attempt. Any other
// failure delays every job for the key by RetryDelaySeconds.
bool CompileRetryAllowed(const CompileFailureRecord& record, bool has_entry, uint64_t now);

// The reason recorded for a failed job. A no-entry-points result is only
// definitive for a job without an entry; with one, it is an ordinary failure.
std::string CompileFailureReason(int status, bool has_entry);
}  // namespace berberis::aot
#endif
