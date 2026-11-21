// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "background.h"

#include <fcntl.h>
#include <linux/magic.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/vfs.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <csignal>
#include <cstdint>
#include <cstring>

#include "berberis/base/config_globals.h"
#include "berberis/base/logging.h"
#include "berberis/base/scoped_errno.h"

namespace berberis::aot {
namespace {
constexpr const char* kCgroupRoot = "/sys/fs/cgroup";
constexpr const char* kCompilerGroup = "berberis_aot";
// <linux/ioprio.h>
constexpr int kIoprioWhoProcess = 1;
constexpr int kIoprioIdle = 3 << 13;
constexpr uint64_t kCompileCpuSecondsPerMiB = 6;
constexpr uint64_t kFunctionUnitCpuSecondsPerMiB = 20;
uint64_t ScaledBudget(uint64_t budget, unsigned failures) {
  for (unsigned i = 0; i < failures && budget < kMaxCompileCpuSeconds; ++i) budget *= 2;
  return std::min(budget, kMaxCompileCpuSeconds);
}
// Set by the broker before its first fork; forked children only read it.
std::string g_compiler_procs;

bool WriteText(const std::string& path, const char* text) {
  const int fd = open(path.c_str(), O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return false;
  const size_t size = strlen(text);
  const bool ok = write(fd, text, size) == ssize_t(size);
  ScopedErrno preserve;
  close(fd);
  return ok;
}
}  // namespace

std::string PrepareIdleCgroup(const char* root, const char* name) {
  struct statfs filesystem{};
  if (statfs(root, &filesystem) || uint64_t(filesystem.f_type) != CGROUP2_SUPER_MAGIC) return {};
  const std::string group = std::string(root) + "/" + name;
  if (mkdir(group.c_str(), 0755) && errno != EEXIST) return {};
  struct stat st{};
  if (lstat(group.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != geteuid()) {
    errno = EPERM;
    return {};
  }
  // cpu.idle only exists when the parent enables the cpu controller.
  if (!WriteText(group + "/cpu.idle", "1")) return {};
  return group + "/cgroup.procs";
}

std::string UseIdleCompilerCgroup() {
  g_compiler_procs = PrepareIdleCgroup(kCgroupRoot, kCompilerGroup);
  if (g_compiler_procs.empty())
    ALOGW("berberis-aot: no idle compiler cgroup (errno %d); compilers keep the broker's group",
          errno);
  else
    ALOGI("berberis-aot: compilers use idle cgroup %s", g_compiler_procs.c_str());
  return g_compiler_procs;
}

bool JoinCgroup(const char* procs) {
  if (!procs || !*procs) return false;
  const int fd = open(procs, O_WRONLY | O_CLOEXEC | O_NOFOLLOW);
  if (fd < 0) return false;
  // PID 0 moves the writer.
  const bool ok = write(fd, "0", 1) == 1;
  close(fd);
  return ok;
}

bool JoinIdleCompilerCgroup() {
  return JoinCgroup(g_compiler_procs.c_str());
}

bool EnterIdleScheduling() {
  // nice does not apply to SCHED_IDLE; it is the fallback if the policy fails.
  setpriority(PRIO_PROCESS, 0, 19);
  syscall(SYS_ioprio_set, kIoprioWhoProcess, 0, kIoprioIdle);
  sched_param param{};
  return !sched_setscheduler(0, SCHED_IDLE, &param);
}

uint64_t CompileCpuBudget(uint64_t source_bytes, unsigned failures) {
  constexpr uint64_t kMiB = 1024 * 1024;
  // Measured on the 3A6000 with the 2026-11-15 production profile, next to two
  // other compilers: a 176.7 MiB libil2cpp.so took 601 CPU seconds (3.4 s per
  // MiB, 518 MiB peak RSS). The factor leaves headroom for denser code and SMT
  // contention; a job that still runs out retries with twice the budget.
  return ScaledBudget(
      std::max(kMinCompileCpuSeconds, (source_bytes / kMiB + 1) * kCompileCpuSecondsPerMiB),
      failures);
}

uint64_t FunctionUnitCpuBudget(uint64_t executable_bytes, unsigned failures) {
  constexpr uint64_t kMiB = 1024 * 1024;
  // Complete version 2 compiles of four app libraries with 18.7 to 25.7 MiB of
  // code took 3.0 to 9.4 CPU seconds per MiB of it (6.2 to 12.8 per MiB of
  // the function bytes compiled); 20 leaves twice the worst.
  return ScaledBudget(std::max(kMinCompileCpuSeconds,
                               (executable_bytes / kMiB + 1) * kFunctionUnitCpuSecondsPerMiB),
                      failures);
}

unsigned AotCompileThreads() {
  constexpr unsigned kDefault = 4;
  ConfigStr config("BERBERIS_AOT_COMPILE_THREADS", "berberis.aot_compile_threads");
  const char* value = config.get();
  if (!value || !*value) return kDefault;
  unsigned threads = 0;
  auto [end, error] = std::from_chars(value, value + strlen(value), threads);
  if (error != std::errc() || *end || !threads) return kDefault;
  return std::min(threads, kMaxCompileThreads);
}

uint64_t CompilerCpuSeconds(pid_t pid) {
  clockid_t clock;
  timespec cpu{};
  if (pid <= 0 || clock_getcpuclockid(pid, &clock) || clock_gettime(clock, &cpu)) return 0;
  return cpu.tv_sec;
}

uint64_t RetryDelaySeconds(uint64_t first, unsigned failures, uint64_t cap) {
  uint64_t delay = std::min(first, cap);
  for (unsigned i = 1; i < failures && delay < cap; ++i) delay = std::min(delay * 4, cap);
  return delay;
}

std::string DescribeCompilerStatus(int status) {
  if (WIFEXITED(status) && WEXITSTATUS(status) == kCompilerNoEntryPointsExit)
    return kNoEntryPointsReason;
  if (WIFEXITED(status)) return "exit " + std::to_string(WEXITSTATUS(status));
  if (WIFSIGNALED(status) && WTERMSIG(status) == SIGXCPU) return "cpu-budget";
  if (WIFSIGNALED(status)) return "signal " + std::to_string(WTERMSIG(status));
  return "status " + std::to_string(status);
}

std::string FormatCompileFailure(const CompileFailureRecord& record) {
  return record.source_id + "\n" + std::to_string(record.failures) + "\n" +
         std::to_string(record.time) + "\n" + record.reason + "\n";
}

bool ParseCompileFailure(const std::string& text, CompileFailureRecord* record) {
  std::string_view rest(text);
  std::string_view lines[4];
  for (auto& line : lines) {
    const size_t end = rest.find('\n');
    if (end == std::string_view::npos) return false;
    line = rest.substr(0, end);
    rest.remove_prefix(end + 1);
  }
  auto number = [](std::string_view s, uint64_t* value) {
    auto [end, error] = std::from_chars(s.data(), s.data() + s.size(), *value);
    return !s.empty() && error == std::errc() && end == s.data() + s.size();
  };
  uint64_t failures, time;
  if (!rest.empty() || lines[0].empty() || !number(lines[1], &failures) ||
      !number(lines[2], &time) || !failures || failures > kMaxRecordedFailures)
    return false;
  record->source_id = lines[0];
  record->failures = failures;
  record->time = time;
  record->reason = lines[3];
  return true;
}

bool CompileRetryAllowed(const CompileFailureRecord& record, bool has_entry, uint64_t now) {
  if (record.reason == kNoEntryPointsReason) return has_entry;
  const uint64_t delay =
      RetryDelaySeconds(kSystemRetrySeconds, record.failures, kSystemRetryCapSeconds);
  // A record from beyond the longest delay in the future predates a clock step.
  if (record.time > now) return record.time - now > kSystemRetryCapSeconds;
  return now - record.time >= delay;
}

std::string CompileFailureReason(int status, bool has_entry) {
  std::string reason = DescribeCompilerStatus(status);
  return has_entry && reason == kNoEntryPointsReason ? "entry " + reason : reason;
}
}  // namespace berberis::aot
