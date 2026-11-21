// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "background.h"

#include <fcntl.h>
#include <grp.h>
#include <sched.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include "gtest/gtest.h"

namespace berberis::aot {
namespace {
std::string ReadFile(const std::string& path) {
  std::string text;
  const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return text;
  char bytes[256];
  for (ssize_t n; (n = read(fd, bytes, sizeof(bytes))) > 0;) text.append(bytes, n);
  close(fd);
  return text;
}
}  // namespace

TEST(AotBackgroundTest, RejectsRootsWithoutCgroupV2) {
  EXPECT_TRUE(PrepareIdleCgroup("/proc", "berberis_aot_test").empty());
  EXPECT_TRUE(PrepareIdleCgroup("/nonexistent-berberis-aot", "group").empty());
  EXPECT_FALSE(JoinCgroup(""));
  EXPECT_FALSE(JoinCgroup(nullptr));
}

TEST(AotBackgroundTest, CompilerSchedulingIsIdle) {
  const pid_t child = fork();
  if (!child) {
    const bool ok = EnterIdleScheduling() && sched_getscheduler(0) == SCHED_IDLE &&
                    getpriority(PRIO_PROCESS, 0) == 19 &&
                    syscall(SYS_ioprio_get, 1 /* IOPRIO_WHO_PROCESS */, 0) == (3 << 13);
    _exit(ok ? 0 : 1);
  }
  ASSERT_GT(child, 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0) << status;
}

// The idle group must sit directly below the cgroup (namespace) root so that it
// is a sibling of Android's top-level apps/system groups.
TEST(AotBackgroundTest, ChildJoinsTopLevelIdleGroup) {
  const std::string name = "berberis_aot_test_" + std::to_string(getpid());
  const std::string procs = PrepareIdleCgroup("/sys/fs/cgroup", name.c_str());
  if (procs.empty()) GTEST_SKIP() << "no delegated cgroup v2 cpu controller: " << strerror(errno);
  const std::string group = "/sys/fs/cgroup/" + name;
  EXPECT_EQ(procs, group + "/cgroup.procs");
  EXPECT_EQ(ReadFile(group + "/cpu.idle"), "1\n");
  EXPECT_EQ(PrepareIdleCgroup("/sys/fs/cgroup", name.c_str()), procs) << "reuse by its owner";

  int ready[2];
  ASSERT_EQ(pipe2(ready, O_CLOEXEC), 0);
  const pid_t child = fork();
  if (!child) {
    const char joined = JoinCgroup(procs.c_str()) ? 1 : 0;
    if (write(ready[1], &joined, 1) != 1) _exit(1);
    pause();
    _exit(0);
  }
  close(ready[1]);
  char joined = 0;
  const bool reported = child > 0 && read(ready[0], &joined, 1) == 1;
  close(ready[0]);
  const std::string membership =
      child > 0 ? ReadFile("/proc/" + std::to_string(child) + "/cgroup") : std::string();
  if (child > 0) {
    kill(child, SIGKILL);
    waitpid(child, nullptr, 0);
  }
  // An exited task leaves its cgroup asynchronously.
  for (int i = 0; i < 100 && rmdir(group.c_str()) && errno == EBUSY; ++i) usleep(10000);
  EXPECT_TRUE(reported);
  EXPECT_EQ(joined, 1);
  EXPECT_TRUE(membership.ends_with("/" + name + "\n")) << membership;
  EXPECT_NE(access(group.c_str(), F_OK), 0) << "test group was not removed";
}

TEST(AotBackgroundTest, CompileBudgetScalesWithInputAndFailures) {
  constexpr uint64_t kMiB = 1024 * 1024;
  EXPECT_EQ(CompileCpuBudget(0, 0), kMinCompileCpuSeconds);
  EXPECT_EQ(CompileCpuBudget(4 * kMiB, 0), kMinCompileCpuSeconds);
  // A large game library gets more than the old fixed 300 s.
  const uint64_t large = CompileCpuBudget(177 * kMiB, 0);
  EXPECT_GT(large, kMinCompileCpuSeconds);
  EXPECT_LT(CompileCpuBudget(100 * kMiB, 0), large);
  EXPECT_EQ(CompileCpuBudget(177 * kMiB, 1), 2 * large);
  EXPECT_EQ(CompileCpuBudget(177 * kMiB, 2), 4 * large);
  EXPECT_EQ(CompileCpuBudget(177 * kMiB, 100), kMaxCompileCpuSeconds);
  EXPECT_EQ(CompileCpuBudget(UINT64_MAX / 2, 0), kMaxCompileCpuSeconds);
}

TEST(AotBackgroundTest, FunctionUnitBudgetFollowsExecutableBytes) {
  constexpr uint64_t kMiB = 1024 * 1024;
  EXPECT_EQ(FunctionUnitCpuBudget(0, 0), kMinCompileCpuSeconds);
  // A library just below the complete-compile limit of 32 MiB of code gets
  // more than version 1 does for the same input, and doubles on failure.
  const uint64_t complete = FunctionUnitCpuBudget(31 * kMiB, 0);
  EXPECT_GT(complete, CompileCpuBudget(31 * kMiB, 0));
  EXPECT_EQ(FunctionUnitCpuBudget(31 * kMiB, 1), 2 * complete);
  EXPECT_EQ(FunctionUnitCpuBudget(31 * kMiB, 100), kMaxCompileCpuSeconds);
  EXPECT_EQ(FunctionUnitCpuBudget(UINT64_MAX / 2, 0), kMaxCompileCpuSeconds);
}

TEST(AotBackgroundTest, CompileThreadsDefaultAndClamp) {
  constexpr const char* kKey = "BERBERIS_AOT_COMPILE_THREADS";
  struct RestoreEnv {
    bool present = getenv(kKey) != nullptr;
    std::string value = present ? getenv(kKey) : "";
    ~RestoreEnv() {
      if (present)
        setenv(kKey, value.c_str(), 1);
      else
        unsetenv(kKey);
    }
  } restore;
  // An empty value hides a device property and selects the default.
  for (const char* invalid : {"", "0", "x", "2x", "-1"}) {
    ASSERT_EQ(setenv(kKey, invalid, 1), 0);
    EXPECT_EQ(AotCompileThreads(), 4u) << invalid;
  }
  ASSERT_EQ(setenv(kKey, "1", 1), 0);
  EXPECT_EQ(AotCompileThreads(), 1u);
  ASSERT_EQ(setenv(kKey, "3", 1), 0);
  EXPECT_EQ(AotCompileThreads(), 3u);
  ASSERT_EQ(setenv(kKey, "100", 1), 0);
  EXPECT_EQ(AotCompileThreads(), kMaxCompileThreads);
}

TEST(AotBackgroundTest, RetryDelayGrowsToCap) {
  EXPECT_EQ(RetryDelaySeconds(30, 1, 86400), 30u);
  EXPECT_EQ(RetryDelaySeconds(30, 2, 86400), 120u);
  EXPECT_EQ(RetryDelaySeconds(30, 3, 86400), 480u);
  EXPECT_EQ(RetryDelaySeconds(30, 64, 86400), 86400u);
  EXPECT_EQ(RetryDelaySeconds(3600, 1, 7 * 86400), 3600u);
  EXPECT_EQ(RetryDelaySeconds(3600, 4, 7 * 86400), 64 * 3600u);
  EXPECT_EQ(RetryDelaySeconds(3600, 5, 7 * 86400), 7 * 86400u);
  EXPECT_EQ(RetryDelaySeconds(100, 1, 50), 50u);
}

// The worker's RLIMIT_CPU soft limit raises SIGXCPU before the SIGKILL backstop,
// which the broker reports as an exhausted budget.
TEST(AotBackgroundTest, CpuBudgetExhaustionIsReported) {
  const pid_t child = fork();
  if (!child) {
    rlimit cpu{1, 6};
    if (setrlimit(RLIMIT_CPU, &cpu)) _exit(1);
    for (volatile uint64_t i = 0;; ++i) {
    }
  }
  ASSERT_GT(child, 0);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_EQ(DescribeCompilerStatus(status), "cpu-budget");

  const pid_t exited = fork();
  if (!exited) _exit(5);
  ASSERT_EQ(waitpid(exited, &status, 0), exited);
  EXPECT_EQ(DescribeCompilerStatus(status), "exit 5");

  const pid_t killed = fork();
  if (!killed) {
    pause();
    _exit(0);
  }
  kill(killed, SIGKILL);
  ASSERT_EQ(waitpid(killed, &status, 0), killed);
  EXPECT_EQ(DescribeCompilerStatus(status), "signal 9");

  const pid_t empty = fork();
  if (!empty) _exit(kCompilerNoEntryPointsExit);
  ASSERT_EQ(waitpid(empty, &status, 0), empty);
  EXPECT_EQ(DescribeCompilerStatus(status), kNoEntryPointsReason);
  EXPECT_EQ(CompileFailureReason(status, false), kNoEntryPointsReason);
  EXPECT_EQ(CompileFailureReason(status, true), "entry no-entry-points");
}

// The broker (UID system) reports the CPU time of a compiler that runs as
// nobody. Android mounts /proc with hidepid=invisible, so outside the readproc
// group /proc/PID/stat of another UID does not exist, and the status reported
// 0 seconds for every running compiler.
TEST(AotBackgroundTest, CompilerCpuSecondsOfAnotherUid) {
  if (getuid() != 0) GTEST_SKIP() << "switching UIDs needs root";
  EXPECT_EQ(CompilerCpuSeconds(0), 0u);
  EXPECT_EQ(CompilerCpuSeconds(-1), 0u);
  // Exit status of the broker child: 0 = the compiler's CPU time was read while
  // its /proc entry was hidden, 3 = read, but /proc was not hidden here,
  // 1 = never read, 2 = setup failed.
  const pid_t broker = fork();
  if (!broker) {
    const pid_t parent = getpid();
    const pid_t compiler = fork();
    if (!compiler) {
      // Dies with the broker child; spins at most 30 s on its own.
      if (setgroups(0, nullptr) || setresgid(65534, 65534, 65534) ||
          setresuid(65534, 65534, 65534) || prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != parent)
        _exit(1);
      const time_t start = time(nullptr);
      for (volatile uint64_t i = 0; time(nullptr) - start < 30; ++i) {
      }
      _exit(0);
    }
    if (compiler < 0 || setgroups(0, nullptr) || setresgid(1000, 1000, 1000) ||
        setresuid(1000, 1000, 1000))
      _exit(2);
    const std::string stat = "/proc/" + std::to_string(compiler) + "/stat";
    for (int i = 0; i < 200; ++i) {
      if (CompilerCpuSeconds(compiler) >= 1) _exit(access(stat.c_str(), R_OK) ? 0 : 3);
      usleep(100000);
    }
    _exit(1);
  }
  ASSERT_GT(broker, 0);
  int status = 0;
  ASSERT_EQ(waitpid(broker, &status, 0), broker);
  ASSERT_TRUE(WIFEXITED(status)) << status;
  if (WEXITSTATUS(status) == 3) std::printf("note: /proc is not hidepid here\n");
  EXPECT_TRUE(WEXITSTATUS(status) == 0 || WEXITSTATUS(status) == 3) << WEXITSTATUS(status);
  EXPECT_EQ(CompilerCpuSeconds(broker), 0u) << "a reaped child";
}

TEST(AotBackgroundTest, FailureRecordRoundTripsAndRejectsMalformedText) {
  const CompileFailureRecord record{std::string(64, 'a'), 3, 1794739306, "cpu-budget"};
  const std::string text = FormatCompileFailure(record);
  EXPECT_EQ(text, std::string(64, 'a') + "\n3\n1794739306\ncpu-budget\n");
  CompileFailureRecord parsed;
  ASSERT_TRUE(ParseCompileFailure(text, &parsed));
  EXPECT_EQ(parsed.source_id, record.source_id);
  EXPECT_EQ(parsed.failures, 3u);
  EXPECT_EQ(parsed.time, 1794739306u);
  EXPECT_EQ(parsed.reason, "cpu-budget");
  for (const char* bad : {"",
                          "id\n3\n100\n",
                          "id\n0\n100\nexit 1\n",
                          "id\n65\n100\nexit 1\n",
                          "id\nx\n100\nexit 1\n",
                          "id\n3\n\nexit 1\n",
                          "\n3\n100\nexit 1\n",
                          "id\n3\n100\nexit 1\nextra\n"})
    EXPECT_FALSE(ParseCompileFailure(bad, &parsed)) << bad;
}

TEST(AotBackgroundTest, RetryPolicyHonorsDelayAndEntryPoints) {
  const uint64_t now = 2000000000;
  CompileFailureRecord failed{"id", 1, now - 3599, "exit 1"};
  EXPECT_FALSE(CompileRetryAllowed(failed, false, now));
  EXPECT_FALSE(CompileRetryAllowed(failed, true, now)) << "an entry does not bypass a failure";
  failed.time = now - 3600;
  EXPECT_TRUE(CompileRetryAllowed(failed, false, now));
  failed.failures = 2;  // 4 h
  EXPECT_FALSE(CompileRetryAllowed(failed, false, now));
  EXPECT_TRUE(CompileRetryAllowed(failed, false, now + 3 * 3600));
  failed.time = now + 60;  // A small clock step back keeps the delay.
  EXPECT_FALSE(CompileRetryAllowed(failed, false, now));
  failed.time = now + kSystemRetryCapSeconds + 1;  // Beyond any delay: stale.
  EXPECT_TRUE(CompileRetryAllowed(failed, false, now));

  const CompileFailureRecord empty{"id", 1, now, kNoEntryPointsReason};
  EXPECT_FALSE(CompileRetryAllowed(empty, false, now + 365 * 86400ull)) << "never without entry";
  EXPECT_TRUE(CompileRetryAllowed(empty, true, now)) << "a lookup's entry runs at once";
}
}  // namespace berberis::aot
