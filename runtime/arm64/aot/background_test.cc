// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "background.h"

#include <fcntl.h>
#include <sched.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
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
}  // namespace berberis::aot
