// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/runtime_primitives/fallback_monitor.h"

#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/system_properties.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
class FallbackMonitorTest : public ::testing::Test {
 protected:
  void SetUp() override {
    ASSERT_NE(mkdtemp(directory_), nullptr);
    InitBerberis();
    __system_property_get("berberis.fallback_monitor", old_property_);
    const char* old_dir = getenv("BERBERIS_FALLBACK_MONITOR_DIR");
    if (old_dir) {
      had_dir_ = true;
      old_dir_ = old_dir;
    }
    setenv("BERBERIS_FALLBACK_MONITOR_DIR", directory_, 1);
    ResetRuntime();
  }
  void TearDown() override {
    ResetRuntime();
    __system_property_set("berberis.fallback_monitor", old_property_);
    if (had_dir_)
      setenv("BERBERIS_FALLBACK_MONITOR_DIR", old_dir_.c_str(), 1);
    else
      unsetenv("BERBERIS_FALLBACK_MONITOR_DIR");
    for (size_t i = 0; i < kFallbackMonitorFiles; ++i) unlink(Path(i).c_str());
    unlink((std::string(directory_) + "/target").c_str());
    rmdir(directory_);
  }
  void ResetRuntime() {
    PrepareFallbackMonitorForFork();
    FinishFallbackMonitorFork(true);
  }
  void Enable(const char* value) {
    ASSERT_EQ(__system_property_set("berberis.fallback_monitor", value), 0);
  }
  std::string Path(size_t i) {
    return std::string(directory_) + "/fallback-v2-" + std::to_string(i) + ".bin";
  }
  const FallbackMonitorRecord* Find(const FallbackMonitor* monitor, uint32_t word) {
    for (auto& r : monitor->data()->records) {
      if (r.key.load() == uint64_t{word} + 1) return &r;
    }
    return nullptr;
  }
  std::unique_ptr<FallbackMonitor> Open() {
    return std::unique_ptr<FallbackMonitor>(FallbackMonitor::Open(directory_, "test.app"));
  }
  char directory_[96] = "/data/local/tmp/berberis-fallback-test-XXXXXX";
  char old_property_[PROP_VALUE_MAX] = {};
  bool had_dir_ = false;
  std::string old_dir_;
};

TEST_F(FallbackMonitorTest, DistinguishesExecutionRejectionColdAndInterpreterOnly) {
  auto monitor = Open();
  ASSERT_NE(monitor, nullptr);
  for (int i = 0; i < 100; ++i) monitor->Record(0x1000, 0x0ea12842, false, i == 0, 1);
  monitor->Record(0x2000, 0x0ea12842, true, false, 0);
  monitor->Record(0x1000, 0x0ea12842, false, true, 2);
  monitor->Record(0x1000, 0x0ea12842, false, true, 3);
  const auto* r = Find(monitor.get(), 0x0ea12842);
  ASSERT_NE(r, nullptr);
  EXPECT_EQ(r->interpreted, 102u);
  EXPECT_EQ(r->jit_rejections, 1u);
  EXPECT_EQ(r->cached_entries, 1u);
  EXPECT_EQ(r->cold_entries, 1u);
  EXPECT_EQ(r->interpreter_only, 1u);
  EXPECT_EQ(r->example_pc, 0x1000u);
  EXPECT_EQ(r->rejection_pc, 0x2000u);
}

TEST_F(FallbackMonitorTest, ConcurrentCountersAndAllBitPatterns) {
  auto monitor = Open();
  ASSERT_NE(monitor, nullptr);
  monitor->Record(4, 0, false, true, 1);
  monitor->Record(8, UINT32_MAX, false, true, 1);
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i)
    threads.emplace_back([&] {
      for (int j = 0; j < 10000; ++j) monitor->Record(8, UINT32_MAX, false, false, 0);
    });
  for (auto& thread : threads) thread.join();
  EXPECT_EQ(Find(monitor.get(), 0)->interpreted, 1u);
  EXPECT_EQ(Find(monitor.get(), UINT32_MAX)->interpreted, 80001u);
  EXPECT_EQ(monitor->data()->header.dropped, 0u);
}

TEST_F(FallbackMonitorTest, CapacityAndCollisionDropsAreAccounted) {
  auto monitor = Open();
  ASSERT_NE(monitor, nullptr);
  for (uint32_t i = 0; i < kFallbackMonitorCapacity * 2; ++i) monitor->Record(4, i, false, true, 1);
  uint64_t accounted = monitor->data()->header.dropped;
  EXPECT_GT(accounted, 0u);
  for (auto& r : monitor->data()->records) accounted += r.interpreted;
  EXPECT_EQ(accounted, kFallbackMonitorCapacity * 2);
}

TEST_F(FallbackMonitorTest, FourFilesBoundStorageAndProtectLiveOwners) {
  std::vector<std::unique_ptr<FallbackMonitor>> monitors;
  for (size_t i = 0; i < kFallbackMonitorFiles; ++i) {
    monitors.push_back(Open());
    ASSERT_NE(monitors.back(), nullptr);
    monitors.back()->Record(4, 123, false, true, 1);
  }
  for (size_t i = 0; i < kFallbackMonitorFiles; ++i) {
    struct stat st{};
    ASSERT_EQ(stat(Path(i).c_str(), &st), 0);
    EXPECT_EQ(st.st_size, static_cast<off_t>(sizeof(FallbackMonitorFile)));
    EXPECT_EQ(st.st_mode & 0777, 0600u);
  }
  EXPECT_EQ(Open(), nullptr);
  monitors.front().reset();
  auto replacement = Open();
  ASSERT_NE(replacement, nullptr);
  EXPECT_EQ(Find(replacement.get(), 123), nullptr);
  for (size_t i = 1; i < monitors.size(); ++i)
    EXPECT_EQ(Find(monitors[i].get(), 123)->interpreted, 1u);
}

TEST_F(FallbackMonitorTest, ColdInstructionsCannotExhaustFallbackEvidenceCapacity) {
  auto monitor = Open();
  ASSERT_NE(monitor, nullptr);
  for (uint32_t i = 0; i < 65536; ++i) monitor->Record(4, i, false, false, 0);
  EXPECT_EQ(monitor->data()->header.entries, 0u);
  EXPECT_EQ(monitor->data()->header.skipped, 65536u);
  EXPECT_EQ(monitor->data()->header.dropped, 0u);
  monitor->Record(8, 0x1e674001, true, false, 0);
  monitor->Record(8, 0x1e674001, false, true, 1);
  auto* record = Find(monitor.get(), 0x1e674001);
  ASSERT_NE(record, nullptr);
  EXPECT_EQ(record->jit_rejections, 1u);
  EXPECT_EQ(record->cached_entries, 1u);
  EXPECT_EQ(record->interpreted, 1u);
}

TEST_F(FallbackMonitorTest, RefusesLinksAndPreservesErrno) {
  std::string target = std::string(directory_) + "/target";
  int fd = open(target.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, "keep", 4), 4);
  close(fd);
  for (size_t i = 0; i < kFallbackMonitorFiles; ++i)
    ASSERT_EQ(symlink(target.c_str(), Path(i).c_str()), 0);
  errno = EDOM;
  EXPECT_EQ(Open(), nullptr);
  EXPECT_EQ(errno, EDOM);
  for (size_t i = 0; i < kFallbackMonitorFiles; ++i) {
    unlink(Path(i).c_str());
    ASSERT_EQ(link(target.c_str(), Path(i).c_str()), 0);
  }
  EXPECT_EQ(Open(), nullptr);
  struct stat st{};
  ASSERT_EQ(stat(target.c_str(), &st), 0);
  EXPECT_EQ(st.st_size, 4);
}

TEST_F(FallbackMonitorTest, LiveToggleAndPackageFilterWithoutRestart) {
  uint32_t instruction = 0x91000400;  // add x0, x0, #1
  auto pc = ToGuestAddr(&instruction);
  Enable("0");
  EXPECT_EQ(GetFallbackMonitorObserver(pc, true).record, nullptr);
  Enable("1");
  auto observer = GetFallbackMonitorObserver(pc, true);
  ASSERT_NE(observer.record, nullptr);
  errno = ERANGE;
  RecordJitRejection(pc);
  EXPECT_EQ(errno, ERANGE);
  auto* monitor = static_cast<FallbackMonitor*>(observer.context);
  ASSERT_NE(Find(monitor, instruction), nullptr);
  EXPECT_EQ(Find(monitor, instruction)->jit_rejections, 1u);
  Enable("0");
  RecordJitRejection(pc);
  EXPECT_EQ(GetFallbackMonitorObserver(pc, true).record, nullptr);
  EXPECT_EQ(Find(monitor, instruction)->jit_rejections, 1u);
  Enable("not.this.test.package");
  EXPECT_EQ(GetFallbackMonitorObserver(pc, true).record, nullptr);
  Enable("1");
  EXPECT_EQ(GetFallbackMonitorObserver(pc, true).context, monitor);
}

TEST_F(FallbackMonitorTest, ObservesEveryBatchInstructionWithoutChangingResults) {
  uint32_t words[] = {0x91000400, 0x91000400, 0x91000400};
  ThreadState plain{}, observed{};
  plain.cpu.insn_addr = observed.cpu.insn_addr = ToGuestAddr(words);
  Enable("1");
  auto observer = GetFallbackMonitorObserver(ToGuestAddr(words), false);
  ASSERT_NE(observer.record, nullptr);
  InterpretBatch(
      &plain, 3, TranslationCache::GetInstance(), InterpreterCacheLookupMode::kNonSequentialOnly);
  InterpretBatchObserved(&observed,
                         3,
                         TranslationCache::GetInstance(),
                         InterpreterCacheLookupMode::kNonSequentialOnly,
                         observer);
  EXPECT_EQ(plain.cpu.x[0], 3u);
  EXPECT_EQ(observed.cpu.x[0], plain.cpu.x[0]);
  EXPECT_EQ(observed.cpu.insn_addr, plain.cpu.insn_addr);
  auto* monitor = static_cast<FallbackMonitor*>(observer.context);
  const auto* r = Find(monitor, words[0]);
  ASSERT_NE(r, nullptr);
  EXPECT_EQ(r->interpreted, 3u);
  EXPECT_EQ(r->interpreter_only, 3u);
  EXPECT_EQ(r->jit_rejections, 0u);
}

TEST_F(FallbackMonitorTest, ForkStartsSeparateCollectorAndSharedVmChildBypasses) {
  uint32_t word = 0x91000400;
  Enable("1");
  auto parent = GetFallbackMonitorObserver(ToGuestAddr(&word), false);
  ASSERT_NE(parent.record, nullptr);
  parent.record(parent.context, ToGuestAddr(&word), word, true, parent.tag);
  auto* monitor = static_cast<FallbackMonitor*>(parent.context);
  pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    // A guest fork can return inside an observed interpreter batch. Its copied
    // observer must tolerate the atfork hook having closed the parent mapping.
    parent.record(parent.context, ToGuestAddr(&word), word, false, parent.tag);
    auto child = GetFallbackMonitorObserver(ToGuestAddr(&word), false);
    if (!child.record) _exit(1);
    child.record(child.context, ToGuestAddr(&word), word, true, child.tag);
    auto* child_monitor = static_cast<FallbackMonitor*>(child.context);
    _exit(child_monitor->data()->header.pid == static_cast<uint64_t>(getpid()) ? 0 : 2);
  }
  int status;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  EXPECT_EQ(status, 0);
  EXPECT_EQ(Find(monitor, word)->interpreted, 1u);
  std::vector<char> stack(1 << 20);
  auto child = [](void* arg) -> int {
    return GetFallbackMonitorObserver(ToGuestAddr(arg), false).record ? 3 : 0;
  };
  pid = clone(child, stack.data() + stack.size(), CLONE_VM | SIGCHLD, &word);
  ASSERT_GE(pid, 0);
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  EXPECT_EQ(status, 0);
  EXPECT_EQ(GetFallbackMonitorObserver(ToGuestAddr(&word), false).context, monitor);
  EXPECT_EQ(Find(monitor, word)->interpreted, 1u);
}
}  // namespace
}  // namespace berberis
