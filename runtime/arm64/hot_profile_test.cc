// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <elf.h>
#include <fcntl.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#include <cstddef>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <thread>
#include <vector>

#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/execute_guest.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
class HotProfileTest : public ::testing::Test {
 protected:
  void SetUp() override { ASSERT_NE(mkdtemp(directory_), nullptr); }
  void TearDown() override {
    // Tests create only these known files; never remove another application's data.
    unlink(Journal().c_str());
    unlink((std::string(directory_) + "/source").c_str());
    rmdir(directory_);
  }
  std::string Journal(pid_t pid = getpid()) {
    return std::string(directory_) + "/hot-v1-" + std::to_string(pid) + ".tsv";
  }
  std::string Read(const std::string& path) {
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in), {}};
  }
  char directory_[80] = "/data/local/tmp/berberis-hot-test-XXXXXX";
};

// Opt-in reproducible source discovery workload. It runs both implementations
// against the same 12k-map process, alternating their order between rounds.
TEST_F(HotProfileTest, SourceDiscoveryBenchmark) {
  if (!getenv("BERBERIS_SOURCE_BENCH")) GTEST_SKIP() << "Opt-in source discovery benchmark";
  InitHostEntries();
  const size_t page = getpagesize(), count = 12000, entries = 512;
  const size_t bytes = (count + 2) * page;
  void* arena = mmap(nullptr, bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(arena, MAP_FAILED);
  for (size_t i = 0; i < count; i += 2)
    ASSERT_EQ(mprotect(static_cast<char*>(arena) + i * page, page, PROT_READ), 0);
  std::string path = std::string(directory_) + "/source";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, page), 0);
  std::vector<uint32_t> words(page / 4, 0xd65f03c0);  // Valid ARM64 RET entries.
  ASSERT_EQ(pwrite(fd, words.data(), page, 0), static_cast<ssize_t>(page));
  auto address = static_cast<char*>(arena) + (count + 1) * page;
  ASSERT_EQ(mmap(address, page, PROT_READ | PROT_EXEC, MAP_PRIVATE | MAP_FIXED, fd, 0), address);
  close(fd);
  GuestAddr pc = ToGuestAddr(address);
  GuestMapShadow::GetInstance()->SetExecutable(pc, page);
  auto nanos = [](clockid_t clock) {
    timespec t{};
    clock_gettime(clock, &t);
    return uint64_t(t.tv_sec) * 1000000000 + t.tv_nsec;
  };
  for (int round = 0; round < 3; ++round) {
    for (int order = 0; order < 2; ++order) {
      bool indexed = ((round + order) % 2) != 0;
      auto before = GetCodeSourceStats();
      auto wall = nanos(CLOCK_MONOTONIC), cpu = nanos(CLOCK_THREAD_CPUTIME_ID);
      for (size_t i = 0; i < entries; ++i) {
        HotProfileRecord record;
        bool ok = indexed ? CaptureCodeSourceRecord(pc + i * 4, 4, &record)
                          : CaptureHotProfileRecord(pc + i * 4, 4, &record);
        ASSERT_TRUE(ok);
        ASSERT_EQ(record.file_offset, i * 4);
        ASSERT_EQ(record.path, path);
        ASSERT_EQ(record.bytes, (std::vector<uint8_t>{0xc0, 0x03, 0x5f, 0xd6}));
      }
      cpu = nanos(CLOCK_THREAD_CPUTIME_ID) - cpu;
      wall = nanos(CLOCK_MONOTONIC) - wall;
      auto after = GetCodeSourceStats();
      printf(
          "SOURCE_DISCOVERY {\"round\":%d,\"mode\":\"%s\",\"filler_maps\":%zu,"
          "\"entries\":%zu,\"cpu_ns\":%llu,\"wall_ns\":%llu,\"queries\":%llu,"
          "\"fallback_scans\":%llu}\n",
          round,
          indexed ? "indexed" : "scan",
          count,
          entries,
          (unsigned long long)cpu,
          (unsigned long long)wall,
          (unsigned long long)(after.queries - before.queries),
          (unsigned long long)(after.scans - before.scans));
    }
  }
  GuestMapShadow::GetInstance()->ClearExecutable(pc, page);
  ASSERT_EQ(munmap(arena, bytes), 0);
}

TEST_F(HotProfileTest, UnsupportedMappingIoctlFallsBackWithoutChangingParent) {
  std::string path = std::string(directory_) + "/source";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, getpagesize()), 0);
  void* source = mmap(nullptr, getpagesize(), PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 0);
  close(fd);
  ASSERT_NE(source, MAP_FAILED);
  // Deny ioctl only in the isolated child. No host/Android security mode changes.
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    alarm(10);
    sock_filter filter[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, __NR_ioctl, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOTTY),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    sock_fprog program{static_cast<unsigned short>(sizeof(filter) / sizeof(filter[0])), filter};
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) ||
        prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &program))
      _exit(2);
    auto before = GetCodeSourceStats();
    HotProfileRecord record;
    bool ok = CaptureCodeSourceRecord(ToGuestAddr(source), 4, &record);
    auto after = GetCodeSourceStats();
    if (!ok || record.path != path || after.scans != before.scans + 1) _exit(3);
    if (mprotect(source, getpagesize(), PROT_READ | PROT_WRITE)) _exit(4);
    if (CaptureCodeSourceRecord(ToGuestAddr(source), 4, &record)) _exit(5);
    _exit(0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  HotProfileRecord record;
  EXPECT_TRUE(CaptureCodeSourceRecord(ToGuestAddr(source), 4, &record));
  munmap(source, getpagesize());
}

TEST_F(HotProfileTest, CapturesFileOffsetAndRejectsWritableAnonymousOrCrossMapCode) {
  const size_t page = sysconf(_SC_PAGESIZE);
  std::string path = std::string(directory_) + "/source";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, page * 2), 0);
  const uint32_t opcode = 0xd2800020;
  ASSERT_EQ(pwrite(fd, &opcode, sizeof(opcode), page + 8), static_cast<ssize_t>(sizeof(opcode)));
  void* address = mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE, fd, page);
  close(fd);
  ASSERT_NE(address, MAP_FAILED);
  HotProfileRecord record;
  EXPECT_FALSE(CaptureHotProfileRecord(ToGuestAddr(address) + 8, 4, &record));
  ASSERT_EQ(mprotect(address, page, PROT_READ | PROT_EXEC), 0);
  errno = ERANGE;
  ASSERT_TRUE(CaptureHotProfileRecord(ToGuestAddr(address) + 8, 4, &record));
  EXPECT_EQ(errno, ERANGE);
  EXPECT_EQ(record.path, path);
  EXPECT_EQ(record.file_offset, page + 8);
  EXPECT_EQ(record.bytes, (std::vector<uint8_t>{0x20, 0x00, 0x80, 0xd2}));
  EXPECT_FALSE(CaptureHotProfileRecord(ToGuestAddr(address) + page - 4, 8, &record));
  EXPECT_FALSE(CaptureHotProfileRecord(ToGuestAddr(address) + 1, 4, &record));
  munmap(address, page);
  address = mmap(nullptr, page, PROT_READ | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(address, MAP_FAILED);
  EXPECT_FALSE(CaptureHotProfileRecord(ToGuestAddr(address), 4, &record));
  munmap(address, page);
}

TEST_F(HotProfileTest, BatchMatchesSingleCaptureAndRefreshesPermissionsAndMappings) {
  const size_t page = getpagesize();
  std::string path = std::string(directory_) + "/source";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, page * 2), 0);
  const uint32_t opcode = 0xd2800020;
  ASSERT_EQ(pwrite(fd, &opcode, 4, page + 8), 4);
  void* address = mmap(nullptr, page, PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, page);
  close(fd);
  ASSERT_NE(address, MAP_FAILED);
  GuestAddr pc = ToGuestAddr(address);
  // Unsorted, duplicate, invalid and cross-map requests must remain independent.
  std::vector<HotProfileCapture> captures{{pc + 8, 4, {}},
                                          {pc + page - 4, 8, {}},
                                          {pc, 8, {}},
                                          {pc + 1, 4, {}},
                                          {pc + 8, 4, {}},
                                          {UINT64_MAX - 3, 8, {}},
                                          {pc, 0, {}}};
  errno = ERANGE;
  CaptureHotProfileRecords(captures);
  EXPECT_EQ(errno, ERANGE);
  for (const auto& capture : captures) {
    HotProfileRecord single;
    bool ok = CaptureHotProfileRecord(capture.pc, capture.size, &single);
    EXPECT_EQ(!capture.record.path.empty(), ok);
    if (ok) {
      EXPECT_EQ(capture.record.path, single.path);
      EXPECT_EQ(capture.record.file_offset, single.file_offset);
      EXPECT_EQ(capture.record.bytes, single.bytes);
      EXPECT_EQ(capture.record.mapping_inode, single.mapping_inode);
    }
  }
  EXPECT_EQ(captures[0].record.file_offset, page + 8);
  ASSERT_EQ(mprotect(address, page, PROT_READ | PROT_WRITE), 0);
  CaptureHotProfileRecords(captures);
  for (const auto& c : captures) EXPECT_TRUE(c.record.path.empty());
  ASSERT_EQ(
      mmap(address, page, PROT_READ | PROT_EXEC, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0),
      address);
  CaptureHotProfileRecords(captures);
  for (const auto& c : captures) EXPECT_TRUE(c.record.path.empty());
  munmap(address, page);
}

TEST_F(HotProfileTest, IndexedSourceRevalidatesPermissionsRemapsAndContents) {
  InitHostEntries();
  const size_t page = getpagesize();
  std::string path = std::string(directory_) + "/source";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, page), 0);
  uint32_t word = 0xd2800020;
  ASSERT_EQ(pwrite(fd, &word, 4, 0), 4);
  void* address = mmap(nullptr, page, PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 0);
  ASSERT_NE(address, MAP_FAILED);
  GuestAddr pc = ToGuestAddr(address);
  GuestMapShadow::GetInstance()->SetExecutable(pc, page);
  auto before = GetCodeSourceStats();
  HotProfileRecord indexed, fresh;
  for (int i = 0; i < 32; ++i) {
    errno = ERANGE;
    ASSERT_TRUE(CaptureCodeSourceRecord(pc, 4, &indexed));
    EXPECT_EQ(errno, ERANGE);
    ASSERT_TRUE(CaptureHotProfileRecord(pc, 4, &fresh));
    EXPECT_EQ(indexed.path, fresh.path);
    EXPECT_EQ(indexed.bytes, fresh.bytes);
    EXPECT_EQ(indexed.mapping_inode, fresh.mapping_inode);
  }
  auto after = GetCodeSourceStats();
  if (after.scans == before.scans) EXPECT_GE(after.hits - before.hits, 32u);
  word = 0xd2800040;
  ASSERT_EQ(pwrite(fd, &word, 4, 0), 4);
  ASSERT_TRUE(CaptureCodeSourceRecord(pc, 4, &indexed));
  EXPECT_EQ(indexed.bytes[0], 0x40);
  // Bypass the guest hooks deliberately: a retained hint must not authorize a
  // writable VMA or a MAP_FIXED replacement made by native host code.
  ASSERT_EQ(mprotect(address, page, PROT_READ | PROT_WRITE), 0);
  EXPECT_FALSE(CaptureCodeSourceRecord(pc, 4, &indexed));
  ASSERT_EQ(
      mmap(address, page, PROT_READ | PROT_EXEC, MAP_FIXED | MAP_PRIVATE | MAP_ANONYMOUS, -1, 0),
      address);
  EXPECT_FALSE(CaptureCodeSourceRecord(pc, 4, &indexed));
  GuestMapShadow::GetInstance()->ClearExecutable(pc, page);
  munmap(address, page);
  close(fd);
}

TEST_F(HotProfileTest, IndexedSourceSurvivesForkAndRejectsDeletedFiles) {
  std::string path = std::string(directory_) + "/source";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, getpagesize()), 0);
  void* address = mmap(nullptr, getpagesize(), PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 0);
  ASSERT_NE(address, MAP_FAILED);
  HotProfileRecord record;
  ASSERT_TRUE(CaptureCodeSourceRecord(ToGuestAddr(address), 4, &record));
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (!child) {
    alarm(5);
    _exit(CaptureCodeSourceRecord(ToGuestAddr(address), 4, &record) ? 0 : 1);
  }
  int status;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  EXPECT_EQ(status, 0);
  ASSERT_EQ(unlink(path.c_str()), 0);
  EXPECT_FALSE(CaptureCodeSourceRecord(ToGuestAddr(address), 4, &record));
  munmap(address, getpagesize());
  close(fd);
}

TEST_F(HotProfileTest, RuntimeCompilesAndUpgradesFileBackedRegion) {
  InitBerberis();
  const size_t page = getpagesize();
  std::vector<uint8_t> image(page);
  Elf64_Ehdr header{};
  memcpy(header.e_ident, ELFMAG, SELFMAG);
  header.e_ident[EI_CLASS] = ELFCLASS64;
  header.e_ident[EI_DATA] = ELFDATA2LSB;
  header.e_machine = EM_AARCH64;
  header.e_type = ET_DYN;
  memcpy(image.data(), &header, sizeof(header));
  const uint32_t insn = 0x11000400;  // add w0,w0,1, repeated 64 times
  for (size_t i = 0; i < 64; ++i) memcpy(image.data() + 256 + i * 4, &insn, 4);
  std::string path = std::string(directory_) + "/source";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, image.data(), image.size()), static_cast<ssize_t>(image.size()));
  void* mapped = mmap(nullptr, page, PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 0);
  close(fd);
  ASSERT_NE(mapped, MAP_FAILED);
  GuestAddr start = ToGuestAddr(mapped) + 256;
  GuestAddr end = start + 64 * 4;
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(start, end);
  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(mapped), page);
  cache->SetStop(end);
  ThreadState* state = GetCurrentGuestThread()->state();
  CPUState saved = state->cpu;
  state->cpu.x[0] = 0;
  for (unsigned i = 0; i < 1200; ++i) {
    state->cpu.insn_addr = start;
    ExecuteGuest(state);
  }
  EXPECT_EQ(state->cpu.x[0], 1200u * 64);
  EXPECT_EQ(state->cpu.insn_addr, end);
  // Also run this case alone with profiling/IR enabled to inspect real runtime
  // tier-1/tier-2 logs and the resulting file-relative journal.
  HotProfileRecord record;
  EXPECT_TRUE(CaptureHotProfileRecord(start, 256, &record));
  EXPECT_EQ(record.file_offset, 256u);
  state->cpu = saved;
  cache->TestingClearStop(end);
  cache->InvalidateGuestRange(start, end);
  GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(mapped), page);
  munmap(mapped, page);
}

TEST_F(HotProfileTest, WritesPortableRecordsAndRejectsInvalidInputs) {
  HotProfileRecord record{"/system/lib64/arm64/example.so", 0xabc, {0x20, 0, 0x80, 0xd2}};
  errno = ERANGE;
  ASSERT_TRUE(AppendHotProfileRecord(directory_, record));
  EXPECT_EQ(errno, ERANGE);
  EXPECT_EQ(Read(Journal()), "BERBERIS_HOT_V1\tabc\t200080d2\t/system/lib64/arm64/example.so\n");
  record.path = "/invalid\npath";
  EXPECT_FALSE(AppendHotProfileRecord(directory_, record));
  record.path = "/valid";
  record.bytes.resize(1028);
  EXPECT_FALSE(AppendHotProfileRecord(directory_, record));
  record.bytes.resize(4);
  record.file_offset = UINT64_MAX - 2;
  EXPECT_FALSE(AppendHotProfileRecord(directory_, record));
}

TEST_F(HotProfileTest, RejectsSymlinkAndBoundsJournalSize) {
  std::string target = std::string(directory_) + "/source";
  int fd = open(target.c_str(), O_CREAT | O_WRONLY | O_EXCL, 0600);
  ASSERT_GE(fd, 0);
  close(fd);
  ASSERT_EQ(symlink(target.c_str(), Journal().c_str()), 0);
  HotProfileRecord record{"/example", 0, {1, 2, 3, 4}};
  EXPECT_FALSE(AppendHotProfileRecord(directory_, record));
  EXPECT_TRUE(Read(target).empty());
  unlink(Journal().c_str());
  // A pre-existing FIFO must neither be used as a journal nor block compilation.
  ASSERT_EQ(mkfifo(Journal().c_str(), 0600), 0);
  EXPECT_FALSE(AppendHotProfileRecord(directory_, record));
  unlink(Journal().c_str());
  fd = open(Journal().c_str(), O_CREAT | O_WRONLY | O_EXCL, 0600);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(ftruncate(fd, 4 * 1024 * 1024), 0);
  close(fd);
  EXPECT_FALSE(AppendHotProfileRecord(directory_, record));
  struct stat st{};
  ASSERT_EQ(stat(Journal().c_str(), &st), 0);
  EXPECT_EQ(st.st_size, 4 * 1024 * 1024);
}

TEST_F(HotProfileTest, ConcurrentAppendKeepsAcceptedRecordsWhole) {
  const HotProfileRecord record{"/example", 0, {1, 2, 3, 4}};
  std::vector<std::thread> threads;
  for (int t = 0; t < 4; ++t)
    threads.emplace_back([&] {
      for (int i = 0; i < 100; ++i) AppendHotProfileRecord(directory_, record);
    });
  for (auto& t : threads) t.join();
  std::ifstream stream(Journal());
  std::string line;
  size_t count = 0;
  while (std::getline(stream, line)) {
    EXPECT_EQ(line, "BERBERIS_HOT_V1\t0\t01020304\t/example");
    ++count;
  }
  EXPECT_GT(count, 0u);
  EXPECT_LE(count, 400u);
}

TEST_F(HotProfileTest, ForkUsesNewProcessJournal) {
  const HotProfileRecord record{"/example", 0, {1, 2, 3, 4}};
  ASSERT_TRUE(AppendHotProfileRecord(directory_, record));
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) _exit(AppendHotProfileRecord(directory_, record) ? 0 : 1);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  EXPECT_EQ(Read(Journal(child)), Read(Journal()));
  unlink(Journal(child).c_str());
}
}  // namespace
}  // namespace berberis
