// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include "berberis/runtime_primitives/persistent_code_cache.h"

#include <dirent.h>
#include <elf.h>
#include <fcntl.h>
#include <openssl/sha.h>
#include <sched.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/arm64_integer_ir.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/shared_fp_helper.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/execute_guest.h"
#include "berberis/runtime_primitives/source_identity.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
// Runtime lookups are intentionally nonblocking. A drained worker can briefly
// reacquire its mutex while going back to sleep. Retry only that transient miss,
// never a queued disk read or rejected record; relocation tests still require
// an already resident, valid record and cannot pass by loading it from disk.
bool LoadResident(PersistentCodeCache& cache,
                  const PersistentCodeTicket& ticket,
                  const LiteTranslateParams& params,
                  MachineCode* code,
                  size_t* size) {
  const auto before = cache.stats();
  for (unsigned attempt = 0; attempt < 64; ++attempt) {
    if (cache.Load(ticket, params, code, size)) return true;
    const auto after = cache.stats();
    if (after.rejected != before.rejected || after.read_requests != before.read_requests)
      return false;
    std::this_thread::yield();
  }
  return false;
}

class PersistentCodeCacheTest : public ::testing::Test {
 protected:
  void SetUp() override {
    InitHostEntries();
    ASSERT_NE(mkdtemp(directory_), nullptr);
    file_ = std::string(directory_) + "/source";
    cache_dir_ = std::string(directory_) + "/cache";
    fd_ = open(file_.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
    ASSERT_GE(fd_, 0);
    ASSERT_EQ(ftruncate(fd_, getpagesize()), 0);
    for (unsigned i = 0; i < 2; ++i) {
      maps_[i] = mmap(nullptr, getpagesize(), PROT_READ | PROT_EXEC, MAP_PRIVATE, fd_, 0);
      ASSERT_NE(maps_[i], MAP_FAILED);
    }
  }
  void TearDown() override {
    for (auto p : maps_) {
      if (p != MAP_FAILED) {
        GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(p), getpagesize());
        munmap(p, getpagesize());
      }
    }
    if (fd_ >= 0) close(fd_);
    if (DIR* dir = opendir(cache_dir_.c_str())) {
      while (auto* entry = readdir(dir)) {
        if (entry->d_name[0] != '.') unlink((cache_dir_ + "/" + entry->d_name).c_str());
      }
      closedir(dir);
      rmdir(cache_dir_.c_str());
    }
    unlink(file_.c_str());
    rmdir(directory_);
  }
  void Source(std::initializer_list<uint32_t> words) {
    words_.assign(words);
    ASSERT_EQ(pwrite(fd_, words_.data(), words_.size() * 4, 256),
              static_cast<ssize_t>(words_.size() * 4));
  }
  GuestAddr Pc(unsigned mapping = 0) { return ToGuestAddr(maps_[mapping]) + pc_offset_; }
  LiteTranslateParams Params(unsigned mapping = 0) {
    LiteTranslateParams p;
    p.end_pc = Pc(mapping) + words_.size() * 4;
    p.allow_dispatch = false;
    p.enable_integer_ir = true;
    return p;
  }
  void Save(PersistentCodeCache& cache, LiteTranslateParams params) {
    auto ticket = cache.Prepare(Pc(), params);
    ASSERT_TRUE(ticket);
    MachineCode code;
    code.RecordCodeReferences(true);
    auto [ok, stop] = TryLiteTranslateRegionBundle(Pc(), &code, params);
    ASSERT_TRUE(ok);
    ASSERT_GT(stop, Pc());
    // Store is intentionally nonblocking too: startup/worker mutex contention
    // may drop an otherwise valid record. Synchronize this persistence fixture
    // and retry only an explicitly counted admission drop, never rejection or
    // an accepted write that later fails on disk.
    cache.WaitForIdle();
    for (unsigned attempt = 0; attempt < 64; ++attempt) {
      const auto before = cache.stats();
      cache.Store(ticket, code, stop - Pc());
      const auto after = cache.stats();
      ASSERT_EQ(after.rejected, before.rejected);
      if (after.queued == before.queued + 1) break;
      ASSERT_EQ(after.queued, before.queued);
      ASSERT_EQ(after.dropped, before.dropped + 1);
      std::this_thread::yield();
    }
    cache.WaitForIdle();
    const auto stats = cache.stats();
    ASSERT_EQ(stats.written, 1u) << "queued=" << stats.queued << " dropped=" << stats.dropped
                                 << " rejected=" << stats.rejected;
  }
  void Run(MachineCode& code, unsigned mapping, ThreadState& state) {
    ScopedExecRegion exec(&code);
    state.cpu.insn_addr = Pc(mapping);
    SetResidence(state, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
  }
  std::string ShardFile() {
    DIR* dir = opendir(cache_dir_.c_str());
    if (!dir) return {};
    std::string result;
    while (auto* entry = readdir(dir)) {
      std::string name = entry->d_name;
      if (name.starts_with("v3-") && name.size() == 9 && name.ends_with(".bin"))
        result = cache_dir_ + "/" + name;
    }
    closedir(dir);
    return result;
  }
  static uint64_t Number(const std::vector<uint8_t>& bytes, size_t offset) {
    uint64_t n = 0;
    for (unsigned i = 0; i < 8; ++i) n |= uint64_t{bytes.at(offset + i)} << (i * 8);
    return n;
  }
  static void Number(std::vector<uint8_t>& bytes, size_t offset, uint64_t n) {
    for (unsigned i = 0; i < 8; ++i) bytes.at(offset + i) = n >> (i * 8);
  }
  std::vector<uint8_t> FileBytes(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) return {};
    struct stat st{};
    if (fstat(fd, &st)) {
      close(fd);
      return {};
    }
    std::vector<uint8_t> bytes(st.st_size);
    bool ok = read(fd, bytes.data(), bytes.size()) == static_cast<ssize_t>(bytes.size());
    close(fd);
    return ok ? bytes : std::vector<uint8_t>{};
  }
  // Test fixtures below contain one record. Parse both on-disk encodings so
  // metadata corruption is tested after decompression as well as before it.
  std::vector<uint8_t> RawRecord(const std::vector<uint8_t>& shard) {
    if (shard.size() < 144 || Number(shard, 8) != 1) return {};
    size_t offset = Number(shard, 120), packed_size = Number(shard, 128);
    size_t raw_size = Number(shard, 136);
    if (offset > shard.size() || packed_size > shard.size() - offset || raw_size > 96 * 1024)
      return {};
    if (packed_size == raw_size) return {shard.begin() + offset, shard.begin() + offset + raw_size};
    std::vector<uint8_t> raw(raw_size);
    uLongf size = raw.size();
    if (uncompress(raw.data(), &size, shard.data() + offset, packed_size) != Z_OK ||
        size != raw_size)
      return {};
    return raw;
  }
  static void CatalogChecksum(std::vector<uint8_t>& shard) {
    std::vector<uint8_t> checked(shard.begin(), shard.begin() + 56);
    size_t count = Number(shard, 8);
    checked.insert(checked.end(), shard.begin() + 88, shard.begin() + 88 + count * 272);
    SHA256(checked.data(), checked.size(), shard.data() + 56);
  }
  std::vector<uint8_t> Repack(std::vector<uint8_t> shard,
                              const std::vector<uint8_t>& raw,
                              bool compressed = true) {
    std::vector<uint8_t> packed(compressBound(raw.size()));
    uLongf size = packed.size();
    if (!compressed ||
        compress2(packed.data(), &size, raw.data(), raw.size(), Z_BEST_SPEED) != Z_OK ||
        size >= raw.size())
      packed = raw;
    else
      packed.resize(size);
    shard.resize(360);
    shard.insert(shard.end(), packed.begin(), packed.end());
    Number(shard, 16, shard.size());
    Number(shard, 128, packed.size());
    Number(shard, 136, raw.size());
    CatalogChecksum(shard);
    return shard;
  }
  void ReplaceFile(int fd, const std::vector<uint8_t>& bytes) {
    ASSERT_EQ(ftruncate(fd, bytes.size()), 0);
    ASSERT_EQ(pwrite(fd, bytes.data(), bytes.size(), 0), static_cast<ssize_t>(bytes.size()));
  }
  void SaveVariant(PersistentCodeCache& cache, unsigned variant) {
    auto params = Params();
    params.counter_threshold += variant;  // Key varies; non-profiling code remains equivalent.
    MachineCode code;
    code.RecordCodeReferences(true);
    auto [ok, stop] = TryLiteTranslateRegion(Pc(), &code, params);
    ASSERT_TRUE(ok);
    cache.Store(cache.Prepare(Pc(), params), code, stop - Pc());
  }
  bool LoadVariant(PersistentCodeCache& cache, unsigned variant) {
    auto params = Params(1);
    params.counter_threshold += variant;
    MachineCode code;
    size_t size;
    bool hit = LoadResident(cache, cache.Prepare(Pc(1), params), params, &code, &size);
    if (hit) {
      ThreadState state{};
      Run(code, 1, state);
      EXPECT_EQ(state.cpu.x[0], 1u);
    }
    return hit;
  }
  void QueueTicket(PersistentCodeCache& cache,
                   const PersistentCodeTicket& ticket,
                   const MachineCode& code,
                   size_t size) {
    for (unsigned retry = 0; retry < 1024; ++retry) {
      auto before = cache.stats();
      cache.Store(ticket, code, size);
      auto after = cache.stats();
      ASSERT_EQ(after.rejected, before.rejected);
      if (after.queued == before.queued + 1) return;
      ASSERT_EQ(after.dropped, before.dropped + 1);
      std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    FAIL() << "Store never admitted the record";
  }
  std::vector<unsigned> SameShardVariants(PersistentCodeCache& cache, size_t count) {
    std::vector<unsigned> variants;
    auto params = Params();
    auto shard = static_cast<unsigned char>(cache.Prepare(Pc(), params).key[0]) % 64;
    for (unsigned i = 0; variants.size() < count && i < 100000; ++i) {
      auto p = params;
      p.counter_threshold += i;
      auto ticket = cache.Prepare(Pc(), p);
      if (ticket && static_cast<unsigned char>(ticket.key[0]) % 64 == shard) variants.push_back(i);
    }
    return variants;
  }
  char directory_[96] = "/data/local/tmp/berberis-code-cache-test-XXXXXX";
  std::string file_, cache_dir_;
  int fd_ = -1;
  std::array<void*, 2> maps_{MAP_FAILED, MAP_FAILED};
  size_t pc_offset_ = 256;  // Of Pc() in its mapped page.
  std::vector<uint32_t> words_;
};

TEST_F(PersistentCodeCacheTest, CoalescesSameShardAndDrainsOnStop) {
  Source({0xd2800020});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  PersistentCodeCacheOptions options;
  options.write_delay_ms = 5000;
  std::vector<unsigned> variants;
  {
    PersistentCodeCache writer(cache_dir_, options);
    writer.WaitForIdle();
    variants = SameShardVariants(writer, 24);
    ASSERT_EQ(variants.size(), 24u);
    for (unsigned n : variants) {
      auto p = params;
      p.counter_threshold += n;
      ASSERT_NO_FATAL_FAILURE(QueueTicket(writer, writer.Prepare(Pc(), p), code, end - Pc()));
    }
    writer.StopAndJoin();
    auto stats = writer.stats();
    EXPECT_EQ(stats.written, variants.size());
    EXPECT_EQ(stats.rejected, 0u);
    EXPECT_EQ(stats.mapping_scans, 2u);
    EXPECT_EQ(stats.shard_rewrites, 1u);
    EXPECT_EQ(stats.shard_write_bytes, FileBytes(ShardFile()).size());
  }
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  for (unsigned n : variants) EXPECT_TRUE(LoadVariant(reader, n));
}

TEST_F(PersistentCodeCacheTest, BufferedRewritePreservesGapsAndReplacedRecords) {
  Source({0xd2800020});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  PersistentCodeCacheOptions options;
  options.write_delay_ms = 5000;
  options.skip_unchanged = false;  // The replacements are equal to the records.
  PersistentCodeCache writer(cache_dir_, options);
  writer.WaitForIdle();
  auto variants = SameShardVariants(writer, 32);
  ASSERT_EQ(variants.size(), 32u);
  for (unsigned n : variants) {
    auto p = params;
    p.counter_threshold += n;
    ASSERT_NO_FATAL_FAILURE(QueueTicket(writer, writer.Prepare(Pc(), p), code, end - Pc()));
  }
  writer.WaitForIdle();
  for (size_t i = 1; i < variants.size(); i += 3) {
    auto p = params;
    p.counter_threshold += variants[i];
    ASSERT_NO_FATAL_FAILURE(QueueTicket(writer, writer.Prepare(Pc(), p), code, end - Pc()));
  }
  writer.WaitForIdle();
  EXPECT_EQ(writer.stats().shard_rewrites, 1u);
  EXPECT_EQ(writer.stats().shard_appends, 1u);
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  for (unsigned n : variants) EXPECT_TRUE(LoadVariant(reader, n));
}

TEST_F(PersistentCodeCacheTest, IncrementalShardPreservesPrefixAndRecoversTornTail) {
  Source({0xd2800020});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  PersistentCodeCache writer(cache_dir_);
  writer.WaitForIdle();
  auto variants = SameShardVariants(writer, 20);
  ASSERT_EQ(variants.size(), 20u);
  auto queue = [&](unsigned n) {
    auto p = params;
    p.counter_threshold += n;
    QueueTicket(writer, writer.Prepare(Pc(), p), code, end - Pc());
    writer.WaitForIdle();
  };
  for (unsigned i = 0; i < 16; ++i) ASSERT_NO_FATAL_FAILURE(queue(variants[i]));
  auto prefix = FileBytes(ShardFile());
  auto before = writer.stats();
  ASSERT_NO_FATAL_FAILURE(queue(variants[16]));
  auto appended = FileBytes(ShardFile());
  ASSERT_GT(appended.size(), prefix.size());
  EXPECT_TRUE(std::equal(prefix.begin(), prefix.end(), appended.begin()));
  EXPECT_LT(writer.stats().shard_write_bytes - before.shard_write_bytes, prefix.size() / 4);
  EXPECT_EQ(writer.stats().shard_rewrites, 1u);
  EXPECT_EQ(writer.stats().shard_appends, 16u);
  // A power loss after part of the next header preserves the committed prefix.
  int fd = open(ShardFile().c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  ASSERT_EQ(write(fd, appended.data(), 43), 43);
  close(fd);
  {
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    for (unsigned i = 0; i <= 16; ++i) EXPECT_TRUE(LoadVariant(reader, variants[i]));
  }
  ASSERT_NO_FATAL_FAILURE(queue(variants[17]));
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  for (unsigned i = 0; i <= 17; ++i) EXPECT_TRUE(LoadVariant(reader, variants[i]));
}

TEST_F(PersistentCodeCacheTest, IncrementalPayloadCorruptionPreservesOtherSegments) {
  Source({0x11000400});
  std::vector<unsigned> variants;
  {
    PersistentCodeCache writer(cache_dir_);
    writer.WaitForIdle();
    variants = SameShardVariants(writer, 2);
    ASSERT_EQ(variants.size(), 2u);
    for (auto variant : variants) {
      SaveVariant(writer, variant);
      writer.WaitForIdle();
    }
    ASSERT_EQ(writer.stats().written, 2u);
    ASSERT_EQ(writer.stats().shard_appends, 1u);
  }
  auto path = ShardFile();
  auto damaged = FileBytes(path);
  ASSERT_EQ(Number(damaged, 8), 1u);
  damaged.at(Number(damaged, 120)) ^= 0xff;
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  ReplaceFile(fd, damaged);
  close(fd);
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  EXPECT_FALSE(LoadVariant(reader, variants[0]));
  reader.WaitForIdle();
  EXPECT_TRUE(LoadVariant(reader, variants[1]));
}

TEST_F(PersistentCodeCacheTest, IncrementalShardCompactsAfterBoundedSegments) {
  Source({0xd2800020});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  PersistentCodeCacheOptions options;
  options.skip_unchanged = false;  // The same two records are written 70 times.
  PersistentCodeCache writer(cache_dir_, options);
  writer.WaitForIdle();
  auto variants = SameShardVariants(writer, 2);
  for (unsigned i = 0; i < 70; ++i) {
    auto p = params;
    p.counter_threshold += variants[i % 2];
    ASSERT_NO_FATAL_FAILURE(QueueTicket(writer, writer.Prepare(Pc(), p), code, end - Pc()));
    writer.WaitForIdle();
  }
  EXPECT_EQ(writer.stats().shard_rewrites, 2u);
  EXPECT_EQ(writer.stats().shard_appends, 68u);
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  for (unsigned n : variants) EXPECT_TRUE(LoadVariant(reader, n));
}

TEST_F(PersistentCodeCacheTest, DelayedWriteRechecksLivePermissionsAndSource) {
  Source({0xd2800020});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  PersistentCodeCacheOptions options;
  options.write_delay_ms = 5000;
  PersistentCodeCache cache(cache_dir_, options);
  cache.WaitForIdle();
  ASSERT_NO_FATAL_FAILURE(QueueTicket(cache, cache.Prepare(Pc(), params), code, end - Pc()));
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ | PROT_WRITE), 0);
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 0u);
  EXPECT_EQ(cache.stats().rejected, 1u);
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ | PROT_EXEC), 0);
  ASSERT_NO_FATAL_FAILURE(QueueTicket(cache, cache.Prepare(Pc(), params), code, end - Pc()));
  Source({0xd2800040});
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 0u);
  EXPECT_EQ(cache.stats().rejected, 2u);
}

TEST_F(PersistentCodeCacheTest, PendingWritesDoNotDelayDemandReads) {
  Source({0xd2800020});
  {
    PersistentCodeCache seed(cache_dir_);
    Save(seed, Params());
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  options.write_delay_ms = 5000;
  PersistentCodeCache cache(cache_dir_, options);
  cache.WaitForIdle();
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  auto variant = params;
  ++variant.counter_threshold;
  ASSERT_NO_FATAL_FAILURE(QueueTicket(cache, cache.Prepare(Pc(), variant), code, end - Pc()));
  MachineCode loaded;
  size_t size = 0;
  EXPECT_EQ(cache.LoadWithStatus(cache.Prepare(Pc(), params), params, &loaded, &size, 50),
            PersistentCodeLoadResult::kHit);
  EXPECT_EQ(cache.stats().written, 0u);
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 1u);
}

TEST_F(PersistentCodeCacheTest, FirstQueuedWriteWakesDeadlineWithoutExplicitDrain) {
  Source({0xd2800020});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  PersistentCodeCacheOptions options;
  options.write_delay_ms = 20;
  PersistentCodeCache cache(cache_dir_, options);
  cache.WaitForIdle();
  ASSERT_NO_FATAL_FAILURE(QueueTicket(cache, cache.Prepare(Pc(), params), code, end - Pc()));
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!cache.stats().written && std::chrono::steady_clock::now() < until)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  EXPECT_EQ(cache.stats().written, 1u);
}

TEST_F(PersistentCodeCacheTest, QueuePressureBypassesLongWriteDeadline) {
  Source({0xd2800020});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  PersistentCodeCacheOptions options;
  options.write_delay_ms = 5000;
  PersistentCodeCache cache(cache_dir_, options);
  cache.WaitForIdle();
  for (unsigned i = 0; i < 100; ++i) {
    auto variant = params;
    variant.counter_threshold += i;
    ASSERT_NO_FATAL_FAILURE(QueueTicket(cache, cache.Prepare(Pc(), variant), code, end - Pc()));
  }
  const auto until = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (!cache.stats().written && std::chrono::steady_clock::now() < until)
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  EXPECT_GT(cache.stats().written, 0u);
  cache.StopAndJoin();
  EXPECT_EQ(cache.stats().written, 100u);
  EXPECT_EQ(cache.stats().rejected, 0u);
}

TEST_F(PersistentCodeCacheTest, MaintenanceBatchBenchmark) {
  const char* mode = getenv("BERBERIS_CACHE_MAINTENANCE_BENCH");
  if (!mode) GTEST_SKIP() << "Opt-in private cache maintenance benchmark";
  ASSERT_TRUE(!strcmp(mode, "legacy") || !strcmp(mode, "batch"));
  for (unsigned i = 0; i < 256; ++i)
    words_.push_back(0xf9400000 | (((i * 137) & 4095) << 10) | (i % 30 + 1));
  ASSERT_EQ(pwrite(fd_, words_.data(), words_.size() * 4, 256),
            static_cast<ssize_t>(words_.size() * 4));
  auto params = Params();
  MachineCode compiled;
  compiled.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &compiled, params);
  ASSERT_TRUE(ok);
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  options.memory_bytes = 0;
  constexpr unsigned kSeed = 1024, kWrites = 256;
  {
    PersistentCodeCache seed(cache_dir_, options);
    seed.WaitForIdle();
    for (unsigned i = 0; i < kSeed; ++i) {
      auto variant = params;
      variant.counter_threshold += i;
      ASSERT_NO_FATAL_FAILURE(QueueTicket(seed, seed.Prepare(Pc(), variant), compiled, end - Pc()));
      if (i % 64 == 63) seed.WaitForIdle();
    }
    seed.StopAndJoin();
    ASSERT_EQ(seed.stats().written, kSeed);
  }
  // Reproduce a large map table without touching the app or changing host settings.
  size_t filler_size = getpagesize() * 2048;
  void* filler = mmap(nullptr, filler_size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(filler, MAP_FAILED);
  for (unsigned i = 0; i < 2048; i += 2)
    ASSERT_EQ(mprotect(static_cast<char*>(filler) + i * getpagesize(), getpagesize(), PROT_READ),
              0);
  if (!strcmp(mode, "legacy")) {
    options.write_delay_ms = 0;
    options.batch_mapping_validation = false;
    options.buffered_shard_io = false;
  }
  auto io = [] {
    std::ifstream stream("/proc/self/io");
    std::string key;
    uint64_t value;
    std::array<uint64_t, 4> result{};
    while (stream >> key >> value) {
      if (key == "syscr:") result[0] = value;
      if (key == "syscw:") result[1] = value;
      if (key == "write_bytes:") result[2] = value;
      if (key == "wchar:") result[3] = value;
    }
    return result;
  };
  auto cpu_us = [] {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return uint64_t(usage.ru_utime.tv_sec + usage.ru_stime.tv_sec) * 1000000 +
           usage.ru_utime.tv_usec + usage.ru_stime.tv_usec;
  };
  PersistentCodeStats stats;
  {
    PersistentCodeCache writer(cache_dir_, options);
    writer.WaitForIdle();
    auto before_io = io();
    auto before_cpu = cpu_us();
    auto start = std::chrono::steady_clock::now();
    for (unsigned i = 0; i < kWrites; ++i) {
      auto variant = params;
      variant.counter_threshold += kSeed + i;
      ASSERT_NO_FATAL_FAILURE(
          QueueTicket(writer, writer.Prepare(Pc(), variant), compiled, end - Pc()));
      std::this_thread::sleep_until(start + std::chrono::milliseconds((i + 1) * 20));
    }
    writer.StopAndJoin();
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count();
    auto used = cpu_us() - before_cpu;
    auto after_io = io();
    stats = writer.stats();
    EXPECT_EQ(stats.written, kWrites);
    EXPECT_EQ(stats.rejected, 0u);
    printf(
        "CACHE_MAINTENANCE {\"mode\":\"%s\",\"cpu_us\":%llu,\"wall_us\":%llu,"
        "\"mapping_scans\":%llu,\"shard_rewrites\":%llu,\"shard_write_bytes\":%llu,"
        "\"read_syscalls\":%llu,\"write_syscalls\":%llu,\"write_bytes\":%llu,"
        "\"wchar\":%llu,\"admission_retries\":%llu}\n",
        mode,
        (unsigned long long)used,
        (unsigned long long)elapsed,
        (unsigned long long)stats.mapping_scans,
        (unsigned long long)stats.shard_rewrites,
        (unsigned long long)stats.shard_write_bytes,
        (unsigned long long)(after_io[0] - before_io[0]),
        (unsigned long long)(after_io[1] - before_io[1]),
        (unsigned long long)(after_io[2] - before_io[2]),
        (unsigned long long)(after_io[3] - before_io[3]),
        (unsigned long long)stats.dropped);
  }
  munmap(filler, filler_size);
  options.memory_bytes = 16 * 1024 * 1024;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  for (unsigned i = 0; i < kWrites; ++i) {
    auto variant = params;
    variant.counter_threshold += kSeed + i;
    MachineCode loaded;
    size_t size = 0;
    ASSERT_EQ(reader.LoadWithStatus(reader.Prepare(Pc(), variant), variant, &loaded, &size, 50),
              PersistentCodeLoadResult::kHit);
    ASSERT_EQ(loaded.install_size(), compiled.install_size());
    ASSERT_EQ(memcmp(loaded.AddrAs<uint8_t>(0), compiled.AddrAs<uint8_t>(0), loaded.install_size()),
              0);
  }
}

TEST_F(PersistentCodeCacheTest, BundleRelocatesEveryEntryDispatchAndRecoveryPoint) {
  // Call out of window, then load/store memory and branch out of window.
  Source({0x94000400, 0xf9400001, 0xf9000401, 0x14000400});
  auto params = Params();
  params.enable_region_bundles = true;
  params.enable_reg_mapping = true;
  params.enable_guest_memory = true;
  params.allow_dispatch = true;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  params.end_pc = Pc(1) + words_.size() * 4;
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  MachineCode code, fresh;
  size_t size;
  ASSERT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), params), params, &code, &size));
  fresh.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegionBundle(Pc(1), &fresh, params)));
  ASSERT_EQ(code.entry_points().size(), 2u);
  EXPECT_EQ(code.entry_points(), fresh.entry_points());
  ASSERT_EQ(code.install_size(), fresh.install_size());
  EXPECT_EQ(memcmp(code.AddrAs<uint8_t>(0), fresh.AddrAs<uint8_t>(0), code.install_size()), 0);
  ScopedExecRegion exec(&code);
  ASSERT_EQ(code.relocations().size(), 2u);
  for (const auto& rel : code.relocations()) {
    EXPECT_GE(rel.pc, code.entry_points()[1].host_offset);
    uintptr_t start = reinterpret_cast<uintptr_t>(exec.get());
    auto found = exec.recovery_map().find(start + rel.pc);
    ASSERT_NE(found, exec.recovery_map().end());
    EXPECT_EQ(found->second, start + rel.data);
  }
  // A pending signal exits at the requested edge without following the
  // outside-window target; both relocated entry prologues still execute.
  ThreadState state{};
  state.pending_signals_status.store(kPendingSignalsPresent);
  state.cpu.insn_addr = Pc(1);
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
  EXPECT_EQ(state.cpu.x[30], Pc(1) + 4);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 4096);
  std::array<uint64_t, 2> data{0x123456789abcdef0, 0};
  state.cpu.x[0] = ToGuestAddr(data.data());
  state.cpu.insn_addr = Pc(1) + 4;
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(
      &state, AsHostCode(exec.GetHostCodeAddr() + code.entry_points()[1].host_offset));
  EXPECT_EQ(data[0], data[1]);
  EXPECT_EQ(state.cpu.x[1], data[0]);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 12 + 4096);
}

// berberis.data_recovery: the memory accesses of the second entry share a
// recovery table, whose link is relative to that entry, as the signal handler
// reads it. Decode once checked it against the whole bundle, so no such record
// could ever be read back.
TEST_F(PersistentCodeCacheTest, BundleDataRecoveryTailsSurviveDiskRelocation) {
  Source({
      0x94000400,  // bl +0x1000
      0x91000442,  // add x2, x2, #1
      0xb1000463,  // adds x3, x3, #1
      0xf9400380,  // ldr x0, [x28]
      0xf9400781,  // ldr x1, [x28, #8]
      0xf9000b82,  // str x2, [x28, #16]
      0x3dc00b84,  // ldr q4, [x28, #32]
      0x8b010005,  // add x5, x0, x1
      0x14000400,  // b +0x1000
  });
  auto params = Params();
  params.enable_region_bundles = true;
  params.enable_reg_mapping = true;
  params.enable_guest_memory = true;
  params.allow_dispatch = true;
  params.enable_unified_native = true;
  params.enable_forward_links = true;
  params.enable_data_recovery = true;
  auto relocated = params;
  relocated.end_pc = Pc(1) + words_.size() * 4;
  MachineCode fresh;
  fresh.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegionBundle(Pc(1), &fresh, relocated)));
  ASSERT_GE(fresh.entry_points().size(), 2u);
  bool tail = false;
  for (const auto& rel : fresh.relocations())
    tail |= rel.type == RelocationType::RelocRecoveryPoint && (rel.data & 1) &&
            static_cast<uint32_t>(rel.data) > fresh.entry_points()[1].host_offset;
  ASSERT_TRUE(tail) << "no data recovery tail in the second entry";
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  auto ticket = reader.Prepare(Pc(1), relocated);
  MachineCode code;
  size_t size;
  EXPECT_FALSE(LoadResident(reader, ticket, relocated, &code, &size));  // Queues the read.
  reader.WaitForIdle();
  ASSERT_TRUE(LoadResident(reader, ticket, relocated, &code, &size));
  EXPECT_EQ(reader.stats().rejected, 0u);
  EXPECT_EQ(code.entry_points(), fresh.entry_points());
  ASSERT_EQ(code.install_size(), fresh.install_size());
  EXPECT_EQ(memcmp(code.AddrAs<uint8_t>(0), fresh.AddrAs<uint8_t>(0), code.install_size()), 0);
  ASSERT_EQ(code.relocations().size(), fresh.relocations().size());
  for (size_t i = 0; i < code.relocations().size(); ++i) {
    EXPECT_EQ(code.relocations()[i].pc, fresh.relocations()[i].pc);
    EXPECT_EQ(code.relocations()[i].data, fresh.relocations()[i].data);
  }
}

TEST_F(PersistentCodeCacheTest, BundleRejectsMalformedEntryMetadataWithValidChecksum) {
  Source({0x94000400, 0x91000400, 0xd65f03c0});
  auto params = Params();
  params.enable_region_bundles = true;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  const auto path = ShardFile();
  const auto original = FileBytes(path);
  const auto raw = RawRecord(original);
  ASSERT_FALSE(raw.empty());
  size_t offset = 8;
  for (unsigned i = 0; i < 4; ++i) offset += 8 + Number(raw, offset);
  offset += 8;  // Guest range.
  offset += 8 + Number(raw, offset) * 24;
  offset += 8 + Number(raw, offset) * 16;
  ASSERT_EQ(Number(raw, offset), 2u);
  const size_t first = offset + 8, second = first + 32;
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  for (auto [position, value] : std::vector<std::pair<size_t, uint64_t>>{{offset, 17},
                                                                         {first, 4},
                                                                         {first + 8, 0},
                                                                         {first + 16, 4},
                                                                         {first + 24, UINT64_MAX},
                                                                         {second, 0},
                                                                         {second, 3},
                                                                         {second + 8, 1024},
                                                                         {second + 16, 0},
                                                                         {second + 24, 4}}) {
    SCOPED_TRACE(position);
    auto damaged = raw;
    Number(damaged, position, value);
    SHA256(damaged.data(),
           damaged.size() - SHA256_DIGEST_LENGTH,
           damaged.data() + damaged.size() - SHA256_DIGEST_LENGTH);
    ReplaceFile(fd, Repack(original, damaged));
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    MachineCode code;
    size_t size;
    EXPECT_FALSE(reader.Load(reader.Prepare(Pc(), params), params, &code, &size));
    EXPECT_EQ(code.install_size(), 0u);
    EXPECT_TRUE(code.entry_points().empty());
  }
  close(fd);
}

TEST_F(PersistentCodeCacheTest, ReopensOnDiskAndExecutesAtAnotherGuestAndHostAddress) {
  Source({0x11000400, 0x11000801, 0x0b000022});  // w0++, w1=w0+2, w2=w1+w0
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  auto ticket = reader.Prepare(Pc(1), Params(1));
  MachineCode code;
  size_t size = 0;
  errno = ERANGE;
  ASSERT_TRUE(LoadResident(reader, ticket, Params(1), &code, &size));
  EXPECT_EQ(errno, ERANGE);
  EXPECT_EQ(size, words_.size() * 4);
  ThreadState state{};
  state.cpu.x[0] = 123;
  Run(code, 1, state);
  EXPECT_EQ(state.cpu.x[0], 124u);
  EXPECT_EQ(state.cpu.x[1], 126u);
  EXPECT_EQ(state.cpu.x[2], 250u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + size);
}

// Waydroid's /system is an overlay over the erofs system image: a mapping of
// a guest library there reports the overlay's device, fstat of its path a
// pseudo device of the erofs layer. Its records must still be written and
// found.
TEST_F(PersistentCodeCacheTest, OverlaySourceRecordsSurviveReopen) {
  constexpr const char* kPath = "/system/lib64/arm64/libc.so";
  constexpr uint32_t kRet = 0xd65f03c0;
  int source = open(kPath, O_RDONLY | O_CLOEXEC);
  if (source < 0 || !IsOverlayFile(source)) {
    if (source >= 0) close(source);
    GTEST_SKIP() << kPath << " is not on overlayfs";
  }
  // A RET in the first executable segment: a one-instruction region.
  uint64_t offset = 0;
  Elf64_Ehdr h{};
  ASSERT_EQ(pread(source, &h, sizeof(h), 0), static_cast<ssize_t>(sizeof(h)));
  for (unsigned i = 0; i < h.e_phnum && !offset; ++i) {
    Elf64_Phdr p{};
    ASSERT_EQ(pread(source, &p, sizeof(p), h.e_phoff + i * sizeof(p)),
              static_cast<ssize_t>(sizeof(p)));
    if (p.p_type != PT_LOAD || !(p.p_flags & PF_X)) continue;
    std::vector<uint32_t> words(std::min<uint64_t>(p.p_filesz, 1 << 20) / 4);
    ASSERT_EQ(pread(source, words.data(), words.size() * 4, p.p_offset),
              static_cast<ssize_t>(words.size() * 4));
    for (size_t w = 0; w < words.size() && !offset; ++w)
      if (words[w] == kRet) offset = p.p_offset + w * 4;
  }
  ASSERT_NE(offset, 0u);
  const uint64_t page = getpagesize();
  for (auto& map : maps_) {
    ASSERT_EQ(munmap(map, page), 0);
    map = mmap(nullptr, page, PROT_READ | PROT_EXEC, MAP_PRIVATE, source, offset & ~(page - 1));
    ASSERT_NE(map, MAP_FAILED);
  }
  close(source);
  pc_offset_ = offset & (page - 1);
  words_ = {kRet};
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  MachineCode code;
  size_t size = 0;
  ASSERT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  EXPECT_EQ(size, 4u);
}

TEST_F(PersistentCodeCacheTest, ValueIrDefinitionsSurviveDiskRelocation) {
  Source({0xaa0103e0, 0x8b030041, 0xcb040002, 0xca020020, 0xd2800025, 0xd2800045});
  TranslationMetrics metrics;
  auto params = Params();
  params.metrics = &metrics;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  ASSERT_GT(metrics.value_spans, 0u);
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  MachineCode code;
  size_t size = 0;
  ASSERT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  for (uint64_t input : {0ULL, 1ULL, 0xffffffffULL, 0x8000000000000001ULL}) {
    ThreadState expected{}, actual{};
    for (unsigned reg = 0; reg < 31; ++reg) actual.cpu.x[reg] = input + reg;
    expected.cpu = actual.cpu;
    expected.cpu.insn_addr = Pc(1);
    for (size_t i = 0; i < words_.size(); ++i) InterpretInsn(&expected);
    Run(code, 1, actual);
    for (unsigned reg = 0; reg < 31; ++reg) EXPECT_EQ(actual.cpu.x[reg], expected.cpu.x[reg]);
    EXPECT_EQ(actual.cpu.insn_addr, Pc(1) + size);
  }
}

TEST_F(PersistentCodeCacheTest, SharedFpKeysRebindAcrossDiskRelocation) {
  Source({0x4e22cc20, 0x4e22cc23, 0x4ea2cc20, 0x4e22cc23});
  auto params = Params();
  params.enable_unified_native = params.enable_shared_fp_helpers = true;
  params.enable_fp_helper_cost_model = false;
  TranslationMetrics metrics;
  params.metrics = &metrics;
  MachineCode probe;
  probe.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &probe, params)));
  unsigned references = 0;
  for (auto ref : probe.code_references())
    if (ref.kind == CodeReferenceKind::kSharedFpHelper) {
      EXPECT_TRUE(IsValidSharedFpHelperKey(ref.value));
      ++references;
    }
  EXPECT_EQ(references, 4u);
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  ASSERT_GT(metrics.unified_native_regions, 0u);
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  MachineCode code;
  size_t size = 0;
  params.end_pc = Pc(1) + words_.size() * 4;
  ASSERT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), params), params, &code, &size));
  // The interpreter's SIMD FMA does not reproduce all FPCR/FPSR modes.
  // Compare relocation against the precise local body, independently covered
  // by the QEMU oracle suite, with sharing explicitly disabled.
  auto reference_params = params;
  reference_params.enable_shared_fp_helpers = false;
  MachineCode reference;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(1), &reference, reference_params)));
  const __uint128_t lanes =
      __uint128_t{0x0000000100000001ULL} | (__uint128_t{0x0000000100000001ULL} << 64);
  for (uint32_t input : {0x3f800001u, 0x7f800001u, 0x00000001u})
    for (unsigned control = 0; control < 16; ++control) {
      ThreadState expected{}, actual{};
      for (unsigned r = 0; r < 31; ++r) actual.cpu.x[r] = 0xfeedface12345678ULL + r;
      actual.cpu.v[0] = actual.cpu.v[3] = lanes * 0x3f800000u;
      actual.cpu.v[1] = lanes * input;
      actual.cpu.v[2] = lanes * 0x3f000001u;
      actual.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
      actual.cpu.emulated_fpsr = 0x8000002;
      expected.cpu = actual.cpu;
      Run(reference, 1, expected);
      Run(code, 1, actual);
      for (unsigned r = 0; r < 31; ++r) EXPECT_EQ(actual.cpu.x[r], expected.cpu.x[r]);
      for (unsigned r = 0; r < 32; ++r) EXPECT_TRUE(actual.cpu.v[r] == expected.cpu.v[r]);
      EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
      EXPECT_EQ(actual.cpu.insn_addr, Pc(1) + size);
    }
}

TEST_F(PersistentCodeCacheTest, FpSpanSlowContinuationsSurviveDiskRelocation) {
  Source({0x4e22cc20, 0x4e22cc23, 0x4ea2cc20, 0x4e22cc23});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  MachineCode code;
  size_t size = 0;
  ASSERT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  const __uint128_t lanes =
      __uint128_t{0x0000000100000001ULL} | (__uint128_t{0x0000000100000001ULL} << 64);
  for (uint32_t input : {0x3f800001u, 0x7f800001u, 0x00000001u}) {
    ThreadState expected{}, actual{};
    actual.cpu.v[0] = actual.cpu.v[3] = lanes * 0x3f800000u;
    actual.cpu.v[1] = lanes * input;
    actual.cpu.v[2] = lanes * 0x3f000001u;
    actual.cpu.cached_fpcr = 0x1000000;
    actual.cpu.emulated_fpsr = 0x8000002;
    expected.cpu = actual.cpu;
    auto p = Params(1);
    p.enable_fp_spans = false;
    MachineCode baseline;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(1), &baseline, p)));
    Run(baseline, 1, expected);
    Run(code, 1, actual);
    for (unsigned reg = 0; reg < 32; ++reg) EXPECT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]);
    EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
    EXPECT_EQ(actual.cpu.insn_addr, Pc(1) + size);
  }
}

TEST_F(PersistentCodeCacheTest, ExtendedValuesAndFpSlowBindingsSurviveDiskRelocation) {
  Source({0x91000738,
          0x4e22cc20,
          0x91000718,
          0x4e22cc23,
          0x91000718,
          0x4ea2cc20,
          0x91000718,
          0x4e22cc23,
          0x91000718,
          0x4e22cc20,
          0x91000718});
  TranslationMetrics metrics;
  auto params = Params();
  params.metrics = &metrics;
  params.enable_fp_bridges = false;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  ASSERT_GT(metrics.extended_value_spans, 0u);
  ASSERT_GT(metrics.value_fp_crossings, 0u);
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  MachineCode code;
  size_t size = 0;
  auto relocated = Params(1);
  relocated.enable_fp_bridges = false;
  ASSERT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), relocated), relocated, &code, &size));
  const __uint128_t lanes =
      __uint128_t{0x0000000100000001ULL} | (__uint128_t{0x0000000100000001ULL} << 64);
  for (uint32_t input : {0x3f800001u, 0x7f800001u, 0x00000001u}) {
    ThreadState expected{}, actual{};
    for (unsigned reg = 0; reg < 31; ++reg) actual.cpu.x[reg] = 37 + reg;
    actual.cpu.v[0] = actual.cpu.v[3] = lanes * 0x3f800000u;
    actual.cpu.v[1] = lanes * input;
    actual.cpu.v[2] = lanes * 0x3f000001u;
    actual.cpu.cached_fpcr = 0x1000000;
    actual.cpu.emulated_fpsr = 0x8000002;
    expected.cpu = actual.cpu;
    auto p = Params(1);
    p.enable_extended_value_ir = false;
    p.enable_fp_bridges = false;
    MachineCode baseline;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(1), &baseline, p)));
    Run(baseline, 1, expected);
    Run(code, 1, actual);
    for (unsigned reg = 0; reg < 31; ++reg) EXPECT_EQ(actual.cpu.x[reg], expected.cpu.x[reg]);
    for (unsigned reg = 0; reg < 32; ++reg) EXPECT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]);
    EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
    EXPECT_EQ(actual.cpu.insn_addr, Pc(1) + size);
  }
}

TEST_F(PersistentCodeCacheTest, BridgedFpEnvironmentSurvivesDiskRelocation) {
  Source({0x91000738,
          0x4e22cc20,
          0x91000718,
          0x4e22cc23,
          0x91000718,
          0x4ea2cc20,
          0x91000718,
          0x4e22cc23,
          0x91000718,
          0x4e22cc20,
          0x91000718});
  TranslationMetrics metrics;
  auto params = Params();
  params.metrics = &metrics;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  ASSERT_GT(metrics.fp_bridge_instructions, 0u);
  ASSERT_EQ(metrics.fp_environment_entries, 1u);
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  MachineCode code;
  size_t size = 0;
  ASSERT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  const __uint128_t lanes =
      __uint128_t{0x0000000100000001ULL} | (__uint128_t{0x0000000100000001ULL} << 64);
  for (uint32_t input : {0x3f800001u, 0x7f800001u, 0x00000001u}) {
    ThreadState expected{}, actual{};
    for (unsigned reg = 0; reg < 31; ++reg) actual.cpu.x[reg] = 37 + reg;
    actual.cpu.v[0] = actual.cpu.v[3] = lanes * 0x3f800000u;
    actual.cpu.v[1] = lanes * input;
    actual.cpu.v[2] = lanes * 0x3f000001u;
    actual.cpu.cached_fpcr = 0x1000000;
    actual.cpu.emulated_fpsr = 0x8000002;
    expected.cpu = actual.cpu;
    auto p = Params(1);
    p.enable_extended_value_ir = false;
    p.enable_fp_bridges = false;
    MachineCode baseline;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(1), &baseline, p)));
    Run(baseline, 1, expected);
    Run(code, 1, actual);
    for (unsigned reg = 0; reg < 31; ++reg) EXPECT_EQ(actual.cpu.x[reg], expected.cpu.x[reg]);
    for (unsigned reg = 0; reg < 32; ++reg) EXPECT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]);
    EXPECT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
    EXPECT_EQ(actual.cpu.insn_addr, Pc(1) + size);
  }
}

TEST_F(PersistentCodeCacheTest, BranchLinkRebindsReturnAddressAndDistantExitPc) {
  Source({0x94000400});  // bl .+4096, outside the small-PC-exit encoding.
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  MachineCode code;
  size_t size;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  ThreadState state{};
  Run(code, 1, state);
  EXPECT_EQ(state.cpu.x[30], Pc(1) + 4);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 4096);
}

TEST_F(PersistentCodeCacheTest, GuestPcAdrAndAdrpAreRelocatedWithoutIr) {
  Source({0x10000040, 0x90000001});  // adr x0,.+8; adrp x1,current page.
  auto params = Params();
  params.enable_integer_ir = false;
  PersistentCodeCache cache(cache_dir_);
  Save(cache, params);
  auto next = Params(1);
  next.enable_integer_ir = false;
  MachineCode code;
  size_t size;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), next), next, &code, &size));
  ThreadState state{};
  Run(code, 1, state);
  EXPECT_EQ(state.cpu.x[0], Pc(1) + 8);
  EXPECT_EQ(state.cpu.x[1], Pc(1) & ~uint64_t{4095});
  EXPECT_TRUE(cache.Prepare(Pc(), Params()));
}

TEST_F(PersistentCodeCacheTest, PcRelativeLiteBarriersStayRelocatableInsideMixedIr) {
  // If ADR/ADRP are ever added to IR, relocation provenance must be added to
  // its folded constants and memory addresses before enabling disk persistence.
  EXPECT_FALSE(arm64::DecodeIntegerIR(0x10000000, Pc(), true));
  EXPECT_FALSE(arm64::DecodeIntegerIR(0x90000000, Pc(), true));
  Source({0x10000000, 0x91002001, 0x11000442, 0x11000843, 0x90000004});
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  MachineCode code;
  size_t size;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  ThreadState state{};
  Run(code, 1, state);
  EXPECT_EQ(state.cpu.x[0], Pc(1));
  EXPECT_EQ(state.cpu.x[1], Pc(1) + 8);
  EXPECT_EQ(state.cpu.x[2], 1u);
  EXPECT_EQ(state.cpu.x[3], 3u);
  EXPECT_EQ(state.cpu.x[4], Pc(1) & ~uint64_t{4095});
}

// berberis.pc_relative_addresses computes ADRP pages and the displacements of
// ADRP/ADR + LDR and LDR (literal) at translation time. A record loaded at
// another mapping of the same file, with the same page offset, addresses the
// new mapping's data; the old one is inaccessible.
TEST_F(PersistentCodeCacheTest, PcRelativeAddressesRebindToTheLoadingMapping) {
  const unsigned data = getpagesize() - 64;  // File offset; the code is at 256.
  auto at = [](unsigned i) { return 256u + 4 * i; };
  auto adr = [](uint32_t base, unsigned rd, int64_t delta) {
    return base | ((uint32_t(delta) & 3) << 29) | (((uint32_t(delta) >> 2) & 0x7ffff) << 5) | rd;
  };
  const uint32_t low = data & 4095;
  words_ = {
      adr(0x90000000, 1, int64_t(data >> 12) - int64_t(at(0) >> 12)),  // adrp x1
      0xf9400000u | ((low / 8) << 10) | (1 << 5) | 2,                  // ldr x2, [x1, #lo]
      0x91000000u | (low << 10) | (1 << 5) | 3,                        // add x3, x1, #lo
      0x3dc00000u | (1 << 10) | (3 << 5) | 4,                          // ldr q4, [x3, #16]
      0x58000000u | ((((data + 8) - at(4)) >> 2) << 5) | 5,            // ldr x5, literal
      adr(0x10000000, 6, int64_t(data + 40) - int64_t(at(5))),         // adr x6
      0xf9400000u | (6 << 5) | 7,                                      // ldr x7, [x6]
      0x91000000u | (8 << 10) | (6 << 5) | 8,                          // add x8, x6, #8
  };
  ASSERT_EQ(pwrite(fd_, words_.data(), words_.size() * 4, 256),
            static_cast<ssize_t>(words_.size() * 4));
  uint64_t values[6];
  for (unsigned i = 0; i < 6; ++i) values[i] = 0x0123456789abcdefULL * (i + 1) ^ (i << 7);
  ASSERT_EQ(pwrite(fd_, values, sizeof(values), data - 16), ssize_t(sizeof(values)));
  auto params = Params();
  params.enable_unified_native = params.enable_pc_relative_addresses = true;
  TranslationMetrics metrics;
  params.metrics = &metrics;
  PersistentCodeCache cache(cache_dir_);
  Save(cache, params);
  ASSERT_GT(metrics.unified_native_regions, 0u);
  MachineCode code;
  size_t size;
  params.end_pc = Pc(1) + words_.size() * 4;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), params), params, &code, &size));
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_NONE), 0);
  ThreadState state{};
  Run(code, 1, state);
  EXPECT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ | PROT_EXEC), 0);
  const uint64_t base = ToGuestAddr(maps_[1]);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + words_.size() * 4);
  EXPECT_EQ(state.cpu.x[1], (base + data) & ~uint64_t{4095});
  EXPECT_EQ(state.cpu.x[2], values[2]);
  EXPECT_EQ(state.cpu.x[3], base + data);
  EXPECT_TRUE(state.cpu.v[4] == ((__uint128_t{values[5]} << 64) | values[4]));
  EXPECT_EQ(state.cpu.x[5], values[3]);
  EXPECT_EQ(state.cpu.x[6], base + data + 40);
  EXPECT_EQ(state.cpu.x[7], 0u);  // Past the values: the zero end of the file.
  EXPECT_EQ(state.cpu.x[8], base + data + 48);
}

TEST_F(PersistentCodeCacheTest, LiteralLoadsRebindDataAddressesAndRecoveryPoints) {
  // Each literal points at the same 16-byte constant, 128 bytes after Pc().
  Source({0x18000400, 0x580003e1, 0x980003c2, 0x1c0003a3, 0x5c000384, 0x9c000365});
  const uint64_t literal[2] = {0xfedcba9887654321ULL, 0x123456789abcdef0ULL};
  ASSERT_EQ(pwrite(fd_, literal, sizeof(literal), 256 + 128), ssize_t(sizeof(literal)));
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  MachineCode code;
  size_t size;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  // Stale literal addresses must fault rather than accidentally reading an
  // identical constant from the original mapping.
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_NONE), 0);
  ThreadState state{};
  memset(state.cpu.v, 0xaa, sizeof(state.cpu.v));
  Run(code, 1, state);
  EXPECT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ | PROT_EXEC), 0);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + words_.size() * 4);
  EXPECT_EQ(state.cpu.x[0], 0x87654321u);
  EXPECT_EQ(state.cpu.x[1], literal[0]);
  EXPECT_EQ(state.cpu.x[2], 0xffffffff87654321ULL);
  EXPECT_TRUE(state.cpu.v[3] == __uint128_t{0x87654321u});
  EXPECT_TRUE(state.cpu.v[4] == __uint128_t{literal[0]});
  EXPECT_TRUE(state.cpu.v[5] == ((__uint128_t{literal[1]} << 64) | literal[0]));
}

TEST_F(PersistentCodeCacheTest, AesTablesRebindAndMatchInterpreter) {
  Source({0x4e284820, 0x4e286800});  // aese v0.16b,v1.16b; aesmc v0.16b,v0.16b
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  MachineCode code;
  size_t size;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  ThreadState expected{}, actual{};
  expected.cpu.v[0] = (__uint128_t{0x0123456789abcdef} << 64) | 0x76543210fedcba98;
  expected.cpu.v[1] = (__uint128_t{0xdeadbeefcafebabe} << 64) | 0xa55aa55a;
  actual.cpu = expected.cpu;
  for (unsigned i = 0; i < words_.size(); ++i) {
    expected.cpu.insn_addr = Pc(1) + i * 4;
    InterpretInsn(&expected);
  }
  Run(code, 1, actual);
  EXPECT_TRUE(expected.cpu.v[0] == actual.cpu.v[0]);
}

TEST_F(PersistentCodeCacheTest, Coverage3BranchesAndFpStateSurviveRelocation) {
  Source({0x5e180420,
          0x4e023820,
          0x6f08a420,
          0x2e228020,
          0x0ee2e020,
          0x1e624020,
          0x0e616820,
          0x0e617820,
          0x1e21c020,
          0x1e18c429});
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  MachineCode code;
  size_t size;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_NONE), 0);
  for (uint64_t bits :
       {uint64_t{0x380fffffffffffff}, uint64_t{0x7ff0000000000001}, uint64_t{0x400800003fc00000}})
    for (unsigned control = 0; control < 16; ++control) {
      ThreadState expected{}, actual{};
      expected.cpu.v[1] = (__uint128_t{bits} << 64) | bits;
      expected.cpu.v[2] = (__uint128_t{0xfedcba9876543210} << 64) | 0x87654321;
      expected.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
      expected.cpu.emulated_fpsr = 0x08000002;
      actual.cpu = expected.cpu;
      for (unsigned i = 0; i < words_.size(); ++i) {
        expected.cpu.insn_addr = Pc(1) + i * 4;
        InterpretInsn(&expected);
      }
      Run(code, 1, actual);
      EXPECT_EQ(memcmp(expected.cpu.v, actual.cpu.v, sizeof(actual.cpu.v)), 0);
      EXPECT_EQ(memcmp(expected.cpu.x, actual.cpu.x, sizeof(actual.cpu.x)), 0);
      EXPECT_EQ(expected.cpu.emulated_fpsr, actual.cpu.emulated_fpsr);
    }
  EXPECT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ | PROT_EXEC), 0);
}

TEST_F(PersistentCodeCacheTest, RestoresMemoryRecoveryOffsetsAndValues) {
  Source({0xf9400001, 0xf9000401});  // ldr x1,[x0]; str x1,[x0,#8]
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  MachineCode code;
  size_t size;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  ASSERT_EQ(code.relocations().size(), 2u);
  ScopedExecRegion exec(&code);
  for (const auto& rel : code.relocations()) {
    uintptr_t start = reinterpret_cast<uintptr_t>(exec.get());
    auto found = exec.recovery_map().find(start + rel.pc);
    ASSERT_NE(found, exec.recovery_map().end());
    EXPECT_EQ(found->second, start + rel.data);
  }
  std::array<uint64_t, 2> data{0xfeed12345678, 0};
  ThreadState state{};
  state.cpu.x[0] = ToGuestAddr(data.data());
  Run(code, 1, state);
  EXPECT_EQ(data[0], data[1]);
  EXPECT_EQ(state.cpu.x[1], data[0]);
}

uintptr_t snapshot_fault_pc, snapshot_recovery_pc;
ThreadState* snapshot_state;
uint64_t snapshot_stale_x0;
volatile sig_atomic_t snapshot_fault_seen;
void RecoverCachedSnapshot(int sig, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  if (uc->uc_mcontext.sc_pc != snapshot_fault_pc) _exit(128 + sig);
  snapshot_stale_x0 = snapshot_state->cpu.x[0];
  snapshot_fault_seen = 1;
  uc->uc_mcontext.sc_pc = snapshot_recovery_pc;
}

TEST_F(PersistentCodeCacheTest, DiskReloadRelocatesAndExecutesDirtyFaultSnapshot) {
  Source({0x91000400, 0x91000800, 0x4e218400, 0x4e218400, 0xf9400142, 0x91000400, 0x4e218400});
  TranslationMetrics metrics;
  auto params = Params();
  params.metrics = &metrics;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  ASSERT_EQ(metrics.recovery_snapshots, 1u);
  PersistentCodeCache reader(cache_dir_);
  auto ticket = reader.Prepare(Pc(1), Params(1));
  MachineCode code;
  size_t size;
  if (!reader.Load(ticket, Params(1), &code, &size)) {
    reader.WaitForIdle();
    ASSERT_TRUE(LoadResident(reader, ticket, Params(1), &code, &size));
  }
  ASSERT_EQ(code.relocations().size(), 1u);
  ScopedExecRegion exec(&code);
  ASSERT_EQ(exec.recovery_map().size(), 1u);
  snapshot_fault_pc = exec.recovery_map().begin()->first;
  snapshot_recovery_pc = exec.recovery_map().begin()->second;
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_NONE), 0);
  ThreadState state{};
  state.cpu.x[0] = 11;
  state.cpu.x[2] = 77;
  state.cpu.x[10] = ToGuestAddr(maps_[0]);
  state.cpu.v[0] = 3;
  state.cpu.v[1] = 7;
  state.cpu.insn_addr = Pc(1);
  SetResidence(state, kOutsideGeneratedCode);
  snapshot_state = &state;
  snapshot_fault_seen = 0;
  struct sigaction action{}, previous{};
  action.sa_sigaction = RecoverCachedSnapshot;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  EXPECT_EQ(snapshot_fault_seen, 1);
  EXPECT_EQ(snapshot_stale_x0, 11u);
  EXPECT_EQ(state.cpu.x[0], 14u);
  EXPECT_EQ(state.cpu.x[2], 77u);
  EXPECT_TRUE(state.cpu.v[0] == 17u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 16);
  EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
}

TEST_F(PersistentCodeCacheTest, BindsDispatchTableAndNewInvocationCounter) {
  Source({0xd65f03c0});  // ret
  uint32_t old_counter = 999, new_counter = 777;
  auto params = Params();
  params.enable_self_profiling = true;
  params.counter_location = &old_counter;
  params.allow_dispatch = true;
  PersistentCodeCache cache(cache_dir_);
  Save(cache, params);
  auto next = params;
  next.end_pc = Pc(1) + 4;
  next.counter_location = &new_counter;
  MachineCode code, expected;
  size_t size;
  old_counter = 88;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), next), next, &code, &size));
  EXPECT_EQ(new_counter, 0u);
  EXPECT_EQ(old_counter, 88u);
  expected.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(1), &expected, next)));
  ASSERT_EQ(code.install_size(), expected.install_size());
  EXPECT_EQ(memcmp(code.AddrAs<uint8_t>(0), expected.AddrAs<uint8_t>(0), code.install_size()), 0);
}

TEST_F(PersistentCodeCacheTest, RebindsDirectDispatchSlot) {
  Source({0x14000020});  // b .+128
  auto params = Params();
  params.allow_dispatch = true;
  PersistentCodeCache cache(cache_dir_);
  Save(cache, params);
  auto next = params;
  next.end_pc = Pc(1) + 4;
  MachineCode code, expected;
  size_t size;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), next), next, &code, &size));
  expected.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(1), &expected, next)));
  ASSERT_EQ(code.install_size(), expected.install_size());
  EXPECT_EQ(memcmp(code.AddrAs<uint8_t>(0), expected.AddrAs<uint8_t>(0), code.install_size()), 0);
}

TEST_F(PersistentCodeCacheTest, RejectsChangedOptionsSourceAndFileVersion) {
  Source({0x11000400});
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  auto changed = Params();
  changed.enable_lbt = !changed.enable_lbt;
  MachineCode code;
  size_t size;
  EXPECT_FALSE(cache.Load(cache.Prepare(Pc(), changed), changed, &code, &size));
  const auto original = cache.Prepare(Pc(), Params());
  for (auto member : {&LiteTranslateParams::enable_value_ir,
                      &LiteTranslateParams::enable_extended_value_ir,
                      &LiteTranslateParams::enable_value_cse,
                      &LiteTranslateParams::enable_value_splitting,
                      &LiteTranslateParams::enable_loop_joins,
                      &LiteTranslateParams::enable_fp_bridges,
                      &LiteTranslateParams::enable_fast_value_analysis,
                      &LiteTranslateParams::enable_expanded_value_ops,
                      &LiteTranslateParams::enable_unified_fp_values,
                      &LiteTranslateParams::enable_fp_value_preservation,
                      &LiteTranslateParams::enable_value_edge_moves,
                      &LiteTranslateParams::enable_compact_dispatch,
                      &LiteTranslateParams::enable_return_cache,
                      &LiteTranslateParams::enable_simd_ir,
                      &LiteTranslateParams::enable_fp_ir,
                      &LiteTranslateParams::enable_fp_spans,
                      &LiteTranslateParams::enable_fp_guard_reuse,
                      &LiteTranslateParams::enable_deferred_writeback,
                      &LiteTranslateParams::enable_recovery_snapshots}) {
    changed = Params();
    changed.*member = !(changed.*member);
    const auto variant = cache.Prepare(Pc(), changed);
    EXPECT_NE(original.key, variant.key);
    EXPECT_NE(original.configuration, variant.configuration);
  }
  auto stale = cache.Prepare(Pc(), Params());
  Source({0x11000800});
  EXPECT_FALSE(cache.Load(stale, Params(), &code, &size));
  EXPECT_FALSE(cache.Load(cache.Prepare(Pc(), Params()), Params(), &code, &size));
  // Identical source bytes with a new inode/version still require a fresh
  // record.
  Source({0x11000400});
  EXPECT_FALSE(cache.Load(cache.Prepare(Pc(), Params()), Params(), &code, &size));
  EXPECT_EQ(code.install_size(), 0u);
}

TEST_F(PersistentCodeCacheTest, RejectsWritableAnonymousAndPrivatelyModifiedPages) {
  Source({0x11000400});
  PersistentCodeCache cache(cache_dir_);
  auto params = Params();
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ | PROT_WRITE | PROT_EXEC), 0);
  auto ticket = cache.Prepare(Pc(), params);
  MachineCode code;
  code.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &code, params)));
  cache.Store(ticket, code, 4);
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 0u);
  *ToHostAddr<uint32_t>(Pc()) = 0x11000800;
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ | PROT_EXEC), 0);
  ticket = cache.Prepare(Pc(), params);
  MachineCode altered;
  altered.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &altered, params)));
  cache.Store(ticket, altered, 4);
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 0u);
  munmap(maps_[0], getpagesize());
  maps_[0] =
      mmap(nullptr, getpagesize(), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(maps_[0], MAP_FAILED);
  memcpy(ToHostAddr<void>(Pc()), words_.data(), 4);
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ | PROT_EXEC), 0);
  params = Params();
  ticket = cache.Prepare(Pc(), params);
  MachineCode anonymous;
  anonymous.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &anonymous, params)));
  cache.Store(ticket, anonymous, 4);
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 0u);
}

TEST_F(PersistentCodeCacheTest, InvalidationCancelsSaveAndLoadAndNormalPublication) {
  Source({0x11000400, 0x11000400});
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  auto ticket = cache.Prepare(Pc(), Params());
  auto* translation = TranslationCache::GetInstance();
  auto* entry = translation->AddAndLockForTranslation(Pc(), 0);
  ASSERT_NE(entry, nullptr);
  translation->InvalidateGuestRange(Pc() + 4, Pc() + 8);
  MachineCode loaded;
  size_t size;
  EXPECT_FALSE(cache.Load(ticket, Params(), &loaded, &size));
  MachineCode compiled;
  compiled.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &compiled, Params())));
  cache.Store(ticket, compiled, 8);
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 1u);
  translation->SetTranslatedAndUnlock(
      Pc(), entry, 8, GuestCodeEntry::Kind::kLiteTranslated, {kEntryInterpret, 0});
  EXPECT_EQ(translation->GetHostCodePtr(Pc())->load(), kEntryNotTranslated);
}

TEST_F(PersistentCodeCacheTest, RejectsCorruptTruncatedSymlinkAndNonPrivateShards) {
  Source({0x11000400});
  {
    PersistentCodeCache cache(cache_dir_);
    Save(cache, Params());
  }
  std::string path = ShardFile();
  ASSERT_FALSE(path.empty());
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  struct stat st{};
  ASSERT_EQ(fstat(fd, &st), 0);
  std::vector<uint8_t> original(st.st_size);
  ASSERT_EQ(read(fd, original.data(), original.size()), static_cast<ssize_t>(original.size()));
  auto expect_miss = [&] {
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    MachineCode code;
    size_t size;
    EXPECT_FALSE(reader.Load(reader.Prepare(Pc(), Params()), Params(), &code, &size));
  };
  uint8_t altered = original.back() ^ 0x40;
  ASSERT_EQ(pwrite(fd, &altered, 1, original.size() - 1), 1);
  expect_miss();
  ASSERT_EQ(ftruncate(fd, 17), 0);
  expect_miss();
  ASSERT_EQ(pwrite(fd, original.data(), original.size(), 0), static_cast<ssize_t>(original.size()));
  ASSERT_EQ(fchmod(fd, 0644), 0);
  expect_miss();
  close(fd);
  ASSERT_EQ(unlink(path.c_str()), 0);
  ASSERT_EQ(symlink(file_.c_str(), path.c_str()), 0);
  expect_miss();
}

TEST_F(PersistentCodeCacheTest, SharedVmChildCannotReplaceRuntimeCache) {
  // Isolate process-global configuration and cache lifetime from other tests.
  pid_t isolated = fork();
  ASSERT_GE(isolated, 0);
  if (isolated == 0) {
    alarm(15);
    setenv("BERBERIS_CODE_CACHE", "1", 1);
    setenv("BERBERIS_CODE_CACHE_DIR", cache_dir_.c_str(), 1);
    auto* parent = GetPersistentCodeCache();
    if (!parent) _exit(1);
    parent->WaitForIdle();
    std::vector<char> stack(128 * 1024);
    pid_t shared = clone(
        [](void*) -> int {
          // Do not create an orphan worker with the old buggy factory. The
          // disabled child still replaces the global slot in that version.
          setenv("BERBERIS_CODE_CACHE", "0", 1);
          if (GetPersistentCodeCache()) return 2;
          StopPersistentCodeCacheForGuestExit();
          return 0;
        },
        stack.data() + stack.size(),
        CLONE_VM | CLONE_VFORK | SIGCHLD,
        nullptr);
    int status;
    if (shared < 0 || waitpid(shared, &status, 0) != shared || status) _exit(3);
    setenv("BERBERIS_CODE_CACHE", "1", 1);
    if (GetPersistentCodeCache() != parent) _exit(4);
    pid_t copied = fork();
    if (copied == 0) {
      alarm(10);
      auto* child = GetPersistentCodeCache();
      if (!child || child == parent) _exit(5);
      child->WaitForIdle();
      child->StopAndJoin();
      _exit(0);
    }
    if (copied < 0 || waitpid(copied, &status, 0) != copied || status) _exit(6);
    if (GetPersistentCodeCache() != parent) _exit(7);
    parent->StopAndJoin();
    _exit(0);
  }
  int status;
  ASSERT_EQ(waitpid(isolated, &status, 0), isolated);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST_F(PersistentCodeCacheTest, ForkChildDoesNotTouchInheritedWorkerLocks) {
  Source({0x11000400});
  PersistentCodeCache parent(cache_dir_);
  Save(parent, Params());
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (child == 0) {
    alarm(10);
    // The inherited explicit object is inert. The runtime getter constructs
    // new per-PID state; a fresh cache can load the parent's completed record.
    if (parent.Prepare(Pc(), Params())) _exit(1);
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    MachineCode code;
    size_t size;
    _exit(reader.Load(reader.Prepare(Pc(1), Params(1)), Params(1), &code, &size) ? 0 : 2);
  }
  int status;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  MachineCode code;
  size_t size;
  EXPECT_TRUE(LoadResident(parent, parent.Prepare(Pc(), Params()), Params(), &code, &size));
}

TEST_F(PersistentCodeCacheTest, AcceptsHostReadOnlyGuestExecutableMappingAndExpiresProof) {
  Source({0x11000400});
  auto* shadow = GuestMapShadow::GetInstance();
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ), 0);
  shadow->SetExecutable(ToGuestAddr(maps_[0]), getpagesize());
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  {
    MachineCode code;
    size_t size;
    ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(), Params()), Params(), &code, &size));
  }
  // Mirror MprotectForGuest: the host loses execute permission, guest X is
  // tracked separately. Making the page writable invalidates the cached proof.
  ASSERT_EQ(mprotect(maps_[0], getpagesize(), PROT_READ | PROT_WRITE), 0);
  shadow->SetExecutable(ToGuestAddr(maps_[0]), getpagesize());
  MachineCode code;
  size_t size;
  EXPECT_FALSE(cache.Load(cache.Prepare(Pc(), Params()), Params(), &code, &size));
  shadow->ClearExecutable(ToGuestAddr(maps_[0]), getpagesize());
}

TEST_F(PersistentCodeCacheTest, ValidChecksumCannotAuthorizeMalformedMetadata) {
  Source({0xf9400001, 0x94000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  std::string path = ShardFile();
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  struct stat st{};
  ASSERT_EQ(fstat(fd, &st), 0);
  std::vector<uint8_t> original(st.st_size);
  ASSERT_EQ(read(fd, original.data(), original.size()), static_cast<ssize_t>(original.size()));
  auto raw = RawRecord(original);
  ASSERT_FALSE(raw.empty());
  auto number = [&](size_t offset) { return Number(raw, offset); };
  size_t key_length = 8, source_length = key_length + 8 + number(key_length);
  size_t identity_length = source_length + 8 + number(source_length);
  size_t code_length = identity_length + 8 + number(identity_length);
  size_t guest_size = code_length + 8 + number(code_length);
  size_t ref_count = guest_size + 8, first_ref = ref_count + 8;
  size_t recovery_count = first_ref + number(ref_count) * 24;
  ASSERT_GT(number(ref_count), 0u);
  ASSERT_GT(number(recovery_count), 0u);
  std::vector<std::pair<size_t, uint64_t>> changes{{0, 0},
                                                   {key_length, UINT64_MAX},
                                                   {source_length, 1025},
                                                   {code_length, UINT64_MAX},
                                                   {guest_size, 0},
                                                   {guest_size, 3},
                                                   {ref_count, UINT64_MAX},
                                                   {first_ref, UINT64_MAX},
                                                   {first_ref + 8, 99},
                                                   {recovery_count, UINT64_MAX},
                                                   {recovery_count + 8, UINT64_MAX},
                                                   {recovery_count + 16, 3}};
  for (auto [offset, value] : changes) {
    SCOPED_TRACE(offset);
    auto damaged = raw;
    for (unsigned i = 0; i < 8; ++i) damaged[offset + i] = value >> (8 * i);
    SHA256(damaged.data(),
           damaged.size() - SHA256_DIGEST_LENGTH,
           damaged.data() + damaged.size() - SHA256_DIGEST_LENGTH);
    ReplaceFile(fd, Repack(original, damaged));
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    MachineCode code;
    size_t size;
    EXPECT_FALSE(reader.Load(reader.Prepare(Pc(), Params()), Params(), &code, &size));
    EXPECT_EQ(code.install_size(), 0u);
  }
  // Oversized disk shards are rejected before allocating their contents.
  ASSERT_EQ(ftruncate(fd, 256 * 1024 + 1), 0);
  {
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    MachineCode code;
    size_t size;
    EXPECT_FALSE(reader.Load(reader.Prepare(Pc(), Params()), Params(), &code, &size));
  }
  close(fd);
}

TEST_F(PersistentCodeCacheTest, ConcurrentProducersPersistWholeRecords) {
  Source({0x11000400, 0x11000801});
  PersistentCodeCache cache(cache_dir_);
  auto ticket = cache.Prepare(Pc(), Params());
  MachineCode code;
  code.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &code, Params())));
  std::vector<std::thread> producers;
  for (unsigned i = 0; i < 4; ++i)
    producers.emplace_back([&] {
      for (unsigned j = 0; j < 40; ++j) cache.Store(ticket, code, 8);
    });
  for (auto& thread : producers) thread.join();
  cache.WaitForIdle();
  EXPECT_GT(cache.stats().written, 0u);
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  MachineCode loaded;
  size_t size;
  EXPECT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), Params(1)), Params(1), &loaded, &size));
}

TEST_F(PersistentCodeCacheTest, PrefixKeepsFullAnalysisWindowDependency) {
  Source({0x11000400, 0xd4200000});  // add w0,w0,1; BRK (intentional trap boundary).
  PersistentCodeCache cache(cache_dir_);
  auto ticket = cache.Prepare(Pc(), Params());
  MachineCode attempted;
  auto [ok, stop] = TryLiteTranslateRegion(Pc(), &attempted, Params());
  ASSERT_FALSE(ok);
  ASSERT_EQ(stop, Pc() + 4);
  auto prefix = Params();
  prefix.end_pc = stop;
  MachineCode code;
  code.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &code, prefix)));
  // Like Save(), require an admitted write before checking the persisted
  // dependency. The initial catalog scan may contend with nonblocking Store.
  // Retry only counted admission drops, never rejected metadata or disk errors.
  cache.WaitForIdle();
  for (unsigned attempt = 0; attempt < 64; ++attempt) {
    const auto before = cache.stats();
    cache.Store(ticket, code, 4);
    const auto after = cache.stats();
    ASSERT_EQ(after.rejected, before.rejected);
    if (after.queued == before.queued + 1) break;
    ASSERT_EQ(after.queued, before.queued);
    ASSERT_EQ(after.dropped, before.dropped + 1);
    std::this_thread::yield();
  }
  cache.WaitForIdle();
  ASSERT_EQ(cache.stats().written, 1u);
  MachineCode loaded;
  size_t size;
  ASSERT_TRUE(LoadResident(cache, cache.Prepare(Pc(1), Params(1)), Params(1), &loaded, &size));
  EXPECT_EQ(size, 4u);
  ThreadState state{};
  Run(loaded, 1, state);
  EXPECT_EQ(state.cpu.x[0], 1u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 4);
  Source({0x11000400, 0xd503201f});
  MachineCode stale;
  EXPECT_FALSE(cache.Load(cache.Prepare(Pc(), Params()), Params(), &stale, &size));
}

TEST_F(PersistentCodeCacheTest, StopsAndResumesWriterWithoutLosingLoadedCode) {
  Source({0x11000400});
  PersistentCodeCacheOptions options;
  options.skip_unchanged = false;  // The restarted writer stores the same record.
  PersistentCodeCache cache(cache_dir_, options);
  Save(cache, Params());
  cache.RequestStop();
  cache.WaitForIdle();
  auto ticket = cache.Prepare(Pc(), Params());  // Restarts an exited writer.
  MachineCode code;
  code.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &code, Params())));
  // The restarted worker's catalog scan may hold the mutex: retry only a
  // counted admission drop (failed once in the full suite, 2026-11-14 and
  // 2026-12-11).
  ASSERT_NO_FATAL_FAILURE(QueueTicket(cache, ticket, code, 4));
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 2u);
  MachineCode loaded;
  size_t size;
  EXPECT_TRUE(LoadResident(cache, ticket, Params(), &loaded, &size));
}

TEST_F(PersistentCodeCacheTest, RawGuestForkDoesNotInheritCacheFileLocks) {
  InitBerberis();
  Source({0x11000400});
  // Both processes store the record already on disk and must still write it:
  // the parent's writer holds the file lock at the fork, the child takes it.
  PersistentCodeCacheOptions options;
  options.skip_unchanged = false;
  PersistentCodeCache parent(cache_dir_, options);
  Save(parent, Params());
  auto ticket = parent.Prepare(Pc(), Params());
  MachineCode code;
  code.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &code, Params())));
  for (unsigned i = 0; i < 32; ++i) parent.Store(ticket, code, 4);
  pid_t pid = CloneGuestThread(GetCurrentGuestThread(), SIGCHLD, 0, 0, 0, 0);
  ASSERT_GE(pid, 0);
  if (pid == 0) {
    alarm(10);
    PersistentCodeCache child(cache_dir_, options);
    child.WaitForIdle();
    auto child_ticket = child.Prepare(Pc(), Params());
    child.Store(child_ticket, code, 4);
    child.WaitForIdle();
    _exit(child.stats().written ? 0 : 1);
  }
  int status;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  parent.WaitForIdle();
}

TEST_F(PersistentCodeCacheTest, LastGuestExitPreservesNonzeroStatusWithWorker) {
  InitBerberis();
  for (int expected : {0, 7, 127}) {
    pid_t pid = CloneGuestThread(GetCurrentGuestThread(), SIGCHLD, 0, 0, 0, 0);
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      alarm(10);
      setenv("BERBERIS_CODE_CACHE", "1", 1);
      setenv("BERBERIS_CODE_CACHE_DIR", cache_dir_.c_str(), 1);
      auto* cache = GetPersistentCodeCache();
      if (!cache) _exit(99);
      cache->WaitForIdle();
      ExitCurrentThread(expected);
      _exit(98);
    }
    int status;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), expected);
  }
}

TEST_F(PersistentCodeCacheTest, RestartsAfterSynchronousExitDrain) {
  Source({0x11000400});
  PersistentCodeCacheOptions options;
  options.skip_unchanged = false;  // The restarted writer stores the same record.
  PersistentCodeCache cache(cache_dir_, options);
  Save(cache, Params());
  cache.StopAndJoin();
  cache.StopAndJoin();
  auto ticket = cache.Prepare(Pc(), Params());
  MachineCode code;
  code.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(), &code, Params())));
  // Resume starts an asynchronous catalog scan. Store explicitly allows an
  // admission drop while that worker owns the mutex; require an accepted job
  // before testing the exit drain, and retry only a counted admission drop.
  bool admitted = false;
  for (unsigned attempt = 0; attempt < 64 && !admitted; ++attempt) {
    const auto before = cache.stats();
    cache.Store(ticket, code, 4);
    const auto after = cache.stats();
    ASSERT_EQ(after.rejected, before.rejected);
    admitted = after.queued == before.queued + 1;
    if (!admitted) {
      ASSERT_EQ(after.queued, before.queued);
      ASSERT_EQ(after.dropped, before.dropped + 1);
      std::this_thread::yield();
    }
  }
  ASSERT_TRUE(admitted);
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 2u);
  cache.StopAndJoin();
}

TEST_F(PersistentCodeCacheTest, ReportsWarmLoadAndCompileCost) {
  words_.assign(64, 0x11000400);
  ASSERT_EQ(pwrite(fd_, words_.data(), words_.size() * 4, 256),
            static_cast<ssize_t>(words_.size() * 4));
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  std::vector<uint64_t> compile, load;
  for (unsigned i = 0; i < 101; ++i) {
    auto start = std::chrono::steady_clock::now();
    MachineCode translated;
    auto result = TryLiteTranslateRegion(Pc(), &translated, Params());
    auto mid = std::chrono::steady_clock::now();
    MachineCode loaded;
    size_t size;
    bool hit = cache.Load(cache.Prepare(Pc(), Params()), Params(), &loaded, &size);
    auto end = std::chrono::steady_clock::now();
    ASSERT_TRUE(std::get<0>(result));
    ASSERT_TRUE(hit);
    compile.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(mid - start).count());
    load.push_back(std::chrono::duration_cast<std::chrono::nanoseconds>(end - mid).count());
  }
  std::sort(compile.begin(), compile.end());
  std::sort(load.begin(), load.end());
  printf("CACHE_TIMING {\"compile_ns\":%llu,\"load_ns\":%llu}\n",
         static_cast<unsigned long long>(compile[50]),
         static_cast<unsigned long long>(load[50]));
}

TEST_F(PersistentCodeCacheTest, CompressesRecordsOffThreadAndReusesThem) {
  words_.assign(64, 0x11000400);
  ASSERT_EQ(pwrite(fd_, words_.data(), words_.size() * 4, 256),
            static_cast<ssize_t>(words_.size() * 4));
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
    auto stats = writer.stats();
    EXPECT_GT(stats.raw_bytes, 0u);
    EXPECT_LT(stats.packed_bytes * 2, stats.raw_bytes);
  }
  auto bytes = FileBytes(ShardFile());
  ASSERT_GE(bytes.size(), 360u);
  EXPECT_LT(Number(bytes, 128), Number(bytes, 136));
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  EXPECT_EQ(reader.stats().prewarmed, 1u);
  MachineCode code;
  size_t size;
  ASSERT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
  ThreadState state{};
  Run(code, 1, state);
  EXPECT_EQ(state.cpu.x[0], 64u);
}

TEST_F(PersistentCodeCacheTest, DemandReadDoesNotRequireStartupPrewarming) {
  Source({0x11000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  EXPECT_EQ(reader.stats().resident_records, 0u);
  EXPECT_FALSE(LoadVariant(reader, 0));
  reader.WaitForIdle();
  EXPECT_TRUE(LoadVariant(reader, 0));
  EXPECT_EQ(reader.stats().read_requests, 1u);
  EXPECT_EQ(reader.stats().disk_hits, 1u);
  EXPECT_EQ(reader.stats().prewarmed, 0u);
}

TEST_F(PersistentCodeCacheTest, EmptyCatalogAvoidsDiskReadsForColdCode) {
  Source({0x11000400});
  PersistentCodeCache cache(cache_dir_);
  cache.WaitForIdle();
  for (unsigned i = 0; i < 100; ++i) EXPECT_FALSE(LoadVariant(cache, i));
  EXPECT_EQ(cache.stats().read_requests, 0u);
}

TEST_F(PersistentCodeCacheTest, ReadIndexReusesValidatedShardWithinSeparateBudget) {
  Source({0x11000400});
  std::vector<unsigned> variants;
  {
    PersistentCodeCache writer(cache_dir_);
    writer.WaitForIdle();
    variants = SameShardVariants(writer, 4);
    ASSERT_EQ(variants.size(), 4u);
    for (unsigned v : variants) {
      SaveVariant(writer, v);
      writer.WaitForIdle();
    }
    ASSERT_EQ(writer.stats().written, variants.size());
  }
  for (size_t budget : {size_t{0}, size_t{64}, size_t{4096}}) {
    PersistentCodeCacheOptions options;
    options.prewarm = false;
    options.read_index_bytes = budget;
    PersistentCodeCache reader(cache_dir_, options);
    reader.WaitForIdle();
    for (unsigned v : variants) {
      EXPECT_FALSE(LoadVariant(reader, v));
      reader.WaitForIdle();
      ASSERT_TRUE(LoadVariant(reader, v));
      EXPECT_LE(reader.stats().read_index_bytes, budget);
      EXPECT_LE(reader.stats().resident_bytes, options.memory_bytes);
    }
    auto stats = reader.stats();
    EXPECT_EQ(stats.read_catalog_parses, budget == 4096 ? 1u : 4u);
    EXPECT_EQ(stats.read_catalog_reuses, budget == 4096 ? 3u : 0u);
    EXPECT_EQ(stats.disk_hits, 4u);
  }
}

TEST_F(PersistentCodeCacheTest, ReadIndexRevalidatesRenameAppendAndRestoredMtime) {
  Source({0x11000400});
  std::vector<unsigned> variants;
  {
    PersistentCodeCache writer(cache_dir_);
    writer.WaitForIdle();
    variants = SameShardVariants(writer, 4);
    ASSERT_EQ(variants.size(), 4u);
    for (unsigned v : variants) {
      SaveVariant(writer, v);
      writer.WaitForIdle();
    }
    ASSERT_EQ(writer.stats().written, variants.size());
  }
  const auto path = ShardFile();
  const auto original = FileBytes(path);
  for (unsigned mutation = 0; mutation < 4; ++mutation) {
    int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
    ASSERT_GE(fd, 0);
    ReplaceFile(fd, original);
    close(fd);
    PersistentCodeCacheOptions options;
    options.prewarm = false;
    PersistentCodeCache reader(cache_dir_, options);
    reader.WaitForIdle();
    EXPECT_FALSE(LoadVariant(reader, variants[0]));
    reader.WaitForIdle();
    ASSERT_TRUE(LoadVariant(reader, variants[0]));
    ASSERT_EQ(reader.stats().read_catalog_parses, 1u);
    struct stat before{};
    ASSERT_EQ(stat(path.c_str(), &before), 0);
    if (mutation == 0) {
      const auto replacement = cache_dir_ + "/replacement";
      fd = open(replacement.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
      ASSERT_GE(fd, 0);
      ReplaceFile(fd, original);
      close(fd);
      ASSERT_EQ(rename(replacement.c_str(), path.c_str()), 0);
    } else {
      fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
      ASSERT_GE(fd, 0);
      if (mutation == 1) {
        // A torn append is ignored, but its changed file length must invalidate
        // the cached directory just like a complete append.
        const uint64_t tail = 0;
        ASSERT_EQ(pwrite(fd, &tail, sizeof(tail), original.size()), static_cast<ssize_t>(sizeof(tail)));
      } else if (mutation == 2) {
        // Same size and restored mtime: ctime must still invalidate the index.
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
        auto corrupt = original;
        corrupt[56] ^= 1;
        ReplaceFile(fd, corrupt);
        struct timespec times[] = {before.st_atim, before.st_mtim};
        ASSERT_EQ(futimens(fd, times), 0);
      } else {
        ASSERT_EQ(ftruncate(fd, 0), 0);
      }
      close(fd);
    }
    EXPECT_FALSE(LoadVariant(reader, variants[1]));
    reader.WaitForIdle();
    EXPECT_EQ(reader.stats().read_catalog_parses, 2u);
    if (mutation < 2) {
      EXPECT_TRUE(LoadVariant(reader, variants[1]));
    } else {
      // Corrupt/truncated catalogs cannot be bypassed by stale locations.
      EXPECT_EQ(reader.stats().disk_hits, 1u);
      fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
      ASSERT_GE(fd, 0);
      ReplaceFile(fd, original);
      close(fd);
      EXPECT_FALSE(LoadVariant(reader, variants[1]));
      reader.WaitForIdle();
      EXPECT_TRUE(LoadVariant(reader, variants[1]));
      EXPECT_EQ(reader.stats().read_catalog_parses, 3u);
    }
  }
}

TEST_F(PersistentCodeCacheTest, ReadIndexDemandBenchmark) {
  if (!getenv("BERBERIS_CACHE_INDEX_BENCH")) GTEST_SKIP();
  Source({0x11000400});
  std::vector<unsigned> variants;
  {
    PersistentCodeCache writer(cache_dir_);
    writer.WaitForIdle();
    variants = SameShardVariants(writer, 512);
    ASSERT_EQ(variants.size(), 512u);
    MachineCode code;
    code.RecordCodeReferences(true);
    auto params = Params();
    auto [ok, stop] = TryLiteTranslateRegion(Pc(), &code, params);
    ASSERT_TRUE(ok);
    for (unsigned v : variants) {
      auto p = params;
      p.counter_threshold += v;
      QueueTicket(writer, writer.Prepare(Pc(), p), code, stop - Pc());
    }
    writer.WaitForIdle();
    ASSERT_EQ(writer.stats().written, variants.size());
  }
  for (unsigned trial = 0; trial < 6; ++trial) {
    PersistentCodeCacheOptions options;
    options.prewarm = false;
    options.read_index_bytes = trial % 2 ? 8 * 1024 * 1024 : 0;
    PersistentCodeCache reader(cache_dir_, options);
    reader.WaitForIdle();
    auto start = std::chrono::steady_clock::now();
    for (unsigned v : variants) {
      EXPECT_FALSE(LoadVariant(reader, v));
      reader.WaitForIdle();
      ASSERT_TRUE(LoadVariant(reader, v));
    }
    auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                       std::chrono::steady_clock::now() - start)
                       .count();
    auto stats = reader.stats();
    printf(
        "CACHE_INDEX trial=%u budget=%zu us=%lld records=%llu parses=%llu reuses=%llu bytes=%llu\n",
        trial,
        options.read_index_bytes,
        static_cast<long long>(elapsed),
        static_cast<unsigned long long>(stats.disk_hits),
        static_cast<unsigned long long>(stats.read_catalog_parses),
        static_cast<unsigned long long>(stats.read_catalog_reuses),
        static_cast<unsigned long long>(stats.read_index_bytes));
    EXPECT_EQ(stats.disk_hits, variants.size());
    EXPECT_EQ(stats.read_catalog_parses, trial % 2 ? 1u : variants.size());
    EXPECT_EQ(stats.read_catalog_reuses, trial % 2 ? variants.size() - 1 : 0u);
  }
}

TEST_F(PersistentCodeCacheTest, ReadIndexEvictsAcrossShardsWithoutLosingDiskRecords) {
  Source({0x11000400});
  std::vector<unsigned> variants;
  {
    PersistentCodeCache writer(cache_dir_);
    writer.WaitForIdle();
    std::array<bool, 64> seen{};
    auto params = Params();
    MachineCode code;
    code.RecordCodeReferences(true);
    auto [ok, stop] = TryLiteTranslateRegion(Pc(), &code, params);
    ASSERT_TRUE(ok);
    for (unsigned v = 0; v < 1000 && variants.size() < 3; ++v) {
      auto p = params;
      p.counter_threshold += v;
      auto ticket = writer.Prepare(Pc(), p);
      ASSERT_TRUE(ticket);
      unsigned shard = static_cast<unsigned char>(ticket.key[0]) % 64;
      if (seen[shard]) continue;
      seen[shard] = true;
      variants.push_back(v);
      QueueTicket(writer, ticket, code, stop - Pc());
    }
    writer.WaitForIdle();
    ASSERT_EQ(writer.stats().written, 3u);
  }
  size_t charge;
  {
    PersistentCodeCache probe(cache_dir_);
    probe.WaitForIdle();
    ASSERT_EQ(probe.stats().resident_records, 3u);
    charge = probe.stats().resident_bytes / 3;
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  options.memory_bytes = charge;
  options.read_index_bytes = 64;  // One compact location fits; two do not.
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  variants.push_back(variants[0]);
  for (unsigned v : variants) {
    EXPECT_FALSE(LoadVariant(reader, v));
    reader.WaitForIdle();
    ASSERT_TRUE(LoadVariant(reader, v));
    EXPECT_LE(reader.stats().read_index_bytes, options.read_index_bytes);
    EXPECT_LE(reader.stats().resident_records, 1u);
  }
  EXPECT_EQ(reader.stats().read_catalog_parses, 4u);
  EXPECT_EQ(reader.stats().read_catalog_reuses, 0u);
  EXPECT_EQ(reader.stats().disk_hits, 4u);
}

TEST_F(PersistentCodeCacheTest, CompiledWritesDoNotEvictPreviouslyLoadedRecords) {
  Source({0x11000400});
  size_t charge;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
    charge = writer.stats().resident_bytes;
  }
  PersistentCodeCacheOptions options;
  options.memory_bytes = charge * 2;
  PersistentCodeCache cache(cache_dir_, options);
  cache.WaitForIdle();
  ASSERT_TRUE(LoadVariant(cache, 0));
  for (unsigned i = 1; i < 8; ++i) {
    SaveVariant(cache, i);
    cache.WaitForIdle();
    EXPECT_TRUE(LoadVariant(cache, 0)) << i;
    EXPECT_LE(cache.stats().resident_bytes, options.memory_bytes);
  }
  EXPECT_EQ(cache.stats().written, 7u);
  EXPECT_EQ(cache.stats().evicted, 0u);
  // The last compiled record still reaches disk and is available on demand.
  EXPECT_FALSE(LoadVariant(cache, 7));
  cache.WaitForIdle();
  EXPECT_TRUE(LoadVariant(cache, 7));
}

TEST_F(PersistentCodeCacheTest, ResidentLruEvictionLeavesDiskRecordsReusable) {
  Source({0x11000400});
  size_t charge;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
    for (unsigned i = 1; i < 4; ++i) SaveVariant(writer, i);
    writer.WaitForIdle();
  }
  {
    PersistentCodeCache probe(cache_dir_);
    probe.WaitForIdle();
    ASSERT_EQ(probe.stats().resident_records, 4u);
    charge = probe.stats().resident_bytes / 4;
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  options.memory_bytes = charge * 2;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  for (unsigned i : {0u, 1u, 2u, 0u}) {
    EXPECT_FALSE(LoadVariant(reader, i));
    reader.WaitForIdle();
    ASSERT_TRUE(LoadVariant(reader, i));
    EXPECT_LE(reader.stats().resident_bytes, options.memory_bytes);
    EXPECT_LE(reader.stats().resident_records, 2u);
  }
  EXPECT_GE(reader.stats().evicted, 2u);
  EXPECT_EQ(reader.stats().disk_hits, 4u);
}

TEST_F(PersistentCodeCacheTest, HistoryPrioritizesPreviouslyUsedCodeWithinBudget) {
  Source({0x11000400});
  size_t raw_size;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
    raw_size = RawRecord(FileBytes(ShardFile())).size();
    ASSERT_GT(raw_size, 0u);
    for (unsigned i = 1; i < 4; ++i) {
      SaveVariant(writer, i);
      writer.WaitForIdle();
    }
    ASSERT_TRUE(LoadVariant(writer, 0));  // Old insertion, latest actual reuse.
    writer.WaitForIdle();
  }
  PersistentCodeCacheOptions options;
  options.memory_bytes = raw_size * 2 + 512;  // Startup admits exactly one estimate.
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  EXPECT_EQ(reader.stats().prewarmed, 1u);
  EXPECT_EQ(reader.stats().resident_records, 1u);
  EXPECT_LE(reader.stats().resident_bytes, options.memory_bytes);
  EXPECT_TRUE(LoadVariant(reader, 0));
  EXPECT_EQ(reader.stats().read_requests, 0u);
}

TEST_F(PersistentCodeCacheTest, SmallDiskQuotaEvictsOldRecordsAndCountsHistory) {
  Source({0x11000400});
  PersistentCodeCacheOptions options;
  options.disk_bytes = 2 * 1024 * 1024;
  std::vector<unsigned> variants;
  {
    PersistentCodeCache writer(cache_dir_, options);
    unsigned shard = static_cast<unsigned char>(writer.Prepare(Pc(), Params()).key[0]) % 64;
    for (unsigned i = 0; i < 20000 && variants.size() < 64; ++i) {
      auto params = Params();
      params.counter_threshold += i;
      if (static_cast<unsigned char>(writer.Prepare(Pc(), params).key[0]) % 64 != shard) continue;
      variants.push_back(i);
      SaveVariant(writer, i);
      writer.WaitForIdle();
    }
    ASSERT_EQ(variants.size(), 64u);
  }
  auto bytes = FileBytes(ShardFile());
  ASSERT_GE(bytes.size(), 360u);
  EXPECT_LT(Number(bytes, 8), variants.size());
  EXPECT_LE(bytes.size() * 64 + 2 * (80 + 16384 * 32), options.disk_bytes);
  options.prewarm = false;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  EXPECT_FALSE(LoadVariant(reader, variants.front()));
  reader.WaitForIdle();
  EXPECT_FALSE(LoadVariant(reader, variants.front()));
  EXPECT_FALSE(LoadVariant(reader, variants.back()));
  reader.WaitForIdle();
  EXPECT_TRUE(LoadVariant(reader, variants.back()));
}

TEST_F(PersistentCodeCacheTest, UnlimitedDiskQuotaKeepsRecordsAndGrowsBloomFilter) {
  Source({0x11000400});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  PersistentCodeCacheOptions options;
  options.disk_bytes = 0;
  options.scale_read_index = true;
  // Smaller than this shard's locations: only the scaled budget keeps them.
  options.read_index_bytes = 64 * 1024;
  // More records than the minimum Bloom filter covers at 16 bits per record.
  constexpr size_t kRecords = 2600;
  constexpr size_t kAbsent = 1024;
  std::vector<unsigned> variants, absent;
  auto probe_absent = [&](PersistentCodeCache& cache) {
    // Never-stored keys of the same shard: a filter sized for its records
    // queues almost no disk reads (an unresized one about ten).
    const auto before = cache.stats();
    for (unsigned n : absent) {
      auto p = Params(1);
      p.counter_threshold += n;
      MachineCode unused;
      size_t size;
      EXPECT_FALSE(cache.Load(cache.Prepare(Pc(1), p), p, &unused, &size));
      if (cache.stats().read_requests != before.read_requests) cache.WaitForIdle();
    }
    return cache.stats().read_requests - before.read_requests;
  };
  {
    PersistentCodeCache writer(cache_dir_, options);
    writer.WaitForIdle();
    unsigned shard = static_cast<unsigned char>(writer.Prepare(Pc(), params).key[0]) % 64;
    for (unsigned i = 0; variants.size() + absent.size() < kRecords + kAbsent && i < 400000; ++i) {
      auto p = params;
      p.counter_threshold += i;
      if (static_cast<unsigned char>(writer.Prepare(Pc(), p).key[0]) % 64 != shard) continue;
      (variants.size() < kRecords ? variants : absent).push_back(i);
    }
    ASSERT_EQ(variants.size(), kRecords);
    ASSERT_EQ(absent.size(), kAbsent);
    for (size_t i = 0; i < variants.size(); ++i) {
      auto p = params;
      p.counter_threshold += variants[i];
      ASSERT_NO_FATAL_FAILURE(QueueTicket(writer, writer.Prepare(Pc(), p), code, end - Pc()));
      if ((i + 1) % 64 == 0) writer.WaitForIdle();
    }
    writer.WaitForIdle();
    EXPECT_EQ(writer.stats().written, kRecords);
    EXPECT_LE(probe_absent(writer), 3u);  // Grown while persisting.
  }
  options.prewarm = false;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  for (unsigned n : {variants.front(), variants[kRecords / 2], variants.back()}) {
    EXPECT_FALSE(LoadVariant(reader, n));
    reader.WaitForIdle();
    EXPECT_TRUE(LoadVariant(reader, n));
  }
  EXPECT_LE(probe_absent(reader), 3u);  // Sized by the startup scan.
  // Every record's location fits the scaled read index.
  EXPECT_EQ(reader.stats().read_catalog_parses, 1u);
}

TEST_F(PersistentCodeCacheTest, RawEncodingAndCompressedEncodingExecuteIdentically) {
  Source({0x11000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  std::string path = ShardFile();
  auto original = FileBytes(path), raw = RawRecord(original);
  ASSERT_FALSE(raw.empty());
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  for (bool compressed : {false, true}) {
    ReplaceFile(fd, Repack(original, raw, compressed));
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    EXPECT_TRUE(LoadVariant(reader, 0));
  }
  close(fd);
}

TEST_F(PersistentCodeCacheTest, RejectsMalformedCatalogAndCompressedPayload) {
  Source({0x11000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  std::string path = ShardFile();
  auto original = FileBytes(path);
  ASSERT_GT(original.size(), 360u);
  ASSERT_LT(Number(original, 128), Number(original, 136));
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  for (auto [offset, value] : std::vector<std::pair<size_t, uint64_t>>{{0, 0},
                                                                       {16, UINT64_MAX},
                                                                       {120, 0},
                                                                       {128, UINT64_MAX},
                                                                       {128, 0},
                                                                       {136, 96 * 1024 + 1},
                                                                       {136, 63},
                                                                       {216, 0},
                                                                       {216, 1028},
                                                                       {224, 17},
                                                                       {232, 4},
                                                                       {240, 1}}) {
    SCOPED_TRACE(offset);
    auto damaged = original;
    Number(damaged, offset, value);
    CatalogChecksum(damaged);  // A valid checksum alone must not authorize it.
    ReplaceFile(fd, damaged);
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    EXPECT_FALSE(LoadVariant(reader, 0));
  }
  for (unsigned kind = 0; kind < 4; ++kind) {
    SCOPED_TRACE(kind);
    auto damaged = original;
    if (kind == 0) {  // Bounded declared output, invalid deflate input.
      std::fill(damaged.begin() + 360, damaged.end(), 0xff);
    } else if (kind == 1) {  // A valid stream followed by unconsumed bytes.
      damaged.push_back(0);
      Number(damaged, 16, damaged.size());
      Number(damaged, 128, Number(damaged, 128) + 1);
    } else if (kind == 3) {  // Wrong translator namespace despite valid catalog hash.
      damaged[24] ^= 1;      // Last: the reader removes another build's shard.
    } else {                 // Invalid entry count, rejected before allocating a catalog.
      Number(damaged, 8, UINT64_MAX);
      ReplaceFile(fd, damaged);
      PersistentCodeCache reader(cache_dir_);
      reader.WaitForIdle();
      EXPECT_FALSE(LoadVariant(reader, 0));
      continue;
    }
    CatalogChecksum(damaged);
    ReplaceFile(fd, damaged);
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    EXPECT_FALSE(LoadVariant(reader, 0));
  }
  close(fd);
}

// A deploy replaces the runtime build. Its first cache start removes the
// shards and history of another build (namespace), which it could never read,
// keeps its own and leaves files of unknown format to the rewrite.
TEST_F(PersistentCodeCacheTest, RemovesFilesOfAnotherRuntimeBuild) {
  Source({0x11000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  const std::string own = ShardFile();
  ASSERT_FALSE(own.empty());
  const auto bytes = FileBytes(own);
  ASSERT_GE(bytes.size(), 56u);
  std::vector<std::string> others;
  for (unsigned shard = 0; shard < 64 && others.size() < 2; ++shard) {
    char name[32];
    snprintf(name, sizeof(name), "/v3-%02x.bin", shard);
    if (cache_dir_ + name != own) others.push_back(cache_dir_ + name);
  }
  auto put = [](const std::string& path, const std::vector<uint8_t>& contents) {
    int fd = open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC | O_NOFOLLOW, 0600);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(::write(fd, contents.data(), contents.size()), static_cast<ssize_t>(contents.size()));
    close(fd);
  };
  auto foreign = bytes;
  foreign[24] ^= 1;  // Another build's namespace.
  ASSERT_NO_FATAL_FAILURE(put(others[0], foreign));
  auto unknown = bytes;
  unknown[0] ^= 1;  // Not a shard format of any build.
  ASSERT_NO_FATAL_FAILURE(put(others[1], unknown));
  const std::string history = cache_dir_ + "/v2-history.bin";
  auto old_history = FileBytes(history);
  if (old_history.size() >= 48) {
    old_history[16] ^= 1;
    ASSERT_NO_FATAL_FAILURE(put(history, old_history));
  }
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  EXPECT_EQ(access(own.c_str(), F_OK), 0);
  EXPECT_NE(access(others[0].c_str(), F_OK), 0);
  EXPECT_EQ(access(others[1].c_str(), F_OK), 0);
  if (old_history.size() >= 48) EXPECT_NE(access(history.c_str(), F_OK), 0);
  MachineCode code;
  size_t size = 0;
  EXPECT_TRUE(LoadResident(reader, reader.Prepare(Pc(1), Params(1)), Params(1), &code, &size));
}

TEST_F(PersistentCodeCacheTest, StopsAndResumesWithDemandReadsAndHistory) {
  Source({0x11000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  reader.StopAndJoin();
  EXPECT_FALSE(LoadVariant(reader, 0));  // Prepare restarts the worker.
  reader.WaitForIdle();
  EXPECT_TRUE(LoadVariant(reader, 0));
  reader.StopAndJoin();
  EXPECT_TRUE(LoadVariant(reader, 0));
  reader.WaitForIdle();
  EXPECT_LE(reader.stats().resident_records, 1u);
}

TEST_F(PersistentCodeCacheTest, ShardBeyondOldDiskLimitKeepsResidentMemoryBounded) {
  words_.clear();
  for (unsigned i = 0; i < 256; ++i) {
    // Legal LDR Xt,[X0,#imm] forms with varied destinations/offsets. No guest
    // memory is dereferenced in this storage/relocation stress test.
    words_.push_back(0xf9400000 | (((i * 137) & 4095) << 10) | (i % 30 + 1));
  }
  ASSERT_EQ(pwrite(fd_, words_.data(), words_.size() * 4, 256),
            static_cast<ssize_t>(words_.size() * 4));
  auto params = Params();
  MachineCode compiled;
  compiled.RecordCodeReferences(true);
  auto [ok, stop] = TryLiteTranslateRegion(Pc(), &compiled, params);
  ASSERT_TRUE(ok);
  PersistentCodeCacheOptions options;
  options.memory_bytes = 64 * 1024;
  unsigned first = 0;
  size_t file_bytes = 0;
  {
    PersistentCodeCache writer(cache_dir_, options);
    writer.WaitForIdle();
    unsigned shard = static_cast<unsigned char>(writer.Prepare(Pc(), params).key[0]) % 64;
    for (unsigned i = 0; i < 100000 && file_bytes <= 320 * 1024; ++i) {
      auto variant = params;
      variant.counter_threshold += i;
      auto ticket = writer.Prepare(Pc(), variant);
      if (static_cast<unsigned char>(ticket.key[0]) % 64 != shard) continue;
      auto previous = writer.stats().written;
      for (unsigned retry = 0; retry < 3 && writer.stats().written == previous; ++retry) {
        writer.Store(ticket, compiled, stop - Pc());
        writer.WaitForIdle();
      }
      ASSERT_GT(writer.stats().written, previous);
      if (!previous) first = i;
      file_bytes = FileBytes(ShardFile()).size();
      EXPECT_LE(writer.stats().resident_bytes, options.memory_bytes);
    }
    EXPECT_GT(file_bytes, 320u * 1024);  // Exceeds v1's 256 KiB per-shard cap.
    EXPECT_EQ(writer.stats().evicted, 0u);
    EXPECT_LT(writer.stats().resident_records, writer.stats().written);
    printf("CACHE_SCALE bytes=%zu records=%llu resident=%llu budget=%zu\n",
           file_bytes,
           static_cast<unsigned long long>(writer.stats().written),
           static_cast<unsigned long long>(writer.stats().resident_bytes),
           options.memory_bytes);
  }
  options.prewarm = false;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  params.counter_threshold += first;
  auto ticket = reader.Prepare(Pc(), params);
  MachineCode loaded;
  size_t size;
  EXPECT_FALSE(reader.Load(ticket, params, &loaded, &size));
  reader.WaitForIdle();
  ASSERT_TRUE(LoadResident(reader, ticket, params, &loaded, &size));
  ASSERT_EQ(loaded.install_size(), compiled.install_size());
  EXPECT_EQ(memcmp(loaded.AddrAs<uint8_t>(0), compiled.AddrAs<uint8_t>(0), loaded.install_size()),
            0);
  EXPECT_LE(reader.stats().resident_bytes, options.memory_bytes);
}

TEST_F(PersistentCodeCacheTest, ReducedQuotaTrimsExistingCompressedShard) {
  Source({0x11000400});
  unsigned last = 0;
  {
    PersistentCodeCache writer(cache_dir_);
    unsigned shard = static_cast<unsigned char>(writer.Prepare(Pc(), Params()).key[0]) % 64;
    unsigned saved = 0;
    for (unsigned i = 0; i < 20000 && saved < 64; ++i) {
      auto params = Params();
      params.counter_threshold += i;
      if (static_cast<unsigned char>(writer.Prepare(Pc(), params).key[0]) % 64 != shard) continue;
      SaveVariant(writer, i);
      writer.WaitForIdle();
      last = i;
      ++saved;
    }
    ASSERT_EQ(saved, 64u);
  }
  std::string shard = ShardFile();
  const auto original = FileBytes(shard);
  size_t offset = 0, count = 0;
  while (offset < original.size()) {
    ASSERT_GE(original.size() - offset, 88u);
    size_t bytes = Number(original, offset + 16);
    ASSERT_GE(bytes, 88u);
    ASSERT_LE(bytes, original.size() - offset);
    count += Number(original, offset + 8);
    offset += bytes;
  }
  EXPECT_EQ(count, 64u);
  PersistentCodeCacheOptions options;
  options.disk_bytes = 2 * 1024 * 1024;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  auto trimmed = FileBytes(shard);
  EXPECT_LT(Number(trimmed, 8), 64u);
  EXPECT_LE(trimmed.size() * 64 + 2 * (80 + 16384 * 32), options.disk_bytes);
  EXPECT_TRUE(LoadVariant(reader, last));
}

TEST_F(PersistentCodeCacheTest, RecompiledRecordReplacesStaleResidentFileIdentity) {
  Source({0x11000400});
  PersistentCodeCache cache(cache_dir_);
  Save(cache, Params());
  auto before = cache.Prepare(Pc(), Params());
  Source({0x11000400});  // Same instructions/key, different file metadata.
  EXPECT_EQ(before.key, cache.Prepare(Pc(), Params()).key);
  EXPECT_FALSE(LoadVariant(cache, 0));
  SaveVariant(cache, 0);
  cache.WaitForIdle();
  EXPECT_EQ(cache.stats().written, 2u);
  EXPECT_EQ(cache.stats().unchanged_records, 0u);
  EXPECT_TRUE(LoadVariant(cache, 0));
  EXPECT_EQ(cache.stats().resident_records, 1u);
}

// A process that compiles a region whose record it has not read yet (a demand
// miss with install_ahead) must not append the same record again: the append
// changes the shard file, and every process then reparses its catalog.
TEST_F(PersistentCodeCacheTest, UnchangedRecordIsNotWrittenAgain) {
  Source({0x11000400});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  {
    PersistentCodeCache writer(cache_dir_);
    writer.WaitForIdle();
    ASSERT_NO_FATAL_FAILURE(QueueTicket(writer, writer.Prepare(Pc(), params), code, end - Pc()));
    writer.WaitForIdle();
    ASSERT_EQ(writer.stats().written, 1u);
  }
  const auto shard = FileBytes(ShardFile());
  ASSERT_FALSE(shard.empty());
  {
    PersistentCodeCacheOptions options;
    options.prewarm = false;
    PersistentCodeCache other(cache_dir_, options);
    other.WaitForIdle();
    ASSERT_NO_FATAL_FAILURE(QueueTicket(other, other.Prepare(Pc(), params), code, end - Pc()));
    other.WaitForIdle();
    auto stats = other.stats();
    EXPECT_EQ(stats.written, 0u);
    EXPECT_EQ(stats.unchanged_records, 1u);
    EXPECT_EQ(stats.shard_appends, 0u);
    EXPECT_EQ(stats.shard_rewrites, 0u);
    EXPECT_EQ(FileBytes(ShardFile()), shard);
    // Kept resident like a written record, without a disk read.
    EXPECT_EQ(stats.resident_records, 1u);
    EXPECT_TRUE(LoadVariant(other, 0));
    EXPECT_EQ(other.stats().disk_hits, 0u);
  }
  {
    PersistentCodeCacheOptions options;
    options.skip_unchanged = false;
    PersistentCodeCache other(cache_dir_, options);
    other.WaitForIdle();
    ASSERT_NO_FATAL_FAILURE(QueueTicket(other, other.Prepare(Pc(), params), code, end - Pc()));
    other.WaitForIdle();
    EXPECT_EQ(other.stats().written, 1u);
    EXPECT_EQ(other.stats().unchanged_records, 0u);
    EXPECT_EQ(other.stats().shard_appends, 1u);
  }
}

// skip_unchanged must not keep a damaged payload: a record this process failed
// to read is written again by its next compilation.
TEST_F(PersistentCodeCacheTest, UnreadableRecordIsWrittenAgain) {
  Source({0x11000400});
  auto params = Params();
  MachineCode code;
  code.RecordCodeReferences(true);
  auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, params);
  ASSERT_TRUE(ok);
  {
    PersistentCodeCache writer(cache_dir_);
    writer.WaitForIdle();
    ASSERT_NO_FATAL_FAILURE(QueueTicket(writer, writer.Prepare(Pc(), params), code, end - Pc()));
    writer.WaitForIdle();
    ASSERT_EQ(writer.stats().written, 1u);
  }
  std::string path = ShardFile();
  auto damaged = FileBytes(path);
  ASSERT_EQ(Number(damaged, 8), 1u);
  damaged.at(Number(damaged, 120)) ^= 0xff;
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  ReplaceFile(fd, damaged);
  close(fd);
  {
    PersistentCodeCacheOptions options;
    options.prewarm = false;
    PersistentCodeCache reader(cache_dir_, options);
    reader.WaitForIdle();
    EXPECT_FALSE(LoadVariant(reader, 0));
    reader.WaitForIdle();
    EXPECT_FALSE(LoadVariant(reader, 0));
    reader.WaitForIdle();
    EXPECT_GE(reader.stats().rejected, 1u);
    ASSERT_NO_FATAL_FAILURE(QueueTicket(reader, reader.Prepare(Pc(), params), code, end - Pc()));
    reader.WaitForIdle();
    EXPECT_EQ(reader.stats().written, 1u);
    EXPECT_EQ(reader.stats().unchanged_records, 0u);
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  PersistentCodeCache next(cache_dir_, options);
  next.WaitForIdle();
  EXPECT_FALSE(LoadVariant(next, 0));
  next.WaitForIdle();
  EXPECT_TRUE(LoadVariant(next, 0));
}

TEST_F(PersistentCodeCacheTest, DifferentProcessesMergeRecordsAndHistory) {
  Source({0x11000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
    pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      alarm(10);
      PersistentCodeCache other(cache_dir_);
      other.WaitForIdle();
      SaveVariant(other, 1);
      other.WaitForIdle();
      _exit(other.stats().written == 1 ? 0 : 1);
    }
    int status;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
    SaveVariant(writer, 2);
    writer.WaitForIdle();
  }
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  EXPECT_EQ(reader.stats().resident_records, 3u);
  for (unsigned i = 0; i < 3; ++i) EXPECT_TRUE(LoadVariant(reader, i));
}

TEST_F(PersistentCodeCacheTest, CorruptHistoryStillAllowsBoundedStartupSeeds) {
  Source({0x11000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  std::string history = cache_dir_ + "/v2-history.bin";
  ASSERT_EQ(truncate(history.c_str(), 7), 0);
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  EXPECT_TRUE(LoadVariant(reader, 0));
  reader.WaitForIdle();
  EXPECT_GT(FileBytes(history).size(), 80u);
}

TEST_F(PersistentCodeCacheTest, NoResidentBudgetStillPersistsForTheNextProcess) {
  Source({0x11000400});
  PersistentCodeCacheOptions options;
  options.memory_bytes = 0;
  {
    PersistentCodeCache writer(cache_dir_, options);
    Save(writer, Params());
    EXPECT_EQ(writer.stats().resident_bytes, 0u);
    EXPECT_EQ(writer.stats().resident_records, 0u);
    EXPECT_FALSE(LoadVariant(writer, 0));
  }
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  EXPECT_TRUE(LoadVariant(reader, 0));
}

TEST_F(PersistentCodeCacheTest, LegacyCleanupDoesNotFollowSymlinks) {
  Source({0x11000400});
  ASSERT_EQ(mkdir(cache_dir_.c_str(), 0700), 0);
  std::string regular = cache_dir_ + "/v1-00.bin", link = cache_dir_ + "/v1-01.bin";
  int fd = open(regular.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  close(fd);
  ASSERT_EQ(symlink(file_.c_str(), link.c_str()), 0);
  PersistentCodeCache cache(cache_dir_);
  cache.WaitForIdle();
  EXPECT_NE(access(regular.c_str(), F_OK), 0);
  struct stat st{};
  EXPECT_EQ(lstat(link.c_str(), &st), 0);
  EXPECT_TRUE(S_ISLNK(st.st_mode));
  EXPECT_EQ(access(file_.c_str(), F_OK), 0);
}

TEST_F(PersistentCodeCacheTest, OneBadCompressedRecordDoesNotInvalidateItsNeighbor) {
  Source({0x11000400});
  unsigned neighbor = 0;
  {
    PersistentCodeCacheOptions options;
    options.write_delay_ms = 5000;
    PersistentCodeCache writer(cache_dir_, options);
    writer.WaitForIdle();
    MachineCode code;
    code.RecordCodeReferences(true);
    auto [ok, end] = TryLiteTranslateRegion(Pc(), &code, Params());
    ASSERT_TRUE(ok);
    unsigned shard = static_cast<unsigned char>(writer.Prepare(Pc(), Params()).key[0]) % 64;
    for (unsigned i = 1; i < 10000; ++i) {
      auto params = Params();
      params.counter_threshold += i;
      if (static_cast<unsigned char>(writer.Prepare(Pc(), params).key[0]) % 64 == shard) {
        neighbor = i;
        break;
      }
    }
    ASSERT_NE(neighbor, 0u);
    auto params = Params();
    ASSERT_NO_FATAL_FAILURE(QueueTicket(writer, writer.Prepare(Pc(), params), code, end - Pc()));
    params.counter_threshold += neighbor;
    ASSERT_NO_FATAL_FAILURE(QueueTicket(writer, writer.Prepare(Pc(), params), code, end - Pc()));
    writer.StopAndJoin();
    ASSERT_EQ(writer.stats().written, 2u);
  }
  std::string path = ShardFile();
  auto original = FileBytes(path);
  ASSERT_EQ(Number(original, 8), 2u);
  int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  auto damaged = original;
  damaged.at(Number(damaged, 120)) ^= 0xff;
  ReplaceFile(fd, damaged);
  {
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    EXPECT_FALSE(LoadVariant(reader, 0));
    // The failed lookup queues asynchronous I/O. Drain it before requiring a
    // hit: Load deliberately permits transient misses while an I/O guard or
    // index lock is held by the worker.
    reader.WaitForIdle();
    EXPECT_TRUE(LoadVariant(reader, neighbor));
  }
  // Reject duplicate catalog keys even when the catalog checksum is valid.
  damaged = original;
  std::copy_n(damaged.begin() + 88, 32, damaged.begin() + 88 + 272);
  CatalogChecksum(damaged);
  ReplaceFile(fd, damaged);
  {
    PersistentCodeCache reader(cache_dir_);
    reader.WaitForIdle();
    EXPECT_FALSE(LoadVariant(reader, 0));
    EXPECT_FALSE(LoadVariant(reader, neighbor));
  }
  close(fd);
}

TEST_F(PersistentCodeCacheTest, DemandWaitReusesDiskRecordWithoutSecondCompilation) {
  Source({0x11000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  MachineCode code;
  size_t size = 0;
  auto ticket = reader.Prepare(Pc(1), Params(1));
  EXPECT_EQ(reader.LoadWithStatus(ticket, Params(1), &code, &size, 50),
            PersistentCodeLoadResult::kHit);
  ThreadState state{};
  Run(code, 1, state);
  EXPECT_EQ(state.cpu.x[0], 1u);
  EXPECT_EQ(reader.stats().pending_waits, 1u);
  EXPECT_EQ(reader.stats().wait_timeouts, 0u);
  EXPECT_EQ(reader.stats().queued, 0u);
}

TEST_F(PersistentCodeCacheTest, IndexedSecondaryEntryRebindsUsingOwningRoot) {
  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(maps_[1]), getpagesize());
  Source({0x94000040, 0x10000001, 0x91001c00, 0xd65f0280});
  auto params = Params();
  params.enable_region_bundles = true;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  options.demand_wait_ms = 50;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  params.end_pc = Pc(1) + words_.size() * 4;
  PersistentCodeTicket root;
  MachineCode code;
  size_t size = 0;
  ASSERT_EQ(reader.LoadForExecution(Pc(1) + 4, params, &code, &size, &root),
            PersistentCodeLoadResult::kHit);
  ASSERT_EQ(root.pc, Pc(1));
  ASSERT_EQ(code.entry_points().size(), 2u);
  ScopedExecRegion executable(&code);
  ThreadState state{};
  state.cpu.insn_addr = Pc(1) + 4;
  state.cpu.x[0] = 100;
  state.cpu.x[20] = Pc(1) + 128;
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(
      &state, AsHostCode(executable.GetHostCodeAddr() + code.entry_points()[1].host_offset));
  EXPECT_EQ(state.cpu.x[0], 107u);
  EXPECT_EQ(state.cpu.x[1], Pc(1) + 4);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 128);
  EXPECT_EQ(reader.stats().alias_hits, 1u);
  EXPECT_EQ(reader.stats().queued, 0u);
}

TEST_F(PersistentCodeCacheTest, SecondaryIndexCannotBypassFullSourceOrConfigurationChecks) {
  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(maps_[1]), getpagesize());
  Source({0x94000040, 0x91001c00, 0xd65f0280});
  auto params = Params();
  params.enable_region_bundles = true;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  options.demand_wait_ms = 50;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  params.end_pc = Pc(1) + words_.size() * 4;
  auto changed = params;
  changed.enable_lbt = !changed.enable_lbt;
  PersistentCodeTicket root;
  MachineCode wrong_config;
  size_t size = 0;
  EXPECT_NE(reader.LoadForExecution(Pc(1) + 4, changed, &wrong_config, &size, &root),
            PersistentCodeLoadResult::kHit);
  // Keep the continuation unchanged but alter the owning source window.
  uint32_t call = 0x94000080;
  ASSERT_EQ(pwrite(fd_, &call, 4, 256), 4);
  TranslationCache::GetInstance()->NotifyGuestMappingChange();
  MachineCode wrong_source;
  EXPECT_NE(reader.LoadForExecution(Pc(1) + 4, params, &wrong_source, &size, &root),
            PersistentCodeLoadResult::kHit);
  EXPECT_EQ(reader.stats().alias_hits, 0u);
}

TEST_F(PersistentCodeCacheTest, CatalogCannotInventEntryInsideSkippedData) {
  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(maps_[1]), getpagesize());
  Source({0x14000002, 0, 0x91001c00, 0xd65f0280});
  auto params = Params();
  params.enable_region_bundles = true;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  auto shard = FileBytes(ShardFile());
  ASSERT_EQ(Number(shard, 8), 1u);
  // Entry[1] is at catalog base + 144 + 8; changing it to an aligned
  // data address remains structurally valid but disagrees with the record.
  Number(shard, 88 + 144 + 8, 4);
  CatalogChecksum(shard);
  int fd = open(ShardFile().c_str(), O_RDWR | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  ReplaceFile(fd, shard);
  close(fd);
  PersistentCodeCacheOptions options;
  options.prewarm = false;
  options.demand_wait_ms = 50;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  params.end_pc = Pc(1) + words_.size() * 4;
  PersistentCodeTicket root;
  MachineCode code;
  size_t size = 0;
  EXPECT_EQ(reader.LoadForExecution(Pc(1) + 4, params, &code, &size, &root),
            PersistentCodeLoadResult::kInvalid);
  EXPECT_EQ(reader.stats().alias_hits, 0u);
}

TEST_F(PersistentCodeCacheTest, ModuleObservationInstallsValidatedEntriesBeforeTheirExecution) {
  Source({0x94000040, 0x91001c00, 0xd65f0280});
  auto params = Params();
  params.enable_region_bundles = true;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  auto* shadow = GuestMapShadow::GetInstance();
  auto* translation = TranslationCache::GetInstance();
  const GuestAddr base = ToGuestAddr(maps_[1]);
  shadow->SetExecutable(base, getpagesize());
  // Default runtime policy retains prewarming without publishing code ahead.
  {
    PersistentCodeCache default_reader(cache_dir_);
    default_reader.WaitForIdle();
    default_reader.ConfigureRuntime(params, words_.size() * 4);
    default_reader.ObserveExecutableMapping(Pc(1), words_.size() * 4);
    default_reader.WaitForIdle();
    EXPECT_EQ(default_reader.stats().preinstalled_entries, 0u);
    EXPECT_TRUE(translation->NeedsCachedRegion(Pc(1) + 4));
  }
  PersistentCodeCacheOptions options;
  options.install_ahead = true;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  params.end_pc = Pc(1) + words_.size() * 4;
  reader.ConfigureRuntime(params, words_.size() * 4);
  // Mapping notifications use try_lock and may be dropped while the worker
  // returns to sleep, even after WaitForIdle. This fixture needs one accepted
  // observation; it does not require guaranteed delivery of a single hint.
  // Keep rejection and final publication assertions strict.
  const auto rejected = reader.stats().rejected;
  for (unsigned attempt = 0; attempt < 64; ++attempt) {
    reader.ObserveExecutableMapping(Pc(1), words_.size() * 4);
    reader.WaitForIdle();
    const auto stats = reader.stats();
    ASSERT_EQ(stats.rejected, rejected);
    if (stats.preinstalled_records) break;
    std::this_thread::yield();
  }
  EXPECT_EQ(reader.stats().preinstalled_records, 1u);
  EXPECT_EQ(reader.stats().preinstalled_entries, 2u);
  EXPECT_GT(reader.stats().preinstalled_bytes, 0u);
  EXPECT_FALSE(translation->NeedsCachedRegion(Pc(1) + 4));
  auto host = translation->GetHostCodePtr(Pc(1) + 4)->load();
  ASSERT_NE(host, kEntryNotTranslated);
  ThreadState state{};
  state.cpu.insn_addr = Pc(1) + 4;
  state.cpu.x[20] = Pc(1) + 128;
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(host));
  EXPECT_EQ(state.cpu.x[0], 7u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 128);
  shadow->ClearExecutable(base, getpagesize());
  translation->InvalidateGuestRange(base, base + getpagesize());
}

TEST_F(PersistentCodeCacheTest, SpeculativeInstallationRespectsExecutableAllocationBudget) {
  Source({0x11000400});
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, Params());
  }
  auto* shadow = GuestMapShadow::GetInstance();
  const GuestAddr base = ToGuestAddr(maps_[1]);
  shadow->SetExecutable(base, getpagesize());
  PersistentCodeCacheOptions options;
  options.install_ahead = true;
  options.install_bytes = 1;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  PersistentCodeTicket root;
  MachineCode code;
  size_t size = 0;
  reader.LoadForExecution(Pc(1), Params(1), &code, &size, &root);
  reader.WaitForIdle();
  EXPECT_EQ(reader.stats().preinstalled_bytes, 0u);
  EXPECT_EQ(reader.stats().preinstalled_entries, 0u);
  shadow->ClearExecutable(base, getpagesize());
}

// The worker is stopped at a deterministic point outside the cache lock.
// Tests can change mappings/content or issue demand calls while its pinned
// immutable catalog is live, instead of hoping to win a timing race.
struct SortGate {
  std::mutex mutex;
  std::condition_variable wake;
  bool entered = false, released = false;
  static void Pause(void* context) {
    auto& gate = *static_cast<SortGate*>(context);
    std::unique_lock lock(gate.mutex);
    gate.entered = true;
    gate.wake.notify_all();
    gate.wake.wait(lock, [&] { return gate.released; });
  }
  bool Wait() {
    std::unique_lock lock(mutex);
    return wake.wait_for(lock, std::chrono::seconds(5), [&] { return entered; });
  }
  void Release() {
    std::lock_guard lock(mutex);
    released = true;
    wake.notify_all();
  }
};
struct ReleaseSortOnExit {
  SortGate& gate;
  ~ReleaseSortOnExit() { gate.Release(); }
};
class AsyncPreinstallTest : public PersistentCodeCacheTest {
 protected:
  void SetUp() override {
    PersistentCodeCacheTest::SetUp();
    Source({0x11000400});
    params_ = Params(1);
    params_.enable_region_bundles = true;
    {
      PersistentCodeCache writer(cache_dir_);
      auto p = Params();
      p.enable_region_bundles = true;
      Save(writer, p);
    }
    GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(maps_[1]), getpagesize());
    TranslationCache::GetInstance()->InvalidateGuestRange(Pc(1), Pc(1) + 4);
  }
  void TearDown() override {
    TranslationCache::GetInstance()->InvalidateGuestRange(Pc(1), Pc(1) + 4);
    PersistentCodeCacheTest::TearDown();
  }
  PersistentCodeCacheOptions Options(SortGate& gate) {
    PersistentCodeCacheOptions options;
    options.install_ahead = true;
    options.memory_bytes = 0;     // Force demand misses while the worker is paused.
    options.demand_wait_ms = 50;  // Async preinstallation must override this wait.
    options.measure_scheduling = true;
    options.preinstall_sorted_for_testing = SortGate::Pause;
    options.preinstall_test_context = &gate;
    return options;
  }
  PersistentCodeLoadResult Demand(PersistentCodeCache& reader) {
    MachineCode code;
    size_t size = 0;
    PersistentCodeTicket root;
    return reader.LoadForExecution(Pc(1), params_, &code, &size, &root);
  }
  LiteTranslateParams params_;
};
TEST_F(AsyncPreinstallTest, PausedWorkerDoesNotBlockDemandAndFirstMissRunsJit) {
  SortGate gate;
  PersistentCodeCache reader(cache_dir_, Options(gate));
  ReleaseSortOnExit release{gate};
  reader.WaitForIdle();
  EXPECT_NE(Demand(reader), PersistentCodeLoadResult::kHit);
  ASSERT_TRUE(gate.Wait());
  // A first miss can compile and execute before the background sorter resumes.
  MachineCode jit;
  auto [ok, end] = TryLiteTranslateRegionBundle(Pc(1), &jit, params_);
  ASSERT_TRUE(ok);
  ASSERT_EQ(end, Pc(1) + 4);
  ThreadState state{};
  state.cpu.x[0] = 41;
  Run(jit, 1, state);
  EXPECT_EQ(state.cpu.x[0], 42u);
  std::atomic<unsigned> done{0}, hits{0};
  std::vector<std::thread> calls;
  for (unsigned i = 0; i < 8; ++i)
    calls.emplace_back([&] {
      if (Demand(reader) == PersistentCodeLoadResult::kHit) ++hits;
      ++done;
    });
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  while (done != 8 && std::chrono::steady_clock::now() < deadline) std::this_thread::yield();
  const auto completed_while_paused = done.load();
  gate.Release();
  for (auto& call : calls) call.join();
  EXPECT_EQ(completed_while_paused, 8u);
  EXPECT_EQ(hits, 0u);
  reader.WaitForIdle();
  const auto stats = reader.stats();
  EXPECT_EQ(stats.preinstall_requests, 1u);
  EXPECT_EQ(stats.background_order_count, 1u);
  EXPECT_EQ(stats.foreground_order_count, 0u);
  EXPECT_EQ(stats.pending_waits, 0u);
}
TEST_F(AsyncPreinstallTest, NewEpochRequestSurvivesDiscardOfOlderSnapshot) {
  SortGate gate;
  auto options = Options(gate);
  options.memory_bytes = 1024 * 1024;
  PersistentCodeCache reader(cache_dir_, options);
  ReleaseSortOnExit release{gate};
  reader.WaitForIdle();
  Demand(reader);
  ASSERT_TRUE(gate.Wait());
  TranslationCache::GetInstance()->NotifyGuestMappingChange();
  Demand(reader);  // A new epoch is queued while the old snapshot is still pinned.
  EXPECT_EQ(reader.stats().preinstall_requests, 2u);
  gate.Release();
  reader.WaitForIdle();
  const auto stats = reader.stats();
  EXPECT_EQ(stats.stale_preinstall_requests, 1u);
  EXPECT_EQ(stats.background_order_count, 2u);
  EXPECT_EQ(stats.preinstalled_records, 1u);
  EXPECT_FALSE(TranslationCache::GetInstance()->NeedsCachedRegion(Pc(1)));
}
TEST_F(AsyncPreinstallTest, ChangedSourceAfterSortingCannotBePublished) {
  SortGate gate;
  auto options = Options(gate);
  options.memory_bytes = 1024 * 1024;
  PersistentCodeCache reader(cache_dir_, options);
  ReleaseSortOnExit release{gate};
  reader.WaitForIdle();
  Demand(reader);
  ASSERT_TRUE(gate.Wait());
  uint32_t changed = 0x11000800;
  ASSERT_EQ(pwrite(fd_, &changed, sizeof(changed), 256), 4);
  // Deliberately no epoch notification: the post-sort content/identity check
  // must independently reject an externally modified source file.
  gate.Release();
  reader.WaitForIdle();
  EXPECT_EQ(reader.stats().stale_preinstall_requests, 1u);
  EXPECT_EQ(reader.stats().preinstalled_records, 0u);
  EXPECT_TRUE(TranslationCache::GetInstance()->NeedsCachedRegion(Pc(1)));
  EXPECT_NE(Demand(reader), PersistentCodeLoadResult::kHit);
  reader.WaitForIdle();
  EXPECT_EQ(reader.stats().preinstall_requests, 1u);  // No repeated sort of an obsolete identity.
}
TEST_F(AsyncPreinstallTest, RemovedExecutableMappingCannotBePublished) {
  SortGate gate;
  PersistentCodeCache reader(cache_dir_, Options(gate));
  ReleaseSortOnExit release{gate};
  reader.WaitForIdle();
  Demand(reader);
  ASSERT_TRUE(gate.Wait());
  GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(maps_[1]), getpagesize());
  TranslationCache::GetInstance()->NotifyGuestMappingChange();
  gate.Release();
  reader.WaitForIdle();
  EXPECT_EQ(reader.stats().stale_preinstall_requests, 1u);
  EXPECT_EQ(reader.stats().preinstalled_records, 0u);
}
TEST_F(AsyncPreinstallTest, StopDuringSortDiscardsWorkAndResumeUsesNewCatalog) {
  SortGate gate;
  auto options = Options(gate);
  options.memory_bytes = 1024 * 1024;
  PersistentCodeCache reader(cache_dir_, options);
  ReleaseSortOnExit release{gate};
  reader.WaitForIdle();
  Demand(reader);
  ASSERT_TRUE(gate.Wait());
  reader.RequestStop();
  gate.Release();
  reader.StopAndJoin();
  EXPECT_EQ(reader.stats().stale_preinstall_requests, 1u);
  EXPECT_EQ(reader.stats().preinstalled_records, 0u);
  reader.Prepare(Pc(1), params_);  // Restart with a newly scanned catalog.
  reader.WaitForIdle();
  Demand(reader);
  reader.WaitForIdle();
  EXPECT_EQ(reader.stats().preinstalled_records, 1u);
  EXPECT_EQ(reader.stats().preinstall_requests, 2u);
}

TEST_F(PersistentCodeCacheTest, LargeModuleForegroundSchedulingBenchmark) {
  if (!getenv("BERBERIS_SCHEDULING_BENCH")) GTEST_SKIP() << "Opt-in real catalog/load benchmark";
  constexpr size_t count = 131072;
  constexpr size_t bytes = count * 4;
  // Every index entry is produced through the normal Store/catalog pipeline.
  // Keys include page offset and source bytes. Vary the ADD immediate by
  // page so all records have distinct content/offset keys in one module.
  std::vector<uint32_t> source(count);
  for (size_t i = 0; i < count; ++i) source[i] = 0x11000000 | (((i / 1024) + 1) << 10);
  ASSERT_EQ(ftruncate(fd_, bytes), 0);
  ASSERT_EQ(pwrite(fd_, source.data(), bytes, 0), static_cast<ssize_t>(bytes));
  void* mapping = mmap(nullptr, bytes, PROT_READ | PROT_EXEC, MAP_PRIVATE, fd_, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  const auto base = ToGuestAddr(mapping);
  auto* shadow = GuestMapShadow::GetInstance();
  shadow->SetExecutable(base, bytes);
  auto params = Params();
  params.end_pc = base + 4;
  params.enable_region_bundles = true;
  PersistentCodeCacheOptions options;
  options.disk_bytes = 256 * 1024 * 1024;
  options.memory_bytes = 1024 * 1024;
  options.prewarm = false;
  options.demand_wait_ms = 0;
  {
    PersistentCodeCache writer(cache_dir_, options);
    writer.WaitForIdle();
    std::unique_ptr<MachineCode> stored;
    for (size_t i = 0; i < count; ++i) {
      params.end_pc = base + i * 4 + 4;
      if (i % 1024 == 0) {
        stored = std::make_unique<MachineCode>();
        stored->RecordCodeReferences(true);
        auto [ok, end] = TryLiteTranslateRegionBundle(base + i * 4, stored.get(), params);
        ASSERT_TRUE(ok);
        ASSERT_EQ(end, base + i * 4 + 4);
      }
      auto ticket = writer.Prepare(base + i * 4, params);
      ASSERT_TRUE(ticket);
      QueueTicket(writer, ticket, *stored, 4);
      if ((i + 1) % 128 == 0) writer.WaitForIdle();
    }
    writer.WaitForIdle();
    ASSERT_EQ(writer.stats().written, count);
    // Record a dispersed startup history through actual foreground requests.
    for (size_t i = 0; i < 16384; ++i) {
      size_t index = (i * 7919) % count;
      params.end_pc = base + index * 4 + 4;
      MachineCode code;
      size_t size;
      PersistentCodeTicket root;
      writer.LoadForExecution(base + index * 4, params, &code, &size, &root);
    }
    writer.WaitForIdle();
  }
  options.prewarm = true;
  options.install_ahead = true;
  options.install_bytes = 1;  // Exercise scheduling without publishing executable code.
  options.measure_scheduling = true;
  auto clock = [] {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  for (unsigned round = 0; round < 14; ++round) {
    PersistentCodeCache reader(cache_dir_, options);
    reader.WaitForIdle();
    ASSERT_EQ(reader.stats().index_records, count);
    params.end_pc = base + 4;
    MachineCode code;
    size_t size;
    PersistentCodeTicket root;
    const unsigned threads = round % 2 ? 8 : 1;
    std::array<int64_t, 8> latencies{};
    std::vector<std::thread> callers;
    std::atomic<unsigned> ready{0};
    std::atomic<bool> go{false};
    for (unsigned i = 0; i < threads; ++i)
      callers.emplace_back([&, i] {
        MachineCode own_code;
        size_t own_size;
        PersistentCodeTicket own_root;
        ready.fetch_add(1);
        while (!go.load()) std::this_thread::yield();
        auto begin = clock();
        reader.LoadForExecution(base, params, &own_code, &own_size, &own_root);
        latencies[i] = clock() - begin;
      });
    while (ready.load() != threads) std::this_thread::yield();
    go.store(true);
    for (auto& caller : callers) caller.join();
    auto elapsed = *std::max_element(latencies.begin(), latencies.begin() + threads);
    auto first = reader.stats();
    ASSERT_EQ(first.foreground_order_count, 0u);
    ASSERT_EQ(first.preinstall_requests, 1u);
    ASSERT_EQ(first.foreground_order_ns, 0u);
    // No mapping notification: this deliberately measures the demand-triggered path.
    // Wait only for the single sort, outside the timed demand call. Do not
    // drain the entire speculative install queue.
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (reader.stats().background_order_count == 0 &&
           std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    ASSERT_EQ(reader.stats().background_order_count, 1u);
    // Do not drain all speculative work: only the foreground path is timed.
    MachineCode again;
    auto start = clock();
    reader.LoadForExecution(base, params, &again, &size, &root);
    auto repeat = clock() - start;
    auto second = reader.stats();
    EXPECT_EQ(second.foreground_order_count, 0u);
    EXPECT_EQ(second.preinstall_requests, 1u);
    EXPECT_EQ(second.background_order_count, 1u);
    EXPECT_EQ(second.preinstalled_bytes, 0u);
    reader.StopAndJoin();
    printf(
        "SCHEDULING_COST {\"round\":%u,\"entries\":%zu,\"threads\":%u,\"load_ns\":%lld,"
        "\"lock_wait_ns\":%llu,\"lock_hold_ns\":%llu,\"order_ns\":%llu,"
        "\"background_order_ns\":%llu,\"repeat_load_ns\":%lld}\n",
        round,
        count,
        threads,
        (long long)elapsed,
        (unsigned long long)first.foreground_lock_wait_ns,
        (unsigned long long)first.foreground_lock_hold_ns,
        (unsigned long long)first.foreground_order_ns,
        (unsigned long long)second.background_order_ns,
        (long long)repeat);
    fflush(stdout);
  }
  shadow->ClearExecutable(base, bytes);
  munmap(mapping, bytes);
}

TEST_F(PersistentCodeCacheTest, StartupOrderIsRecordedWithoutAnySuccessfulCodeWrite) {
  Source({0x11000400});
  PersistentCodeCache reader(cache_dir_);
  reader.WaitForIdle();
  PersistentCodeTicket root;
  MachineCode code;
  size_t size = 0;
  reader.LoadForExecution(Pc(), Params(), &code, &size, &root);
  reader.WaitForIdle();
  auto order = FileBytes(cache_dir_ + "/v3-startup.bin");
  ASSERT_EQ(order.size(), 112u);
  EXPECT_EQ(Number(order, 8), 1u);
  EXPECT_EQ(reader.stats().written, 0u);
  EXPECT_EQ(reader.stats().queued, 0u);
  EXPECT_EQ(reader.stats().absent, 1u);
}

TEST_F(PersistentCodeCacheTest, HostForkDoesNotInheritPreinstallerTranslationLocks) {
  Source({0x94000040, 0x91001c00, 0xd65f0280});
  auto params = Params();
  params.enable_region_bundles = true;
  {
    PersistentCodeCache writer(cache_dir_);
    Save(writer, params);
  }
  auto* shadow = GuestMapShadow::GetInstance();
  auto* translation = TranslationCache::GetInstance();
  const GuestAddr base = ToGuestAddr(maps_[1]);
  shadow->SetExecutable(base, getpagesize());
  PersistentCodeCacheOptions options;
  options.install_ahead = true;
  PersistentCodeCache reader(cache_dir_, options);
  reader.WaitForIdle();
  reader.ConfigureRuntime(params, words_.size() * 4);
  for (unsigned i = 0; i < 16; ++i) {
    translation->InvalidateGuestRange(base, base + getpagesize());
    reader.ObserveExecutableMapping(Pc(1), words_.size() * 4);
    pid_t child = fork();
    ASSERT_GE(child, 0);
    if (!child) {
      alarm(5);
      (void)translation->NeedsCachedRegion(Pc(1));
      _exit(0);
    }
    int status;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    ASSERT_EQ(WEXITSTATUS(status), 0);
    reader.WaitForIdle();
  }
  EXPECT_GT(reader.stats().preinstalled_entries, 0u);
  shadow->ClearExecutable(base, getpagesize());
}

// Opt-in integration workload for comparing bundle compilation/cache admission
// with identical dispatch and register semantics. Timings are observational.
TEST(PersistentCodeRuntime, RegionBundleCallWorkload) {
  const char* directory = getenv("BERBERIS_BUNDLE_BENCH_DIR");
  if (!directory) GTEST_SKIP() << "Requires a private benchmark directory";
  std::string path = std::string(directory) + "/calls.bin";
  int fd = open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  std::vector<uint32_t> words(getpagesize() / 4, 0);
  for (unsigned i = 0; i < 16; ++i) {
    unsigned index = 64 + i * 2;
    words[index] = 0x94000000 | (192 - index);  // BL callee.
    words[index + 1] = 0x11000400;              // w0++.
  }
  words[96] = 0xd65f0280;  // RET x20.
  words[192] = 0x11000400;
  words[193] = 0xd65f03c0;
  ASSERT_EQ(write(fd, words.data(), words.size() * 4), static_cast<ssize_t>(words.size() * 4));
  void* mapped = mmap(nullptr, getpagesize(), PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 0);
  close(fd);
  ASSERT_NE(mapped, MAP_FAILED);
  InitBerberis();
  GuestAddr pc = ToGuestAddr(mapped) + 256, end = pc + 132;
  auto* shadow = GuestMapShadow::GetInstance();
  shadow->SetExecutable(ToGuestAddr(mapped), getpagesize());
  auto* translation = TranslationCache::GetInstance();
  ASSERT_TRUE(translation->SetStop(end));
  auto* cache = GetPersistentCodeCache();
  ASSERT_NE(cache, nullptr);
  cache->WaitForIdle();
  auto* state = GetCurrentGuestThread()->state();
  CPUState saved = state->cpu;
  state->cpu.x[0] = 0;
  state->cpu.x[20] = end;
  auto now = [] {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000 + ts.tv_nsec;
  };
  auto run = [&](unsigned count) {
    auto start = now();
    for (unsigned i = 0; i < count; ++i) {
      state->cpu.insn_addr = pc;
      ExecuteGuest(state);
    }
    return now() - start;
  };
  auto startup_ns = run(1200);
  cache->WaitForIdle();
  auto hot_ns = run(100000);
  EXPECT_EQ(state->cpu.x[0], 101200u * 32);
  auto stats = cache->stats();
  size_t entries = 0, host_bytes = 0;
  for (size_t i = 0; i < words.size(); ++i) {
    auto* entry = translation->LookupGuestCodeEntryUnsafeForTesting(ToGuestAddr(mapped) + 4 * i);
    if (entry && entry->kind == GuestCodeEntry::Kind::kLiteOptimized) {
      ++entries;
      host_bytes += entry->host_size;
    }
  }
  EXPECT_EQ(entries, 18u);  // Root, 16 return sites, callee.
  printf(
      "BUNDLE_BENCH enabled=%s startup_cpu_ns=%llu hot_cpu_ns=%llu entries=%zu "
      "host_bytes=%zu queued=%llu written=%llu dropped=%llu\n",
      getenv("BERBERIS_REGION_BUNDLES"),
      static_cast<unsigned long long>(startup_ns),
      static_cast<unsigned long long>(hot_ns),
      entries,
      host_bytes,
      static_cast<unsigned long long>(stats.queued),
      static_cast<unsigned long long>(stats.written),
      static_cast<unsigned long long>(stats.dropped));
  state->cpu = saved;
  translation->TestingClearStop(end);
  shadow->ClearExecutable(ToGuestAddr(mapped), getpagesize());
  translation->InvalidateGuestRange(ToGuestAddr(mapped), ToGuestAddr(mapped) + getpagesize());
  munmap(mapped, getpagesize());
  unlink(path.c_str());
}

// Run separately with BERBERIS_CODE_CACHE=1, BERBERIS_CODE_CACHE_DIR=<private
// test dir>, BERBERIS_MODE=lite-translate-or-interpret and IR on.
// Exec gives helpers, dispatch tables and guest mappings new addresses.
TEST(PersistentCodeRuntime, ReusesOptimizedCodeAcrossExec) {
  const char* directory = getenv("BERBERIS_CODE_CACHE_EXEC_TEST");
  if (!directory) GTEST_SKIP() << "Dedicated cross-exec validation requires a private fixture";
  bool child = getenv("BERBERIS_CODE_CACHE_EXEC_CHILD") != nullptr;
  std::string path = std::string(directory) + "/guest.bin";
  int fd = open(
      path.c_str(), child ? O_RDONLY | O_CLOEXEC : O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
  ASSERT_GE(fd, 0);
  if (!child) {
    std::vector<uint32_t> image(getpagesize() / 4, 0xd503201f);
    for (size_t i = 0; i < 64; ++i) image[64 + i] = 0x11000400;
    // The hot root now contains a BL and its separately callable continuation
    // in one persistent record. The callee remains a distinct runtime entry.
    image[64] = 0x94000060;  // BL to image[160], outside the source window.
    image[160] = 0x11000400;
    image[161] = 0xd65f03c0;
    // Keep the x0 increment count, while exercising value liveness and
    // publication in the optimized continuation saved by the parent.
    image[64 + 8] = 0x11000400;   // w0 += 1
    image[64 + 9] = 0xd280002b;   // x11 = 1, dead
    image[64 + 10] = 0xd280004b;  // x11 = 2
    image[64 + 11] = 0x11000c00;  // w0 += 3
    // Exercise rodata relocation and outlined FP continuations across ASLR.
    image[64 + 59] = 0xd53be049;  // CNTVCT x9: relocatable runtime-boundary stub.
    image[64 + 60] = 0x6ea1d823;  // FRSQRTE V3.4S,V1.4S (host estimate table).
    image[64 + 61] = 0x4e21cc22;  // FMLA V2.4S,V1.4S,V1.4S (fast LSX path).
    image[64 + 62] = 0x4e21f485;  // FMAX V5.4S,V4.4S,V1.4S (NaN cold path).
    // A helper splits the region before the stop PC. End guest control flow
    // explicitly; a stop-cache entry cannot delimit a longer compiled region.
    image[64 + 63] = 0xd65f0280;  // RET x20 to the synthetic stop.
    ASSERT_EQ(write(fd, image.data(), image.size() * 4), static_cast<ssize_t>(image.size() * 4));
  }
  void* mapped = mmap(reinterpret_cast<void*>(child ? 0x5300000000ULL : 0x4100000000ULL),
                      getpagesize(),
                      PROT_READ | PROT_EXEC,
                      MAP_PRIVATE,
                      fd,
                      0);
  close(fd);
  ASSERT_NE(mapped, MAP_FAILED);
  InitBerberis();
  GuestAddr pc = ToGuestAddr(mapped) + 256, end = pc + 256;
  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(mapped), getpagesize());
  auto* translation = TranslationCache::GetInstance();
  translation->SetStop(end);
  auto* cache = GetPersistentCodeCache();
  ASSERT_NE(cache, nullptr);
  cache->WaitForIdle();
  auto* state = GetCurrentGuestThread()->state();
  CPUState saved = state->cpu;
  state->cpu.x[0] = 0;
  state->cpu.x[30] = end;
  state->cpu.x[20] = end;
  auto splat = [](uint32_t bits) {
    return __uint128_t{bits} *
           ((__uint128_t{1} << 96) | (__uint128_t{1} << 64) | (__uint128_t{1} << 32) | 1);
  };
  state->cpu.v[1] = splat(0x3f800000);
  state->cpu.v[2] = 0;
  state->cpu.v[4] = splat(0x7fc12345);
  state->cpu.cached_fpcr = 0;
  state->cpu.emulated_fpsr = 0;
  if (child && getenv("BERBERIS_CODE_CACHE_EXEC_SECONDARY")) {
    // Reach a continuation before ever calling its root. More than the cold
    // threshold is necessary to test the runtime resolver, not just interpretation.
    for (unsigned i = 0; i < 8; ++i) {
      state->cpu.insn_addr = pc + 4;
      ExecuteGuest(state);
    }
    EXPECT_EQ(state->cpu.x[0], 8u * 58);
    state->cpu.x[0] = 0;
    state->cpu.v[2] = 0;
  }
  unsigned repetitions = child ? 10 : 1200;
  for (unsigned i = 0; i < repetitions; ++i) {
    state->cpu.insn_addr = pc;
    ExecuteGuest(state);
  }
  EXPECT_EQ(state->cpu.x[0], repetitions * 59u);
  EXPECT_EQ(state->cpu.v[3], splat(0x3f7f8000));  // ARM estimate of 1.0.
  EXPECT_EQ(state->cpu.v[5], splat(0x7fc12345));
  const float accumulated = repetitions;
  uint32_t accumulated_bits;
  memcpy(&accumulated_bits, &accumulated, sizeof(accumulated_bits));
  EXPECT_EQ(state->cpu.v[2], splat(accumulated_bits));
  cache->WaitForIdle();
  auto stats = cache->stats();
  printf("CACHE_EXEC %s pc=%llx host=%llx hits=%llu queued=%llu written=%llu\n",
         child ? "child" : "parent",
         static_cast<unsigned long long>(pc),
         static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(&TryLiteTranslateRegion)),
         static_cast<unsigned long long>(stats.hits),
         static_cast<unsigned long long>(stats.queued),
         static_cast<unsigned long long>(stats.written));
  printf(
      "CACHE_REUSE child=%d aliases=%llu waits=%llu timeouts=%llu ahead_records=%llu "
      "ahead_entries=%llu allocated=%llu\n",
      child,
      static_cast<unsigned long long>(stats.alias_hits),
      static_cast<unsigned long long>(stats.pending_waits),
      static_cast<unsigned long long>(stats.wait_timeouts),
      static_cast<unsigned long long>(stats.preinstalled_records),
      static_cast<unsigned long long>(stats.preinstalled_entries),
      static_cast<unsigned long long>(stats.preinstalled_bytes));
  if (child) {
    if (getenv("BERBERIS_CODE_CACHE_EXEC_SECONDARY")) EXPECT_GE(stats.alias_hits, 1u);
    EXPECT_GE(stats.hits, 1u);
    EXPECT_EQ(stats.queued,
              0u);  // No compiler-produced record on the warm run.
  } else {
    ASSERT_GE(stats.written, 1u);
    pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
      alarm(20);
      setenv("BERBERIS_CODE_CACHE_EXEC_CHILD", "1", 1);
      execl("/proc/self/exe",
            "cache-exec-child",
            "--gtest_filter=PersistentCodeRuntime.ReusesOptimizedCodeAcrossExec",
            nullptr);
      _exit(127);
    }
    int status;
    ASSERT_EQ(waitpid(pid, &status, 0), pid);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
  }
  state->cpu = saved;
  translation->TestingClearStop(end);
  translation->InvalidateGuestRange(pc, end);
  GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(mapped), getpagesize());
  munmap(mapped, getpagesize());
  if (!child) unlink(path.c_str());
}
}  // namespace
}  // namespace berberis
