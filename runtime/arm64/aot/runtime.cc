// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "format.h"
#include "profile.h"
#include "selinux.h"
#include "system_service.h"
#include "verity.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <tuple>

#include "berberis/base/config_globals.h"
#include "berberis/base/forever_alloc.h"
#include "berberis/base/gettid.h"
#include "berberis/base/logging.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/base/scoped_fd.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/source_identity.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {
// Never destroyed: exit() runs static destructors while other threads (an
// app's own after System.exit(), the background gear-up worker) may still
// translate and look up AOT units. A destroyed mutex aborts in bionic.
std::timed_mutex& g_aot_mutex = *NewForever<std::timed_mutex>();
// A lookup that finds the mutex held waits this long for it. Giving up at
// once left the entry to JIT for the rest of the process, and the function's
// further execution there missed again: 12% of Genshin's lookups found the
// mutex held, and a third of its first-gear JIT regions in libyuanshen.so
// started at unit entries. A lookup holds it about a millisecond at most,
// binding a large artifact longer; a lookup waiting past that still misses.
constexpr auto kAotLookupWait = std::chrono::milliseconds(20);
pid_t g_aot_pid = GetpidSyscall();
struct Module {
  std::unique_ptr<MappedAotImage> image;
  std::chrono::steady_clock::time_point retry{};
  bool requested = false;
};
auto& g_modules = *NewForever<std::map<std::pair<std::string, uint64_t>, Module>>();
auto& g_source_ranges = *NewForever<std::map<std::string, std::vector<AotSourceRange>>>();
auto& g_segments = *NewForever<
    std::map<std::tuple<std::string, uint64_t, uint64_t>, std::vector<aot::ExecutableSegment>>>();
constexpr size_t kMaxRememberedSegments = 4096;
uint64_t g_aot_hits = 0;
// berberis.aot_profile_units: file offsets of JIT translation starts in large
// installed source ranges, by FileKey, sent to the system broker in batches.
struct ProfileBatch {
  std::vector<uint64_t> offsets;
  std::chrono::steady_clock::time_point sent{};
};
auto& g_profile_batches = *NewForever<std::map<std::string, ProfileBatch>>();
constexpr auto kProfileBatchInterval = std::chrono::seconds(30);
uint64_t g_profile_offsets_sent = 0;
// Called with g_aot_mutex held. A batch goes out at aot::ProfileBatchOffsets()
// offsets, or with the first miss 30 seconds after the previous one; an
// unavailable broker loses it.
void NoteProfileOffset(const std::string& key, int source, AotSourceRange range, uint64_t offset) {
  static const size_t batch_offsets = aot::ProfileBatchOffsets();
  auto& batch = g_profile_batches[key];
  const auto now = std::chrono::steady_clock::now();
  if (batch.sent == std::chrono::steady_clock::time_point{}) batch.sent = now;
  batch.offsets.push_back(offset);
  if (batch.offsets.size() < batch_offsets && now - batch.sent < kProfileBatchInterval) return;
  std::sort(batch.offsets.begin(), batch.offsets.end());
  batch.offsets.erase(std::unique(batch.offsets.begin(), batch.offsets.end()), batch.offsets.end());
  for (size_t i = 0; i < batch.offsets.size(); i += aot::kMaxProfileBatch) {
    const size_t count = std::min(aot::kMaxProfileBatch, batch.offsets.size() - i);
    if (aot::SendSystemProfile(source, range, std::span(batch.offsets).subspan(i, count)))
      g_profile_offsets_sent += count;
  }
  batch.offsets.clear();
  batch.sent = now;
}

// berberis.aot_diagnostics: why lookups miss. Misses before the AOT mutex
// (another process image after fork, the mutex busy) are atomic counts; the
// others are counted by reason with the mutex held, and every 10 s a summary
// goes to the log, in the same call.
std::atomic<uint64_t> g_aot_fork_misses{0}, g_aot_busy_misses{0};
// Lookups that waited for the mutex (kAotLookupWait), and how long in all.
std::atomic<uint64_t> g_aot_waits{0}, g_aot_wait_us{0};
auto& g_aot_miss_reasons = *NewForever<std::map<std::string, uint64_t>>();
bool AotDiagnostics() {
  static ConfigStr diagnostics("BERBERIS_AOT_DIAGNOSTICS", "berberis.aot_diagnostics");
  return diagnostics.get() && *diagnostics.get() == '1';
}
// With diagnostics, how long lookups held the mutex, by outcome (a miss
// reason, or "hit"). g_aot_held_since is when the current holder took it,
// and zero without diagnostics. Both are used with g_aot_mutex held.
auto& g_aot_hold_ns = *NewForever<std::map<std::string, uint64_t>>();
std::chrono::steady_clock::time_point g_aot_held_since{};
void NoteAotHold(const char* outcome) {
  if (g_aot_held_since == std::chrono::steady_clock::time_point{}) return;
  g_aot_hold_ns[outcome] += std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - g_aot_held_since)
                                .count();
  g_aot_held_since = {};
}
// Called with g_aot_mutex held.
void ReportAotLookups() {
  static std::chrono::steady_clock::time_point next{};
  const auto now = std::chrono::steady_clock::now();
  if (now < next || !AotDiagnostics()) return;
  next = now + std::chrono::seconds(10);
  std::string text;
  for (const auto& [reason, count] : g_aot_miss_reasons)
    text += ", " + reason + " " + std::to_string(count);
  ALOGI("berberis-aot: lookups hit %llu, waited %llu (%llu us); missed: busy %llu, fork %llu%s",
        static_cast<unsigned long long>(g_aot_hits),
        static_cast<unsigned long long>(g_aot_waits.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_aot_wait_us.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_aot_busy_misses.load(std::memory_order_relaxed)),
        static_cast<unsigned long long>(g_aot_fork_misses.load(std::memory_order_relaxed)),
        text.c_str());
  uint64_t held = 0;
  std::string by_outcome;
  for (const auto& [outcome, ns] : g_aot_hold_ns) {
    held += ns;
    by_outcome += ", " + outcome + " " + std::to_string(ns / 1000);
  }
  const auto checks = MappedAotImage::GetSourceCheckStats();
  ALOGI("berberis-aot: mutex held %llu us%s; unit source checks %llu (%llu KiB)",
        static_cast<unsigned long long>(held / 1000),
        by_outcome.c_str(),
        static_cast<unsigned long long>(checks.checks),
        static_cast<unsigned long long>(checks.bytes / 1024));
}
// Called with g_aot_mutex held.
bool MissedBecause(const char* reason) {
  NoteAotHold(reason);
  ++g_aot_miss_reasons[reason];
  ReportAotLookups();
  return false;
}
}  // namespace
void PrepareMappedAotForFork() {
  g_aot_mutex.lock();
}
void FinishMappedAotFork(bool child) {
  if (child) {
    g_aot_pid = GetpidSyscall();
    g_profile_batches.clear();  // The parent reports its own.
  }
  g_aot_mutex.unlock();
}
bool TryMappedAot(GuestAddr pc,
                  const LiteTranslateParams& params,
                  HostCodePiece* code,
                  size_t* coverage,
                  std::pair<GuestAddr, GuestAddr>* unit) {
  ScopedErrno preserve;
  static ConfigStr config("BERBERIS_AOT_DIR", "berberis.aot_dir");
  const char* directory = config.get();
  const bool private_store = directory && *directory;
  const pid_t pid = GetpidSyscall();
  if (g_aot_pid != pid) {
    g_aot_fork_misses.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  // An open artifact keeps descriptors that a zygote fork rejects. A zygote's
  // preload uses the JIT; its fork children open the artifacts themselves.
  if (InZygoteProcess()) return false;
  std::unique_lock lock(g_aot_mutex, std::try_to_lock);
  if (!lock.owns_lock()) {
    const auto start = std::chrono::steady_clock::now();
    const bool acquired = lock.try_lock_for(kAotLookupWait);
    const auto waited = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start);
    g_aot_waits.fetch_add(1, std::memory_order_relaxed);
    g_aot_wait_us.fetch_add(waited.count(), std::memory_order_relaxed);
    if (!acquired) {
      g_aot_busy_misses.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
  }
  g_aot_held_since =
      AotDiagnostics() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
  // One snapshot per consumer process, including children of a preloaded
  // zygote. It is diagnostic only: the kernel always decides access.
  static pid_t status_pid = 0;
  if (status_pid != pid) {
    status_pid = pid;
    aot::LogSelinuxStatus("consumer");
  }
  struct stat dir_stat{};
  if (private_store && (lstat(directory, &dir_stat) || !S_ISDIR(dir_stat.st_mode) ||
                        dir_stat.st_uid != getuid() || (dir_stat.st_mode & 0077)))
    return MissedBecause("private store");
  const auto epoch = TranslationCache::GetInstance()->invalidation_epoch();
  HotProfileRecord captured;
  if (!CaptureCodeSourceRecord(pc, 4, &captured) || captured.path.empty())
    return MissedBecause("no file mapping");
  ScopedFd source(open(captured.path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  if (source.Get() < 0) aot::LogAotAccessFailure(aot::AotAccessOperation::kSourceOpen, errno);
  struct stat st{};
  if (source.Get() < 0 || fstat(source.Get(), &st) ||
      !MappedFileMatches(source.Get(), st, captured.mapping_device, captured.mapping_inode))
    return MissedBecause("source identity");
  const std::string source_key = aot::FileKey(source.Get(), params);
  auto [ranges, inserted] = g_source_ranges.try_emplace(source_key);
  if (inserted) ranges->second = aot::SourceRanges(source.Get());
  std::optional<uint64_t> vaddr;
  AotSourceRange range;
  uint64_t executable_bytes = 0;
  for (auto candidate : ranges->second) {
    if (captured.file_offset < candidate.offset ||
        (candidate.size && captured.file_offset - candidate.offset >= candidate.size))
      continue;
    // source_key covers the file's fstat identity, so the program headers
    // read here stay valid for as long as the key does.
    auto [segments, read] =
        g_segments.try_emplace(std::tuple(source_key, candidate.offset, candidate.size));
    if (read) {
      if (g_segments.size() > kMaxRememberedSegments) {
        g_segments.clear();
        segments = g_segments.try_emplace(std::tuple(source_key, candidate.offset, candidate.size))
                       .first;
      }
      segments->second = aot::ExecutableSegments(source.Get(), candidate);
    }
    vaddr = aot::ElfAddress(segments->second, captured.file_offset, candidate);
    if (vaddr) {
      range = candidate;
      executable_bytes = aot::ExecutableBytes(segments->second);
      break;
    }
  }
  if (!vaddr) return MissedBecause("no source range");
  const std::string key = aot::FileKey(source.Get(), params, range);
  if (key.empty()) return MissedBecause("file key");
  auto& module = g_modules[{key, pc - *vaddr}];
  // berberis.aot_profile_units: a miss in a large installed source range is a
  // JIT translation start that the range's artifact should cover next time.
  static const bool profile_units = aot::AotProfileUnitsEnabled();
  static const uint64_t profile_min_bytes = aot::ProfileMinBytes();
  const bool profiled = profile_units && !private_store && params.enable_aot_function_units &&
                        executable_bytes > profile_min_bytes;
  auto miss = [&](const char* reason) {
    if (profiled) NoteProfileOffset(key, source.Get(), range, captured.file_offset);
    return MissedBecause(reason);
  };
  if (!module.image) {
    const auto now = std::chrono::steady_clock::now();
    if (now < module.retry) return miss("artifact retry wait");
    module.retry = now + std::chrono::seconds(1);
    bool verity = false;
    ScopedFd artifact(
        private_store ? open((std::string(directory) + "/" + key + ".aot").c_str(),
                             O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
                      : aot::LookupSystemArtifact(source.Get(), *vaddr, range, params, &verity));
    if (private_store && artifact.Get() < 0)
      aot::LogAotAccessFailure(aot::AotAccessOperation::kArtifactOpen, errno);
    struct stat ast{};
    if (artifact.Get() >= 0 && !fstat(artifact.Get(), &ast) && S_ISREG(ast.st_mode) &&
        (private_store ? ast.st_uid == getuid() : (ast.st_uid == 1000 || ast.st_uid == 0)) &&
        !(ast.st_mode & 0222) && (!verity || aot::MeasureVerity(artifact.Get()))) {
      std::string error;
      module.image = MappedAotImage::Open(artifact.Get(), source.Get(), params, &error, range);
    }
    if (private_store && !module.image && !module.requested)
      module.requested = aot::RequestCompilation(directory, source.Get(), *vaddr, params, range);
  }
  if (!module.image) return miss("no artifact");
  if (!module.image->Lookup(captured.file_offset, pc, code, coverage, unit))
    return miss(MappedAotImage::LastLookupFailure());
  if (epoch != TranslationCache::GetInstance()->invalidation_epoch())
    return MissedBecause("epoch changed");
  ++g_aot_hits;
  NoteAotHold("hit");
  ReportAotLookups();
  if (AotDiagnostics() && (g_aot_hits <= 20 || g_aot_hits % 1000 == 0))
    fprintf(stderr,
            "berberis-aot: hit=%llu file_offset=0x%llx mapped_code=%llu\n",
            (unsigned long long)g_aot_hits,
            (unsigned long long)captured.file_offset,
            (unsigned long long)module.image->mapped_code_bytes());
  return true;
}
}  // namespace berberis
