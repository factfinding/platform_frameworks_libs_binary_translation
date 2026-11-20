// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "format.h"
#include "selinux.h"
#include "system_service.h"
#include "verity.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <map>
#include <mutex>
#include <tuple>

#include "berberis/base/config_globals.h"
#include "berberis/base/gettid.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/base/scoped_fd.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {
std::mutex g_aot_mutex;
pid_t g_aot_pid = GetpidSyscall();
struct Module {
  std::unique_ptr<MappedAotImage> image;
  std::chrono::steady_clock::time_point retry{};
  bool requested = false;
};
std::map<std::pair<std::string, uint64_t>, Module> g_modules;
std::map<std::string, std::vector<AotSourceRange>> g_source_ranges;
std::map<std::tuple<std::string, uint64_t, uint64_t>, std::vector<aot::ExecutableSegment>>
    g_segments;
constexpr size_t kMaxRememberedSegments = 4096;
uint64_t g_aot_hits = 0;
}  // namespace
void PrepareMappedAotForFork() {
  g_aot_mutex.lock();
}
void FinishMappedAotFork(bool child) {
  if (child) g_aot_pid = GetpidSyscall();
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
  if (g_aot_pid != pid) return false;
  // Do not delay another foreground translator while it binds a module.
  std::unique_lock lock(g_aot_mutex, std::try_to_lock);
  if (!lock.owns_lock()) return false;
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
    return false;
  const auto epoch = TranslationCache::GetInstance()->invalidation_epoch();
  HotProfileRecord captured;
  if (!CaptureCodeSourceRecord(pc, 4, &captured) || captured.path.empty()) return false;
  ScopedFd source(open(captured.path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  if (source.Get() < 0) aot::LogAotAccessFailure(aot::AotAccessOperation::kSourceOpen, errno);
  struct stat st{};
  if (source.Get() < 0 || fstat(source.Get(), &st) ||
      uint64_t(st.st_dev) != captured.mapping_device ||
      uint64_t(st.st_ino) != captured.mapping_inode)
    return false;
  const std::string source_key = aot::FileKey(source.Get(), params);
  auto [ranges, inserted] = g_source_ranges.try_emplace(source_key);
  if (inserted) ranges->second = aot::SourceRanges(source.Get());
  std::optional<uint64_t> vaddr;
  AotSourceRange range;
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
      break;
    }
  }
  if (!vaddr) return false;
  const std::string key = aot::FileKey(source.Get(), params, range);
  if (key.empty()) return false;
  auto& module = g_modules[{key, pc - *vaddr}];
  if (!module.image) {
    const auto now = std::chrono::steady_clock::now();
    if (now < module.retry) return false;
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
  if (!module.image || !module.image->Lookup(captured.file_offset, pc, code, coverage, unit))
    return false;
  if (epoch != TranslationCache::GetInstance()->invalidation_epoch()) return false;
  ++g_aot_hits;
  static ConfigStr diagnostics("BERBERIS_AOT_DIAGNOSTICS", "berberis.aot_diagnostics");
  if (diagnostics.get() && *diagnostics.get() == '1' &&
      (g_aot_hits <= 20 || g_aot_hits % 1000 == 0))
    fprintf(stderr,
            "berberis-aot: hit=%llu file_offset=0x%llx mapped_code=%llu\n",
            (unsigned long long)g_aot_hits,
            (unsigned long long)captured.file_offset,
            (unsigned long long)module.image->mapped_code_bytes());
  return true;
}
}  // namespace berberis
