// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include "berberis/runtime_primitives/hot_profile.h"

#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysmacros.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

#include "berberis/base/config_globals.h"
#include "berberis/base/forever_alloc.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"

#include <sys/ioctl.h>
#include <array>
#include <map>
#include <mutex>
#include "berberis/base/scoped_fd.h"

namespace berberis {
namespace {
constexpr size_t kMaxRegionBytes = 1024;
constexpr off_t kMaxJournalBytes = 4 * 1024 * 1024;

bool ValidRecord(const HotProfileRecord& record) {
  return !record.path.empty() && record.path.front() == '/' && record.path.size() <= 4096 &&
         record.path.find_first_of("\t\r\n") == std::string::npos &&
         record.path.find('\0') == std::string::npos && !record.bytes.empty() &&
         record.bytes.size() <= kMaxRegionBytes && record.bytes.size() % 4 == 0 &&
         record.file_offset <= UINT64_MAX - record.bytes.size();
}
}  // namespace

namespace {
// Linux UAPI PROCMAP_QUERY (struct size 104); local spelling supports Android
// headers predating the ioctl. No kernel configuration or security mode change.
struct SourceMapQuery {
  uint64_t size, flags, address, start, end, permissions, page_size, offset, inode;
  uint32_t major, minor, name_size, build_id_size;
  uint64_t name_address, build_id_address;
};
static_assert(sizeof(SourceMapQuery) == 104);
constexpr unsigned long kSourceMapQuery = _IOWR('f', 17, SourceMapQuery);
// Never destroyed: threads can still translate while exit() runs destructors.
std::mutex& g_sources_mutex = *NewForever<std::mutex>();
auto& g_sources = *NewForever<std::map<GuestAddr, HotProfileRecord>>();
pid_t g_sources_pid = 0;
bool g_query_unsupported = false;
CodeSourceStats g_source_stats{};
// Returns -1 only when the fast interface is unavailable, 0 for a rejected VMA.
int QuerySource(GuestAddr pc, size_t size, HotProfileRecord* out) {
  std::lock_guard lock(g_sources_mutex);
  if (g_sources_pid != getpid()) {
    g_sources.clear();
    g_sources_pid = getpid();
  }
  if (g_query_unsupported) return -1;
  ScopedFd maps(open("/proc/self/maps", O_RDONLY | O_CLOEXEC));
  if (maps.Get() < 0) return -1;
  std::array<char, 4096> name{};
  SourceMapQuery q{};
  q.size = sizeof(q);
  q.address = pc;
  q.name_size = name.size();
  q.name_address = reinterpret_cast<uintptr_t>(name.data());
  ++g_source_stats.queries;
  if (ioctl(maps.Get(), kSourceMapQuery, &q)) {
    if (errno == ENOTTY || errno == EINVAL || errno == ENOSYS || errno == EPERM ||
        errno == EACCES) {
      g_query_unsupported = true;
      return -1;
    }
    return 0;
  }
  if (q.start > pc || q.end < pc + size || !(q.permissions & 1) || (q.permissions & 2) ||
      !q.inode || !q.name_size || q.name_size > name.size() ||
      (!(q.permissions & 4) && !GuestMapShadow::GetInstance()->IsExecutable(pc, size)) ||
      q.offset > UINT64_MAX - (pc - q.start))
    return 0;
  std::string path(name.data(), q.name_size - 1);
  if (path.empty() || path[0] != '/' || path.ends_with(" (deleted)")) return 0;
  auto it = g_sources.find(q.start);
  const uint64_t dev = makedev(q.major, q.minor);
  if (it != g_sources.end() && it->second.mapping_end == q.end &&
      it->second.mapping_inode == q.inode && it->second.mapping_device == dev &&
      it->second.file_offset == q.offset && it->second.path == path) {
    ++g_source_stats.hits;
  } else {
    if (g_sources.size() >= 4096) g_sources.clear();
    HotProfileRecord hint{};
    hint.path = std::move(path);
    hint.file_offset = q.offset;
    hint.mapping_start = q.start;
    hint.mapping_end = q.end;
    hint.mapping_device = dev;
    hint.mapping_inode = q.inode;
    it = g_sources.insert_or_assign(q.start, std::move(hint)).first;
  }
  *out = it->second;
  out->file_offset += pc - q.start;
  return 1;
}
}  // namespace
void NotifyCodeSourceMappingChange(GuestAddr start, size_t size) {
  std::lock_guard lock(g_sources_mutex);
  const GuestAddr end = size > UINT64_MAX - start ? UINT64_MAX : start + size;
  auto it = g_sources.upper_bound(start);
  if (it != g_sources.begin()) --it;
  while (it != g_sources.end() && it->first < end) {
    if (it->second.mapping_end > start)
      it = g_sources.erase(it);
    else
      ++it;
  }
}
void RegisterCodeSourceMapping(GuestAddr start, size_t size) {
  ScopedErrno preserve_errno;
  NotifyCodeSourceMappingChange(start, size);
  // Module loaders and mmap/mprotect converge at SetExecutable. Registration
  // is bounded to one VMA query; subsequent segments are discovered on demand.
  HotProfileRecord record{};
  if (size && QuerySource(start, 1, &record) > 0) {
    std::lock_guard lock(g_sources_mutex);
    ++g_source_stats.registrations;
  }
}
void PrepareCodeSourcesForFork() {
  g_sources_mutex.lock();
}
void FinishCodeSourcesFork(bool child) {
  if (child) {
    g_sources_pid = 0;
  }
  g_sources_mutex.unlock();
}
CodeSourceStats GetCodeSourceStats() {
  std::lock_guard lock(g_sources_mutex);
  return g_source_stats;
}
bool CaptureCodeSourceRecord(GuestAddr pc, size_t size, HotProfileRecord* record) {
  return CaptureCodeSourceRecord(pc, size, record, kMaxRegionBytes);
}
bool CaptureCodeSourceRecord(GuestAddr pc, size_t size, HotProfileRecord* record, size_t max_size) {
  ScopedErrno preserve_errno;
  if (!record) return false;
  *record = {};
  if (!size || size > max_size || (pc | size) % 4 || pc > UINT64_MAX - size) return false;
  HotProfileRecord fresh{};
  int result = QuerySource(pc, size, &fresh);
  if (result < 0) {
    {
      std::lock_guard lock(g_sources_mutex);
      ++g_source_stats.scans;
    }
    return size <= kMaxRegionBytes && CaptureHotProfileRecord(pc, size, record);
  }
  if (!result) return false;
  fresh.bytes.resize(size);
  iovec local{fresh.bytes.data(), size}, remote{reinterpret_cast<void*>(pc), size};
  if (syscall(__NR_process_vm_readv, getpid(), &local, 1, &remote, 1, 0) != static_cast<long>(size))
    return false;
  *record = std::move(fresh);
  return true;
}

bool CaptureHotProfileRecord(GuestAddr pc, size_t size, HotProfileRecord* record) {
  ScopedErrno preserve_errno;
  if (!record) return false;
  HotProfileCapture capture{pc, size, {}};
  CaptureHotProfileRecords(std::span(&capture, 1));
  if (capture.record.path.empty()) return false;
  *record = std::move(capture.record);
  return true;
}

void CaptureHotProfileRecords(std::span<HotProfileCapture> captures) {
  ScopedErrno preserve_errno;
  std::vector<HotProfileCapture*> ordered;
  ordered.reserve(captures.size());
  for (auto& capture : captures) {
    capture.record = {};
    if (capture.size && capture.size <= kMaxRegionBytes && !(capture.size % 4) &&
        !(capture.pc % 4) && capture.pc <= UINT64_MAX - capture.size)
      ordered.push_back(&capture);
  }
  if (ordered.empty()) return;
  std::sort(
      ordered.begin(), ordered.end(), [](const auto* a, const auto* b) { return a->pc < b->pc; });
  FILE* maps = fopen("/proc/self/maps", "re");
  if (!maps) return;
  char* line = nullptr;
  size_t capacity = 0;
  size_t next = 0;
  while (next < ordered.size() && getline(&line, &capacity, maps) > 0) {
    uintptr_t start, end;
    uint64_t offset;
    unsigned long inode;
    unsigned device_major, device_minor;
    char permissions[5]{};
    int path_start = 0;
    if (sscanf(line,
               "%" SCNxPTR "-%" SCNxPTR " %4s %" SCNx64 " %x:%x %lu %n",
               &start,
               &end,
               permissions,
               &offset,
               &device_major,
               &device_minor,
               &inode,
               &path_start) != 7 ||
        !path_start)
      continue;
    while (next < ordered.size() && ordered[next]->pc < end) {
      auto& capture = *ordered[next++];
      auto [pc, size] = std::pair(capture.pc, capture.size);
      // Gaps, cross-map, writable, anonymous and inaccessible code are rejected.
      if (pc < start || pc + size > end || permissions[0] != 'r' || permissions[1] != '-' ||
          (permissions[2] != 'x' && !GuestMapShadow::GetInstance()->IsExecutable(pc, size)) ||
          inode == 0 || offset > UINT64_MAX - (pc - start))
        continue;
      HotProfileRecord candidate;
      candidate.path = line + path_start;
      if (!candidate.path.empty() && candidate.path.back() == '\n') candidate.path.pop_back();
      if (candidate.path.ends_with(" (deleted)")) continue;
      candidate.file_offset = offset + pc - start;
      candidate.mapping_start = start;
      candidate.mapping_end = end;
      candidate.mapping_device = makedev(device_major, device_minor);
      candidate.mapping_inode = inode;
      candidate.bytes.resize(size);
      if (!ValidRecord(candidate)) continue;
      iovec local{candidate.bytes.data(), size};
      iovec remote{reinterpret_cast<void*>(pc), size};
      // Read each source again; a mapping snapshot never authorizes a direct load.
      if (syscall(__NR_process_vm_readv, getpid(), &local, 1, &remote, 1, 0) !=
          static_cast<long>(size))
        continue;
      capture.record = std::move(candidate);
    }
  }
  free(line);
  fclose(maps);
}

bool AppendHotProfileRecord(const char* directory, const HotProfileRecord& record) {
  ScopedErrno preserve_errno;
  if (!directory || !ValidRecord(record)) return false;
  int dir = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (dir < 0) return false;
  // Open per append: no inherited file descriptor or mutex survives fork.
  // One journal per process, capped at 4 MiB; contention drops profiling data.
  char name[96];
  snprintf(name, sizeof(name), "hot-v1-%u.tsv", getpid());
  int fd =
      openat(dir, name, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
  close(dir);
  if (fd < 0) return false;
  struct stat st{};
  bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid() && st.st_nlink == 1;
  if (!ok) {
    close(fd);
    return false;
  }
  // Locks are held only while appending profiling data, never by generated code.
  if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
    close(fd);
    return false;
  }
  char prefix[64];
  snprintf(prefix, sizeof(prefix), "BERBERIS_HOT_V1\t%" PRIx64 "\t", record.file_offset);
  std::string entry = prefix;
  constexpr char kHex[] = "0123456789abcdef";
  for (uint8_t byte : record.bytes) {
    entry.push_back(kHex[byte >> 4]);
    entry.push_back(kHex[byte & 15]);
  }
  entry += '\t';
  entry += record.path;
  entry += '\n';
  ok = fstat(fd, &st) == 0 && st.st_size >= 0 &&
       st.st_size <= kMaxJournalBytes - static_cast<off_t>(entry.size());
  if (ok) {
    // A short append leaves a rejected/truncated record; don't retry into a
    // record written by another thread after a signal handler changes flow.
    ok = write(fd, entry.data(), entry.size()) == static_cast<ssize_t>(entry.size());
    if (!ok) ftruncate(fd, st.st_size);
  }
  flock(fd, LOCK_UN);
  close(fd);
  return ok;
}

void RecordHotRegionForProfiling(GuestAddr pc, size_t size) {
  ScopedErrno preserve_errno;
  static ConfigStr directory("BERBERIS_HOT_PROFILE_DIR", "berberis.hot_profile_dir");
  if (!directory.get() || !*directory.get()) return;
  // Explicit opt-in directory must already exist and be writable by the app.
  // The collector never creates directories in another package's data.
  HotProfileRecord record;
  if (CaptureHotProfileRecord(pc, size, &record)) {
    AppendHotProfileRecord(directory.get(), record);
  }
}
}  // namespace berberis
