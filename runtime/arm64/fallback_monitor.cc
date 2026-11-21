// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/runtime_primitives/fallback_monitor.h"

#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/system_properties.h>
#include <time.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <new>
#include <string>

#include "berberis/base/config_globals.h"
#include "berberis/base/forever_alloc.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/base/tracing.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {
constexpr uint64_t kPublishing = uint64_t{1} << 63;
// Never destroyed: threads can still run guest code while exit() runs destructors.
std::mutex& g_init_mutex = *NewForever<std::mutex>();
std::once_flag g_atfork;
std::atomic<pid_t> g_owner;
std::atomic<FallbackMonitor*> g_monitor;
bool g_open_attempted;
std::atomic<uint32_t> g_config_serial{~uint32_t{0}};
std::atomic<bool> g_enabled;
bool g_env_override;
char g_env_value[PROP_VALUE_MAX];

void BuildIdentity(char* output) {
  dl_iterate_phdr(
      [](dl_phdr_info* info, size_t, void* opaque) {
        auto anchor = reinterpret_cast<uintptr_t>(&BuildIdentity);
        bool match = false;
        for (size_t i = 0; i < info->dlpi_phnum; ++i) {
          const auto& h = info->dlpi_phdr[i];
          if (h.p_type == PT_LOAD && anchor >= info->dlpi_addr + h.p_vaddr &&
              anchor < info->dlpi_addr + h.p_vaddr + h.p_memsz)
            match = true;
        }
        if (!match) return 0;
        for (size_t i = 0; i < info->dlpi_phnum; ++i) {
          const auto& h = info->dlpi_phdr[i];
          if (h.p_type != PT_NOTE || h.p_memsz > 65536) continue;
          auto* bytes = reinterpret_cast<const uint8_t*>(info->dlpi_addr + h.p_vaddr);
          size_t offset = 0;
          while (offset + sizeof(Elf64_Nhdr) <= h.p_memsz) {
            Elf64_Nhdr note;
            memcpy(&note, bytes + offset, sizeof(note));
            offset += sizeof(note);
            size_t names = (uint64_t{note.n_namesz} + 3) & ~uint64_t{3};
            size_t desc = (uint64_t{note.n_descsz} + 3) & ~uint64_t{3};
            if (names > h.p_memsz - offset || desc > h.p_memsz - offset - names) break;
            if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
                !memcmp(bytes + offset, "GNU", 4) && note.n_descsz <= 32) {
              auto* out = static_cast<char*>(opaque);
              for (size_t j = 0; j < note.n_descsz; ++j)
                snprintf(out + j * 2, 3, "%02x", bytes[offset + names + j]);
            }
            offset += names + desc;
          }
        }
        return 1;
      },
      output);
}

bool Matches(const char* selected) {
  if (!selected[0] || strcmp(selected, "0") == 0) return false;
  if (strcmp(selected, "1") == 0) return true;
  const char* app = GetAppPackageName();
  return app && strcmp(selected, app) == 0;
}

void RefreshConfig(uint32_t serial) {
  ScopedErrno saved_errno;
  std::unique_lock lock(g_init_mutex, std::try_to_lock);
  if (!lock.owns_lock()) return;
  char value[PROP_VALUE_MAX] = {};
  __system_property_get("berberis.fallback_monitor", value);
  g_enabled.store(Matches(value), std::memory_order_relaxed);
  g_config_serial.store(serial, std::memory_order_release);
}

bool Enabled() {
  // ConfigStr is intentionally immutable; this diagnostic switch is live.
  // Android's area serial is a shared-memory read, not a property-service RPC.
  // In particular, avoid dynamic TLS lookup on this disabled hot path.
  if (g_env_override) return g_enabled.load(std::memory_order_relaxed);
  uint32_t current = __system_property_area_serial();
  if (g_config_serial.load(std::memory_order_acquire) != current) RefreshConfig(current);
  return g_enabled.load(std::memory_order_relaxed);
}

FallbackMonitor* GetMonitor() {
  ScopedErrno saved_errno;
  if (!Enabled()) return nullptr;
  // In CLONE_VM process children libc's cached PID can still name the parent.
  // They must not replace or write the parent address space's collector.
  if (g_owner.load(std::memory_order_relaxed) != syscall(SYS_getpid)) return nullptr;
  auto* monitor = g_monitor.load(std::memory_order_acquire);
  if (monitor) return monitor;
  std::unique_lock lock(g_init_mutex, std::try_to_lock);
  if (!lock.owns_lock()) return nullptr;
  if (g_open_attempted) return g_monitor.load(std::memory_order_acquire);
  std::string directory;
  const char* override_dir = getenv("BERBERIS_FALLBACK_MONITOR_DIR");
  if (override_dir && override_dir[0]) {
    directory = override_dir;
  } else {
    const char* private_dir = GetAppPrivateDir();
    if (!private_dir || !private_dir[0]) return nullptr;
    directory = std::string(private_dir) + "/code_cache";
    if (mkdir(directory.c_str(), 0700) != 0 && errno != EEXIST) {
      g_open_attempted = true;
      TRACE_AND_ALOGE("berberis-fallback: cannot create code-cache directory");
      return nullptr;
    }
    directory += "/berberis-fallback";
    if (mkdir(directory.c_str(), 0700) != 0 && errno != EEXIST) {
      g_open_attempted = true;
      TRACE_AND_ALOGE("berberis-fallback: cannot create monitor directory");
      return nullptr;
    }
  }
  monitor = FallbackMonitor::Open(directory.c_str(), GetAppPackageName());
  g_open_attempted = true;
  g_monitor.store(monitor, std::memory_order_release);
  if (!monitor) {
    TRACE_AND_ALOGE(
        "berberis-fallback: collector unavailable (permissions, storage, or four live "
        "collectors); restart this process to retry");
  }
  return monitor;
}

void Observe(void* context, GuestAddr pc, uint32_t opcode, bool first, uint32_t tag) {
  static_cast<FallbackMonitor*>(context)->Record(pc, opcode, false, first, tag);
}
}  // namespace

FallbackMonitor* FallbackMonitor::Open(const char* directory, const char* app) {
  ScopedErrno saved_errno;
  int dir = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
  if (dir < 0) return nullptr;
  const auto pid = static_cast<uint64_t>(syscall(SYS_getpid));
  int fd = -1;
  for (size_t i = 0; i < kFallbackMonitorFiles; ++i) {
    char name[40];
    snprintf(name, sizeof(name), "fallback-v2-%zu.bin", (pid + i) % kFallbackMonitorFiles);
    fd = openat(dir, name, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
    if (fd < 0) continue;
    struct stat st{};
    if (fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid() && st.st_nlink == 1 &&
        flock(fd, LOCK_EX | LOCK_NB) == 0 && fchmod(fd, 0600) == 0 && ftruncate(fd, 0) == 0 &&
        ftruncate(fd, sizeof(FallbackMonitorFile)) == 0)
      break;
    close(fd);
    fd = -1;
  }
  close(dir);
  if (fd < 0) return nullptr;
  void* mapping =
      mmap(nullptr, sizeof(FallbackMonitorFile), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (mapping == MAP_FAILED) {
    close(fd);
    return nullptr;
  }
  auto* file = new (mapping) FallbackMonitorFile{};
  file->header.version = 2;
  file->header.capacity = kFallbackMonitorCapacity;
  file->header.pid = pid;
  file->header.uid = getuid();
  timespec now{};
  clock_gettime(CLOCK_MONOTONIC, &now);
  file->header.started_ns = static_cast<uint64_t>(now.tv_sec) * 1000000000 + now.tv_nsec;
  snprintf(file->header.app, sizeof(file->header.app), "%s", app ? app : "standalone");
  BuildIdentity(file->header.translator_build_id);
  // Publish magic last. Exporters also check the file size and version.
  memcpy(file->header.magic, "BFBMON2", 8);
  return new FallbackMonitor(fd, file);
}

FallbackMonitor::~FallbackMonitor() {
  if (file_) {
    msync(file_, sizeof(*file_), MS_SYNC);
    CloseAfterFork();
  }
}

void FallbackMonitor::CloseAfterFork() {
  if (!file_) return;
  munmap(file_, sizeof(*file_));
  close(fd_);
  file_ = nullptr;
}

void FallbackMonitor::Record(GuestAddr pc,
                             uint32_t opcode,
                             bool rejection,
                             bool first,
                             uint32_t tag) {
  // A guest fork may return into an already observed interpreter batch. The
  // child hook closes this copied collector, but that batch still holds its
  // observer. Skip its remainder; the next batch obtains the child's collector.
  if (!file_) return;
  const uint64_t key = uint64_t{opcode} + 1;
  const bool evidence = rejection || (first && tag == 1) || tag == 3;
  // Mix every encoding bit: nearby register/immediate variants otherwise form
  // long clusters. Published keys never change, so counter updates stay safe
  // without locking, reclamation or relabeling an old instruction's counts.
  uint32_t hash = opcode;
  hash ^= hash >> 16;
  hash *= 0x7feb352d;
  hash ^= hash >> 15;
  hash *= 0x846ca68b;
  hash ^= hash >> 16;
  size_t index = hash;
  // Bound work even when the table is full or adversarially colliding.
  for (size_t probe = 0; probe < 128; ++probe) {
    auto& r = file_->records[(index + probe) & (kFallbackMonitorCapacity - 1)];
    uint64_t seen = r.key.load(std::memory_order_acquire);
    if (!seen) {
      // Cold startup and companion instructions cannot allocate slots. Once
      // a word has actual rejection/entry evidence, count every interpretation
      // of that word, including later appearances as a batch companion.
      if (!evidence) {
        file_->header.skipped.fetch_add(1, std::memory_order_relaxed);
        return;
      }
      file_->header.entries.fetch_add(1, std::memory_order_relaxed);
      if (r.key.compare_exchange_strong(seen, key | kPublishing, std::memory_order_acq_rel)) {
        r.example_pc = pc;
        r.key.store(key, std::memory_order_release);
        seen = key;
      } else {
        file_->header.entries.fetch_sub(1, std::memory_order_relaxed);
      }
    }
    if (seen == (key | kPublishing)) break;  // bounded, never wait for another thread
    if (seen != key) continue;
    if (rejection) {
      r.rejection_pc.store(pc, std::memory_order_relaxed);
      r.jit_rejections.fetch_add(1, std::memory_order_relaxed);
    } else {
      r.interpreted.fetch_add(1, std::memory_order_relaxed);
      if (first && tag == 1) r.cached_entries.fetch_add(1, std::memory_order_relaxed);
      if (first && tag == 2) r.cold_entries.fetch_add(1, std::memory_order_relaxed);
      if (tag == 3) r.interpreter_only.fetch_add(1, std::memory_order_relaxed);
    }
    return;
  }
  (evidence ? file_->header.dropped : file_->header.skipped)
      .fetch_add(1, std::memory_order_relaxed);
}

void InitFallbackMonitor() {
  std::call_once(g_atfork, [] {
    if (const char* value = getenv("BERBERIS_FALLBACK_MONITOR")) {
      g_env_override = true;
      snprintf(g_env_value, sizeof(g_env_value), "%s", value);
      g_enabled.store(Matches(g_env_value), std::memory_order_relaxed);
    }
    int error = pthread_atfork(
        PrepareFallbackMonitorForFork,
        [] { FinishFallbackMonitorFork(false); },
        [] { FinishFallbackMonitorFork(true); });
    if (error == 0) g_owner.store(syscall(SYS_getpid), std::memory_order_relaxed);
  });
}

bool IsFallbackMonitorEnabled() {
  return Enabled();
}

InterpreterObserver GetFallbackMonitorObserver(GuestAddr pc, bool jit_enabled) {
  auto* monitor = GetMonitor();
  if (!monitor) return {};
  uint32_t tag = 3;
  if (jit_enabled) {
    auto code = TranslationCache::GetInstance()->GetHostCodePtr(pc)->load();
    tag = code == kEntryInterpret ? 1 : code == kEntryNotTranslated ? 2 : 0;
  }
  return {monitor, Observe, tag};
}

void RecordJitRejection(GuestAddr pc) {
  if (auto* monitor = GetMonitor())
    monitor->Record(pc, *ToHostAddr<const uint32_t>(pc), true, false, 0);
}

void PrepareFallbackMonitorForFork() {
  g_init_mutex.lock();
}
void FinishFallbackMonitorFork(bool child) {
  if (child) {
    // No allocation/free in the atfork child. The tiny copied owner object is
    // abandoned, while its inherited mapping and descriptor are released.
    if (auto* monitor = g_monitor.exchange(nullptr)) monitor->CloseAfterFork();
    g_owner.store(syscall(SYS_getpid), std::memory_order_relaxed);
    g_open_attempted = false;
    g_config_serial.store(~uint32_t{0}, std::memory_order_relaxed);
  }
  g_init_mutex.unlock();
}
}  // namespace berberis
