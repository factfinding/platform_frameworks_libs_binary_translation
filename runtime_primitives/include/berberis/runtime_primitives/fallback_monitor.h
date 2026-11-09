// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_FALLBACK_MONITOR_H_
#define BERBERIS_RUNTIME_PRIMITIVES_FALLBACK_MONITOR_H_

#include <atomic>
#include <cstddef>
#include <cstdint>

#include "berberis/guest_state/guest_addr.h"

namespace berberis {
struct InterpreterObserver;

// Little-endian, fixed-size on-disk ABI. A reader must ignore slots whose key
// is zero or has bit 63 set (publication in progress). Other keys are opcode+1.
// Live snapshots have individually atomic counters, not a global transaction.
constexpr size_t kFallbackMonitorCapacity = 65536;
constexpr size_t kFallbackMonitorFiles = 4;
struct FallbackMonitorHeader {
  char magic[8];
  uint32_t version;
  uint32_t capacity;
  uint64_t pid;
  uint64_t uid;
  uint64_t started_ns;
  std::atomic<uint64_t> dropped;
  char app[128];
  char translator_build_id[72];
  std::atomic<uint64_t> entries;
  // Events deliberately omitted because this word has no fallback evidence yet.
  std::atomic<uint64_t> skipped;
  uint8_t reserved[56];
};
struct FallbackMonitorRecord {
  std::atomic<uint64_t> key;
  std::atomic<uint64_t> interpreted;
  std::atomic<uint64_t> jit_rejections;
  std::atomic<uint64_t> cached_entries;
  std::atomic<uint64_t> cold_entries;
  std::atomic<uint64_t> interpreter_only;
  uint64_t example_pc;
  std::atomic<uint64_t> rejection_pc;
};
struct FallbackMonitorFile {
  FallbackMonitorHeader header;
  FallbackMonitorRecord records[kFallbackMonitorCapacity];
};
static_assert(sizeof(FallbackMonitorHeader) == 320);
static_assert(sizeof(FallbackMonitorRecord) == 64);
static_assert(std::atomic<uint64_t>::is_always_lock_free);

// This class also allows isolated tests without changing application settings.
class FallbackMonitor {
 public:
  // Directory must already exist. At most four files are retained. Live files
  // are locked, and never overwritten by a second process.
  static FallbackMonitor* Open(const char* directory, const char* app);
  ~FallbackMonitor();
  void Record(GuestAddr pc, uint32_t opcode, bool rejection, bool first, uint32_t tag);
  const FallbackMonitorFile* data() const { return file_; }
  void CloseAfterFork();

 private:
  FallbackMonitor(int fd, FallbackMonitorFile* file) : fd_(fd), file_(file) {}
  int fd_;
  FallbackMonitorFile* file_;
};

void InitFallbackMonitor();
bool IsFallbackMonitorEnabled();
InterpreterObserver GetFallbackMonitorObserver(GuestAddr pc, bool jit_enabled);
void RecordJitRejection(GuestAddr pc);
void PrepareFallbackMonitorForFork();
void FinishFallbackMonitorFork(bool child);

}  // namespace berberis
#endif
