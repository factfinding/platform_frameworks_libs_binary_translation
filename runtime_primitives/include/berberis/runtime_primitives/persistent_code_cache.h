// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_PERSISTENT_CODE_CACHE_H_
#define BERBERIS_RUNTIME_PRIMITIVES_PERSISTENT_CODE_CACHE_H_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "berberis/guest_state/guest_addr.h"

namespace berberis {
class MachineCode;
struct LiteTranslateParams;

// Only immutable, file-backed source is persisted. Tickets cover the entire
// analysis window, including instructions beyond a translated prefix.
struct PersistentCodeTicket {
  GuestAddr pc = 0;
  uint64_t epoch = 0;
  std::string key;
  std::string configuration;
  std::vector<uint8_t> source;
  explicit operator bool() const { return !key.empty(); }
};

struct PersistentCodeStats {
  uint64_t hits, misses, queued, written, rejected, dropped;
  uint64_t read_requests, disk_hits, prewarmed, evicted;
  uint64_t resident_bytes, resident_records, raw_bytes, packed_bytes;
  uint64_t alias_hits, pending_waits, wait_timeouts, absent, contended;
  uint64_t preinstalled_records, preinstalled_entries, preinstalled_bytes;
  uint64_t index_records;
  // Worker-only maintenance counters; no instrumentation in generated code.
  uint64_t mapping_scans, shard_rewrites, shard_write_bytes, shard_appends;
  // Opt-in scheduling diagnostics, wall nanoseconds; no per-call logging.
  uint64_t foreground_lock_wait_ns, foreground_lock_hold_ns;
  uint64_t foreground_order_ns, background_order_ns, foreground_order_count;
  uint64_t preinstall_requests, background_order_count, stale_preinstall_requests;
  uint64_t read_catalog_parses, read_catalog_reuses, read_index_bytes;
  // Compiled records not written because their shard already holds them.
  uint64_t unchanged_records;
};

enum class PersistentCodeLoadResult { kHit, kPending, kMissing, kInvalid, kContended };

struct PersistentCodeCacheOptions {
  // Per-process cache directory quota. Zero means no quota: shards grow to the
  // corruption bound (kMaxShardBytes) and nothing is evicted for space; the
  // runtime uses that unless berberis.code_cache_disk_mb sets a quota.
  size_t disk_bytes = 128 * 1024 * 1024;
  // Decoded record allocations and conservative container accounting. The
  // executable code pool and bounded worker scratch space are separate.
  size_t memory_bytes = 16 * 1024 * 1024;
  bool prewarm = true;
  // Experimental until application stability validation is complete.
  bool install_ahead = false;
  bool diagnostics = false;
  // Bound foreground demand I/O and speculative executable allocation separately.
  uint32_t demand_wait_ms = 8;
  size_t install_bytes = 64 * 1024 * 1024;
  // Coalesce writes without delaying demand reads. Explicit drains and queue
  // pressure bypass this deadline; zero retains the immediate worker policy.
  uint32_t write_delay_ms = 1000;
  bool batch_mapping_validation = true;
  bool buffered_shard_io = true;
  bool measure_scheduling = false;
  // Compact worker-only disk locations, separate from decoded records. Zero
  // disables reuse; no file descriptors or decoded code are retained here.
  size_t read_index_bytes = 8 * 1024 * 1024;
  // Raise the read-index budget to the locations of every record on disk
  // (counted at startup, at most 64 MiB), so that a large cache does not
  // reparse shard catalogs on every miss. Off for fixed-budget tests.
  bool scale_read_index = false;
  // Do not write a compiled record whose shard already holds its key with the
  // same mapping identity (berberis.code_cache_skip_unchanged). Such a record
  // is the result of a miss that raced its own disk read; writing it again
  // only appends a segment, which invalidates every process's read index of
  // that shard.
  bool skip_unchanged = true;
  // Deterministic race tests only. Called by the worker outside all cache locks,
  // after sorting and before source/epoch revalidation. Runtime leaves this null.
  void (*preinstall_sorted_for_testing)(void*) = nullptr;
  void* preinstall_test_context = nullptr;
};

class PersistentCodeCache {
 public:
  explicit PersistentCodeCache(std::string directory, PersistentCodeCacheOptions options = {});
  ~PersistentCodeCache();
  PersistentCodeTicket Prepare(GuestAddr pc, const LiteTranslateParams& params);
  bool Load(const PersistentCodeTicket& ticket,
            const LiteTranslateParams& params,
            MachineCode* code,
            size_t* guest_size);
  PersistentCodeLoadResult LoadWithStatus(const PersistentCodeTicket& ticket,
                                          const LiteTranslateParams& params,
                                          MachineCode* code,
                                          size_t* guest_size,
                                          uint32_t wait_ms = 0);
  // Resolve any indexed entry to its owning record. The returned root is the
  // relocation origin; the caller must select pc's entry within that record.
  PersistentCodeLoadResult LoadForExecution(GuestAddr pc,
                                            const LiteTranslateParams& params,
                                            MachineCode* code,
                                            size_t* guest_size,
                                            PersistentCodeTicket* root);
  void ConfigureRuntime(const LiteTranslateParams& params, size_t source_window);
  // Enqueue only: mmap/mprotect callers never perform cache I/O or wait here.
  void ObserveExecutableMapping(GuestAddr start, size_t size);
  void Store(const PersistentCodeTicket& ticket, const MachineCode& code, size_t guest_size);
  PersistentCodeStats stats() const;
  // Explicit worker drain used by tests/benchmarks, never by the translation
  // path.
  void WaitForIdle();
  void RequestStop();
  // The last guest SYS_exit must outlive the worker to preserve process status.
  void StopAndJoin();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// App code_cache/berberis-la64; explicitly opt in via berberis.code_cache=1.
// Real fork children get fresh workers; CLONE_VM process children bypass the
// optional cache without replacing their parent's state.
PersistentCodeCache* GetPersistentCodeCache();
void PreparePersistentCodeCacheForFork();
void FinishPersistentCodeCacheFork(bool child);
void StopPersistentCodeCacheForGuestExit();
void NotifyPersistentExecutableMapping(GuestAddr start, size_t size);
}  // namespace berberis
#endif
