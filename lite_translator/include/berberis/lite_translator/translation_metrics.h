// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_LITE_TRANSLATOR_TRANSLATION_METRICS_H_
#define BERBERIS_LITE_TRANSLATOR_TRANSLATION_METRICS_H_

#include <time.h>
#include <cstdint>

namespace berberis {

// Wall-clock stage durations, not exclusive CPU time. Caller owns/reset the
// counters; prefix retries and multiple regions can accumulate into one sample.
struct TranslationMetrics {
  uint64_t unified_native_regions = 0;
  uint64_t unified_native_instructions = 0;
  uint64_t unified_native_spills = 0;
  uint64_t decode_ns = 0;
  uint64_t optimize_ns = 0;
  uint64_t analysis_ns = 0;
  uint64_t emit_ns = 0;
  uint64_t install_ns = 0;
  uint64_t lookup_ns = 0;  // Cache lookup/locking together; not lock wait alone.
  uint64_t total_ns = 0;
  uint64_t profile_ns = 0;
  uint64_t value_analysis_ns = 0;
  uint64_t value_spans = 0;
  uint64_t value_instructions = 0;
  uint64_t value_dead_instructions = 0;
  uint64_t value_coalesced = 0;
  uint64_t value_avoided_stores = 0;
  uint64_t value_forwarded_reads = 0;
  uint64_t value_pressure_fallbacks = 0;
  uint64_t extended_value_spans = 0;
  uint64_t value_memory_crossings = 0;
  uint64_t value_fp_crossings = 0;
  uint64_t value_branch_crossings = 0;
  uint64_t value_common_expressions = 0;
  uint64_t value_loop_invariants = 0;
  uint64_t value_split_spans = 0;
  uint64_t value_loop_joins = 0;
  uint64_t fp_bridge_instructions = 0;
  uint64_t value_edge_moves = 0;
  uint64_t value_fp_preserves = 0;
  uint64_t ir_regions = 0;
  uint64_t ir_instructions = 0;
  uint64_t ir_folds = 0;
  uint64_t ir_spans = 0;
  uint64_t fp_ir_instructions = 0;
  uint64_t fp_span_instructions = 0;
  uint64_t fp_environment_entries = 0;
  uint64_t fp_guard_reuse_sites = 0;
  uint64_t deferred_writes = 0;
  uint64_t writeback_stores = 0;
  uint64_t recovery_snapshots = 0;
  uint64_t direct_analysis_instructions = 0;
  uint64_t decoded_analysis_instructions = 0;
};

inline uint64_t TranslationClockNanos() {
  timespec now{};
  if (clock_gettime(CLOCK_MONOTONIC, &now) != 0) return 0;
  return static_cast<uint64_t>(now.tv_sec) * 1'000'000'000ULL + now.tv_nsec;
}

// A null counter costs no clock read. End() also permits excluding subsequent
// stages while retaining early-return accounting.
class TranslationStageTimer {
 public:
  explicit TranslationStageTimer(uint64_t* counter)
      : counter_(counter), start_(counter ? TranslationClockNanos() : 0) {}
  ~TranslationStageTimer() { End(); }
  void End() {
    if (counter_) {
      uint64_t end = TranslationClockNanos();
      if (start_ && end >= start_) *counter_ += end - start_;
      counter_ = nullptr;
    }
  }

 private:
  uint64_t* counter_;
  uint64_t start_;
};

}  // namespace berberis
#endif
