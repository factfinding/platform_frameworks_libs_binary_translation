/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "translator.h"

#include <pthread.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <span>
#include <string>
#include <tuple>
#include <unordered_set>
#include <vector>

#include "berberis/base/checks.h"
#include "berberis/base/config.h"
#include "berberis/base/config_globals.h"
#include "berberis/base/gettid.h"
#include "berberis/base/logging.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_signal.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/kernel_api/run_guest_syscall.h"
#include "berberis/lite_translator/guest_code_view.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/fallback_monitor.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/mapped_aot.h"
#include "berberis/runtime_primitives/persistent_code_cache.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {

enum class TranslationMode {
  kInterpretOnly,
  kLiteTranslateOrInterpret,
};

// Keep the new backend opt-in until its instruction coverage is broad enough
// for arbitrary APK startup code.  Set berberis.mode to
// lite-translate-or-interpret to exercise translated regions.
TranslationMode g_translation_mode = TranslationMode::kInterpretOnly;
// Loading a large game touches hundreds of thousands of one-shot basic blocks.
// Translating every first encounter both grows the code cache and makes the
// application thread pay for register-usage analysis that it may never reuse.
// Interpret cold entries in bounded batches and only compile recurring entry
// points.  A value of four means translation starts on the fifth dispatch.
constexpr uint32_t kDefaultJitThreshold = 4;
constexpr uint32_t kMaxJitThreshold = 64;
constexpr uint32_t kDefaultMaxRegionInsns = 128;
constexpr uint32_t kMaxRegionInsns = 256;
uint32_t g_jit_threshold = kDefaultJitThreshold;
uint32_t g_gear_switch_threshold = config::kGearSwitchThreshold;
uint32_t g_max_region_insns = kDefaultMaxRegionInsns;
bool g_runtime_diagnostics_enabled;
bool g_integer_ir_enabled;
bool g_unified_native_enabled = false;
bool g_native_fp_enabled = false;
bool g_lazy_fpsr_enabled = false;
bool g_fp_result_insert_enabled = false;
bool g_lbt_across_fp_enabled = false;
bool g_fpcr_flag_enabled = false;
bool g_fp_special_fallback_enabled = false;
bool g_spill_slot_coalescing_enabled = false;
bool g_callee_saved_gprs_enabled = false;
bool g_loop_frequency_allocation_enabled = false;
bool g_george_coalescing_enabled = false;
bool g_scalable_allocation_enabled = true;
bool g_sink_pure_nodes_enabled = false;
bool g_eager_fp_environment_enabled = false;
bool g_region_tails_enabled = false;
bool g_bitwise_fp_skip_fcsr_enabled = false;
bool g_chained_fp_mode_enabled = kChainedFpModeDefault;
// Effective DeferredFpsrFlags() of every generated region.
bool g_deferred_fpsr_flags_enabled = false;
bool g_call_inlining_enabled = false;
// Effective NativeFz() of every generated region.
bool g_native_fz_enabled = false;
bool g_fz_guard_sharing_enabled = false;
bool g_native_fp_step_enabled = false;
bool g_native_fp_round_enabled = false;
bool g_native_ties_away_enabled = false;
bool g_native_fp_fixed_enabled = false;
bool g_native_ucvtf64_enabled = false;
bool g_native_fp_vconvert_enabled = false;
bool g_wide_hot_regions_enabled = false;
bool g_aot_function_units_enabled = false;
bool g_data_recovery_enabled = false;
// Second-tier P1.4: optimizations measured slower in small regions, to be
// measured again in function-level units. Off unless set to 1.
bool g_region_optimization_enabled = false;
bool g_machine_ir_enabled = false;
bool g_machine_scheduling_enabled = false;
bool g_live_range_splitting_enabled = false;
bool g_home_values_enabled = false;
bool g_home_residency_enabled = false;
bool g_call_return_frequency_enabled = false;
bool g_trivial_parameters_enabled = false;
bool g_compact_branches_enabled = false;
bool g_narrow_results_enabled = false;
bool g_fp_memory_direct_enabled = false;
bool g_lazy_flags_enabled = false;
bool g_loop_alignment_enabled = false;
bool g_dead_parameters_enabled = false;
bool g_lazy_fp_upper_enabled = false;
bool g_known_zero_upper_enabled = false;
bool g_unread_destination_enabled = false;
bool g_pc_relative_addresses_enabled = false;
bool g_forward_exit_no_poll_enabled = false;
bool g_fast_estimate = false;
bool g_memory_ir_enabled = true;
bool g_address_folding_enabled = true;
bool g_forward_links_enabled = true;
bool g_region_bundles_enabled = true;
std::atomic<uint64_t> g_jit_bundle_units;
std::atomic<uint64_t> g_jit_bundle_regions;
std::atomic<uint64_t> g_jit_bundle_published;
bool g_lbt_enabled = true;
bool g_lbt_flag_spans_enabled = true;
bool g_branchless_select_enabled = true;
bool g_return_cache_enabled = false;
std::atomic<uint64_t> g_jit_successes;
std::atomic<uint64_t> g_jit_gear_ups;
// Background gear-up workers (berberis.background_gear_up); 0 compiles on the
// executing thread.
constexpr unsigned kMaxGearUpWorkers = 4;
unsigned g_background_gear_up_workers = 0;
std::atomic<uint64_t> g_jit_fallbacks;
std::atomic<uint64_t> g_jit_cold_interpretations;
std::atomic<uint64_t> g_jit_guest_insns;
std::atomic<uint64_t> g_jit_host_bytes;
constexpr size_t kJitRegionBucketCount = 7;
std::array<std::atomic<uint64_t>, kJitRegionBucketCount> g_jit_region_buckets{};
// A failed translation attempt is followed by one adaptive interpreter batch
// on the same host thread. Isolated unsupported instructions should hand the
// next PC back to the translator immediately, while runs of unsupported code
// need progressively more interpretation to amortize failed translation.
thread_local uint32_t g_consecutive_jit_fallbacks;
struct InterpreterBatchState {
  int next_size = 0;
  uint32_t monitor_poll = 0;
  bool monitor_enabled = false;
};
thread_local InterpreterBatchState g_interpreter_batch;

constexpr int kDefaultJitInterpreterBatchSize = 16;
constexpr uint32_t kMaxJitFallbackBackoffShift = 4;

constexpr size_t GetJitRegionBucket(size_t guest_insns) {
  if (guest_insns <= 1) {
    return 0;
  }
  if (guest_insns == 2) {
    return 1;
  }
  if (guest_insns <= 4) {
    return 2;
  }
  if (guest_insns <= 8) {
    return 3;
  }
  if (guest_insns <= 16) {
    return 4;
  }
  if (guest_insns <= 32) {
    return 5;
  }
  return 6;
}

static_assert(GetJitRegionBucket(1) == 0);
static_assert(GetJitRegionBucket(2) == 1);
static_assert(GetJitRegionBucket(3) == 2);
static_assert(GetJitRegionBucket(8) == 3);
static_assert(GetJitRegionBucket(16) == 4);
static_assert(GetJitRegionBucket(32) == 5);
static_assert(GetJitRegionBucket(64) == 6);

uint64_t RecordJitRegion(size_t guest_size, size_t host_size) {
  size_t guest_insns = guest_size / sizeof(uint32_t);
  uint64_t regions = g_jit_successes.fetch_add(1, std::memory_order_relaxed) + 1;
  g_jit_guest_insns.fetch_add(guest_insns, std::memory_order_relaxed);
  g_jit_host_bytes.fetch_add(host_size, std::memory_order_relaxed);
  g_jit_region_buckets[GetJitRegionBucket(guest_insns)].fetch_add(1, std::memory_order_relaxed);

  // Region installation is cold compared with region execution.  Report a
  // cumulative snapshot at exponentially increasing intervals so production
  // runs retain useful region-quality data without per-dispatch overhead.
  if (g_runtime_diagnostics_enabled && (regions & (regions - 1)) == 0) {
    uint64_t total_guest_insns = g_jit_guest_insns.load(std::memory_order_relaxed);
    uint64_t total_host_bytes = g_jit_host_bytes.load(std::memory_order_relaxed);
    TRACE_AND_ALOGD(
        "berberis-la64: region-stats regions=%lu guest_insns=%lu host_bytes=%lu "
        "avg_guest_x100=%lu avg_host_bytes_x100=%lu buckets=%lu,%lu,%lu,%lu,%lu,%lu,%lu",
        static_cast<unsigned long>(regions),
        static_cast<unsigned long>(total_guest_insns),
        static_cast<unsigned long>(total_host_bytes),
        static_cast<unsigned long>(total_guest_insns * 100 / regions),
        static_cast<unsigned long>(total_host_bytes * 100 / regions),
        static_cast<unsigned long>(g_jit_region_buckets[0].load(std::memory_order_relaxed)),
        static_cast<unsigned long>(g_jit_region_buckets[1].load(std::memory_order_relaxed)),
        static_cast<unsigned long>(g_jit_region_buckets[2].load(std::memory_order_relaxed)),
        static_cast<unsigned long>(g_jit_region_buckets[3].load(std::memory_order_relaxed)),
        static_cast<unsigned long>(g_jit_region_buckets[4].load(std::memory_order_relaxed)),
        static_cast<unsigned long>(g_jit_region_buckets[5].load(std::memory_order_relaxed)),
        static_cast<unsigned long>(g_jit_region_buckets[6].load(std::memory_order_relaxed)));
  }
  return regions;
}

constexpr int GetJitFallbackBatchSize(uint32_t consecutive_fallbacks) {
  uint32_t shift = consecutive_fallbacks == 0 ? 0 : consecutive_fallbacks - 1;
  if (shift > kMaxJitFallbackBackoffShift) {
    shift = kMaxJitFallbackBackoffShift;
  }
  return 1 << shift;
}

static_assert(GetJitFallbackBatchSize(1) == 1);
static_assert(GetJitFallbackBatchSize(2) == 2);
static_assert(GetJitFallbackBatchSize(3) == 4);
static_assert(GetJitFallbackBatchSize(4) == 8);
static_assert(GetJitFallbackBatchSize(5) == 16);
static_assert(GetJitFallbackBatchSize(100) == 16);

// InterpretBatch amortizes dispatch overhead over as many as 500 guest
// instructions.  Sampling its entry instruction is therefore cheap while
// still making persistently hot interpreted code stand out.  Keep counters
// thread-local so profiling never adds atomic contention to guest execution.
constexpr size_t kInterpreterOpcodeBucketBits = 11;
constexpr size_t kInterpreterOpcodeBucketCount = 1 << kInterpreterOpcodeBucketBits;
thread_local std::array<uint32_t, kInterpreterOpcodeBucketCount> g_interpreter_opcode_counts{};

void RecordInterpreterEntry(ThreadState* state) {
  if (!g_runtime_diagnostics_enabled) {
    return;
  }
  GuestAddr pc = state->cpu.insn_addr;
  uint32_t insn = *ToHostAddr<const uint32_t>(pc);
  size_t bucket = insn >> (32 - kInterpreterOpcodeBucketBits);
  uint32_t count = ++g_interpreter_opcode_counts[bucket];

  // Delay logging until a bucket is demonstrably hot, then use exponential
  // sampling to keep long-running applications quiet.
  if (count >= 128 && (count & (count - 1)) == 0) {
    TRACE_AND_ALOGD(
        "berberis-la64: hot-interpreter bucket=0x%03lx count=%u pc=0x%lx "
        "insn=0x%08x",
        static_cast<unsigned long>(bucket),
        count,
        static_cast<unsigned long>(pc),
        insn);
  }
}

void UpdateRuntimeDiagnostics() {
  const char* profiling = GetProfilingConfig();
  const char* package = GetAppPackageName();
  g_runtime_diagnostics_enabled =
      profiling && (strcmp(profiling, "1") == 0 || ProfilingConfigSelects(profiling, package));
}

// Where the code installed by the last TryLiteTranslateAndInstallRegion on
// this thread came from; compile-time statistics count only compilations.
enum class InstallSource { kCompiled, kPersistentCache, kMappedAot };
thread_local InstallSource g_install_source = InstallSource::kCompiled;

// Compile-time histogram buckets by guest bytes: <=64, <=128, <=256, <=512,
// <=1024 and larger.
constexpr unsigned kCompileSizeBuckets = 6;
unsigned CompileSizeBucket(size_t guest_bytes) {
  unsigned bucket = 0;
  for (size_t limit = 64; bucket + 1 < kCompileSizeBuckets && guest_bytes > limit; limit *= 2)
    ++bucket;
  return bucket;
}

// Metrics are disabled with the existing profiling switch. Counts and wall
// times are per host thread and tier; no atomics or clocks on region execution.
class RuntimeCompilationSample {
 public:
  explicit RuntimeCompilationSample(bool gear_up)
      : enabled_(g_runtime_diagnostics_enabled),
        gear_up_(gear_up),
        start_(enabled_ ? TranslationClockNanos() : 0) {}
  TranslationMetrics* get() { return enabled_ ? &metrics : nullptr; }
  ~RuntimeCompilationSample() {
    if (!enabled_) return;
    const uint64_t end = TranslationClockNanos();
    metrics.total_ns = start_ && end >= start_ ? end - start_ : 0;
    struct Bucket {
      uint64_t count = 0, ns = 0, max_ns = 0;
    };
    struct Totals {
      TranslationMetrics stages;
      uint64_t attempts = 0;
      uint64_t installs = 0;
      uint64_t cache_hits = 0, aot_hits = 0;
      Bucket compiled[kCompileSizeBuckets];
    };
    static thread_local Totals totals[2];
    static thread_local pid_t owner_pid = 0;
    const pid_t pid = getpid();
    if (owner_pid != pid) {
      // A fork inherits TLS values, but its compile totals belong to a new
      // process. Do not charge the parent's translation work to the child.
      totals[0] = {};
      totals[1] = {};
      owner_pid = pid;
    }
    auto& sum = totals[gear_up_];
    ++sum.attempts;
    sum.installs += installed;
    if (installed) {
      if (source == InstallSource::kPersistentCache) {
        ++sum.cache_hits;
      } else if (source == InstallSource::kMappedAot) {
        ++sum.aot_hits;
      } else {
        auto& bucket = sum.compiled[CompileSizeBucket(guest_bytes)];
        ++bucket.count;
        bucket.ns += metrics.total_ns;
        bucket.max_ns = std::max(bucket.max_ns, metrics.total_ns);
      }
    }
#define ADD_STAGE(field) sum.stages.field += metrics.field
    ADD_STAGE(decode_ns);
    ADD_STAGE(optimize_ns);
    ADD_STAGE(analysis_ns);
    ADD_STAGE(emit_ns);
    ADD_STAGE(install_ns);
    ADD_STAGE(lookup_ns);
    ADD_STAGE(total_ns);
    ADD_STAGE(profile_ns);
    ADD_STAGE(ir_regions);
    ADD_STAGE(ir_instructions);
    ADD_STAGE(ir_folds);
    ADD_STAGE(ir_spans);
    ADD_STAGE(direct_analysis_instructions);
    ADD_STAGE(decoded_analysis_instructions);
    ADD_STAGE(unified_native_regions);
    ADD_STAGE(unified_native_instructions);
    ADD_STAGE(unified_native_spills);
#undef ADD_STAGE
    const bool sample_attempts = (sum.attempts & (sum.attempts - 1)) == 0;
    const bool sample_install = installed && (sum.installs & (sum.installs - 1)) == 0;
    if (!sample_attempts && !sample_install) return;
    const auto& m = sum.stages;
    TRACE_AND_ALOGD(
        "berberis-la64: compile-stats tier=%u attempts=%" PRIu64 " installs=%" PRIu64
        " total_ns=%" PRIu64 " lookup_ns=%" PRIu64 " decode_ns=%" PRIu64 " optimize_ns=%" PRIu64
        " analysis_ns=%" PRIu64 " emit_ns=%" PRIu64 " install_ns=%" PRIu64 " profile_ns=%" PRIu64
        " ir_regions=%" PRIu64 " ir_insns=%" PRIu64 " ir_folds=%" PRIu64 " ir_spans=%" PRIu64
        " direct_analysis_insns=%" PRIu64 " decoded_analysis_insns=%" PRIu64
        " unified_regions=%" PRIu64 " unified_insns=%" PRIu64 " unified_spills=%" PRIu64,
        gear_up_ ? 2u : 1u,
        sum.attempts,
        sum.installs,
        m.total_ns,
        m.lookup_ns,
        m.decode_ns,
        m.optimize_ns,
        m.analysis_ns,
        m.emit_ns,
        m.install_ns,
        m.profile_ns,
        m.ir_regions,
        m.ir_instructions,
        m.ir_folds,
        m.ir_spans,
        m.direct_analysis_instructions,
        m.decoded_analysis_instructions,
        m.unified_native_regions,
        m.unified_native_instructions,
        m.unified_native_spills);
    // Compiled regions by guest size as count/avg_us/max_us, cache and AOT
    // hits, and host code the pools keep: total, and superseded or
    // invalidated translations no entry reaches any more.
    char buckets[kCompileSizeBuckets][48];
    for (unsigned i = 0; i < kCompileSizeBuckets; ++i) {
      const auto& b = sum.compiled[i];
      snprintf(buckets[i],
               sizeof(buckets[i]),
               "%" PRIu64 "/%" PRIu64 "/%" PRIu64,
               b.count,
               b.count ? b.ns / b.count / 1000 : 0,
               b.max_ns / 1000);
    }
    const auto code = TranslationCache::GetInstance()->code_stats();
    TRACE_AND_ALOGD(
        "berberis-la64: compile-hist tier=%u cache_hits=%" PRIu64 " aot_hits=%" PRIu64
        " le64=%s le128=%s le256=%s le512=%s le1k=%s gt1k=%s pool_bytes=%zu cold_pool_bytes=%zu"
        " superseded_bytes=%" PRIu64 " invalidated_bytes=%" PRIu64,
        gear_up_ ? 2u : 1u,
        sum.cache_hits,
        sum.aot_hits,
        buckets[0],
        buckets[1],
        buckets[2],
        buckets[3],
        buckets[4],
        buckets[5],
        GetDefaultCodePoolInstance()->GetTotalSizeLocked(),
        GetColdCodePoolInstance()->GetTotalSizeLocked(),
        code.superseded_bytes,
        code.invalidated_bytes);
  }
  TranslationMetrics metrics;
  bool installed = false;
  size_t guest_bytes = 0;
  InstallSource source = InstallSource::kCompiled;

 private:
  bool enabled_;
  bool gear_up_;
  uint64_t start_;
};

void UpdateIntegerIRMode() {
  static ConfigStr unified_config("BERBERIS_UNIFIED_NATIVE", "berberis.unified_native");
  const char* unified = unified_config.get();
  // Keep the baseline default off. A package override permits isolated APK
  // acceptance before the global switch, and an explicit environment value
  // retains precedence for runners and tests through ConfigStr.
  if (const char* package = GetAppPackageName()) {
    const std::string key = std::string("berberis.unified_native.") + package;
    ConfigStr app_config("BERBERIS_UNIFIED_NATIVE", key.c_str());
    if (app_config.get() && *app_config.get()) unified = app_config.get();
  }
  g_unified_native_enabled = unified && strcmp(unified, "1") == 0;
  static ConfigStr native_fp_config("BERBERIS_NATIVE_FP", "berberis.native_fp");
  const char* native_fp = native_fp_config.get();
  g_native_fp_enabled = native_fp && strcmp(native_fp, "1") == 0;
  static ConfigStr lazy_fpsr_config("BERBERIS_LAZY_FPSR", "berberis.lazy_fpsr");
  const char* lazy_fpsr = lazy_fpsr_config.get();
  g_lazy_fpsr_enabled = g_native_fp_enabled && lazy_fpsr && strcmp(lazy_fpsr, "1") == 0;
  static ConfigStr insert_config("BERBERIS_FP_RESULT_INSERT", "berberis.fp_result_insert");
  const char* insert = insert_config.get();
  g_fp_result_insert_enabled = g_native_fp_enabled && insert && strcmp(insert, "1") == 0;
  static ConfigStr fpcr_flag_config("BERBERIS_FPCR_FLAG", "berberis.fpcr_flag");
  const char* fpcr_flag = fpcr_flag_config.get();
  g_fpcr_flag_enabled = g_native_fp_enabled && fpcr_flag && strcmp(fpcr_flag, "1") == 0;
  static ConfigStr special_config("BERBERIS_FP_SPECIAL_FALLBACK", "berberis.fp_special_fallback");
  const char* special = special_config.get();
  g_fp_special_fallback_enabled = g_native_fp_enabled && special && strcmp(special, "1") == 0;
  static ConfigStr coalescing_config("BERBERIS_SPILL_SLOT_COALESCING",
                                     "berberis.spill_slot_coalescing");
  const char* coalescing = coalescing_config.get();
  g_spill_slot_coalescing_enabled = coalescing && strcmp(coalescing, "1") == 0;
  static ConfigStr callee_saved_config("BERBERIS_CALLEE_SAVED_GPRS", "berberis.callee_saved_gprs");
  const char* callee_saved = callee_saved_config.get();
  g_callee_saved_gprs_enabled = callee_saved && strcmp(callee_saved, "1") == 0;
  static ConfigStr loop_frequency_config("BERBERIS_LOOP_FREQUENCY_ALLOCATION",
                                         "berberis.loop_frequency_allocation");
  const char* loop_frequency = loop_frequency_config.get();
  g_loop_frequency_allocation_enabled = loop_frequency && strcmp(loop_frequency, "1") == 0;
  static ConfigStr george_config("BERBERIS_GEORGE_COALESCING", "berberis.george_coalescing");
  const char* george = george_config.get();
  g_george_coalescing_enabled = george && strcmp(george, "1") == 0;
  // Identical allocations, so on unless explicitly disabled.
  static ConfigStr scalable_config("BERBERIS_SCALABLE_ALLOCATION", "berberis.scalable_allocation");
  const char* scalable = scalable_config.get();
  g_scalable_allocation_enabled = !scalable || strcmp(scalable, "0") != 0;
  static ConfigStr sink_config("BERBERIS_SINK_PURE_NODES", "berberis.sink_pure_nodes");
  const char* sink = sink_config.get();
  g_sink_pure_nodes_enabled = sink && strcmp(sink, "1") == 0;
  static ConfigStr eager_fp_config("BERBERIS_EAGER_FP_ENVIRONMENT",
                                   "berberis.eager_fp_environment");
  const char* eager_fp = eager_fp_config.get();
  g_eager_fp_environment_enabled = eager_fp && strcmp(eager_fp, "1") == 0;
  static ConfigStr region_tails_config("BERBERIS_REGION_TAILS", "berberis.region_tails");
  const char* region_tails = region_tails_config.get();
  g_region_tails_enabled = region_tails && strcmp(region_tails, "1") == 0;
  static ConfigStr bitwise_config("BERBERIS_BITWISE_FP_SKIP_FCSR", "berberis.bitwise_fp_skip_fcsr");
  const char* bitwise = bitwise_config.get();
  g_bitwise_fp_skip_fcsr_enabled = bitwise && strcmp(bitwise, "1") == 0;
  static ConfigStr chained_config("BERBERIS_CHAINED_FP_MODE", "berberis.chained_fp_mode");
  if (const char* chained = chained_config.get())
    g_chained_fp_mode_enabled = strcmp(chained, "1") == 0;
  static ConfigStr deferred_config("BERBERIS_DEFERRED_FPSR_FLAGS", "berberis.deferred_fpsr_flags");
  const char* deferred = deferred_config.get();
  // Same conditions as DeferredFpsrFlags() of OptimizedCodegenParams().
  g_deferred_fpsr_flags_enabled = g_chained_fp_mode_enabled && g_lazy_fpsr_enabled &&
                                  g_fp_special_fallback_enabled && deferred &&
                                  strcmp(deferred, "1") == 0;
  static ConfigStr inlining_config("BERBERIS_CALL_INLINING", "berberis.call_inlining");
  const char* inlining = inlining_config.get();
  g_call_inlining_enabled = inlining && strcmp(inlining, "1") == 0;
  static ConfigStr native_fz_config("BERBERIS_NATIVE_FZ", "berberis.native_fz");
  const char* native_fz = native_fz_config.get();
  // Same conditions as NativeFz() of OptimizedCodegenParams().
  g_native_fz_enabled = g_native_fp_enabled && g_fp_special_fallback_enabled && native_fz &&
                        strcmp(native_fz, "1") == 0;
  static ConfigStr fz_sharing_config("BERBERIS_FZ_GUARD_SHARING", "berberis.fz_guard_sharing");
  const char* fz_sharing = fz_sharing_config.get();
  g_fz_guard_sharing_enabled = fz_sharing && strcmp(fz_sharing, "1") == 0;
  static ConfigStr fz_ignore_config("BERBERIS_FZ_IGNORE", "berberis.fz_ignore");
  const char* fz_ignore = fz_ignore_config.get();
  if (const char* package = GetAppPackageName()) {
    // Lower case: Waydroid keeps [properties] keys through ConfigParser,
    // which lower-cases them when it rewrites waydroid.cfg and base props.
    std::string key = std::string("berberis.fz_ignore.") + package;
    for (char& c : key) c = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
    ConfigStr app_config("BERBERIS_FZ_IGNORE", key.c_str());
    if (app_config.get() && *app_config.get()) fz_ignore = app_config.get();
  }
  // Like other translators on hosts without flush-to-zero, FZ is recorded but
  // not applied by default; "0" restores the exact (slower) emulation.
  g_fz_ignore = !fz_ignore || !*fz_ignore || strcmp(fz_ignore, "1") == 0;
  // berberis.fast_nan: same default and per-app lookup.
  static ConfigStr fast_nan_config("BERBERIS_FAST_NAN", "berberis.fast_nan");
  const char* fast_nan = fast_nan_config.get();
  if (const char* package = GetAppPackageName()) {
    std::string key = std::string("berberis.fast_nan.") + package;
    for (char& c : key) c = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
    ConfigStr app_config("BERBERIS_FAST_NAN", key.c_str());
    if (app_config.get() && *app_config.get()) fast_nan = app_config.get();
  }
  g_fast_nan = !fast_nan || !*fast_nan || strcmp(fast_nan, "1") == 0;
  // berberis.native_fp_step: exact, so off by default like other new lowerings.
  static ConfigStr step_config("BERBERIS_NATIVE_FP_STEP", "berberis.native_fp_step");
  const char* step = step_config.get();
  g_native_fp_step_enabled = g_native_fp_enabled && step && strcmp(step, "1") == 0;
  // Exact conversion/rounding lowerings, off by default like native_fp_step.
  static ConfigStr round_config("BERBERIS_NATIVE_FP_ROUND", "berberis.native_fp_round");
  const char* round = round_config.get();
  g_native_fp_round_enabled = g_native_fp_enabled && round && strcmp(round, "1") == 0;
  static ConfigStr ties_config("BERBERIS_NATIVE_TIES_AWAY", "berberis.native_ties_away");
  const char* ties = ties_config.get();
  g_native_ties_away_enabled = g_native_fp_enabled && ties && strcmp(ties, "1") == 0;
  static ConfigStr fixed_config("BERBERIS_NATIVE_FP_FIXED", "berberis.native_fp_fixed");
  const char* fixed = fixed_config.get();
  g_native_fp_fixed_enabled = g_native_fp_enabled && fixed && strcmp(fixed, "1") == 0;
  static ConfigStr ucvtf_config("BERBERIS_NATIVE_UCVTF64", "berberis.native_ucvtf64");
  const char* ucvtf = ucvtf_config.get();
  g_native_ucvtf64_enabled = g_native_fp_enabled && ucvtf && strcmp(ucvtf, "1") == 0;
  static ConfigStr vconvert_config("BERBERIS_NATIVE_FP_VCONVERT", "berberis.native_fp_vconvert");
  const char* vconvert = vconvert_config.get();
  g_native_fp_vconvert_enabled = g_native_fp_enabled && vconvert && strcmp(vconvert, "1") == 0;
  static ConfigStr wide_config("BERBERIS_WIDE_HOT_REGIONS", "berberis.wide_hot_regions");
  const char* wide = wide_config.get();
  g_wide_hot_regions_enabled = wide && strcmp(wide, "1") == 0;
  // Same conditions as SystemCompileParams(): the consumer's key must match.
  static ConfigStr function_units_config("BERBERIS_AOT_FUNCTION_UNITS",
                                         "berberis.aot_function_units");
  const char* function_units = function_units_config.get();
  g_aot_function_units_enabled =
      g_unified_native_enabled && function_units && strcmp(function_units, "1") == 0;
  // Same conditions as SystemCompileParams(): the consumer's key must match.
  static ConfigStr data_recovery_config("BERBERIS_DATA_RECOVERY", "berberis.data_recovery");
  const char* data_recovery = data_recovery_config.get();
  g_data_recovery_enabled =
      g_unified_native_enabled && data_recovery && strcmp(data_recovery, "1") == 0;
  // Same conditions as SystemCompileParams().
  auto on = [](const char* env, const char* property) {
    const char* value = ConfigStr(env, property).get();
    return value && strcmp(value, "1") == 0;
  };
  g_region_optimization_enabled =
      on("BERBERIS_REGION_OPTIMIZATION", "berberis.region_optimization");
  g_machine_ir_enabled = on("BERBERIS_MACHINE_IR", "berberis.machine_ir");
  g_machine_scheduling_enabled = on("BERBERIS_MACHINE_SCHEDULING", "berberis.machine_scheduling");
  g_live_range_splitting_enabled =
      on("BERBERIS_LIVE_RANGE_SPLITTING", "berberis.live_range_splitting");
  static ConfigStr home_values_config("BERBERIS_HOME_VALUES", "berberis.home_values");
  const char* home_values = home_values_config.get();
  g_home_values_enabled = home_values && strcmp(home_values, "1") == 0;
  static ConfigStr home_residency_config("BERBERIS_HOME_RESIDENCY", "berberis.home_residency");
  const char* home_residency = home_residency_config.get();
  g_home_residency_enabled = home_residency && strcmp(home_residency, "1") == 0;
  g_call_return_frequency_enabled =
      on("BERBERIS_CALL_RETURN_FREQUENCY", "berberis.call_return_frequency");
  g_forward_exit_no_poll_enabled =
      on("BERBERIS_FORWARD_EXIT_NO_POLL", "berberis.forward_exit_no_poll");
  g_trivial_parameters_enabled = on("BERBERIS_TRIVIAL_PARAMETERS", "berberis.trivial_parameters");
  g_compact_branches_enabled = on("BERBERIS_COMPACT_BRANCHES", "berberis.compact_branches");
  g_narrow_results_enabled = on("BERBERIS_NARROW_RESULTS", "berberis.narrow_results");
  g_fp_memory_direct_enabled = on("BERBERIS_FP_MEMORY_DIRECT", "berberis.fp_memory_direct");
  g_lazy_flags_enabled = on("BERBERIS_LAZY_FLAGS", "berberis.lazy_flags");
  g_loop_alignment_enabled = on("BERBERIS_LOOP_ALIGNMENT", "berberis.loop_alignment");
  g_dead_parameters_enabled = on("BERBERIS_DEAD_PARAMETERS", "berberis.dead_parameters");
  g_lazy_fp_upper_enabled = on("BERBERIS_LAZY_FP_UPPER", "berberis.lazy_fp_upper");
  g_known_zero_upper_enabled = on("BERBERIS_KNOWN_ZERO_UPPER", "berberis.known_zero_upper");
  g_unread_destination_enabled = on("BERBERIS_UNREAD_DESTINATION", "berberis.unread_destination");
  g_pc_relative_addresses_enabled =
      on("BERBERIS_PC_RELATIVE_ADDRESSES", "berberis.pc_relative_addresses");
  // berberis.short_dispatch: install-time only, so not part of the codegen key.
  MachineCode::EnableShortDispatch(on("BERBERIS_SHORT_DISPATCH", "berberis.short_dispatch"));
  // berberis.fast_estimate: inexact like fz_ignore and fast_nan, with the same
  // default (unset or empty means on) and per-app lookup.
  static ConfigStr estimate_config("BERBERIS_FAST_ESTIMATE", "berberis.fast_estimate");
  const char* estimate = estimate_config.get();
  if (const char* package = GetAppPackageName()) {
    std::string key = std::string("berberis.fast_estimate.") + package;
    for (char& c : key) c = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
    ConfigStr app_config("BERBERIS_FAST_ESTIMATE", key.c_str());
    if (app_config.get() && *app_config.get()) estimate = app_config.get();
  }
  g_fast_estimate = !estimate || !*estimate || strcmp(estimate, "1") == 0;
  // Generated code and trampolines must agree before any region runs.
  berberis_chained_fp_mode = g_chained_fp_mode_enabled
                                 ? kChainedFpModeOn |
                                       (g_deferred_fpsr_flags_enabled ? kDeferredFpsrFlagsOn : 0) |
                                       (g_native_fz_enabled ? kNativeFzOn : 0)
                                 : 0;
  berberis_configured_chained_fp_mode = berberis_chained_fp_mode;
  static ConfigStr config("BERBERIS_INTEGER_IR", "berberis.integer_ir");
  const char* value = config.get();
  g_integer_ir_enabled = value && strcmp(value, "1") == 0;
  static ConfigStr memory_config("BERBERIS_MEMORY_IR", "berberis.memory_ir");
  static ConfigStr address_config("BERBERIS_ADDRESS_FOLDING", "berberis.address_folding");
  static ConfigStr forward_config("BERBERIS_FORWARD_LINKS", "berberis.forward_links");
  static ConfigStr bundle_config("BERBERIS_REGION_BUNDLES", "berberis.region_bundles");
  const char* memory = memory_config.get();
  const char* address = address_config.get();
  const char* forward = forward_config.get();
  const char* bundles = bundle_config.get();
  g_memory_ir_enabled = !memory || strcmp(memory, "0") != 0;
  g_address_folding_enabled = !address || strcmp(address, "0") != 0;
  g_forward_links_enabled = !forward || strcmp(forward, "0") != 0;
  g_region_bundles_enabled = !bundles || strcmp(bundles, "0") != 0;
}

void UpdateLbtMode() {
  static ConfigStr lbt_config("BERBERIS_LBT", "berberis.lbt");
  const char* lbt = lbt_config.get();
  g_lbt_enabled = !lbt || strcmp(lbt, "0") != 0;
  static ConfigStr spans_config("BERBERIS_LBT_FLAG_SPANS", "berberis.lbt_flag_spans");
  const char* spans = spans_config.get();
  g_lbt_flag_spans_enabled = !spans || strcmp(spans, "0") != 0;
  static ConfigStr select_config("BERBERIS_BRANCHLESS_SELECT", "berberis.branchless_select");
  const char* select = select_config.get();
  g_branchless_select_enabled = !select || strcmp(select, "0") != 0;
  static ConfigStr return_config("BERBERIS_RETURN_CACHE", "berberis.return_cache");
  const char* returns = return_config.get();
  g_return_cache_enabled = returns && !strcmp(returns, "1");
  static ConfigStr across_config("BERBERIS_LBT_ACROSS_FP", "berberis.lbt_across_fp");
  const char* across = across_config.get();
  g_lbt_across_fp_enabled = across && !strcmp(across, "1");
}

// Every global codegen switch, as optimized (gear-up) translation uses it.
// The persistent cache keys records by these options, so install-ahead must
// use exactly the parameters TranslateRegion uses. Build both from here: an
// option set in only one place silently splits the cache configuration.
LiteTranslateParams OptimizedCodegenParams() {
  LiteTranslateParams params;
  params.enable_reg_mapping = true;
  params.enable_integer_ir = g_integer_ir_enabled;
  params.enable_unified_native = g_unified_native_enabled;
  params.enable_native_fp = g_native_fp_enabled;
  params.enable_lazy_fpsr = g_lazy_fpsr_enabled;
  params.enable_fp_result_insert = g_fp_result_insert_enabled;
  params.enable_fpcr_flag = g_fpcr_flag_enabled;
  params.enable_fp_special_fallback = g_fp_special_fallback_enabled;
  params.enable_spill_slot_coalescing = g_spill_slot_coalescing_enabled;
  params.enable_callee_saved_gprs = g_callee_saved_gprs_enabled;
  params.enable_loop_frequency_allocation = g_loop_frequency_allocation_enabled;
  params.enable_george_coalescing = g_george_coalescing_enabled;
  params.enable_scalable_allocation = g_scalable_allocation_enabled;
  params.enable_sink_pure_nodes = g_sink_pure_nodes_enabled;
  params.enable_eager_fp_environment = g_eager_fp_environment_enabled;
  params.enable_region_tails = g_region_tails_enabled;
  params.enable_bitwise_fp_skip_fcsr = g_bitwise_fp_skip_fcsr_enabled;
  params.enable_chained_fp_mode = g_chained_fp_mode_enabled;
  params.enable_deferred_fpsr_flags = g_deferred_fpsr_flags_enabled;
  params.enable_call_inlining = g_call_inlining_enabled;
  params.enable_native_fz = g_native_fz_enabled;
  params.enable_fz_guard_sharing = g_fz_guard_sharing_enabled;
  params.enable_fz_ignore = g_fz_ignore;
  params.enable_fast_nan = g_fast_nan;
  params.enable_native_fp_step = g_native_fp_step_enabled;
  params.enable_native_fp_round = g_native_fp_round_enabled;
  params.enable_native_ties_away = g_native_ties_away_enabled;
  params.enable_native_fp_fixed = g_native_fp_fixed_enabled;
  params.enable_native_ucvtf64 = g_native_ucvtf64_enabled;
  params.enable_native_fp_vconvert = g_native_fp_vconvert_enabled;
  params.enable_wide_hot_regions = g_wide_hot_regions_enabled;
  params.enable_aot_function_units = g_aot_function_units_enabled;
  params.enable_data_recovery = g_data_recovery_enabled;
  params.enable_region_optimization = g_region_optimization_enabled;
  params.enable_machine_ir = g_machine_ir_enabled;
  params.enable_machine_scheduling = g_machine_scheduling_enabled;
  params.enable_live_range_splitting = g_live_range_splitting_enabled;
  params.enable_home_values = g_home_values_enabled;
  params.enable_home_residency = g_home_residency_enabled;
  params.enable_call_return_frequency = g_call_return_frequency_enabled;
  params.enable_trivial_parameters = g_trivial_parameters_enabled;
  params.enable_compact_branches = g_compact_branches_enabled;
  params.enable_narrow_results = g_narrow_results_enabled;
  params.enable_fp_memory_direct = g_fp_memory_direct_enabled;
  params.enable_lazy_flags = g_lazy_flags_enabled;
  params.enable_loop_alignment = g_loop_alignment_enabled;
  params.enable_dead_parameters = g_dead_parameters_enabled;
  params.enable_lazy_fp_upper = g_lazy_fp_upper_enabled;
  params.enable_known_zero_upper = g_known_zero_upper_enabled;
  params.enable_unread_destination = g_unread_destination_enabled;
  params.enable_pc_relative_addresses = g_pc_relative_addresses_enabled;
  params.enable_forward_exit_no_poll = g_forward_exit_no_poll_enabled;
  params.enable_fast_estimate = g_fast_estimate;
  params.enable_memory_ir = g_memory_ir_enabled;
  params.enable_address_folding = g_address_folding_enabled;
  params.enable_forward_links = g_forward_links_enabled;
  params.enable_region_bundles = g_region_bundles_enabled;
  params.enable_lbt = g_lbt_enabled;
  params.enable_lbt_flag_spans = g_lbt_flag_spans_enabled;
  params.enable_lbt_across_fp = g_lbt_across_fp_enabled;
  params.enable_branchless_select = g_branchless_select_enabled;
  params.enable_return_cache = g_return_cache_enabled;
  params.counter_threshold = g_gear_switch_threshold;
  return params;
}

void UpdateTranslationMode() {
  const char* mode = GetTranslationModeConfig();
  if (!mode || strcmp(mode, "interpret-only") == 0) {
    return;
  }
  if (strcmp(mode, "lite-translate-or-interpret") == 0 || strcmp(mode, "two-gear") == 0) {
    g_translation_mode = TranslationMode::kLiteTranslateOrInterpret;
    return;
  }
  LOG_ALWAYS_FATAL("Unsupported LoongArch64 translation mode '%s'", mode);
}

void UpdateJitThreshold() {
  const char* value = GetJitThresholdConfig();
  if (!value || *value == '\0') {
    return;
  }
  errno = 0;
  char* end = nullptr;
  unsigned long threshold = std::strtoul(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' || threshold > kMaxJitThreshold) {
    LOG_ALWAYS_FATAL(
        "Invalid LoongArch64 JIT threshold '%s' (expected 0..%u)", value, kMaxJitThreshold);
  }
  g_jit_threshold = static_cast<uint32_t>(threshold);
}

void UpdateGearSwitchThreshold() {
  static ConfigStr config("BERBERIS_GEAR_SWITCH_THRESHOLD", "berberis.gear_switch_threshold");
  const char* value = config.get();
  if (!value || *value == '\0') {
    return;
  }
  errno = 0;
  char* end = nullptr;
  unsigned long threshold = std::strtoul(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' || threshold == 0 || threshold > UINT32_MAX) {
    LOG_ALWAYS_FATAL(
        "Invalid LoongArch64 gear-switch threshold '%s' (expected 1..%u)", value, UINT32_MAX);
  }
  g_gear_switch_threshold = static_cast<uint32_t>(threshold);
}

void UpdateBackgroundGearUp() {
  static ConfigStr config("BERBERIS_BACKGROUND_GEAR_UP", "berberis.background_gear_up");
  const char* value = config.get();
  g_background_gear_up_workers =
      value && value[0] >= '1' && value[0] <= char('0' + kMaxGearUpWorkers) && !value[1]
          ? value[0] - '0'
          : 0;
}

void UpdateMaxRegionInsns() {
  static ConfigStr config("BERBERIS_MAX_REGION_INSNS", "berberis.max_region_insns");
  const char* value = config.get();
  if (!value || *value == '\0') {
    return;
  }
  errno = 0;
  char* end = nullptr;
  unsigned long insns = std::strtoul(value, &end, 10);
  if (errno != 0 || end == value || *end != '\0' || insns == 0 || insns > kMaxRegionInsns) {
    LOG_ALWAYS_FATAL("Invalid LoongArch64 max region instruction count '%s' (expected 1..%u)",
                     value,
                     kMaxRegionInsns);
  }
  g_max_region_insns = static_cast<uint32_t>(insns);
}

// Guest bytes a region may cover: g_max_region_insns, or 256 instructions for
// a gear-up region with enable_wide_hot_regions (the persistent record
// source limit is 1024 bytes).
size_t HotRegionBytes(const LiteTranslateParams& params) {
  size_t bytes = g_max_region_insns * sizeof(uint32_t);
  if (params.enable_wide_hot_regions && !params.enable_self_profiling)
    bytes = std::max(bytes, size_t{256 * sizeof(uint32_t)});
  return bytes;
}

size_t GetExecutableRegionSize(GuestAddr pc) {
  auto [is_executable, size] =
      GuestMapShadow::GetInstance()->GetExecutableRegionSize(pc, config::kGuestPageSize);
  CHECK(is_executable);
  return size;
}

// A persistent record validates only its own source window.
bool Inlined(const LiteTranslateParams& params) {
  return params.inlined_code && !params.inlined_code->empty();
}

bool IsGuestCodeReadable(GuestAddr pc, size_t size) {
  return GuestMapShadow::GetInstance()->IsExecutable(pc, size);
}

// With a snapshot (background gear-up), compiles that copy of the guest code
// at pc, read at invalidation epoch snapshot_epoch, instead of live memory.
// `dependencies` receives guest code outside [pc, pc + coverage) that the
// installed code depends on: the rest of a function-level AOT unit.
std::tuple<bool, HostCodePiece, size_t> TryLiteTranslateAndInstallRegion(
    GuestAddr pc,
    LiteTranslateParams params,
    std::vector<TranslationCache::AdditionalRegion>* additional,
    bool* optimized,
    std::vector<TranslationCache::CodeRange>* dependencies,
    std::span<const uint8_t> snapshot = {},
    uint64_t snapshot_epoch = 0) {
  additional->clear();
  dependencies->clear();
  *optimized = false;
  if (snapshot.empty()) {
    size_t executable_size = GetExecutableRegionSize(pc);
    size_t max_size = HotRegionBytes(params);
    params.end_pc = pc + (executable_size < max_size ? executable_size : max_size);
  } else {
    params.source = GuestCodeView{pc, snapshot};
    params.end_pc = pc + snapshot.size();
  }
  params.allow_dispatch = true;
  params.enable_guest_memory = true;

  auto install_code = [&](MachineCode* code,
                          size_t coverage,
                          const char* name,
                          bool cached = false,
                          GuestAddr origin = 0) {
    if (!origin) origin = pc;
    *optimized = cached || !params.enable_self_profiling;
    auto piece = InstallTranslated(code, origin, coverage, name);
    if (piece.code == kNullHostCodeAddr) return std::tuple{false, piece, coverage};
    if (g_runtime_diagnostics_enabled && MachineCode::short_dispatch_enabled()) {
      static std::atomic<uint64_t> installs{0};
      if (++installs % 4096 == 0) {
        const auto stats = MachineCode::short_dispatch_stats();
        TRACE_AND_ALOGD("berberis-la64: short dispatch exits rewritten=%lu rejected=%lu",
                        static_cast<unsigned long>(stats.rewritten),
                        static_cast<unsigned long>(stats.rejected));
      }
    }
    if (!code->entry_points().empty()) {
      HostCodePiece selected{};
      for (const auto& e : code->entry_points()) {
        HostCodePiece entry_piece{piece.code + e.host_offset, e.host_size};
        if (origin + e.guest_offset == pc) {
          selected = entry_piece;
          coverage = e.guest_size;
        } else {
          additional->push_back({origin + e.guest_offset, e.guest_size, entry_piece});
        }
      }
      CHECK_NE(selected.code, kNullHostCodeAddr);
      piece = selected;
    }
    return std::tuple{true, piece, coverage};
  };

  auto* persistent = GetPersistentCodeCache();
  auto cache_params = params;
  // A previously hot region can skip both baseline emission and its next hot
  // upgrade. Cold interpretation thresholds remain unchanged.
  if (params.enable_self_profiling) {
    cache_params.enable_self_profiling = false;
    cache_params.counter_location = nullptr;
    cache_params.enable_reg_mapping = true;
    cache_params.enable_integer_ir = g_integer_ir_enabled;
    cache_params.enable_unified_native = g_unified_native_enabled;
    cache_params.enable_forward_links = g_forward_links_enabled;
    cache_params.enable_region_bundles = g_region_bundles_enabled;
  }
  HostCodePiece aot_piece{};
  size_t aot_coverage = 0;
  std::pair<GuestAddr, GuestAddr> aot_unit{};
  g_install_source = InstallSource::kCompiled;
  if (TryMappedAot(pc, cache_params, &aot_piece, &aot_coverage, &aot_unit)) {
    *optimized = true;
    g_install_source = InstallSource::kMappedAot;
    // An entry inside a function-level unit can loop back before it.
    if (aot_unit.first < pc) dependencies->push_back({aot_unit.first, aot_unit.second});
    return {true, aot_piece, aot_coverage};
  }
  PersistentCodeTicket cached_ticket;
  MachineCode cached_code;
  size_t cached_size = 0;
  if (persistent &&
      persistent->LoadForExecution(pc, cache_params, &cached_code, &cached_size, &cached_ticket) ==
          PersistentCodeLoadResult::kHit) {
    if (g_runtime_diagnostics_enabled) {
      auto hits = persistent->stats().hits;
      if (hits <= 20 || hits % 1000 == 0)
        TRACE_AND_ALOGD("berberis-la64: persistent-hit #%lu pc=0x%lx insns=%lu",
                        static_cast<unsigned long>(hits),
                        static_cast<unsigned long>(pc),
                        static_cast<unsigned long>(cached_size / 4));
    }
    g_install_source = InstallSource::kPersistentCache;
    return install_code(&cached_code, cached_size, "cached_la64", true, cached_ticket.pc);
  }
  // Reuse the already validated foreground ticket on ordinary misses. Only an
  // alias miss needs a fresh ticket rooted at the entry we will compile.
  auto ticket = cached_ticket.pc == pc
                    ? std::move(cached_ticket)
                    : (persistent ? persistent->Prepare(pc, cache_params) : PersistentCodeTicket{});
  // The cache keys a record by its own copy of the source. Store only when
  // that copy is the snapshot compiled here.
  if (ticket && !snapshot.empty() &&
      (ticket.epoch != snapshot_epoch ||
       !std::equal(ticket.source.begin(), ticket.source.end(), snapshot.begin(), snapshot.end())))
    ticket = {};
  MachineCode machine_code;
  machine_code.RecordCodeReferences(ticket && !params.enable_self_profiling);
  auto [success, stop_pc] = TryLiteTranslateRegionBundle(pc, &machine_code, params);
  size_t size = stop_pc - pc;
  if (success) {
    TranslationStageTimer install(params.metrics ? &params.metrics->install_ns : nullptr);
    if (ticket && !params.enable_self_profiling && !Inlined(params))
      persistent->Store(ticket, machine_code, size);
    return install_code(
        &machine_code, size, params.enable_self_profiling ? "lite_la64" : "hot_la64");
  }
  // The fallback monitor reads the instruction from live guest memory.
  if (snapshot.empty()) RecordJitRejection(stop_pc);
  if (size == 0) {
    return {false, {}, 0};
  }

  // Preserve a useful supported prefix when the next instruction is not yet
  // implemented.  Re-emitting with a clamped end adds a normal dispatcher
  // exit at the exact unsupported instruction.
  MachineCode prefix_code;
  prefix_code.RecordCodeReferences(ticket && !params.enable_self_profiling);
  params.end_pc = stop_pc;
  if (params.inlined_code) params.inlined_code->clear();
  std::tie(success, stop_pc) = TryLiteTranslateRegion(pc, &prefix_code, params);
  CHECK(success);
  TranslationStageTimer install(params.metrics ? &params.metrics->install_ns : nullptr);
  if (ticket && !params.enable_self_profiling && !Inlined(params))
    persistent->Store(ticket, prefix_code, size);
  return install_code(
      &prefix_code, size, params.enable_self_profiling ? "lite_la64_prefix" : "hot_la64_prefix");
}

bool TranslateRegion(GuestAddr pc, bool gear_up = false) {
  RuntimeCompilationSample sample(gear_up);
  auto* metrics = sample.get();
  TranslationStageTimer lookup(metrics ? &metrics->lookup_ns : nullptr);
  TranslationCache* cache = TranslationCache::GetInstance();
  uint32_t threshold =
      g_translation_mode == TranslationMode::kLiteTranslateOrInterpret ? g_jit_threshold : 0;
  GuestCodeEntry* entry = gear_up ? cache->LockForGearUpTranslation(pc)
                                  : cache->AddAndLockForTranslation(pc, threshold);
  lookup.End();
  if (!entry) {
    // AddAndLockForTranslation leaves the entry at NotTranslated only when its
    // cold counter has not reached the requested threshold.  A translating or
    // already-installed entry is handled by the normal outer dispatch loop.
    return !gear_up && cache->GetHostCodePtr(pc)->load() == kEntryNotTranslated;
  }

  auto [is_executable, insn_size] = IsPcExecutable(pc, GuestMapShadow::GetInstance());
  if (!is_executable) {
    cache->SetTranslatedAndUnlock(
        pc, entry, insn_size, GuestCodeEntry::Kind::kSpecialHandler, {kEntryNoExec, 0});
    return false;
  }

  if (g_translation_mode == TranslationMode::kLiteTranslateOrInterpret) {
    LiteTranslateParams params = OptimizedCodegenParams();
    if (!gear_up) {
      params.enable_reg_mapping = false;
      params.enable_integer_ir = false;
      params.enable_forward_links = false;
      params.enable_region_bundles = false;
    }
    params.metrics = metrics;
    params.enable_self_profiling = !gear_up;
    params.counter_location = !gear_up ? &entry->invocation_counter : nullptr;
    // Guest code inlined from outside the region: published as dependencies.
    std::vector<std::pair<GuestAddr, GuestAddr>> inlined;
    if (params.enable_call_inlining) {
      params.inlined_code = &inlined;
      params.code_readable = IsGuestCodeReadable;
    }
    std::vector<TranslationCache::AdditionalRegion> additional;
    std::vector<TranslationCache::CodeRange> dependencies;
    bool optimized;
    auto [success, piece, size] =
        TryLiteTranslateAndInstallRegion(pc, params, &additional, &optimized, &dependencies);
    if (!success && gear_up) {
      // The optimized pass uses the same decoder and instruction lowerings as
      // first gear.  Still keep a single-pass fallback so allocation pressure
      // can never turn a working hot region into interpreted code.
      params.enable_reg_mapping = false;
      params.enable_integer_ir = false;
      inlined.clear();
      auto fallback =
          TryLiteTranslateAndInstallRegion(pc, params, &additional, &optimized, &dependencies);
      std::tie(success, piece, size) = fallback;
    }
    if (success) {
      g_consecutive_jit_fallbacks = 0;
      g_interpreter_batch.next_size = 0;
      if (gear_up) {
        uint64_t gear_ups = g_jit_gear_ups.fetch_add(1, std::memory_order_relaxed) + 1;
        if (g_runtime_diagnostics_enabled && (gear_ups <= 20 || gear_ups % 1000 == 0)) {
          TRACE_AND_ALOGD("berberis-la64: gear-up #%lu pc=0x%lx insns=%lu",
                          static_cast<unsigned long>(gear_ups),
                          static_cast<unsigned long>(pc),
                          static_cast<unsigned long>(size / 4));
        }
      } else {
        uint64_t jit_successes = RecordJitRegion(size, piece.size);
        if (g_runtime_diagnostics_enabled && (jit_successes <= 20 || jit_successes % 1000 == 0)) {
          TRACE_AND_ALOGD("berberis-la64: JIT #%lu pc=0x%lx insns=%lu",
                          static_cast<unsigned long>(jit_successes),
                          static_cast<unsigned long>(pc),
                          static_cast<unsigned long>(size / 4));
        }
      }
      for (const auto& [begin, end] : inlined) dependencies.push_back({begin, end});
      size_t published = cache->SetTranslatedRegionsAndUnlock(
          pc,
          entry,
          size,
          optimized ? GuestCodeEntry::Kind::kLiteOptimized : GuestCodeEntry::Kind::kLiteTranslated,
          piece,
          additional,
          dependencies);
      if (published && !additional.empty()) {
        auto units = g_jit_bundle_units.fetch_add(1, std::memory_order_relaxed) + 1;
        auto regions =
            g_jit_bundle_regions.fetch_add(additional.size() + 1, std::memory_order_relaxed) +
            additional.size() + 1;
        auto entries =
            g_jit_bundle_published.fetch_add(published, std::memory_order_relaxed) + published;
        if (g_runtime_diagnostics_enabled && (units & (units - 1)) == 0) {
          TRACE_AND_ALOGD("berberis-la64: bundle-stats units=%lu regions=%lu published=%lu",
                          static_cast<unsigned long>(units),
                          static_cast<unsigned long>(regions),
                          static_cast<unsigned long>(entries));
        }
      }
      sample.installed = true;
      sample.guest_bytes = size;
      sample.source = g_install_source;
      if (gear_up) {
        TranslationStageTimer profile(metrics ? &metrics->profile_ns : nullptr);
        RecordHotRegionForProfiling(pc, size);
      }
      return false;
    }
  }
  if (g_translation_mode == TranslationMode::kLiteTranslateOrInterpret) {
    if (g_consecutive_jit_fallbacks < kMaxJitFallbackBackoffShift + 1) {
      ++g_consecutive_jit_fallbacks;
    }
    g_interpreter_batch.next_size = GetJitFallbackBatchSize(g_consecutive_jit_fallbacks);
    uint64_t jit_fallbacks = g_jit_fallbacks.fetch_add(1, std::memory_order_relaxed) + 1;
    if (g_runtime_diagnostics_enabled && (jit_fallbacks <= 20 || jit_fallbacks % 1000 == 0)) {
      TRACE_AND_ALOGD("berberis-la64: fallback #%lu pc=0x%lx insn=0x%08x batch=%d",
                      static_cast<unsigned long>(jit_fallbacks),
                      static_cast<unsigned long>(pc),
                      *ToHostAddr<const uint32_t>(pc),
                      g_interpreter_batch.next_size);
    }
  }
  cache->SetTranslatedAndUnlock(
      pc, entry, insn_size, GuestCodeEntry::Kind::kInterpreted, {kEntryInterpret, 0});
  return false;
}

bool ReadGuestCode(GuestAddr pc, std::span<uint8_t> bytes) {
  iovec local{bytes.data(), bytes.size()}, remote{reinterpret_cast<void*>(pc), bytes.size()};
  return syscall(__NR_process_vm_readv, GetpidSyscall(), &local, 1, &remote, 1, 0) ==
         static_cast<long>(bytes.size());
}

// Background gear-up (berberis.background_gear_up=N, N workers from 1 to 4).
// A thread whose first-gear region reaches the gear-up threshold only queues
// it and keeps running the first-gear code. A worker compiles from a copy of
// the guest code read with process_vm_readv, so an unmap meanwhile cannot
// fault it, and publishes like the persistent cache preloader: only if no
// executable mapping changed and no code was invalidated since the copy, and
// only over first-gear or untranslated entries. Threads still running the
// first-gear code keep its invalidation coverage.
class BackgroundGearUp;
std::atomic<BackgroundGearUp*> g_background_gear_up{nullptr};
thread_local BackgroundGearUp* t_forking_gear_up = nullptr;

class BackgroundGearUp {
 public:
  static BackgroundGearUp* Get() {
    // Never destroyed: workers can outlive static destructors at exit().
    static BackgroundGearUp* instance = [] {
      auto* created = new BackgroundGearUp;
      g_background_gear_up.store(created, std::memory_order_release);
      return created;
    }();
    return instance;
  }

  void Request(GuestAddr pc) {
    const uint64_t now = TranslationClockNanos();
    std::lock_guard lock(mutex_);
    ++requests_;
    if (stopping_ || failed_.contains(pc)) return;
    if (pending_.contains(pc)) {
      ++repeats_;
      return;
    }
    if (queue_.size() >= kMaxQueue) {
      ++dropped_;
      return;
    }
    pending_.insert(pc);
    queue_.push_back({pc, now});
    max_queue_ = std::max<uint64_t>(max_queue_, queue_.size());
    StartWorkersLocked();
    wake_.notify_one();
  }

  void PrepareForFork() {
    for (auto& busy : busy_) busy.lock();
    mutex_.lock();
  }

  void FinishFork(bool child) {
    if (child) {
      // The workers did not survive. Abandon the copied containers and the
      // condition variable without freeing anything in the fork child.
      new (&queue_) std::deque<Item>();
      new (&pending_) std::unordered_set<GuestAddr>();
      new (&wake_) std::condition_variable();
      started_ = 0;
      stopping_ = false;
    }
    mutex_.unlock();
    for (auto& busy : busy_) busy.unlock();
  }

  void Stop() {
    unsigned started;
    {
      std::lock_guard lock(mutex_);
      stopping_ = true;
      started = started_;
    }
    wake_.notify_all();
    // Each worker finishes at most the region it is compiling.
    for (unsigned i = 0; i < started; ++i) pthread_join(threads_[i], nullptr);
  }

 private:
  static constexpr size_t kMaxQueue = 4096;
  static constexpr size_t kMaxFailed = 65536;
  struct Item {
    GuestAddr pc;
    uint64_t queued_ns;
  };
  enum class Outcome { kPublished, kStale, kRejected, kFailed };

  void StartWorkersLocked() {
    while (started_ < g_background_gear_up_workers) {
      // Guest signals must never be delivered to a worker.
      sigset_t all, old;
      sigfillset(&all);
      pthread_sigmask(SIG_SETMASK, &all, &old);
      const int error = pthread_create(
          &threads_[started_], nullptr, Main, reinterpret_cast<void*>(uintptr_t{started_}));
      pthread_sigmask(SIG_SETMASK, &old, nullptr);
      if (error) break;
      ++started_;
    }
  }

  static void* Main(void* arg) {
    g_background_gear_up.load(std::memory_order_acquire)
        ->Run(static_cast<unsigned>(reinterpret_cast<uintptr_t>(arg)));
    return nullptr;
  }

  void Run(unsigned worker) {
    pthread_setname_np(pthread_self(), "berberis-gearup");
    // Not above ordinary app threads, whichever thread started the worker.
    errno = 0;
    const int nice = getpriority(PRIO_PROCESS, 0);
    if (!errno && nice < 0) setpriority(PRIO_PROCESS, 0, 0);
    std::unique_lock lock(mutex_);
    for (;;) {
      wake_.wait(lock, [&] { return stopping_ || !queue_.empty(); });
      if (stopping_) return;
      const Item item = queue_.front();
      queue_.pop_front();
      const uint64_t wait = TranslationClockNanos() - item.queued_ns;
      wait_ns_ += wait;
      max_wait_ns_ = std::max(max_wait_ns_, wait);
      lock.unlock();
      Outcome outcome;
      {
        std::lock_guard busy(busy_[worker]);
        outcome = Compile(item.pc);
      }
      lock.lock();
      pending_.erase(item.pc);
      switch (outcome) {
        case Outcome::kPublished:
          ++published_;
          break;
        case Outcome::kStale:
          ++stale_;
          break;
        case Outcome::kRejected:
          ++rejected_;
          break;
        case Outcome::kFailed:
          ++failed_count_;
          if (failed_.size() < kMaxFailed) failed_.insert(item.pc);
          break;
      }
      const uint64_t done = published_ + stale_ + rejected_ + failed_count_;
      if (g_runtime_diagnostics_enabled && (done & (done - 1)) == 0) {
        TRACE_AND_ALOGD(
            "berberis-la64: gear-up-queue done=%lu published=%lu stale=%lu rejected=%lu "
            "failed=%lu requests=%lu repeats=%lu dropped=%lu queued=%zu max_queue=%lu "
            "wait_avg_us=%lu wait_max_us=%lu",
            static_cast<unsigned long>(done),
            static_cast<unsigned long>(published_),
            static_cast<unsigned long>(stale_),
            static_cast<unsigned long>(rejected_),
            static_cast<unsigned long>(failed_count_),
            static_cast<unsigned long>(requests_),
            static_cast<unsigned long>(repeats_),
            static_cast<unsigned long>(dropped_),
            queue_.size(),
            static_cast<unsigned long>(max_queue_),
            static_cast<unsigned long>(wait_ns_ / done / 1000),
            static_cast<unsigned long>(max_wait_ns_ / 1000));
      }
    }
  }

  Outcome Compile(GuestAddr pc) {
    RuntimeCompilationSample sample(true);
    TranslationCache* cache = TranslationCache::GetInstance();
    // Before the copy: publication requires that nothing changed since.
    const uint64_t epoch = cache->invalidation_epoch();
    if (!cache->IsLiteTranslated(pc)) return Outcome::kStale;
    auto [executable, executable_size] =
        GuestMapShadow::GetInstance()->GetExecutableRegionSize(pc, config::kGuestPageSize);
    if (!executable) return Outcome::kStale;
    LiteTranslateParams params = OptimizedCodegenParams();
    params.metrics = sample.get();
    std::vector<uint8_t> snapshot(std::min(executable_size, HotRegionBytes(params)) & ~size_t{3});
    if (snapshot.empty() || !ReadGuestCode(pc, snapshot)) return Outcome::kStale;
    std::vector<TranslationCache::AdditionalRegion> regions;
    std::vector<TranslationCache::CodeRange> dependencies;
    bool optimized;
    auto [success, piece, size] = TryLiteTranslateAndInstallRegion(
        pc, params, &regions, &optimized, &dependencies, snapshot, epoch);
    if (!success) {
      // The same single-pass fallback as a synchronous gear-up.
      params.enable_reg_mapping = false;
      params.enable_integer_ir = false;
      std::tie(success, piece, size) = TryLiteTranslateAndInstallRegion(
          pc, params, &regions, &optimized, &dependencies, snapshot, epoch);
    }
    if (!success) return Outcome::kFailed;
    regions.insert(regions.begin(),
                   TranslationCache::AdditionalRegion{pc, static_cast<uint32_t>(size), piece});
    if (!cache->PublishCachedRegions(epoch, regions, dependencies)) return Outcome::kRejected;
    g_jit_gear_ups.fetch_add(1, std::memory_order_relaxed);
    sample.installed = true;
    sample.guest_bytes = size;
    sample.source = g_install_source;
    RecordHotRegionForProfiling(pc, size);
    return Outcome::kPublished;
  }

  std::mutex mutex_;  // Guards everything below except busy_.
  std::condition_variable wake_;
  std::deque<Item> queue_;
  std::unordered_set<GuestAddr> pending_;  // Queued or being compiled.
  std::unordered_set<GuestAddr> failed_;   // Not compilable: never queued again.
  pthread_t threads_[kMaxGearUpWorkers];
  unsigned started_ = 0;
  bool stopping_ = false;
  uint64_t requests_ = 0, repeats_ = 0, dropped_ = 0, max_queue_ = 0;
  uint64_t published_ = 0, stale_ = 0, rejected_ = 0, failed_count_ = 0;
  uint64_t wait_ns_ = 0, max_wait_ns_ = 0;
  // Held by a worker while it compiles one region; fork waits for them.
  std::mutex busy_[kMaxGearUpWorkers];
};

}  // namespace

void PrepareBackgroundGearUpForFork() {
  t_forking_gear_up = g_background_gear_up.load(std::memory_order_acquire);
  if (t_forking_gear_up) t_forking_gear_up->PrepareForFork();
}

void FinishBackgroundGearUpFork(bool child) {
  if (t_forking_gear_up) t_forking_gear_up->FinishFork(child);
  t_forking_gear_up = nullptr;
}

void StopBackgroundGearUpForGuestExit() {
  if (auto* gear_up = g_background_gear_up.load(std::memory_order_acquire)) gear_up->Stop();
}

void InitTranslatorArch() {
  InitFallbackMonitor();
  ClaimHostFaultSignals();
  UpdateTranslationMode();
  UpdateJitThreshold();
  UpdateGearSwitchThreshold();
  UpdateBackgroundGearUp();
  UpdateMaxRegionInsns();
  UpdateRuntimeDiagnostics();
  UpdateIntegerIRMode();
  UpdateLbtMode();
  // NativeBridge has supplied the app-private directory before this point.
  // Start optional cache preloading before guest code creates its threads.
  if (auto* cache = GetPersistentCodeCache()) {
    // Same options as gear-up translation; this previously omitted native_fp
    // and lazy_fpsr, so install-ahead looked up a different configuration.
    LiteTranslateParams hot = OptimizedCodegenParams();
    hot.allow_dispatch = true;
    hot.enable_guest_memory = true;
    cache->ConfigureRuntime(hot, HotRegionBytes(hot));
  }
  if (g_runtime_diagnostics_enabled) {
    TRACE_AND_ALOGD(
        "berberis-la64: JIT cold threshold=%u gear-switch threshold=%u "
        "max-region-insns=%u background-gear-up=%u",
        g_jit_threshold,
        g_gear_switch_threshold,
        g_max_region_insns,
        g_background_gear_up_workers);
  }
}

extern "C" __attribute__((used, __visibility__("hidden"))) void berberis_HandleInterpret(
    ThreadState* state);

namespace {

bool InVmCloneProcess(const ThreadState& state) {
  const GuestThread* thread = GetGuestThread(state);
  return thread != nullptr && thread->in_vm_clone_process();
}

// A thread of a CLONE_VM process (see GuestThread::in_vm_clone_process)
// interprets what is not translated yet. Translation, gear-up, AOT lookups and
// the persistent cache all take locks that a thread stopped by this process
// may hold forever. Already translated code still runs: the interpreter leaves
// at the next PC that has a translation, and ExecuteGuest runs it.
void InterpretInVmCloneProcess(ThreadState* state) {
  auto [is_executable, insn_size] =
      IsPcExecutable(state->cpu.insn_addr, GuestMapShadow::GetInstance());
  if (!is_executable) {
    berberis_HandleNoExec(state);
    return;
  }
  // The process runs on the host TLS of the thread that created it, which may
  // still run as well, so keep no thread-local state (g_interpreter_batch) and
  // record no diagnostics.
  const bool jit = g_translation_mode == TranslationMode::kLiteTranslateOrInterpret;
  InterpretBatch(
      state,
      jit ? kDefaultJitInterpreterBatchSize : 500,
      TranslationCache::GetInstance(),
      jit ? InterpreterCacheLookupMode::kAll : InterpreterCacheLookupMode::kNonSequentialOnly);
}

}  // namespace

extern "C" __attribute__((used, __visibility__("hidden"))) void berberis_HandleNotTranslated(
    ThreadState* state) {
  // A hardened guest may discover an exact host symbol through /proc/self/maps
  // and branch to it directly.  Usually GuestMapShadow rejects host mappings,
  // but a host function can share one of its coarse executable pages with a
  // guest mapping.  Give the exact-target hook a chance to install a host-call
  // wrapper before decoding host LoongArch instructions as ARM64.
  if (TryHandleNoExecHook(state)) {
    return;
  }
  if (InVmCloneProcess(*state)) {
    InterpretInVmCloneProcess(state);
    return;
  }
  if (TranslateRegion(state->cpu.insn_addr)) {
    uint64_t cold = g_jit_cold_interpretations.fetch_add(1, std::memory_order_relaxed) + 1;
    if (g_runtime_diagnostics_enabled && (cold <= 20 || (cold & (cold - 1)) == 0)) {
      TRACE_AND_ALOGD("berberis-la64: cold-interpret #%lu pc=0x%lx threshold=%u",
                      static_cast<unsigned long>(cold),
                      static_cast<unsigned long>(state->cpu.insn_addr),
                      g_jit_threshold);
    }
    berberis_HandleInterpret(state);
  }
}

extern "C" __attribute__((used, __visibility__("hidden"))) void berberis_HandleInterpret(
    ThreadState* state) {
  if (InVmCloneProcess(*state)) {
    InterpretInVmCloneProcess(state);
    return;
  }
  if (g_translation_mode == TranslationMode::kLiteTranslateOrInterpret) {
    RecordInterpreterEntry(state);
  }
  InterpreterCacheLookupMode lookup_mode =
      g_translation_mode == TranslationMode::kLiteTranslateOrInterpret
          ? InterpreterCacheLookupMode::kAll
          : InterpreterCacheLookupMode::kNonSequentialOnly;
  int max_insns = 500;
  auto& batch = g_interpreter_batch;
  if (g_translation_mode == TranslationMode::kLiteTranslateOrInterpret) {
    max_insns = batch.next_size != 0 ? batch.next_size : kDefaultJitInterpreterBatchSize;
    // Consume the one-shot response to the most recent translation failure.
    // Re-entering an already cached interpreter block uses the bounded default
    // instead of remaining stuck at a one-instruction batch indefinitely.
    batch.next_size = 0;
  }
  // Reuse the existing batch-state TLS lookup. Query the property serial on
  // the first batch and every 64 batches, rather than every isolated fallback.
  // Live control needs neither a worker thread nor an application restart.
  if ((batch.monitor_poll++ & 63) == 0) {
    batch.monitor_enabled = IsFallbackMonitorEnabled();
  }
  if (__builtin_expect(batch.monitor_enabled, false)) {
    auto observer = GetFallbackMonitorObserver(
        state->cpu.insn_addr, g_translation_mode == TranslationMode::kLiteTranslateOrInterpret);
    if (observer.record) {
      InterpretBatchObserved(
          state, max_insns, TranslationCache::GetInstance(), lookup_mode, observer);
      return;
    }
  }
  InterpretBatch(state, max_insns, TranslationCache::GetInstance(), lookup_mode);
}

// Restores the lazy-FPSR invariant before generated code resumes: runtime C++
// code, host calls and the interpreter may leave host FCSR Flags that guest
// FPSR does not contain. Regions folded their own bits on exit, so clearing
// every Flag is safe. Only writes FCSR when a spurious bit is present.
void ReconcileHostFpFlagsBeforeGeneratedCode(ThreadState* state) {
  if (!g_lazy_fpsr_enabled) return;
  uint32_t fcsr;
  asm volatile("movfcsr2gr %0, $fcsr0" : "=r"(fcsr));
  const uint32_t f = (fcsr >> 16) & 0x1f;  // I U O Z V
  const uint32_t arm = ((f >> 4) & 1) | (((f >> 3) & 1) << 1) | (((f >> 2) & 1) << 2) |
                       (((f >> 1) & 1) << 3) | ((f & 1) << 4);  // IOC DZC OFC UFC IXC
  if (arm & ~state->cpu.emulated_fpsr) asm volatile("movgr2fcsr $fcsr2, $zero" ::: "memory");
}

extern "C" __attribute__((used, __visibility__("hidden"))) const void* berberis_GetDispatchAddress(
    ThreadState* state) {
  CHECK(state);
  ReconcileHostFpFlagsBeforeGeneratedCode(state);
  if (ArePendingSignalsPresent(*state)) {
    return AsHostCode(kEntryExitGeneratedCode);
  }
  return AsHostCode(TranslationCache::GetInstance()->GetHostCodePtr(state->cpu.insn_addr)->load());
}

extern "C" __attribute__((used, __visibility__("hidden"))) void
berberis_HandleLiteRuntime(ThreadState* state, uint64_t operand, LiteRuntimeOperation operation) {
  // The entry stub publishes the instruction PC and leaves generated code
  // before calling us. No interpreter decode or fallback recording occurs.
  switch (operation) {
    case LiteRuntimeOperation::kSyscall:
      // Preserve the existing ABI conversion, signal/restart, clone and exit
      // handling. A raw host syscall instruction cannot implement that ABI.
      RunGuestSyscall(state);
      break;
    case LiteRuntimeOperation::kReadCounter: {
      // Match the interpreter's CNTFRQ_EL0 = 19.2 MHz and clock epoch.
      const uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::steady_clock::now().time_since_epoch())
                              .count();
      if (operand != 31)
        state->cpu.x[operand] = (static_cast<__uint128_t>(ns) * 19200000) / 1000000000;
      break;
    }
    case LiteRuntimeOperation::kInvalidateInstructionLine: {
      const GuestAddr line = operand & ~GuestAddr{63};
      InvalidateGuestRange(line, line + 64);
      break;
    }
  }
  state->cpu.insn_addr += 4;
}

extern "C" __attribute__((used, __visibility__("hidden"))) void
berberis_HandleLiteCounterThresholdReached(ThreadState* state) {
  // First-gear code at pc checks its counter on entry and leaves here until
  // the counter is restarted, which needs the TranslationCache lock. Make
  // progress without it.
  if (InVmCloneProcess(*state)) {
    InterpretInVmCloneProcess(state);
    return;
  }
  const GuestAddr pc = state->cpu.insn_addr;
  // A zygote (an app zygote's preload) must not start a worker: it gears up
  // on this thread. Its fork children start their own workers.
  if (g_background_gear_up_workers && !InZygoteProcess()) {
    // Keep running the first-gear code while a worker compiles the gear-up.
    // Anything else at pc has nothing to upgrade, as for TranslateRegion.
    if (TranslationCache::GetInstance()->RestartInvocationCount(pc))
      BackgroundGearUp::Get()->Request(pc);
    return;
  }
  TranslateRegion(pc, true);
}

}  // namespace berberis
