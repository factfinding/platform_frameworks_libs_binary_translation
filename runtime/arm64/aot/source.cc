// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "format.h"

#include <elf.h>
#include <sys/stat.h>
#include <ziparchive/zip_archive.h>
#include <cstring>
#include "berberis/base/config_globals.h"

namespace berberis::aot {
std::vector<AotSourceRange> SourceRanges(int fd) {
  struct stat st{};
  Elf64_Ehdr h{};
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < int64_t(sizeof(h)) ||
      !ReadAt(fd, &h, sizeof(h), 0))
    return {};
  auto arm64 = [](const Elf64_Ehdr& e) {
    return !memcmp(e.e_ident, ELFMAG, SELFMAG) && e.e_ident[EI_CLASS] == ELFCLASS64 &&
           e.e_ident[EI_DATA] == ELFDATA2LSB && e.e_machine == EM_AARCH64;
  };
  // Preserve the canonical whole-file key used by the standalone CLI.
  if (arm64(h)) return {{0, 0}};
  if (h.e_ident[0] != 'P' || h.e_ident[1] != 'K') return {};
  ZipArchiveHandle archive;
  if (OpenArchiveFd(fd, "berberis-aot-source", &archive, false)) return {};
  std::vector<AotSourceRange> result;
  void* cookie;
  if (!StartIteration(archive, &cookie, "lib/arm64-v8a/", ".so")) {
    ZipEntry64 entry;
    std::string_view name;
    while (!Next(cookie, &entry, &name)) {
      // Compressed members cannot back executable VMAs. The package installer
      // extracts them; those extracted ELF files are discovered independently.
      if (entry.method != kCompressStored || entry.offset < 0 || entry.offset % kPage ||
          entry.uncompressed_length != entry.compressed_length ||
          entry.uncompressed_length < sizeof(h) ||
          !Range(entry.offset, entry.uncompressed_length, st.st_size) ||
          !ReadAt(fd, &h, sizeof(h), entry.offset) || !arm64(h))
        continue;
      result.push_back({uint64_t(entry.offset), entry.uncompressed_length});
    }
    EndIteration(cookie);
  }
  CloseArchive(archive);
  return result;
}

LiteTranslateParams SystemCompileParams() {
  LiteTranslateParams p;
  auto enabled = [](const char* env, const char* property, bool fallback) {
    ConfigStr config(env, property);
    const char* value = config.get();
    return value ? !strcmp(value, "1") : fallback;
  };
  p.enable_integer_ir = enabled("BERBERIS_INTEGER_IR", "berberis.integer_ir", false);
  p.enable_unified_native = enabled("BERBERIS_UNIFIED_NATIVE", "berberis.unified_native", false);
  p.enable_native_fp = enabled("BERBERIS_NATIVE_FP", "berberis.native_fp", false);
  p.enable_lazy_fpsr =
      p.enable_native_fp && enabled("BERBERIS_LAZY_FPSR", "berberis.lazy_fpsr", false);
  p.enable_fp_result_insert =
      p.enable_native_fp && enabled("BERBERIS_FP_RESULT_INSERT", "berberis.fp_result_insert", false);
  p.enable_lbt_across_fp = enabled("BERBERIS_LBT_ACROSS_FP", "berberis.lbt_across_fp", false);
  p.enable_fpcr_flag =
      p.enable_native_fp && enabled("BERBERIS_FPCR_FLAG", "berberis.fpcr_flag", false);
  p.enable_fp_special_fallback =
      p.enable_native_fp &&
      enabled("BERBERIS_FP_SPECIAL_FALLBACK", "berberis.fp_special_fallback", false);
  p.enable_spill_slot_coalescing =
      enabled("BERBERIS_SPILL_SLOT_COALESCING", "berberis.spill_slot_coalescing", false);
  p.enable_callee_saved_gprs =
      enabled("BERBERIS_CALLEE_SAVED_GPRS", "berberis.callee_saved_gprs", false);
  p.enable_loop_frequency_allocation =
      enabled("BERBERIS_LOOP_FREQUENCY_ALLOCATION", "berberis.loop_frequency_allocation", false);
  p.enable_george_coalescing =
      enabled("BERBERIS_GEORGE_COALESCING", "berberis.george_coalescing", false);
  p.enable_sink_pure_nodes = enabled("BERBERIS_SINK_PURE_NODES", "berberis.sink_pure_nodes", false);
  // Not keyed: the allocation is identical either way.
  {
    ConfigStr config("BERBERIS_SCALABLE_ALLOCATION", "berberis.scalable_allocation");
    p.enable_scalable_allocation = !config.get() || strcmp(config.get(), "0") != 0;
  }
  p.enable_eager_fp_environment =
      enabled("BERBERIS_EAGER_FP_ENVIRONMENT", "berberis.eager_fp_environment", false);
  p.enable_region_tails = enabled("BERBERIS_REGION_TAILS", "berberis.region_tails", false);
  p.enable_bitwise_fp_skip_fcsr =
      enabled("BERBERIS_BITWISE_FP_SKIP_FCSR", "berberis.bitwise_fp_skip_fcsr", false);
  p.enable_chained_fp_mode =
      enabled("BERBERIS_CHAINED_FP_MODE", "berberis.chained_fp_mode", kChainedFpModeDefault);
  // Same effective value as the consumers' OptimizedCodegenParams().
  p.enable_deferred_fpsr_flags =
      p.enable_chained_fp_mode && p.enable_lazy_fpsr && p.enable_fp_special_fallback &&
      enabled("BERBERIS_DEFERRED_FPSR_FLAGS", "berberis.deferred_fpsr_flags", false);
  // Keyed like the consumers' profile; AOT code itself never inlines callees
  // (no inlined_code), since an artifact validates only its source window.
  p.enable_call_inlining = enabled("BERBERIS_CALL_INLINING", "berberis.call_inlining", false);
  p.enable_native_fz = p.enable_native_fp && p.enable_fp_special_fallback &&
                       enabled("BERBERIS_NATIVE_FZ", "berberis.native_fz", false);
  p.enable_fz_guard_sharing =
      enabled("BERBERIS_FZ_GUARD_SHARING", "berberis.fz_guard_sharing", false);
  // Same default as the consumers: unset or empty means on. Apps that
  // override it per package look up a different key and use their own JIT.
  {
    ConfigStr config("BERBERIS_FZ_IGNORE", "berberis.fz_ignore");
    const char* value = config.get();
    p.enable_fz_ignore = !value || !*value || !strcmp(value, "1");
  }
  {
    ConfigStr config("BERBERIS_FAST_NAN", "berberis.fast_nan");
    const char* value = config.get();
    p.enable_fast_nan = !value || !*value || !strcmp(value, "1");
  }
  p.enable_native_fp_step =
      p.enable_native_fp && enabled("BERBERIS_NATIVE_FP_STEP", "berberis.native_fp_step", false);
  p.enable_native_fp_round =
      p.enable_native_fp && enabled("BERBERIS_NATIVE_FP_ROUND", "berberis.native_fp_round", false);
  p.enable_native_ties_away =
      p.enable_native_fp &&
      enabled("BERBERIS_NATIVE_TIES_AWAY", "berberis.native_ties_away", false);
  p.enable_native_fp_fixed =
      p.enable_native_fp && enabled("BERBERIS_NATIVE_FP_FIXED", "berberis.native_fp_fixed", false);
  p.enable_native_ucvtf64 =
      p.enable_native_fp && enabled("BERBERIS_NATIVE_UCVTF64", "berberis.native_ucvtf64", false);
  p.enable_wide_hot_regions =
      enabled("BERBERIS_WIDE_HOT_REGIONS", "berberis.wide_hot_regions", false);
  p.enable_aot_function_units =
      p.enable_unified_native &&
      enabled("BERBERIS_AOT_FUNCTION_UNITS", "berberis.aot_function_units", false);
  p.enable_native_fp_vconvert =
      p.enable_native_fp &&
      enabled("BERBERIS_NATIVE_FP_VCONVERT", "berberis.native_fp_vconvert", false);
  p.enable_data_recovery =
      p.enable_unified_native && enabled("BERBERIS_DATA_RECOVERY", "berberis.data_recovery", false);
  // Second-tier P1.4 experiments, as read by the consumers.
  p.enable_region_optimization =
      enabled("BERBERIS_REGION_OPTIMIZATION", "berberis.region_optimization", false);
  p.enable_machine_ir = enabled("BERBERIS_MACHINE_IR", "berberis.machine_ir", false);
  p.enable_machine_scheduling =
      enabled("BERBERIS_MACHINE_SCHEDULING", "berberis.machine_scheduling", false);
  p.enable_live_range_splitting =
      enabled("BERBERIS_LIVE_RANGE_SPLITTING", "berberis.live_range_splitting", false);
  p.enable_home_values = enabled("BERBERIS_HOME_VALUES", "berberis.home_values", false);
  p.enable_home_residency = enabled("BERBERIS_HOME_RESIDENCY", "berberis.home_residency", false);
  p.enable_forward_exit_no_poll =
      enabled("BERBERIS_FORWARD_EXIT_NO_POLL", "berberis.forward_exit_no_poll", false);
  p.enable_call_return_frequency =
      enabled("BERBERIS_CALL_RETURN_FREQUENCY", "berberis.call_return_frequency", false);
  p.enable_trivial_parameters =
      enabled("BERBERIS_TRIVIAL_PARAMETERS", "berberis.trivial_parameters", false);
  p.enable_compact_branches =
      enabled("BERBERIS_COMPACT_BRANCHES", "berberis.compact_branches", false);
  p.enable_narrow_results = enabled("BERBERIS_NARROW_RESULTS", "berberis.narrow_results", false);
  p.enable_fp_memory_direct =
      enabled("BERBERIS_FP_MEMORY_DIRECT", "berberis.fp_memory_direct", false);
  p.enable_lazy_flags = enabled("BERBERIS_LAZY_FLAGS", "berberis.lazy_flags", false);
  p.enable_loop_alignment = enabled("BERBERIS_LOOP_ALIGNMENT", "berberis.loop_alignment", false);
  p.enable_dead_parameters = enabled("BERBERIS_DEAD_PARAMETERS", "berberis.dead_parameters", false);
  p.enable_lazy_fp_upper = enabled("BERBERIS_LAZY_FP_UPPER", "berberis.lazy_fp_upper", false);
  p.enable_known_zero_upper =
      enabled("BERBERIS_KNOWN_ZERO_UPPER", "berberis.known_zero_upper", false);
  p.enable_unread_destination =
      enabled("BERBERIS_UNREAD_DESTINATION", "berberis.unread_destination", false);
  p.enable_pc_relative_addresses =
      enabled("BERBERIS_PC_RELATIVE_ADDRESSES", "berberis.pc_relative_addresses", false);
  {
    ConfigStr config("BERBERIS_FAST_ESTIMATE", "berberis.fast_estimate");
    const char* value = config.get();
    p.enable_fast_estimate = !value || !*value || !strcmp(value, "1");
  }
  p.enable_memory_ir = enabled("BERBERIS_MEMORY_IR", "berberis.memory_ir", true);
  p.enable_address_folding = enabled("BERBERIS_ADDRESS_FOLDING", "berberis.address_folding", true);
  p.enable_forward_links = enabled("BERBERIS_FORWARD_LINKS", "berberis.forward_links", true);
  p.enable_lbt = enabled("BERBERIS_LBT", "berberis.lbt", true);
  p.enable_lbt_flag_spans = enabled("BERBERIS_LBT_FLAG_SPANS", "berberis.lbt_flag_spans", true);
  p.enable_return_cache = enabled("BERBERIS_RETURN_CACHE", "berberis.return_cache", false);
  p.enable_branchless_select =
      enabled("BERBERIS_BRANCHLESS_SELECT", "berberis.branchless_select", true);
  return Normalize(p);
}
}  // namespace berberis::aot
