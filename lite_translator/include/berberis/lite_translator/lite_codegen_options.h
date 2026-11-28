// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_LITE_TRANSLATOR_LITE_CODEGEN_OPTIONS_H_
#define BERBERIS_LITE_TRANSLATOR_LITE_CODEGEN_OPTIONS_H_
#include <array>
#include "berberis/lite_translator/lite_translate_region.h"
namespace berberis {
// One ordered schema for artifact compatibility and compiler-service profiles.
// Append new codegen switches here; preserve order for the legacy cache key.
inline constexpr auto kLiteCodegenOptions = std::to_array<bool LiteTranslateParams::*>({
    &LiteTranslateParams::allow_dispatch,
    &LiteTranslateParams::enable_reg_mapping,
    &LiteTranslateParams::enable_guest_memory,
    &LiteTranslateParams::enable_lbt,
    &LiteTranslateParams::enable_lbt_conditions,
    &LiteTranslateParams::enable_lbt_flag_spans,
    &LiteTranslateParams::enable_branchless_select,
    &LiteTranslateParams::enable_self_profiling,
    &LiteTranslateParams::enable_integer_ir,
    &LiteTranslateParams::enable_value_ir,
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
    &LiteTranslateParams::enable_simd_ir,
    &LiteTranslateParams::enable_fp_ir,
    &LiteTranslateParams::enable_fp_spans,
    &LiteTranslateParams::enable_fp_guard_reuse,
    &LiteTranslateParams::enable_deferred_writeback,
    &LiteTranslateParams::enable_recovery_snapshots,
    &LiteTranslateParams::enable_memory_ir,
    &LiteTranslateParams::enable_address_folding,
    &LiteTranslateParams::enable_forward_links,
    &LiteTranslateParams::enable_region_bundles,
    &LiteTranslateParams::use_direct_integer_ir_analysis,
    &LiteTranslateParams::enable_return_cache,
    &LiteTranslateParams::enable_unified_native,
    &LiteTranslateParams::enable_region_optimization,
    &LiteTranslateParams::enable_machine_ir,
    &LiteTranslateParams::enable_machine_scheduling,
    &LiteTranslateParams::enable_fp_class_analysis,
    &LiteTranslateParams::enable_live_range_splitting,
    &LiteTranslateParams::enable_shared_fp_helpers,
    &LiteTranslateParams::enable_fp_helper_cost_model,
    &LiteTranslateParams::enable_native_fp,
    &LiteTranslateParams::enable_lazy_fpsr,
    &LiteTranslateParams::enable_fp_result_insert,
    &LiteTranslateParams::enable_lbt_across_fp,
    &LiteTranslateParams::enable_fpcr_flag,
    &LiteTranslateParams::enable_fp_special_fallback,
    &LiteTranslateParams::enable_spill_slot_coalescing,
    &LiteTranslateParams::enable_callee_saved_gprs,
    &LiteTranslateParams::enable_loop_frequency_allocation,
    &LiteTranslateParams::enable_george_coalescing,
    &LiteTranslateParams::enable_sink_pure_nodes,
    &LiteTranslateParams::enable_eager_fp_environment,
    &LiteTranslateParams::enable_region_tails,
    &LiteTranslateParams::enable_bitwise_fp_skip_fcsr,
    &LiteTranslateParams::enable_chained_fp_mode,
    &LiteTranslateParams::enable_deferred_fpsr_flags,
    &LiteTranslateParams::enable_call_inlining,
    &LiteTranslateParams::enable_native_fz,
    &LiteTranslateParams::enable_fz_guard_sharing,
    &LiteTranslateParams::enable_fz_ignore,
    &LiteTranslateParams::enable_fast_nan,
    &LiteTranslateParams::enable_native_fp_step,
    &LiteTranslateParams::enable_fast_estimate,
});
static_assert(kLiteCodegenOptions.size() <= 64);
// The second word of the schema (OptionWords::high), for switches added once
// the first one was full. Append only.
inline constexpr auto kLiteCodegenOptions2 = std::to_array<bool LiteTranslateParams::*>({
    &LiteTranslateParams::enable_native_fp_round,
    &LiteTranslateParams::enable_native_fp_fixed,
    &LiteTranslateParams::enable_native_ucvtf64,
    &LiteTranslateParams::enable_native_fp_vconvert,
    &LiteTranslateParams::enable_wide_hot_regions,
    &LiteTranslateParams::enable_aot_function_units,
    &LiteTranslateParams::enable_data_recovery,
    &LiteTranslateParams::enable_home_values,
    &LiteTranslateParams::enable_home_residency,
    &LiteTranslateParams::enable_call_return_frequency,
    &LiteTranslateParams::enable_forward_exit_no_poll,
    &LiteTranslateParams::enable_trivial_parameters,
    &LiteTranslateParams::enable_compact_branches,
    &LiteTranslateParams::enable_narrow_results,
    &LiteTranslateParams::enable_fp_memory_direct,
});
static_assert(kLiteCodegenOptions2.size() <= 64);
}  // namespace berberis
#endif
