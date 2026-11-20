// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_LITE_TRANSLATOR_UNIFIED_NATIVE_H_
#define BERBERIS_LITE_TRANSLATOR_UNIFIED_NATIVE_H_
#include "berberis/lite_translator/lite_translate_region.h"
namespace berberis {
// Transactional rejection: failure emits no bytes/references/recovery entries.
std::tuple<bool, GuestAddr> TryUnifiedNative(GuestAddr start,
                                             MachineCode* code,
                                             const LiteTranslateParams& params);
// Whether the unified backend translates `word` at `pc`.
bool UnifiedNativeSupports(uint32_t word, GuestAddr pc);
// Whether `word` (a system call, counter read or instruction cache operation)
// leaves the region for the runtime, so that execution resumes after it only
// through dispatch.
bool UnifiedNativeRuntimeBoundary(uint32_t word);
}  // namespace berberis
#endif
