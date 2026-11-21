// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_LITE_TRANSLATOR_UNIFIED_NATIVE_H_
#define BERBERIS_LITE_TRANSLATOR_UNIFIED_NATIVE_H_
#include <cstdint>
#include <span>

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
// Registers the signal-handler half of berberis.data_recovery
// (SetDataRecoveryHandler). Code with data-driven recovery points must not run
// before; emission, the AOT loader and the persistent cache call it.
void EnableDataRecovery();
// For a loader of stored code (AOT artifact, persistent cache): whether the
// code object `code` has a well-formed data-driven recovery tail at
// `tail_offset` (link and table header; the signal handler trusts them).
bool ValidDataRecoveryTail(std::span<const uint8_t> code, uint32_t tail_offset);
}  // namespace berberis
#endif
