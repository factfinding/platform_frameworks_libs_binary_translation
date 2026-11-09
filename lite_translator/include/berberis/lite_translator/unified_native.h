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
}  // namespace berberis
#endif
