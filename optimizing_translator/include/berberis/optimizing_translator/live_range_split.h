// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_LIVE_RANGE_SPLIT_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_LIVE_RANGE_SPLIT_H_
#include "berberis/optimizing_translator/native_allocation.h"
namespace berberis::opt {
// Experimental SSA live-range splitting around a potentially clobbering FP
// helper. Copies separate pre-call, call-spanning and post-call locations;
// allocation is rerun afterwards. Copy costs are intentionally measured before
// enabling this transformation. Does not introduce new architectural state.
std::optional<unsigned> SplitNativeLiveRanges(Region& region, const NativeAllocation& allocation,
                                              unsigned max_splits = 4,
                                              std::string* error = nullptr);
}  // namespace berberis::opt
#endif
