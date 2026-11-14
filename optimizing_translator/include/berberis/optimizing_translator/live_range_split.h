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
// Moves pure integer computations (add/sub/logic/shift/not/sign-extend) to
// just after the last use of an operand that dies before the result's first
// use, including uses by fault snapshots. The operand and the result then no
// longer overlap, so the allocator can give both one register: a post-index
// writeback or SUBS counter update stops needing a copy on its loop's back
// edge. Never moves a node past a use of its result, never extends the live
// range of another operand, and never touches memory, FP or flag nodes.
// Transactional: returns the number of moved nodes, or nullopt (region
// untouched) if the input or the result fails verification.
std::optional<unsigned> SinkPureNodes(Region& region, std::string* error = nullptr);
}  // namespace berberis::opt
#endif
