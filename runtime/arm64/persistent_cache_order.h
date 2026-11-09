// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_PERSISTENT_CACHE_ORDER_H_
#define BERBERIS_RUNTIME_ARM64_PERSISTENT_CACHE_ORDER_H_

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace berberis {

// Equivalent to stable_sort(order, rank(a) < rank(b)) followed by truncation.
// Resolve expensive ranks once per candidate, outside the comparator. Original
// positions break ties, retaining file order for entries absent from history.
// This only schedules speculative work: admission still validates source bytes,
// mapping identity, configuration, epoch, and entry points independently.
template <typename Rank>
void OrderPersistentCacheEntries(std::vector<size_t>& order, size_t limit, Rank rank) {
  limit = std::min(limit, order.size());
  if (!limit) {
    order.clear();
    return;
  }
  std::vector<std::pair<uint64_t, size_t>> ranked;
  ranked.reserve(order.size());
  for (size_t position = 0; position < order.size(); ++position)
    ranked.emplace_back(rank(order[position]), position);
  if (limit < ranked.size())
    std::partial_sort(ranked.begin(), ranked.begin() + limit, ranked.end());
  else
    std::sort(ranked.begin(), ranked.end());
  std::vector<size_t> selected;
  selected.reserve(limit);
  for (size_t i = 0; i < limit; ++i) selected.push_back(order[ranked[i].second]);
  order.swap(selected);
}

}  // namespace berberis
#endif
