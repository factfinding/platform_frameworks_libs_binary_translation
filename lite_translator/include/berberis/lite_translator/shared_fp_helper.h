// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_LITE_TRANSLATOR_SHARED_FP_HELPER_H_
#define BERBERIS_LITE_TRANSLATOR_SHARED_FP_HELPER_H_
#include <cstdint>
#include <vector>
namespace berberis {
// Translation/load-time API only, never called from generated code or a signal
// handler. Returns a native leaf entry, or zero on invalid key/unsupported host/
// exhausted cache budget. Entries and published code live for the process.
uint64_t ResolveSharedFpHelper(uint64_t key);
bool IsValidSharedFpHelperKey(uint64_t key);
// Distinct helpers a plan records at most, in a context or process-wide.
inline constexpr unsigned kFpPlanningEntries = 512;
// Owned by one compilation (not shared between threads). Fresh AOT contexts
// make selection independent of process history and address-space layout.
struct FpHelperSharingContext {
  struct Entry {
    uint64_t key, first_pc;
    uint32_t body_bytes;
  };
  std::vector<Entry> entries;
};
// Plans only; never allocates executable code. False always permits local code.
// First-use allocation is amortized over subsequent regions, not guaranteed to
// pay off if a process stops immediately after its second distinct use.
bool ShouldShareFpHelper(uint64_t key, uint64_t pc, unsigned calls,
                         FpHelperSharingContext* context = nullptr);
struct SharedFpHelperStats {
  uint64_t entries = 0, published_bytes = 0, installed_bytes = 0, planning_bytes = 0;
};
SharedFpHelperStats GetSharedFpHelperStats();
}  // namespace berberis
#endif
