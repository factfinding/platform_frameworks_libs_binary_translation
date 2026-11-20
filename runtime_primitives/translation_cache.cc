/*
 * Copyright (C) 2023 The Android Open Source Project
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

#include "berberis/runtime_primitives/translation_cache.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>  // std::lock_guard, std::mutex
#include <vector>

#include "berberis/base/bit_util.h"
#include "berberis/base/checks.h"
#include "berberis/base/config.h"
#include "berberis/base/forever_alloc.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/runtime_library.h"

namespace berberis {

TranslationCache* TranslationCache::GetInstance() {
  static auto* g_translation_cache = NewForever<TranslationCache>();
  return g_translation_cache;
}

void TranslationCache::PrepareForFork() {
  mutex_.lock();
}

void TranslationCache::FinishFork(bool is_child) {
  if (is_child) {
    // The threads producing these entries no longer exist. This also covers
    // wrapping and invalidation-in-progress, which are not in translating_.
    // Keep finished translations and wrappers: generated code may reference
    // their entry objects and counters. The maps use lock-free ForeverPool
    // deallocation, so removing unfinished entries needs no allocator lock.
    translating_.clear();
    for (auto it = guest_entries_.begin(); it != guest_entries_.end();) {
      auto current = it++;
      auto& entry = current->second;
      if (entry.kind == GuestCodeEntry::Kind::kUnderProcessing) {
        entry.host_code->store(kEntryNotTranslated);
        guest_entries_.erase(current);
      }
    }
  }
  mutex_.unlock();
}

GuestCodeEntry* TranslationCache::AddAndLockForTranslation(GuestAddr pc,
                                                           uint32_t counter_threshold) {
  // Make sure host code is updated under the mutex, so that it's in sync with
  // the set of the translating regions (e.g as invalidation observes it).
  std::lock_guard<std::mutex> lock(mutex_);

  auto* host_code_ptr = GetHostCodePtrWritable(pc);
  bool added;
  auto* entry = AddUnsafe(pc,
                          host_code_ptr,
                          {kEntryNotTranslated, 0},  // TODO(b/232598137): set true host_size?
                          1,                         // Non-zero size simplifies invalidation.
                          GuestCodeEntry::Kind::kInterpreted,
                          &added);
  CHECK(entry);

  // Must not be translated yet.
  if (entry->host_code->load() != kEntryNotTranslated) {
    return nullptr;
  }

  // Check the threshold.
  if (entry->invocation_counter < counter_threshold) {
    ++entry->invocation_counter;
    return nullptr;
  }

  LockForTranslationUnsafe(entry);
  return entry;
}

GuestCodeEntry* TranslationCache::LockForGearUpTranslation(GuestAddr pc) {
  std::lock_guard<std::mutex> lock(mutex_);

  auto* entry = LookupGuestCodeEntryUnsafe(pc);
  if (!entry) {
    // Entry could have been invalidated and erased.
    return nullptr;
  }

  // This method should be called for lite-translated region, but we cannot
  // guarantee they stay as such before we lock the mutex.
  if (entry->kind != GuestCodeEntry::Kind::kLiteTranslated) {
    return nullptr;
  }

  // The first-gear code stays in the code pool after the gear-up.
  code_stats_.superseded_bytes += entry->host_size;
  LockForTranslationUnsafe(entry);
  return entry;
}

bool TranslationCache::IsLiteTranslated(GuestAddr pc) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto* entry = LookupGuestCodeEntryUnsafe(pc);
  return entry && entry->kind == GuestCodeEntry::Kind::kLiteTranslated;
}

bool TranslationCache::RestartInvocationCount(GuestAddr pc) {
  std::lock_guard<std::mutex> lock(mutex_);
  auto* entry = LookupGuestCodeEntryUnsafe(pc);
  if (!entry || entry->kind != GuestCodeEntry::Kind::kLiteTranslated) return false;
  // First-gear code increments this without the lock; losing one of its
  // increments only delays the next request.
  entry->invocation_counter = 0;
  return true;
}

void TranslationCache::LockForTranslationUnsafe(GuestCodeEntry* entry) {
  entry->host_code->store(kEntryTranslating);
  entry->kind = GuestCodeEntry::Kind::kUnderProcessing;

  bool inserted = translating_.insert(entry).second;
  CHECK(inserted);
}

void TranslationCache::SetTranslatedAndUnlock(GuestAddr pc,
                                              GuestCodeEntry* entry,
                                              uint32_t guest_size,
                                              GuestCodeEntry::Kind kind,
                                              HostCodePiece code,
                                              std::span<const CodeRange> dependencies) {
  SetTranslatedRegionsAndUnlock(pc, entry, guest_size, kind, code, {}, dependencies);
}

bool TranslationCache::NeedsCachedRegion(GuestAddr pc) {
  std::lock_guard lock(mutex_);
  if (GetHostCodePtr(pc)->load() == kEntryNotTranslated) return true;
  auto* entry = LookupGuestCodeEntryUnsafe(pc);
  return entry && entry->kind == GuestCodeEntry::Kind::kLiteTranslated;
}

size_t TranslationCache::PublishCachedRegions(uint64_t epoch,
                                              std::span<const AdditionalRegion> regions,
                                              std::span<const CodeRange> dependencies) {
  std::lock_guard lock(mutex_);
  if (epoch != invalidation_epoch_.load(std::memory_order_acquire)) return 0;
  size_t published = 0;
  for (const auto& region : regions) {
    CHECK_GT(region.guest_size, 0u);
    auto* slot = GetHostCodePtrWritable(region.pc);
    auto* entry = LookupGuestCodeEntryUnsafe(region.pc);
    if (slot->load() != kEntryNotTranslated) {
      if (!entry || entry->kind != GuestCodeEntry::Kind::kLiteTranslated) continue;
      code_stats_.superseded_bytes += entry->host_size;
    } else {
      bool added;
      entry = AddUnsafe(
          region.pc, slot, {kEntryNotTranslated, 0}, 1, GuestCodeEntry::Kind::kInterpreted, &added);
    }
    entry->guest_size = std::max(entry->guest_size, region.guest_size);
    entry->host_size = region.code.size;
    entry->kind = GuestCodeEntry::Kind::kLiteOptimized;
    max_guest_size_ = std::max(max_guest_size_, size_t{entry->guest_size});
    slot->store(region.code.code);
    ++published;
    ForgetDependenciesUnsafe(region.pc);
    for (const auto& range : dependencies) {
      CHECK_LT(range.start, range.end);
      dependencies_[{range.start, region.pc}] = range.end;
      dependents_[{region.pc, range.start}] = range.end;
      max_dependency_size_ = std::max(max_dependency_size_, size_t{range.end - range.start});
    }
  }
  return published;
}

size_t TranslationCache::SetTranslatedRegionsAndUnlock(GuestAddr pc,
                                                       GuestCodeEntry* entry,
                                                       uint32_t guest_size,
                                                       GuestCodeEntry::Kind kind,
                                                       HostCodePiece code,
                                                       std::span<const AdditionalRegion> additional,
                                                       std::span<const CodeRange> dependencies) {
  CHECK(kind != GuestCodeEntry::Kind::kUnderProcessing);
  CHECK(kind != GuestCodeEntry::Kind::kGuestWrapped);
  CHECK(kind != GuestCodeEntry::Kind::kHostWrapped);
  // Make sure host code is updated under the mutex, so that it's in sync with
  // the set of the translating regions (e.g as invalidation observes it).
  std::lock_guard<std::mutex> lock(mutex_);

  auto current = entry->host_code->load();

  // Might have been invalidated while translating.
  if (current == kEntryInvalidating) {
    // ATTENTION: all transitions from kEntryInvalidating are protected by mutex!
    entry->host_code->store(kEntryNotTranslated);
    guest_entries_.erase(pc);
    return 0;
  }

  // Must be translating
  CHECK_EQ(current, kEntryTranslating);
  CHECK(entry->kind == GuestCodeEntry::Kind::kUnderProcessing);

  size_t published = 1;
  std::vector<GuestAddr> dependents{pc};
  for (const auto& region : additional) {
    CHECK_NE(region.pc, pc);
    CHECK_GT(region.guest_size, 0u);
    auto* slot = GetHostCodePtrWritable(region.pc);
    auto* secondary = LookupGuestCodeEntryUnsafe(region.pc);
    if (slot->load() != kEntryNotTranslated) {
      if (kind != GuestCodeEntry::Kind::kLiteOptimized || !secondary ||
          secondary->kind != GuestCodeEntry::Kind::kLiteTranslated)
        continue;
      code_stats_.superseded_bytes += secondary->host_size;
    } else {
      bool added;
      secondary = AddUnsafe(
          region.pc, slot, {kEntryNotTranslated, 0}, 1, GuestCodeEntry::Kind::kInterpreted, &added);
    }
    secondary->host_size = region.code.size;
    // Another thread may still be executing the old baseline, whose range
    // can extend past a newly split entry. Keep its invalidation coverage
    // until this entry is removed, so a tail write still requests a flush.
    secondary->guest_size = std::max(secondary->guest_size, region.guest_size);
    secondary->kind = kind;
    max_guest_size_ = std::max(max_guest_size_, size_t{secondary->guest_size});
    secondary->host_code->store(region.code.code);
    ++published;
    // Secondary entries run parts of the same code, inlined callees included.
    dependents.push_back(region.pc);
  }

  // ATTENTION: all transitions from kEntryTranslating are protected by mutex!
  entry->host_code->store(code.code);

  CHECK_GT(guest_size, 0);
  entry->host_size = code.size;
  entry->guest_size = guest_size;
  entry->kind = kind;

  size_t num_erased = translating_.erase(entry);
  CHECK_EQ(num_erased, 1);

  if (max_guest_size_ < guest_size) {
    max_guest_size_ = guest_size;
  }
  // Any invalidation since translation started marked this entry above, so
  // the dependencies cannot have changed in between.
  for (GuestAddr dependent : dependents) {
    ForgetDependenciesUnsafe(dependent);
    for (const auto& range : dependencies) {
      CHECK_LT(range.start, range.end);
      dependencies_[{range.start, dependent}] = range.end;
      dependents_[{dependent, range.start}] = range.end;
      max_dependency_size_ = std::max(max_dependency_size_, size_t{range.end - range.start});
    }
  }
  return published;
}

void TranslationCache::ForgetDependenciesUnsafe(GuestAddr dependent) {
  for (auto it = dependents_.lower_bound({dependent, 0});
       it != dependents_.end() && it->first.first == dependent;) {
    dependencies_.erase({it->first.second, dependent});
    it = dependents_.erase(it);
  }
}

bool TranslationCache::InvalidateEntryUnsafe(ForeverMap<GuestAddr, GuestCodeEntry>::iterator it) {
  GuestCodeEntry* entry = &it->second;
  HostCodeAddr current = entry->host_code->load();
  if (current == kEntryInvalidating) {
    // Translating but invalidated entry is handled in SetTranslatedAndUnlock.
    return false;
  }
  if (current == kEntryWrapping) {
    // Wrapping entry range is known in advance, so we don't have it in translating_.
    entry->host_code->store(kEntryInvalidating);
    // Wrapping but invalidated entry is handled in SetWrappedAndUnlock.
    return true;
  }
  ForgetDependenciesUnsafe(it->first);
  using Kind = GuestCodeEntry::Kind;
  if (entry->kind == Kind::kLiteTranslated || entry->kind == Kind::kLiteOptimized ||
      entry->kind == Kind::kHeavyOptimized)
    code_stats_.invalidated_bytes += entry->host_size;
  entry->host_code->store(kEntryNotTranslated);
  guest_entries_.erase(it);
  return true;
}

GuestCodeEntry* TranslationCache::AddAndLockForWrapping(GuestAddr pc) {
  // This should be relatively rare, don't need a fast pass.
  std::lock_guard<std::mutex> lock(mutex_);

  // ATTENTION: kEntryWrapping is a locked state, can return the entry.
  bool locked;
  auto* entry = AddUnsafe(pc,
                          GetHostCodePtrWritable(pc),
                          {kEntryWrapping, 0},  // TODO(b/232598137): set true host_size?
                          1,                    // Non-zero size simplifies invalidation.
                          GuestCodeEntry::Kind::kUnderProcessing,
                          &locked);
  return locked ? entry : nullptr;
}

void TranslationCache::SetWrappedAndUnlock(GuestAddr pc,
                                           GuestCodeEntry* entry,
                                           bool is_host_func,
                                           HostCodePiece code) {
  std::lock_guard<std::mutex> lock(mutex_);

  auto current = entry->host_code->load();

  // Might have been invalidated while wrapping.
  if (current == kEntryInvalidating) {
    // ATTENTION: all transitions from kEntryInvalidating are protected by mutex!
    entry->host_code->store(kEntryNotTranslated);
    guest_entries_.erase(pc);
    return;
  }

  // Must be wrapping.
  CHECK_EQ(current, kEntryWrapping);
  CHECK(entry->kind == GuestCodeEntry::Kind::kUnderProcessing);

  // ATTENTION: all transitions from kEntryWrapping are protected by mutex!
  entry->host_code->store(code.code);

  entry->host_size = code.size;
  entry->kind =
      is_host_func ? GuestCodeEntry::Kind::kHostWrapped : GuestCodeEntry::Kind::kGuestWrapped;
  // entry->guest_size remains from 'wrapping'.
  CHECK_EQ(entry->guest_size, 1);
}

bool TranslationCache::IsHostFunctionWrapped(GuestAddr pc) const {
  std::lock_guard<std::mutex> lock(mutex_);
  if (auto* entry = LookupGuestCodeEntryUnsafe(pc)) {
    return entry->kind == GuestCodeEntry::Kind::kHostWrapped;
  }
  return false;
}

GuestCodeEntry* TranslationCache::AddUnsafe(GuestAddr pc,
                                            std::atomic<HostCodeAddr>* host_code_ptr,
                                            HostCodePiece host_code_piece,
                                            uint32_t guest_size,
                                            GuestCodeEntry::Kind kind,
                                            bool* added) {
  auto [it, inserted] = guest_entries_.emplace(
      std::pair{pc, GuestCodeEntry{host_code_ptr, host_code_piece.size, guest_size, kind, 0}});

  if (inserted) {
    host_code_ptr->store(host_code_piece.code);
  }

  *added = inserted;
  return &it->second;
}

GuestCodeEntry* TranslationCache::ProfilerLookupGuestCodeEntryByGuestPC(GuestAddr pc) {
  std::lock_guard<std::mutex> lock(mutex_);
  return LookupGuestCodeEntryUnsafe(pc);
}

uint32_t TranslationCache::GetInvocationCounter(GuestAddr pc) const {
  std::lock_guard<std::mutex> lock(mutex_);
  auto* entry = LookupGuestCodeEntryUnsafe(pc);
  if (entry == nullptr) {
    return 0;
  }
  return entry->invocation_counter;
}

GuestCodeEntry* TranslationCache::LookupGuestCodeEntryUnsafe(GuestAddr pc) {
  auto it = guest_entries_.find(pc);
  if (it != std::end(guest_entries_)) {
    return &it->second;
  }

  return nullptr;
}

const GuestCodeEntry* TranslationCache::LookupGuestCodeEntryUnsafe(GuestAddr pc) const {
  return const_cast<TranslationCache*>(this)->LookupGuestCodeEntryUnsafe(pc);
}

GuestAddr TranslationCache::SlowLookupGuestCodeEntryPCByHostPC(HostCode pc) {
  std::lock_guard<std::mutex> lock(mutex_);
  const auto pc_addr = AsHostCodeAddr(pc);

  for (auto& it : guest_entries_) {
    auto* entry = &it.second;
    auto host_code = entry->host_code->load();
    if (host_code <= pc_addr && pc_addr < host_code + entry->host_size) {
      return it.first;
    }
  }
  return 0;
}

void TranslationCache::InvalidateEntriesBeingTranslatedUnsafe() {
  for (GuestCodeEntry* entry : translating_) {
    CHECK(entry->kind == GuestCodeEntry::Kind::kUnderProcessing);
    CHECK_EQ(entry->host_code->load(), kEntryTranslating);
    entry->host_code->store(kEntryInvalidating);
    entry->host_size = 0;  // TODO(b/232598137): set true host_size?
    // entry->guest_size and entry->kind remain from 'translating'.
    // The entry will be erased on SetTranslatedAndUnlock.
  }
  translating_.clear();
}

void TranslationCache::NotifyGuestMappingChange() {
  std::lock_guard<std::mutex> lock(mutex_);
  invalidation_epoch_.fetch_add(1, std::memory_order_release);
  // Also close the validation/publication race for an in-flight disk load.
  InvalidateEntriesBeingTranslatedUnsafe();
}

bool TranslationCache::InvalidateGuestRange(GuestAddr start, GuestAddr end) {
  std::lock_guard<std::mutex> lock(mutex_);
  invalidation_epoch_.fetch_add(1, std::memory_order_release);

  // Also invalidate all entries being translated, since they may possibly overlap with the
  // start/end invalidation range. Technically, in the current implementation where we only
  // translate regions that are a linear range of addresses, we would not need to invalidate the
  // Translating entries that come after the end of the region being invalidated. But whether this
  // would be beneficial is unclear and unlikely, and furthermore we may change the "linear" aspect
  // later e.g. to follow static jumps.
  InvalidateEntriesBeingTranslatedUnsafe();

  std::map<GuestAddr, GuestCodeEntry>::iterator first;
  if (start <= max_guest_size_) {
    first = guest_entries_.begin();
  } else {
    first = guest_entries_.upper_bound(start - max_guest_size_);
  }

  // Tracks whether we invalidated any entry that a running thread might still be
  // executing (already-translated or being-wrapped). Only then must the caller
  // flush the guest code cache; a range with no such entry (e.g. freshly-written
  // code not yet translated) lets the caller skip that very expensive step.
  bool invalidated_executable = false;

  while (first != guest_entries_.end()) {
    auto curr = first++;
    auto guest_pc = curr->first;
    GuestCodeEntry* entry = &curr->second;

    CHECK_GT(entry->guest_size, 0);
    if (guest_pc + entry->guest_size <= start) {
      continue;
    }
    if (guest_pc >= end) {
      break;
    }

    invalidated_executable |= InvalidateEntryUnsafe(curr);
  }

  // Translations that embed code from the range elsewhere (inlined callees).
  std::vector<GuestAddr> dependents;
  const GuestAddr low = start > max_dependency_size_ ? start - max_dependency_size_ : 0;
  for (auto it = dependencies_.lower_bound({low, 0});
       it != dependencies_.end() && it->first.first < end;
       ++it)
    if (it->second > start) dependents.push_back(it->first.second);
  for (GuestAddr dependent : dependents) {
    auto it = guest_entries_.find(dependent);
    // Only a translation registers dependencies; a stop, wrapper or entry
    // being processed at that pc since then is not built from the range.
    using Kind = GuestCodeEntry::Kind;
    if (it != guest_entries_.end() &&
        (it->second.kind == Kind::kLiteTranslated || it->second.kind == Kind::kLiteOptimized ||
         it->second.kind == Kind::kHeavyOptimized))
      invalidated_executable |= InvalidateEntryUnsafe(it);
    ForgetDependenciesUnsafe(dependent);
  }
  return invalidated_executable;
}

void TranslationCache::TriggerGearShift(GuestAddr target, size_t range) {
  std::lock_guard<std::mutex> lock(mutex_);
  GuestAddr start = (target > range) ? target - range : kNullGuestAddr;

  for (auto it = guest_entries_.lower_bound(start); it != guest_entries_.end(); ++it) {
    auto& [guest_pc, entry] = *it;
    CHECK_GT(entry.guest_size, 0);
    if ((guest_pc > target) && ((guest_pc - target) > range)) {
      break;
    }
    if (entry.kind == GuestCodeEntry::Kind::kLiteTranslated) {
      // Lite translator may update the counter non-atomically for efficiency, but here
      // we can be more strict.
      auto* counter = bit_cast<std::atomic<uint32_t>*>(&entry.invocation_counter);
      *counter = config::kGearSwitchThreshold;
    }
  }
}

}  // namespace berberis
