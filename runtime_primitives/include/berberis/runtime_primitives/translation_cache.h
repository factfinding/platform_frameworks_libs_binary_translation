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

#ifndef BERBERIS_RUNTIME_PRIMITIVES_TRANSLATION_CACHE_H_
#define BERBERIS_RUNTIME_PRIMITIVES_TRANSLATION_CACHE_H_

#include <atomic>
#include <cstdint>
#include <mutex>
#include <span>

#include "berberis/base/forever_map.h"
#include "berberis/base/forever_set.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/table_of_tables.h"

namespace berberis {

// Translated code entry.
// ATTENTION: associated guest pc and host code pointer never change!
// TODO(b/232598137): consider making TranslationCache-internal!
struct GuestCodeEntry {
  std::atomic<HostCodeAddr>* const host_code;

  // Fields below are protected by TranslationCache mutex.

  uint32_t host_size;

  // Must be greater than zero even for special entries, such as wrapped or
  // translation-in-progress.
  uint32_t guest_size;

  enum class Kind {
    kInterpreted,
    kLiteTranslated,
    kHeavyOptimized,
    kGuestWrapped,
    kHostWrapped,
    // E.g. translating, wrapping, invalidating.
    kUnderProcessing,
    // E.g. non-executable, unpredictable.
    kSpecialHandler,
    // Final LoongArch Lite tier: no self-profiling or further gear-up.
    kLiteOptimized,
  };

  Kind kind;

  // The number of times this entry has been invoked.
  uint32_t invocation_counter;
};

// Cache of translated code regions:
// - Thread-safe: coordinates translation across threads.
// - Provides host code to execute for a given guest pc.
//   This is lock- and wait-free.
// - Tracks translated regions and invalidates them when corresponding guest code is updated.
//   This is protected by mutex.
//
// Each guest code cache entry is not necessarily translated code. Each entry is a _state machine_,
// where only one state actually contains translated guest code. However, each entry always contains
// a pointer to code that should be executed; such code will either be translated code, or an
// berberis function e.g. to call the interpreter or to call a 'trampoline' function which
// calls a host function, or a no-op function for when the entry is to be invalidated, etc.
//
// The possible guest entry states are:
// - Not Translated. Execution should interpret or translate.
//   Nothing to track.
// - Translating. 'Locked' by a translating thread. Execution should interpret or wait for
//   translation to complete.
//   At this point the guest range for a region is still unknown, since we don't know how much of
//   the guest code at the start address can be translated to a continuous region until it is
//   translated.
//   If ANY guest code gets updated, translation should be abandoned (invalidated). Because we don't
//   know the size of the region before translation, any updated code could overlap with a region
//   that is being translated, and thereby invalidates the translation. (Also, in the future
//   translated regions may not be simple linear blocks.)
// - Invalidating. Execution should interpret or wait.
//   'Locked' by a translating thread, which should abandon the translation.
//   Nothing to track.
// - Translated. Execution should run generated code.
//   Guest range is now known. If guest code that overlaps the region gets updated, the entry should
//   be invalidated.
//
// There are more entries that do not correspond to real guest code:
// - wrapping. Execution should wait.
//   'locked' by a wrapper generating thread.
//   Nothing to track.
// - wrapped. Execution should run generated code.
//   Nothing to track.
//
class TranslationCache {
 public:
  TranslationCache() = default;
  TranslationCache(const TranslationCache&) = delete;
  TranslationCache& operator=(const TranslationCache&) = delete;

  [[nodiscard]] static TranslationCache* GetInstance();

  // Disk-cache snapshots and file-map proofs must not span guest mapping or
  // instruction-cache changes. This does not replace normal entry invalidation.
  uint64_t invalidation_epoch() const {
    return invalidation_epoch_.load(std::memory_order_acquire);
  }
  void NotifyGuestMappingChange();

  // Host code that no entry reaches any more but the code pool still holds:
  // translations superseded by a gear-up or cached upgrade, and invalidated
  // ones. Diagnostics only.
  struct CodeStats {
    uint64_t superseded_bytes = 0;
    uint64_t invalidated_bytes = 0;
  };
  CodeStats code_stats() {
    std::lock_guard<std::mutex> lock(mutex_);
    return code_stats_;
  }

  // Pair around a non-CLONE_VM clone, with signals blocked. The cloning thread
  // must not itself be translating or wrapping a function. Locking before clone
  // preserves the maps' invariants; resetting an inherited mutex alone cannot.
  void PrepareForFork();
  void FinishFork(bool is_child);

  bool SetStop(GuestAddr pc) {
    auto host_code_ptr = GetHostCodePtrWritable(pc);
    // Guest call frames reuse their stop PC; keep that common path lock-free.
    if (host_code_ptr->load() == kEntryStop) return true;
    std::lock_guard lock(mutex_);
    auto expected = kEntryNotTranslated;  // expect default value.
    if (host_code_ptr->compare_exchange_strong(expected, kEntryStop)) {
      return true;
    }
    return expected == kEntryStop;
  }

  void TestingClearStop(GuestAddr pc) {
    GetHostCodePtrWritable(pc)->store(kEntryNotTranslated);  // set default value.
  }

  // Inserts NotTranslated entry for the given PC if not inserted already. Then transitions from
  // NotTranslated state to Translating, or returns nullptr if the entry has not yet been
  // interpreted at least counter_threshold times, in which case the entry's interpretation counter
  // will be incremented. Also returns nullptr if the state was not Translating, or if somehow there
  // is no entry for the given PC.
  [[nodiscard]] GuestCodeEntry* AddAndLockForTranslation(GuestAddr pc, uint32_t counter_threshold);

  // Locks entry for the given PC for translation if it's currently in LiteTranslated state.
  // If successful returns the locked entry, otherwise returns nullptr.
  [[nodiscard]] GuestCodeEntry* LockForGearUpTranslation(GuestAddr pc);

  // Background gear-up compiles without locking the entry and publishes with
  // PublishCachedRegions. Whether pc has first-gear (LiteTranslated) code:
  bool IsLiteTranslated(GuestAddr pc);
  // For first-gear code at pc, restarts its invocation counter, so that it
  // reaches the gear-up threshold again only after as many executions.
  // Returns false and changes nothing for any other entry.
  bool RestartInvocationCount(GuestAddr pc);

  // Guest code outside an entry's own [pc, pc + guest_size) that its
  // translation also embeds, such as an inlined callee.
  struct CodeRange {
    GuestAddr start;
    GuestAddr end;
  };

  // Transitions the entry for the given guest address from Translating to Translated, making it
  // available to other threads. Invalidating any of `dependencies` later also
  // invalidates this translation; they replace those of an earlier one.
  void SetTranslatedAndUnlock(GuestAddr pc,
                              GuestCodeEntry* entry,
                              uint32_t guest_size,
                              GuestCodeEntry::Kind kind,
                              HostCodePiece code,
                              std::span<const CodeRange> dependencies = {});

  struct AdditionalRegion {
    GuestAddr pc;
    uint32_t guest_size;
    HostCodePiece code;
  };
  // Speculative cache loading has no foreground producer. Publication is
  // conditional on the exact validation epoch and never replaces a producer,
  // optimized code, wrapper or stop. Baseline coverage must remain valid for
  // threads still running the old code.
  bool NeedsCachedRegion(GuestAddr pc);
  // `dependencies` become those of every published region, as in
  // SetTranslatedRegionsAndUnlock (for example a function-level AOT unit).
  size_t PublishCachedRegions(uint64_t epoch,
                              std::span<const AdditionalRegion> regions,
                              std::span<const CodeRange> dependencies = {});
  // Publish a bundle under the same invalidation lock as its root. Secondary
  // entries are installed while untranslated, or upgraded from the baseline
  // Lite tier when publishing kLiteOptimized. Never replace stops, wrappers,
  // another producer, or an already optimized translation. Returns the
  // number published, including the root (zero if invalidated in flight).
  size_t SetTranslatedRegionsAndUnlock(GuestAddr pc,
                                       GuestCodeEntry* entry,
                                       uint32_t guest_size,
                                       GuestCodeEntry::Kind kind,
                                       HostCodePiece code,
                                       std::span<const AdditionalRegion> additional,
                                       std::span<const CodeRange> dependencies = {});

  // ATTENTION: interpreter doesn't handle code that is being wrapped!
  [[nodiscard]] GuestCodeEntry* AddAndLockForWrapping(GuestAddr pc);

  void SetWrappedAndUnlock(GuestAddr pc,
                           GuestCodeEntry* entry,
                           bool is_host_func,
                           HostCodePiece code);

  [[nodiscard]] bool IsHostFunctionWrapped(GuestAddr pc) const;

  // TODO(b/232598137): flawed, used only in profiler - replace or remove!
  [[nodiscard]] GuestCodeEntry* ProfilerLookupGuestCodeEntryByGuestPC(GuestAddr pc);

  [[nodiscard]] uint32_t GetInvocationCounter(GuestAddr pc) const;

  // Find guest entry pc by a host pc.
  // WARNING: SUPER SLOW! Use it with caution.
  GuestAddr SlowLookupGuestCodeEntryPCByHostPC(HostCode pc);

  // Invalidate region of entries.
  // Returns true iff it invalidated any already-translated (executable) or
  // being-wrapped entry — i.e. code a running thread might still be executing,
  // for which callers must flush the guest code cache. Freshly-written code
  // with no translation in range returns false, letting the caller skip the
  // very expensive FlushGuestCodeCache (which forces every guest thread to the
  // dispatcher) — critical for large IC IVAU flush loops over decrypted code.
  bool InvalidateGuestRange(GuestAddr start, GuestAddr end);

  // Schedules gear shift translation for all lite-translated regions that are within range from
  // target.
  void TriggerGearShift(GuestAddr target, size_t range);

  [[nodiscard]] const std::atomic<std::atomic<HostCodeAddr>*>* main_table_ptr() const {
    return address_map_.main_table();
  }

  [[nodiscard]] const std::atomic<HostCodeAddr>* GetHostCodePtr(GuestAddr pc) {
    return address_map_.GetPointer(pc);
  }

  void PreZygoteForkUnsafe() {
    // Zygote's fork doesn't allow unrecognized open file descriptors, so we close them.
    address_map_.CloseDefaultMemfdUnsafe();
  }

  [[nodiscard]] GuestCodeEntry* LookupGuestCodeEntryUnsafeForTesting(GuestAddr pc) {
    return LookupGuestCodeEntryUnsafe(pc);
  }

 private:
  [[nodiscard]] GuestCodeEntry* LookupGuestCodeEntryUnsafe(GuestAddr pc);
  [[nodiscard]] const GuestCodeEntry* LookupGuestCodeEntryUnsafe(GuestAddr pc) const;
  [[nodiscard]] std::atomic<HostCodeAddr>* GetHostCodePtrWritable(GuestAddr pc) {
    return address_map_.GetPointer(pc);
  }

  // Add call record for an address, reuse if already here.
  [[nodiscard]] GuestCodeEntry* AddUnsafe(GuestAddr pc,
                                          std::atomic<HostCodeAddr>* host_code_ptr,
                                          HostCodePiece host_code_piece,
                                          uint32_t guest_size,
                                          GuestCodeEntry::Kind kind,
                                          bool* added);

  void LockForTranslationUnsafe(GuestCodeEntry* entry);

  void InvalidateEntriesBeingTranslatedUnsafe();

  // Returns whether the entry was executable (translated or being wrapped).
  bool InvalidateEntryUnsafe(ForeverMap<GuestAddr, GuestCodeEntry>::iterator it);
  void ForgetDependenciesUnsafe(GuestAddr dependent);

  // ATTENTION: all GuestCodeEntry state transitions must be protected by mutex!
  std::atomic<uint64_t> invalidation_epoch_{0};
  mutable std::mutex mutex_;

  // Stores guest entries that are in Translating state. These will also be in guest_entries_.
  ForeverSet<GuestCodeEntry*> translating_;

  // Guest code entries for all guest PCs ever looked up.
  ForeverMap<GuestAddr, GuestCodeEntry> guest_entries_;
  CodeStats code_stats_;  // Protected by mutex_.

  // Maps guest code addresses to the host address of the translated code.
  TableOfTables<GuestAddr, HostCodeAddr> address_map_{kEntryNotTranslated};

  // The size of the largest entry.
  // Wrapped entries do not update it, so if we only have wrapped the size
  // should be 1 at least. This is practically only important for tests.
  size_t max_guest_size_{1};

  // Code dependencies of translated entries, indexed both ways:
  // (range start, dependent pc) -> range end, and (dependent pc, range start)
  // -> range end. Records go away when they trigger or the dependent entry
  // is translated again.
  ForeverMap<std::pair<GuestAddr, GuestAddr>, GuestAddr> dependencies_;
  ForeverMap<std::pair<GuestAddr, GuestAddr>, GuestAddr> dependents_;
  size_t max_dependency_size_{1};
};

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_TRANSLATION_CACHE_H_
