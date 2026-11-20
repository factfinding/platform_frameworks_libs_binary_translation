// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// TranslationCache::code_stats(): host code that no entry reaches any more
// but the code pool keeps, i.e. translations superseded by a gear-up and
// invalidated translations.
#include "gtest/gtest.h"

#include "berberis/base/config_globals.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {

TEST(TranslationCodeStatsTest, CountsSupersededAndInvalidatedHostCode) {
  InitHostEntries();
  TranslationCache tc;
  constexpr GuestAddr kPc = 0x1000, kOther = 0x2000;
  auto install = [&](GuestAddr pc, GuestCodeEntry::Kind kind, uint32_t host_size) {
    GuestCodeEntry* entry = tc.AddAndLockForTranslation(pc, 0);
    ASSERT_TRUE(entry);
    tc.SetTranslatedAndUnlock(pc, entry, 16, kind, {kEntryNoExec, host_size});
  };
  install(kPc, GuestCodeEntry::Kind::kLiteTranslated, 100);
  install(kOther, GuestCodeEntry::Kind::kLiteOptimized, 40);
  EXPECT_EQ(tc.code_stats().superseded_bytes, 0u);
  EXPECT_EQ(tc.code_stats().invalidated_bytes, 0u);

  // Gear-up: the first-gear code (100 bytes) stays in the pool.
  GuestCodeEntry* entry = tc.LockForGearUpTranslation(kPc);
  ASSERT_TRUE(entry);
  tc.SetTranslatedAndUnlock(
      kPc, entry, 16, GuestCodeEntry::Kind::kLiteOptimized, {kEntryNoExec, 300});
  EXPECT_EQ(tc.code_stats().superseded_bytes, 100u);
  // An optimized entry is final and is not superseded again.
  EXPECT_FALSE(tc.LockForGearUpTranslation(kPc));
  EXPECT_EQ(tc.code_stats().superseded_bytes, 100u);

  // Invalidation counts the current translation of each removed entry.
  EXPECT_TRUE(tc.InvalidateGuestRange(kPc, kPc + 4));
  EXPECT_EQ(tc.code_stats().invalidated_bytes, 300u);
  EXPECT_TRUE(tc.InvalidateGuestRange(kOther, kOther + 4));
  EXPECT_EQ(tc.code_stats().invalidated_bytes, 340u);
  // Nothing left in the range: no change.
  EXPECT_FALSE(tc.InvalidateGuestRange(kPc, kOther + 16));
  EXPECT_EQ(tc.code_stats().invalidated_bytes, 340u);
  EXPECT_EQ(tc.code_stats().superseded_bytes, 100u);
}

// Background gear-up compiles without locking the first-gear entry and
// publishes with PublishCachedRegions, only over first-gear code and only if
// nothing was invalidated since its snapshot.
TEST(TranslationCodeStatsTest, BackgroundGearUpReplacesOnlyCurrentFirstGearCode) {
  InitHostEntries();
  TranslationCache tc;
  constexpr GuestAddr kPc = 0x1000, kOther = 0x2000;
  GuestCodeEntry* entry = tc.AddAndLockForTranslation(kPc, 0);
  ASSERT_TRUE(entry);
  tc.SetTranslatedAndUnlock(
      kPc, entry, 16, GuestCodeEntry::Kind::kLiteTranslated, {kEntryNoExec, 100});
  EXPECT_TRUE(tc.IsLiteTranslated(kPc));
  EXPECT_FALSE(tc.IsLiteTranslated(kOther));
  entry->invocation_counter = 1234;
  EXPECT_TRUE(tc.RestartInvocationCount(kPc));
  EXPECT_EQ(entry->invocation_counter, 0u);
  EXPECT_FALSE(tc.RestartInvocationCount(kOther));

  // Any invalidation after the snapshot discards the result.
  const uint64_t stale = tc.invalidation_epoch();
  EXPECT_FALSE(tc.InvalidateGuestRange(0x8000, 0x8004));
  std::vector<TranslationCache::AdditionalRegion> optimized{{kPc, 8, {kEntryNoExec, 300}}};
  EXPECT_EQ(tc.PublishCachedRegions(stale, optimized), 0u);
  EXPECT_TRUE(tc.IsLiteTranslated(kPc));

  // Replaces the first-gear code, which keeps its 16-byte coverage for threads
  // still running it.
  EXPECT_EQ(tc.PublishCachedRegions(tc.invalidation_epoch(), optimized), 1u);
  EXPECT_FALSE(tc.IsLiteTranslated(kPc));
  EXPECT_FALSE(tc.RestartInvocationCount(kPc));
  EXPECT_EQ(entry->kind, GuestCodeEntry::Kind::kLiteOptimized);
  EXPECT_EQ(entry->guest_size, 16u);
  EXPECT_EQ(entry->host_size, 300u);
  EXPECT_EQ(tc.code_stats().superseded_bytes, 100u);
  // Optimized code is never replaced again.
  optimized[0].code.size = 500;
  EXPECT_EQ(tc.PublishCachedRegions(tc.invalidation_epoch(), optimized), 0u);
  EXPECT_EQ(entry->host_size, 300u);
}

// An entry of a function-level AOT unit depends on its whole unit: code
// entered there can loop back before the entry.
TEST(TranslationCodeStatsTest, PublishedRegionDependsOnItsWholeUnit) {
  InitHostEntries();
  TranslationCache tc;
  constexpr GuestAddr kUnit = 0x4000, kEntry = 0x4010;
  std::vector<TranslationCache::AdditionalRegion> region{{kEntry, 16, {kEntryNoExec, 64}}};
  std::vector<TranslationCache::CodeRange> unit{{kUnit, kUnit + 32}};
  EXPECT_EQ(tc.PublishCachedRegions(tc.invalidation_epoch(), region, unit), 1u);
  EXPECT_EQ(tc.GetHostCodePtr(kEntry)->load(), kEntryNoExec);
  EXPECT_TRUE(tc.InvalidateGuestRange(kUnit, kUnit + 4));
  EXPECT_EQ(tc.GetHostCodePtr(kEntry)->load(), kEntryNotTranslated);
}

// berberis.profiling selects apps by a comma-separated package list.
TEST(TranslationCodeStatsTest, ProfilingConfigSelectsListedPackages) {
  EXPECT_TRUE(ProfilingConfigSelects("com.a.b", "com.a.b"));
  EXPECT_TRUE(ProfilingConfigSelects("com.a.b,tv.c.d", "tv.c.d"));
  EXPECT_TRUE(ProfilingConfigSelects("com.a.b,tv.c.d", "com.a.b"));
  EXPECT_FALSE(ProfilingConfigSelects("com.a.b,tv.c.d", "com.a"));
  EXPECT_FALSE(ProfilingConfigSelects("com.a.bc", "com.a.b"));
  EXPECT_FALSE(ProfilingConfigSelects("com.a.b,", "com.a"));
  EXPECT_FALSE(ProfilingConfigSelects(nullptr, "com.a.b"));
  EXPECT_FALSE(ProfilingConfigSelects("com.a.b", nullptr));
}

}  // namespace
}  // namespace berberis
