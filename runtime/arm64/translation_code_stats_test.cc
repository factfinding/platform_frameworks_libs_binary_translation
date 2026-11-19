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
