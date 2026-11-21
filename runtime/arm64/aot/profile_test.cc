// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "profile.h"

#include <fcntl.h>
#include <unistd.h>
#include <cstdlib>
#include <cstring>

#include "gtest/gtest.h"

namespace berberis::aot {
namespace {

std::span<const uint8_t> AsBytes(const std::string& text) {
  return {reinterpret_cast<const uint8_t*>(text.data()), text.size()};
}

TEST(AotProfileTest, FormatsAndParsesSortedOffsets) {
  Profile profile{{0x1000, 0x1004, 0x2000}, 2};
  const std::string text = FormatProfile(profile);
  ASSERT_EQ(text.size(), 32u + 3 * 8);
  Profile parsed;
  ASSERT_TRUE(ParseProfile(AsBytes(text), &parsed));
  EXPECT_EQ(parsed.offsets, profile.offsets);
  EXPECT_EQ(parsed.compiled, 2u);
  EXPECT_TRUE(ParseProfile(AsBytes(FormatProfile({})), &parsed));
  EXPECT_TRUE(parsed.offsets.empty());
}

TEST(AotProfileTest, RejectsMalformedProfiles) {
  Profile parsed;
  const std::string good = FormatProfile({{0x1000, 0x2000}, 1});
  EXPECT_FALSE(ParseProfile(AsBytes(good.substr(0, good.size() - 1)), &parsed));  // Truncated.
  EXPECT_FALSE(ParseProfile(AsBytes(good + std::string(8, '\0')), &parsed));      // Extra.
  std::string bad_magic = good;
  bad_magic[0] ^= 1;
  EXPECT_FALSE(ParseProfile(AsBytes(bad_magic), &parsed));
  EXPECT_FALSE(ParseProfile(AsBytes(FormatProfile({{0x2000, 0x1000}, 0})), &parsed));  // Unsorted.
  EXPECT_FALSE(ParseProfile(AsBytes(FormatProfile({{0x1000, 0x1000}, 0})), &parsed));  // Duplicate.
  EXPECT_FALSE(ParseProfile(AsBytes(FormatProfile({{0x1000}, 2})), &parsed));  // compiled > count.
}

TEST(AotProfileTest, ReadsProfileFilesAndCounts) {
  char path[] = "/data/local/tmp/aot-profile-XXXXXX";
  int fd = mkstemp(path);
  ASSERT_GE(fd, 0);
  const std::string text = FormatProfile({{0x10, 0x20, 0x30}, 3});
  ASSERT_TRUE(WriteAt(fd, text.data(), text.size(), 0));
  Profile profile;
  EXPECT_TRUE(ReadProfile(fd, &profile));
  EXPECT_EQ(profile.offsets.size(), 3u);
  uint64_t count = 0, compiled = 0;
  EXPECT_TRUE(ReadProfileCounts(fd, &count, &compiled));
  EXPECT_EQ(count, 3u);
  EXPECT_EQ(compiled, 3u);
  ASSERT_EQ(ftruncate(fd, text.size() - 8), 0);
  EXPECT_FALSE(ReadProfile(fd, &profile));
  EXPECT_FALSE(ReadProfileCounts(fd, &count, &compiled));
  close(fd);
  unlink(path);
}

TEST(AotProfileTest, MergeKeepsAlignedOffsetsInExecutableSegments) {
  // An APK slice at file offset 0x10000 with one executable segment at slice
  // offsets [0x1000, 0x3000).
  const AotSourceRange range{0x10000, 0x8000};
  const std::vector<ExecutableSegment> segments{{0x1000, 0x2000, 0x401000}};
  Profile profile;
  const std::vector<uint64_t> reported{
      0x11000,  // First word of the segment.
      0x11000,  // Duplicate.
      0x12ffc,  // Last word.
      0x13000,  // Just past the segment.
      0x11002,  // Misaligned.
      0x01000,  // Before the range: the segment's offset relative to the file.
      0x10ffc,  // Just before the segment.
  };
  EXPECT_EQ(MergeProfile(&profile, reported, segments, range), 2u);
  EXPECT_EQ(profile.offsets, (std::vector<uint64_t>{0x11000, 0x12ffc}));
  const std::vector<uint64_t> more{0x11004, 0x11000};
  EXPECT_EQ(MergeProfile(&profile, more, segments, range), 1u);
  EXPECT_EQ(profile.offsets, (std::vector<uint64_t>{0x11000, 0x11004, 0x12ffc}));
  EXPECT_EQ(MergeProfile(&profile, more, segments, range), 0u);
}

TEST(AotProfileTest, MergeStopsAtTheLimitAndKeepsExistingOffsets) {
  const AotSourceRange range{0, 0};
  const std::vector<ExecutableSegment> segments{{0, uint64_t(kMaxProfileOffsets + 16) * 4, 0}};
  Profile profile;
  for (uint64_t i = 0; i < kMaxProfileOffsets - 2; ++i) profile.offsets.push_back(i * 8 + 4);
  std::vector<uint64_t> reported;
  for (uint64_t i = 0; i < 8; ++i) reported.push_back(i * 8);  // All new.
  EXPECT_EQ(MergeProfile(&profile, reported, segments, range), 2u);
  EXPECT_EQ(profile.offsets.size(), kMaxProfileOffsets);
  EXPECT_EQ(profile.offsets[0], 0u);
  EXPECT_EQ(profile.offsets[1], 4u);
  EXPECT_EQ(profile.offsets[2], 8u);
  EXPECT_EQ(profile.offsets.back(), (kMaxProfileOffsets - 3) * 8 + 4);  // Kept.
  EXPECT_EQ(MergeProfile(&profile, reported, segments, range), 0u);
}

TEST(AotProfileTest, CompileIsDueWhenTheProfileDoublesOrGrowsAndRests) {
  Profile profile;
  profile.offsets.resize(kMinProfileOffsets - 1);
  EXPECT_FALSE(ProfileCompileDue(profile, kProfileQuietSeconds));  // Too small.
  profile.offsets.resize(kMinProfileOffsets);
  EXPECT_FALSE(ProfileCompileDue(profile, 0));
  EXPECT_TRUE(ProfileCompileDue(profile, kProfileQuietSeconds));
  profile.offsets.resize(2 * kMinProfileOffsets);
  EXPECT_TRUE(ProfileCompileDue(profile, 0));  // Doubled from nothing.
  profile.compiled = 5000;
  profile.offsets.resize(5000);
  EXPECT_FALSE(ProfileCompileDue(profile, kProfileQuietSeconds));  // Nothing new.
  profile.offsets.resize(9999);
  EXPECT_FALSE(ProfileCompileDue(profile, kProfileQuietSeconds - 1));
  EXPECT_TRUE(ProfileCompileDue(profile, kProfileQuietSeconds));
  profile.offsets.resize(10000);
  EXPECT_TRUE(ProfileCompileDue(profile, 0));
}

TEST(AotProfileTest, KeyNamesTheFileAndRange) {
  char path[] = "/data/local/tmp/aot-profile-key-XXXXXX";
  int fd = mkstemp(path);
  ASSERT_GE(fd, 0);
  ASSERT_TRUE(WriteAt(fd, "elf", 3, 0));
  const std::string key = ProfileKey(fd, {});
  EXPECT_EQ(key.size(), 64u);
  EXPECT_EQ(ProfileKey(fd, {}), key);
  EXPECT_NE(ProfileKey(fd, {4096, 8192}), key);
  int again = open(path, O_RDONLY | O_CLOEXEC);
  ASSERT_GE(again, 0);
  EXPECT_EQ(ProfileKey(again, {}), key);  // The same file through another descriptor.
  ASSERT_TRUE(WriteAt(fd, "x", 1, 3));    // A changed file is another profile.
  EXPECT_NE(ProfileKey(fd, {}), key);
  close(again);
  close(fd);
  unlink(path);
}

TEST(AotProfileTest, TestOverridesComeOnlyFromTheEnvironment) {
  for (const char* name : {"BERBERIS_AOT_PROFILE_MIN_OFFSETS", "BERBERIS_AOT_PROFILE_BATCH"})
    unsetenv(name);
  EXPECT_EQ(ProfileMinOffsets(), kMinProfileOffsets);
  EXPECT_EQ(ProfileBatchOffsets(), kProfileBatchOffsets);
  setenv("BERBERIS_AOT_PROFILE_MIN_OFFSETS", "16", 1);
  setenv("BERBERIS_AOT_PROFILE_BATCH", "1", 1);
  EXPECT_EQ(ProfileMinOffsets(), 16u);
  EXPECT_EQ(ProfileBatchOffsets(), 1u);
  setenv("BERBERIS_AOT_PROFILE_MIN_OFFSETS", "0", 1);  // Out of range.
  setenv("BERBERIS_AOT_PROFILE_BATCH", "100000", 1);
  EXPECT_EQ(ProfileMinOffsets(), kMinProfileOffsets);
  EXPECT_EQ(ProfileBatchOffsets(), kProfileBatchOffsets);
  for (const char* name : {"BERBERIS_AOT_PROFILE_MIN_OFFSETS", "BERBERIS_AOT_PROFILE_BATCH"})
    unsetenv(name);
  Profile profile;
  profile.offsets.resize(16);
  EXPECT_FALSE(ProfileCompileDue(profile, 0));
  EXPECT_TRUE(ProfileCompileDue(profile, kProfileQuietSeconds, 16));
}

TEST(AotProfileTest, MinimumBytesHaveATestOverride) {
  unsetenv("BERBERIS_AOT_PROFILE_MIN_BYTES");
  EXPECT_EQ(ProfileMinBytes(), kAotCompleteFunctionBytes);
  setenv("BERBERIS_AOT_PROFILE_MIN_BYTES", "4096", 1);
  EXPECT_EQ(ProfileMinBytes(), 4096u);
  setenv("BERBERIS_AOT_PROFILE_MIN_BYTES", "12x", 1);
  EXPECT_EQ(ProfileMinBytes(), kAotCompleteFunctionBytes);
  unsetenv("BERBERIS_AOT_PROFILE_MIN_BYTES");
}

}  // namespace
}  // namespace berberis::aot
