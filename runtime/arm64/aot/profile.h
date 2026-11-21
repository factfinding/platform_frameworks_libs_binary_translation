// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_PROFILE_H_
#define BERBERIS_RUNTIME_ARM64_AOT_PROFILE_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "format.h"

namespace berberis::aot {

// Second-tier P1.3, berberis.aot_profile_units (default off; it needs
// berberis.aot_function_units). A source range with more executable bytes
// than ProfileMinBytes() is compiled only for the functions its consumers
// executed. A consumer reports the file offset of every JIT translation start
// there (Operation::kProfile); the system broker merges the reports into one
// profile per source range and compiles the functions that contain them.

inline constexpr size_t kMaxProfileOffsets = 1 << 20;  // Per source range.
inline constexpr size_t kMaxProfileBatch = 8192;       // Per kProfile request.
// A first compile needs this many offsets. Later ones need a doubled profile,
// or growth followed by kProfileQuietSeconds without growth.
inline constexpr size_t kMinProfileOffsets = 1024;
inline constexpr uint64_t kProfileQuietSeconds = 600;
// A consumer sends a batch at this many offsets, or with its first miss 30
// seconds after the previous batch.
inline constexpr size_t kProfileBatchOffsets = 4096;

// berberis.aot_profile_units (BERBERIS_AOT_PROFILE_UNITS) is "1".
bool AotProfileUnitsEnabled();
// kAotCompleteFunctionBytes, kMinProfileOffsets and kProfileBatchOffsets.
// For private test brokers and their consumers, the environment (only)
// overrides them: BERBERIS_AOT_PROFILE_MIN_BYTES, _MIN_OFFSETS and _BATCH.
uint64_t ProfileMinBytes();
size_t ProfileMinOffsets();
size_t ProfileBatchOffsets();
uint64_t ExecutableBytes(std::span<const ExecutableSegment> segments);

// Names a profile by the identity of the source file and the range only, not
// by the compile configuration or the runtime build, so profiles survive a
// new runtime library.
std::string ProfileKey(int fd, AotSourceRange range);

struct Profile {
  std::vector<uint64_t> offsets;  // Sorted, unique absolute file offsets.
  uint64_t compiled = 0;          // offsets.size() when the last compile started.
};
// <key>.profile: a header {magic, count, compiled, 0}, then `count` offsets.
std::string FormatProfile(const Profile& profile);
bool ParseProfile(std::span<const uint8_t> bytes, Profile* profile);
bool ReadProfile(int fd, Profile* profile);
// Only the header's counts.
bool ReadProfileCounts(int fd, uint64_t* count, uint64_t* compiled);
// Adds the reported offsets that are 4-aligned and lie in `segments` of
// `range`, up to kMaxProfileOffsets in all. Returns how many were new.
size_t MergeProfile(Profile* profile,
                    std::span<const uint64_t> reported,
                    std::span<const ExecutableSegment> segments,
                    AotSourceRange range);
// Whether a compiled profile should be compiled again, `quiet_seconds` after
// it last grew (see kMinProfileOffsets).
bool ProfileCompileDue(const Profile& profile,
                       uint64_t quiet_seconds,
                       size_t min_offsets = kMinProfileOffsets);

// Consumer side: sends 1 to kMaxProfileBatch offsets in `range` of the
// installed `source` to the system broker. Never waits for a reply.
bool SendSystemProfile(int source, AotSourceRange range, std::span<const uint64_t> offsets);

}  // namespace berberis::aot

#endif  // BERBERIS_RUNTIME_ARM64_AOT_PROFILE_H_
