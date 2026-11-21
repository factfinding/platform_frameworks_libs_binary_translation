// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "profile.h"

#include <sys/stat.h>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iterator>

#include "berberis/base/config_globals.h"
#include "berberis/runtime_primitives/source_identity.h"

namespace berberis::aot {
namespace {
constexpr uint64_t kProfileMagic = 0x3130464f52505242;  // BRPROF01, little endian.
struct ProfileHeader {
  uint64_t magic, count, compiled, reserved;
};
static_assert(sizeof(ProfileHeader) == 32);
bool ReadHeader(int fd, ProfileHeader* header, uint64_t* size) {
  struct stat st{};
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < off_t(sizeof(*header)) ||
      !ReadAt(fd, header, sizeof(*header), 0))
    return false;
  *size = st.st_size;
  return header->magic == kProfileMagic && !header->reserved &&
         header->count <= kMaxProfileOffsets && header->compiled <= header->count &&
         *size == sizeof(*header) + header->count * sizeof(uint64_t);
}
}  // namespace

bool AotProfileUnitsEnabled() {
  ConfigStr config("BERBERIS_AOT_PROFILE_UNITS", "berberis.aot_profile_units");
  return config.get() && !strcmp(config.get(), "1");
}

namespace {
uint64_t EnvNumber(const char* name, uint64_t fallback, uint64_t min, uint64_t max) {
  const char* value = getenv(name);
  if (!value || !*value) return fallback;
  char* end = nullptr;
  const unsigned long long number = strtoull(value, &end, 0);
  return *end || number < min || number > max ? fallback : number;
}
}  // namespace

uint64_t ProfileMinBytes() {
  return EnvNumber("BERBERIS_AOT_PROFILE_MIN_BYTES", kAotCompleteFunctionBytes, 0, UINT64_MAX);
}

size_t ProfileMinOffsets() {
  return EnvNumber("BERBERIS_AOT_PROFILE_MIN_OFFSETS", kMinProfileOffsets, 1, kMaxProfileOffsets);
}

size_t ProfileBatchOffsets() {
  return EnvNumber("BERBERIS_AOT_PROFILE_BATCH", kProfileBatchOffsets, 1, kMaxProfileBatch);
}

uint64_t ExecutableBytes(std::span<const ExecutableSegment> segments) {
  uint64_t bytes = 0;
  for (const auto& s : segments) bytes += s.size;
  return bytes;
}

std::string ProfileKey(int fd, AotSourceRange range) {
  struct stat st{};
  if (fstat(fd, &st) || !S_ISREG(st.st_mode)) return {};
  const uint64_t values[]{kProfileMagic,
                          PersistentDevice(fd, st),
                          uint64_t(st.st_ino),
                          uint64_t(st.st_size),
                          uint64_t(st.st_mtim.tv_sec),
                          uint64_t(st.st_mtim.tv_nsec),
                          uint64_t(st.st_ctim.tv_sec),
                          uint64_t(st.st_ctim.tv_nsec),
                          range.offset,
                          range.size};
  const auto* bytes = reinterpret_cast<const uint8_t*>(values);
  return Hex(Digest(std::span(bytes, sizeof(values))));
}

std::string FormatProfile(const Profile& profile) {
  const ProfileHeader header{kProfileMagic, profile.offsets.size(), profile.compiled, 0};
  std::string text(reinterpret_cast<const char*>(&header), sizeof(header));
  text.append(reinterpret_cast<const char*>(profile.offsets.data()),
              profile.offsets.size() * sizeof(uint64_t));
  return text;
}

bool ParseProfile(std::span<const uint8_t> bytes, Profile* profile) {
  ProfileHeader header;
  if (bytes.size() < sizeof(header)) return false;
  memcpy(&header, bytes.data(), sizeof(header));
  if (header.magic != kProfileMagic || header.reserved || header.count > kMaxProfileOffsets ||
      header.compiled > header.count ||
      bytes.size() != sizeof(header) + header.count * sizeof(uint64_t))
    return false;
  std::vector<uint64_t> offsets(header.count);
  memcpy(offsets.data(), bytes.data() + sizeof(header), header.count * sizeof(uint64_t));
  for (size_t i = 1; i < offsets.size(); ++i)
    if (offsets[i - 1] >= offsets[i]) return false;
  profile->offsets = std::move(offsets);
  profile->compiled = header.compiled;
  return true;
}

bool ReadProfile(int fd, Profile* profile) {
  ProfileHeader header;
  uint64_t size;
  if (!ReadHeader(fd, &header, &size)) return false;
  Bytes bytes(size);
  return ReadAt(fd, bytes.data(), bytes.size(), 0) && ParseProfile(bytes, profile);
}

bool ReadProfileCounts(int fd, uint64_t* count, uint64_t* compiled) {
  ProfileHeader header;
  uint64_t size;
  if (!ReadHeader(fd, &header, &size)) return false;
  *count = header.count;
  *compiled = header.compiled;
  return true;
}

size_t MergeProfile(Profile* profile,
                    std::span<const uint64_t> reported,
                    std::span<const ExecutableSegment> segments,
                    AotSourceRange range) {
  std::vector<uint64_t> valid;
  for (uint64_t offset : reported)
    if (!(offset & 3) && ElfAddress(segments, offset, range)) valid.push_back(offset);
  std::sort(valid.begin(), valid.end());
  valid.erase(std::unique(valid.begin(), valid.end()), valid.end());
  std::vector<uint64_t> fresh;
  std::set_difference(valid.begin(),
                      valid.end(),
                      profile->offsets.begin(),
                      profile->offsets.end(),
                      std::back_inserter(fresh));
  // A full profile keeps what it has.
  const size_t room = kMaxProfileOffsets - std::min(kMaxProfileOffsets, profile->offsets.size());
  if (fresh.size() > room) fresh.resize(room);
  if (fresh.empty()) return 0;
  std::vector<uint64_t> merged;
  merged.reserve(profile->offsets.size() + fresh.size());
  std::merge(profile->offsets.begin(),
             profile->offsets.end(),
             fresh.begin(),
             fresh.end(),
             std::back_inserter(merged));
  profile->offsets = std::move(merged);
  return fresh.size();
}

bool ProfileCompileDue(const Profile& profile, uint64_t quiet_seconds, size_t min_offsets) {
  const uint64_t count = profile.offsets.size();
  if (count < min_offsets || count <= profile.compiled) return false;
  return count >= 2 * std::max<uint64_t>(profile.compiled, min_offsets) ||
         quiet_seconds >= kProfileQuietSeconds;
}

}  // namespace berberis::aot
