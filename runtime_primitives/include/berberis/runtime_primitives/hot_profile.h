// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_RUNTIME_PRIMITIVES_HOT_PROFILE_H_
#define BERBERIS_RUNTIME_PRIMITIVES_HOT_PROFILE_H_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "berberis/guest_state/guest_addr.h"

namespace berberis {

// Collection only: no profile record can authorize execution or change tiering.
// Offset is a backing-file offset, not an absolute PC or an ELF virtual address.
struct HotProfileRecord {
  std::string path;
  uint64_t file_offset;
  std::vector<uint8_t> bytes;
  // Ephemeral map metadata, never written to the observation journal.
  GuestAddr mapping_start = 0, mapping_end = 0;
  uint64_t mapping_device = 0, mapping_inode = 0;
};

// Event-maintained source hints are always revalidated against a fresh kernel
// VMA query. Older kernels retain the conservative text-scan implementation.
void NotifyCodeSourceMappingChange(GuestAddr start, size_t size);
void RegisterCodeSourceMapping(GuestAddr start, size_t size);
void PrepareCodeSourcesForFork();
void FinishCodeSourcesFork(bool child);
struct CodeSourceStats {
  uint64_t queries, scans, registrations, hits;
};
CodeSourceStats GetCodeSourceStats();
bool CaptureCodeSourceRecord(GuestAddr pc, size_t size, HotProfileRecord* record);
// The same for up to `max_size` bytes instead of the 1 KiB of hot-profile
// records: an AOT function-level unit verifies its whole source. Kernels
// without PROCMAP_QUERY keep the 1 KiB limit (the text scan builds records).
bool CaptureCodeSourceRecord(GuestAddr pc, size_t size, HotProfileRecord* record, size_t max_size);

bool CaptureHotProfileRecord(GuestAddr pc, size_t size, HotProfileRecord* record);
struct HotProfileCapture {
  GuestAddr pc;
  size_t size;
  // Empty on failure. Each call uses a fresh maps scan, never a retained VMA hint.
  HotProfileRecord record;
};
void CaptureHotProfileRecords(std::span<HotProfileCapture> captures);
bool AppendHotProfileRecord(const char* directory, const HotProfileRecord& record);
void RecordHotRegionForProfiling(GuestAddr pc, size_t size);

}  // namespace berberis
#endif
