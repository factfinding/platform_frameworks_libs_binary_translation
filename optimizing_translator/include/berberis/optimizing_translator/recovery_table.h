// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_RECOVERY_TABLE_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_RECOVERY_TABLE_H_
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "berberis/optimizing_translator/recovery_map.h"

namespace berberis::opt {
// Data-driven recovery (berberis.data_recovery): the recovery records of one
// code object stored as data inside it, read by the host signal handler, in
// place of a cold stub per memory access that writes the guest state back.
//
// A recovery map target with bit 0 set is the code object's shared recovery
// tail. The kRecoveryLinkBytes before the tail locate the table, all offsets
// relative to the start of the code object:
//   u32 table offset, u32 table bytes, u32 tail offset.
//
// Table (little endian):
//   u32 kRecoveryTableMagic, u32 records, u32 checkpoints, u32 spill bytes
//   per checkpoint: u32 host offset, u32 stream offset (from the stream start)
//   record stream, sorted by strictly increasing host offset:
//     varint host offset: absolute at a checkpoint, else the increase
//     zigzag varint guest offset (guest PC minus the code's guest base):
//       absolute at a checkpoint, else the change
//     varint count of changed slots, then per slot: u8 slot, location
//   location: u8 (kind << 5 | payload), then
//     0 own home; 1 home of another slot (u8 slot); 2 GPR (payload);
//     3 vector register (payload); 4 spill (varint byte offset);
//     5 constant (8 bytes, 16 for a vector slot); 6 lazy NZCV (see the
//     encoder); 7 low 32 or 64 bits of a vector register (payload), the
//     rest zero (u8 bits; berberis.lazy_fp_upper, VectorLocationValue).
// Every kRecoveryCheckpoint-th record is a checkpoint: its slots start at
// their own homes. Other records start from the previous record's locations.
inline constexpr uint32_t kRecoveryTableMagic = 0x31545242;  // "BRT1"
inline constexpr unsigned kRecoveryCheckpoint = 16;
inline constexpr uint32_t kRecoveryLinkBytes = 12;

struct RecoveryTableEntry {
  uint32_t host_offset = 0;
  int64_t guest_offset = 0;  // Instruction to retry, from the code's guest base.
  std::array<ValueLocation, kStateSlots> slots{};
};

// Appends the table to `out`. Entries must have strictly increasing host
// offsets, guest offsets that are multiples of 4, and locations valid for
// `layout` (ValidateRecovery). Returns false, leaving `out` unchanged, if not.
bool EncodeRecoveryTable(std::span<const RecoveryTableEntry> entries,
                         RecoveryLayout layout,
                         std::vector<uint8_t>* out);

// Async-signal-safe and allocation-free: the record at exactly `host_offset`.
// Every read is bounds-checked and every decoded location validated, so
// corrupt bytes fail instead of producing a wrong state.
bool DecodeRecoveryTable(std::span<const uint8_t> table,
                         uint32_t host_offset,
                         RecoveryTableEntry* out) noexcept;

// Cheap structural check of an untrusted code object (AOT artifact, persistent
// cache) for a tagged recovery target: the link before the tail and the table
// header lie inside `code` and agree with `tail_offset`.
bool ValidateRecoveryTail(std::span<const uint8_t> code, uint32_t tail_offset) noexcept;

// For the signal handler: the record for the fault at `fault` in the code
// object whose recovery tail is `tail` (untagged). Async-signal-safe.
bool LookupRecoveryAtTail(uintptr_t tail, uintptr_t fault, RecoveryTableEntry* out) noexcept;
}  // namespace berberis::opt
#endif
