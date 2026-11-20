// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/recovery_map.h"
#include <cstring>

namespace berberis::opt {
namespace {
bool ValidLocation(const ValueLocation& loc, Type type, RecoveryLayout layout) noexcept {
  if (loc.type != type || (type != Type::kI64 && type != Type::kV128)) return false;
  const unsigned bytes = type == Type::kV128 ? 16 : 8;
  switch (loc.kind) {
    case LocationKind::kHome:
      return loc.index < kStateSlots && SlotType(loc.index) == type;
    case LocationKind::kGpr:
      return type == Type::kI64 && loc.index < layout.gprs;
    case LocationKind::kVector:
      return loc.index < layout.vectors;  // Integer values may occupy a vector's low half.
    case LocationKind::kSpill:
      return loc.index <= layout.spill_bytes && bytes <= layout.spill_bytes - loc.index;
    case LocationKind::kConstant:
      return type == Type::kV128 || loc.constant.high == 0;
  }
  return false;
}
}  // namespace
bool ValidateRecovery(const RecoveryRecord& r, RecoveryLayout layout) noexcept {
  if (r.format_version != RecoveryRecord::kFormatVersion || !r.code_version ||
      r.host_begin >= r.host_end || r.host_begin % 4 || r.host_end % 4 || r.guest_pc % 4)
    return false;
  for (unsigned slot = 0; slot < kStateSlots; ++slot)
    if (!ValidLocation(r.slots[slot], SlotType(slot), layout)) return false;
  return true;
}
std::optional<RecoveryRecord> LowerRecovery(
    const Region& r,
    uint32_t snapshot,
    std::span<const std::optional<ValueLocation>> allocation,
    uint64_t code_version,
    uint32_t begin,
    uint32_t end,
    RecoveryLayout layout,
    bool verified) {
  if ((!verified && Verify(r)) || snapshot >= r.snapshots.size()) return std::nullopt;
  RecoveryRecord result;
  result.code_version = code_version;
  result.host_begin = begin;
  result.host_end = end;
  result.guest_pc = r.snapshots[snapshot].pc;
  for (unsigned s = 0; s < kStateSlots; ++s) {
    auto value = r.snapshots[snapshot].values[s];
    if (value >= allocation.size() || !allocation[value]) return std::nullopt;
    result.slots[s] = *allocation[value];
  }
  if (!ValidateRecovery(result, layout)) return std::nullopt;
  return result;
}
RecoveryStatus Restore(const RecoveryRecord& r,
                       const RecoveryContext& c,
                       GuestState& destination) noexcept {
  if (r.format_version != RecoveryRecord::kFormatVersion || !r.code_version ||
      r.code_version != c.code_version)
    return RecoveryStatus::kWrongVersion;
  if (c.host_offset < r.host_begin || c.host_offset >= r.host_end) return RecoveryStatus::kWrongPC;
  if (c.gprs.size() > UINT32_MAX || c.vectors.size() > UINT32_MAX || c.spills.size() > UINT32_MAX ||
      !ValidateRecovery(r,
                        {static_cast<uint32_t>(c.gprs.size()),
                         static_cast<uint32_t>(c.vectors.size()),
                         static_cast<uint32_t>(c.spills.size())}))
    return RecoveryStatus::kInvalidLocation;
  GuestState next;
  next.pc = r.guest_pc;
  for (unsigned s = 0; s < kStateSlots; ++s) {
    const auto& loc = r.slots[s];
    Bits value{};
    switch (loc.kind) {
      case LocationKind::kHome:
        value = c.homes.slots[loc.index];
        break;
      case LocationKind::kGpr:
        value.low = c.gprs[loc.index];
        break;
      case LocationKind::kVector:
        value = c.vectors[loc.index];
        break;
      case LocationKind::kSpill:
        // Copy bytes explicitly in guest little-endian order, independent of host endianness.
        for (unsigned i = 0; i < (loc.type == Type::kV128 ? 16u : 8u); ++i) {
          auto byte = static_cast<uint64_t>(std::to_integer<uint8_t>(c.spills[loc.index + i]));
          if (i < 8)
            value.low |= byte << (i * 8);
          else
            value.high |= byte << ((i - 8) * 8);
        }
        break;
      case LocationKind::kConstant:
        value = loc.constant;
        break;
    }
    if (loc.type == Type::kI64) value.high = 0;
    next.slots[s] = value;
  }
  destination = next;
  return RecoveryStatus::kOk;
}
bool ValidateRecoveryTable(std::span<const RecoveryRecord> records,
                           uint64_t version,
                           uint32_t bytes,
                           RecoveryLayout layout) noexcept {
  if (!version || bytes % 4) return false;
  uint32_t end = 0;
  for (const auto& r : records) {
    if (!ValidateRecovery(r, layout) || r.code_version != version || r.host_begin < end ||
        r.host_end > bytes)
      return false;
    end = r.host_end;
  }
  return true;
}
const RecoveryRecord* FindRecovery(std::span<const RecoveryRecord> records,
                                   uint32_t offset) noexcept {
  // Input must have passed ValidateRecoveryTable before publication.
  size_t lo = 0, hi = records.size();
  while (lo < hi) {
    const size_t mid = lo + (hi - lo) / 2;
    if (records[mid].host_end <= offset)
      lo = mid + 1;
    else
      hi = mid;
  }
  return lo < records.size() && records[lo].host_begin <= offset ? &records[lo] : nullptr;
}
}  // namespace berberis::opt
