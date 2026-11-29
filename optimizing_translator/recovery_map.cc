// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/recovery_map.h"
#include <cstring>

namespace berberis::opt {
namespace {
// A kFlags location's `constant`: low holds the value of its one constant
// operand, if any; high holds, from bit 0, the operation (2 bits), wide,
// result_form, tagged, three zero bits, then the 16-bit fields of a, b and
// tag: a kind code (3 bits: home, GPR, vector, spill, constant, or 7 for
// none) above an index (13 bits).
constexpr unsigned kFlagsIndexBits = 13;
constexpr uint64_t kConstantCode = 4, kNoOperand = 7;

bool PackOperand(const ValueLocation& loc,
                 uint64_t* field,
                 uint64_t* constant,
                 bool* constant_used) {
  switch (loc.kind) {
    case LocationKind::kHome:
    case LocationKind::kGpr:
    case LocationKind::kVector:
    case LocationKind::kSpill:
      if (loc.index >= 1u << kFlagsIndexBits) return false;
      *field = uint64_t(static_cast<unsigned>(loc.kind)) << kFlagsIndexBits | loc.index;
      return true;
    case LocationKind::kConstant:
      if (*constant_used || loc.constant.high) return false;
      *constant_used = true;
      *constant = loc.constant.low;
      *field = kConstantCode << kFlagsIndexBits;
      return true;
    case LocationKind::kFlags:
      return false;
  }
  return false;
}

// Decodes one 16-bit field; false for an unknown code or a constant's index.
bool UnpackOperand(uint64_t field, uint64_t constant, ValueLocation* loc) noexcept {
  const uint64_t code = field >> kFlagsIndexBits;
  const uint32_t index = field & ((1u << kFlagsIndexBits) - 1);
  if (code > kConstantCode || (code == kConstantCode && index)) return false;
  *loc = {static_cast<LocationKind>(code),
          Type::kI64,
          index,
          {code == kConstantCode ? constant : 0, 0}};
  return true;
}

bool ValidLocation(const ValueLocation& loc, Type type, RecoveryLayout layout) noexcept {
  if (loc.type != type || (type != Type::kI64 && type != Type::kV128)) return false;
  const unsigned bytes = type == Type::kV128 ? 16 : 8;
  switch (loc.kind) {
    case LocationKind::kHome:
      return loc.index < kStateSlots && SlotType(loc.index) == type;
    case LocationKind::kGpr:
      return type == Type::kI64 && loc.index < layout.gprs;
    case LocationKind::kVector:
      // Integer values may occupy a vector's low half. A V128 value may hold
      // only its low 32 or 64 bits (VectorLocationValue).
      return loc.index < layout.vectors && !loc.constant.high &&
             (!loc.constant.low ||
              (type == Type::kV128 && (loc.constant.low == 32 || loc.constant.low == 64)));
    case LocationKind::kSpill:
      return loc.index <= layout.spill_bytes && bytes <= layout.spill_bytes - loc.index;
    case LocationKind::kConstant:
      return type == Type::kV128 || loc.constant.high == 0;
    case LocationKind::kFlags: {
      FlagsOperands flags;
      if (type != Type::kI64 || !DecodeFlagsLocation(loc, &flags)) return false;
      return ValidLocation(flags.a, Type::kI64, layout) &&
             (flags.recipe.op == FlagsOp::kLogical || ValidLocation(flags.b, Type::kI64, layout)) &&
             (!flags.tagged || ValidLocation(flags.tag, Type::kI64, layout));
    }
  }
  return false;
}
}  // namespace

uint8_t EvaluateFlags(FlagsRecipe recipe, uint64_t a, uint64_t b) noexcept {
  const unsigned bits = recipe.wide ? 64 : 32;
  const uint64_t mask = recipe.wide ? UINT64_MAX : UINT32_MAX;
  auto sign = [&](uint64_t v) { return unsigned(v >> (bits - 1)) & 1; };
  a &= mask;
  b &= mask;
  uint64_t result = a;
  unsigned carry = 0, overflow = 0;
  if (recipe.op == FlagsOp::kSub) {
    const uint64_t lhs = recipe.result_form ? (a + b) & mask : a;
    result = (lhs - b) & mask;
    carry = lhs >= b;
    overflow = sign((lhs ^ b) & (lhs ^ result));
  } else if (recipe.op == FlagsOp::kAdd) {
    const uint64_t lhs = recipe.result_form ? (a - b) & mask : a;
    result = (lhs + b) & mask;
    carry = result < lhs;
    overflow = sign(~(lhs ^ b) & (lhs ^ result));
  }
  return uint8_t(sign(result) << 3 | unsigned(result == 0) << 2 | carry << 1 | overflow);
}

std::optional<ValueLocation> FlagsLocation(const FlagsOperands& flags) {
  uint64_t constant = 0, a = 0, b = kNoOperand << kFlagsIndexBits,
           tag = kNoOperand << kFlagsIndexBits;
  bool constant_used = false;
  if (static_cast<unsigned>(flags.recipe.op) > 2 ||
      !PackOperand(flags.a, &a, &constant, &constant_used))
    return std::nullopt;
  if (flags.recipe.op != FlagsOp::kLogical && !PackOperand(flags.b, &b, &constant, &constant_used))
    return std::nullopt;
  if (flags.tagged &&
      ((flags.tag.kind != LocationKind::kGpr && flags.tag.kind != LocationKind::kSpill) ||
       !PackOperand(flags.tag, &tag, &constant, &constant_used)))
    return std::nullopt;
  const uint64_t high = static_cast<uint64_t>(flags.recipe.op) | uint64_t(flags.recipe.wide) << 2 |
                        uint64_t(flags.recipe.result_form) << 3 | uint64_t(flags.tagged) << 4 |
                        a << 8 | b << 24 | tag << 40;
  return ValueLocation{LocationKind::kFlags, Type::kI64, 0, {constant, high}};
}

bool DecodeFlagsLocation(const ValueLocation& loc, FlagsOperands* flags) noexcept {
  if (loc.kind != LocationKind::kFlags || loc.type != Type::kI64 || loc.index) return false;
  const uint64_t high = loc.constant.high, constant = loc.constant.low;
  const unsigned op = high & 3;
  if (op > 2 || (high & 0xe0) || (high >> 56)) return false;
  flags->recipe = {static_cast<FlagsOp>(op), bool(high & 4), bool(high & 8)};
  flags->tagged = high & 16;
  const uint64_t a = (high >> 8) & 0xffff, b = (high >> 24) & 0xffff, tag = (high >> 40) & 0xffff;
  const uint64_t none = kNoOperand << kFlagsIndexBits;
  const bool logical = flags->recipe.op == FlagsOp::kLogical;
  if ((b == none) != logical || (tag == none) == flags->tagged) return false;
  unsigned constants = 0;
  for (uint64_t field : {a, b, tag}) constants += field >> kFlagsIndexBits == kConstantCode;
  if (constants > 1 || (!constants && constant)) return false;
  flags->a = flags->b = flags->tag = {};
  if (!UnpackOperand(a, constant, &flags->a)) return false;
  if (!logical && !UnpackOperand(b, constant, &flags->b)) return false;
  if (flags->tagged &&
      (!UnpackOperand(tag, constant, &flags->tag) ||
       (flags->tag.kind != LocationKind::kGpr && flags->tag.kind != LocationKind::kSpill)))
    return false;
  return true;
}
bool ValidateRecovery(const RecoveryRecord& r, RecoveryLayout layout) noexcept {
  if (r.format_version != RecoveryRecord::kFormatVersion || !r.code_version ||
      r.host_begin >= r.host_end || r.host_begin % 4 || r.host_end % 4 || r.guest_pc % 4)
    return false;
  for (unsigned slot = 0; slot < kStateSlots; ++slot)
    if (!ValidLocation(r.slots[slot], SlotType(slot), layout) ||
        (r.slots[slot].kind == LocationKind::kFlags && slot != kNzcvSlot))
      return false;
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
  // Locations were validated above; a kFlags location's operands are plain.
  auto read = [&](const ValueLocation& loc) {
    Bits value{};
    switch (loc.kind) {
      case LocationKind::kHome:
        value = c.homes.slots[loc.index];
        break;
      case LocationKind::kGpr:
        value.low = c.gprs[loc.index];
        break;
      case LocationKind::kVector:
        value = VectorLocationValue(loc, c.vectors[loc.index]);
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
      case LocationKind::kFlags:
        break;
    }
    if (loc.type == Type::kI64) value.high = 0;
    return value;
  };
  for (unsigned s = 0; s < kStateSlots; ++s) {
    const auto& loc = r.slots[s];
    Bits value = read(loc);
    FlagsOperands flags;
    if (loc.kind == LocationKind::kFlags && DecodeFlagsLocation(loc, &flags)) {
      value = flags.tagged ? read(flags.tag) : Bits{kFlagsTag, 0};
      if (value.low == kFlagsTag)
        value.low = EvaluateFlags(flags.recipe, read(flags.a).low, read(flags.b).low);
    }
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
