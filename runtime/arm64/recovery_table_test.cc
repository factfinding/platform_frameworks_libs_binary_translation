// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/recovery_table.h"

#include <cstring>
#include <vector>

#include "gtest/gtest.h"

namespace berberis::opt {
namespace {

constexpr RecoveryLayout kLayout{32, 32, 256};

uint64_t Next(uint64_t& seed) {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  return seed;
}

// An I64 operand of a kFlags location, as the 256-byte layout allows.
ValueLocation RandomOperand(uint64_t& seed, bool constant) {
  const uint64_t r = Next(seed);
  if (constant) return {LocationKind::kConstant, Type::kI64, 0, {Next(seed), 0}};
  switch (r % 4) {
    case 0:
      return {LocationKind::kHome, Type::kI64, unsigned((r >> 8) % 32), {}};
    case 1:
      return {LocationKind::kGpr, Type::kI64, unsigned((r >> 8) % 32), {}};
    case 2:
      return {LocationKind::kVector, Type::kI64, unsigned((r >> 8) % 32), {}};
    default:
      return {LocationKind::kSpill, Type::kI64, unsigned((r >> 8) % 249), {}};
  }
}

ValueLocation RandomFlags(uint64_t& seed) {
  const uint64_t r = Next(seed);
  FlagsOperands flags;
  flags.recipe = {static_cast<FlagsOp>(r % 3), bool(r & 4), bool(r & 8)};
  flags.tagged = r & 16;
  const unsigned constant = (r >> 5) % 3;  // 0: a, 1: b, 2: neither.
  flags.a = RandomOperand(seed, constant == 0);
  flags.b = RandomOperand(seed, constant == 1 && flags.recipe.op != FlagsOp::kLogical);
  flags.tag = r & 32
                  ? ValueLocation{LocationKind::kGpr, Type::kI64, unsigned((r >> 8) % 32), {}}
                  : ValueLocation{LocationKind::kSpill, Type::kI64, unsigned((r >> 8) % 249), {}};
  return *FlagsLocation(flags);
}

ValueLocation RandomLocation(unsigned slot, uint64_t& seed) {
  const Type type = SlotType(slot);
  const uint64_t r = Next(seed);
  if (slot == kNzcvSlot && r % 3 == 0) return RandomFlags(seed);
  switch (r % 6) {
    case 0:
      return {LocationKind::kHome, type, slot, {}};
    case 1: {
      // The home of another slot of the same type.
      unsigned other = (r >> 8) % kStateSlots;
      while (SlotType(other) != type) other = (other + 1) % kStateSlots;
      return {LocationKind::kHome, type, other, {}};
    }
    case 2:
      if (type == Type::kI64) return {LocationKind::kGpr, type, unsigned((r >> 8) % 32), {}};
      [[fallthrough]];
    case 3: {
      // lazy_fp_upper: a V128 value may hold only its low 32 or 64 bits.
      const uint64_t bits = type == Type::kV128 ? (r >> 16) % 3 * 32 : 0;
      return {LocationKind::kVector, type, unsigned((r >> 8) % 32), {bits, 0}};
    }
    case 4: {
      const unsigned bytes = type == Type::kV128 ? 16 : 8;
      return {LocationKind::kSpill, type, unsigned((r >> 8) % (256 - bytes + 1)), {}};
    }
    default: {
      Bits constant{Next(seed), type == Type::kV128 ? Next(seed) : 0};
      return {LocationKind::kConstant, type, 0, constant};
    }
  }
}

bool Same(const ValueLocation& a, const ValueLocation& b) {
  return a.kind == b.kind && a.type == b.type &&
         (a.kind == LocationKind::kConstant || a.kind == LocationKind::kFlags
              ? a.constant == b.constant
              : a.index == b.index &&
                    (a.kind != LocationKind::kVector || a.constant == b.constant));
}

void ExpectEqual(const RecoveryTableEntry& expected, const RecoveryTableEntry& actual) {
  EXPECT_EQ(actual.host_offset, expected.host_offset);
  EXPECT_EQ(actual.guest_offset, expected.guest_offset);
  for (unsigned slot = 0; slot < kStateSlots; ++slot)
    EXPECT_TRUE(Same(expected.slots[slot], actual.slots[slot])) << "slot " << slot;
}

// Entries whose locations drift slowly, like an allocation across a unit:
// each access changes a few slots of the previous one.
std::vector<RecoveryTableEntry> Drifting(unsigned count, unsigned changes, uint64_t seed) {
  std::vector<RecoveryTableEntry> entries(count);
  RecoveryTableEntry current;
  for (unsigned slot = 0; slot < kStateSlots; ++slot)
    current.slots[slot] = {LocationKind::kHome, SlotType(slot), slot, {}};
  uint32_t host = 64;
  int64_t guest = 0;
  for (auto& e : entries) {
    for (unsigned c = 0; c < changes; ++c) {
      const unsigned slot = Next(seed) % kStateSlots;
      current.slots[slot] = RandomLocation(slot, seed);
    }
    host += 4 * (1 + Next(seed) % 12);
    guest += 4 * (int64_t(Next(seed) % 9) - 2);
    current.host_offset = host;
    current.guest_offset = guest;
    e = current;
  }
  return entries;
}

// Consecutive records that differ only in the recipe or the operands of the
// NZCV slot must not share its encoding.
TEST(RecoveryTableTest, FlagsLocationsRoundTripAcrossRecords) {
  uint64_t seed = 11;
  std::vector<RecoveryTableEntry> entries(40);
  for (unsigned i = 0; i < entries.size(); ++i) {
    for (unsigned slot = 0; slot < kStateSlots; ++slot)
      entries[i].slots[slot] = {LocationKind::kHome, SlotType(slot), slot, {}};
    entries[i].slots[kNzcvSlot] = RandomFlags(seed);
    entries[i].host_offset = 64 + 4 * i;
    entries[i].guest_offset = 4 * i;
  }
  std::vector<uint8_t> table;
  ASSERT_TRUE(EncodeRecoveryTable(entries, kLayout, &table));
  for (const auto& e : entries) {
    RecoveryTableEntry decoded;
    ASSERT_TRUE(DecodeRecoveryTable(table, e.host_offset, &decoded)) << e.host_offset;
    ExpectEqual(e, decoded);
  }
  // Only the NZCV slot may hold one.
  entries[3].slots[5] = entries[3].slots[kNzcvSlot];
  EXPECT_FALSE(EncodeRecoveryTable(entries, kLayout, &table));
}

// berberis.lazy_fp_upper: the low 32 or 64 bits of a vector register are a
// location of their own, also when only the bits change between records.
TEST(RecoveryTableTest, LowVectorLocationsRoundTripAcrossRecords) {
  constexpr uint64_t kBits[] = {0, 32, 64};
  std::vector<RecoveryTableEntry> entries(40);
  for (unsigned i = 0; i < entries.size(); ++i) {
    for (unsigned slot = 0; slot < kStateSlots; ++slot)
      entries[i].slots[slot] = {LocationKind::kHome, SlotType(slot), slot, {}};
    entries[i].slots[32] = {LocationKind::kVector, Type::kV128, 7, {kBits[i % 3], 0}};
    entries[i].slots[40] = {
        LocationKind::kVector, Type::kV128, unsigned(i % 32), {kBits[(i / 3) % 3], 0}};
    entries[i].host_offset = 64 + 4 * i;
    entries[i].guest_offset = 4 * i;
  }
  std::vector<uint8_t> table;
  ASSERT_TRUE(EncodeRecoveryTable(entries, kLayout, &table));
  for (const auto& e : entries) {
    RecoveryTableEntry decoded;
    ASSERT_TRUE(DecodeRecoveryTable(table, e.host_offset, &decoded)) << e.host_offset;
    ExpectEqual(e, decoded);
  }
  // Only a V128 value, and only 32 or 64 bits.
  entries[5].slots[3] = {LocationKind::kVector, Type::kI64, 7, {64, 0}};
  EXPECT_FALSE(EncodeRecoveryTable(entries, kLayout, &table));
  entries[5].slots[3] = {LocationKind::kHome, Type::kI64, 3, {}};
  entries[5].slots[33] = {LocationKind::kVector, Type::kV128, 7, {16, 0}};
  EXPECT_FALSE(EncodeRecoveryTable(entries, kLayout, &table));
}

TEST(RecoveryTableTest, RoundTripsEveryRecordAndRejectsOtherOffsets) {
  for (unsigned changes : {0u, 2u, 71u}) {
    SCOPED_TRACE(changes);
    auto entries = Drifting(100, changes, 0x9e3779b97f4a7c15 + changes);
    std::vector<uint8_t> table;
    ASSERT_TRUE(EncodeRecoveryTable(entries, kLayout, &table));
    for (const auto& e : entries) {
      RecoveryTableEntry decoded;
      ASSERT_TRUE(DecodeRecoveryTable(table, e.host_offset, &decoded)) << e.host_offset;
      ExpectEqual(e, decoded);
      EXPECT_FALSE(DecodeRecoveryTable(table, e.host_offset + 2, &decoded));
    }
    RecoveryTableEntry decoded;
    EXPECT_FALSE(DecodeRecoveryTable(table, 0, &decoded));
    EXPECT_FALSE(DecodeRecoveryTable(table, entries.back().host_offset + 4, &decoded));
  }
}

// A cold stub per access took 81 to 141 bytes (2026-11-21 code-size breakdown).
// Random drift ends with nearly every slot away from its home, so this is an
// upper bound: each checkpoint lists all of them.
TEST(RecoveryTableTest, SlowlyChangingRecordsTakeFewBytes) {
  auto entries = Drifting(4096, 2, 7);
  std::vector<uint8_t> table;
  ASSERT_TRUE(EncodeRecoveryTable(entries, kLayout, &table));
  const double per_record = double(table.size()) / entries.size();
  std::printf(
      "%zu records: %zu bytes, %.1f per record\n", entries.size(), table.size(), per_record);
  EXPECT_LT(per_record, 81.0 / 2);
}

TEST(RecoveryTableTest, EncoderRejectsUnsortedOrInvalidRecords) {
  auto entries = Drifting(3, 1, 3);
  std::vector<uint8_t> table;
  auto unsorted = entries;
  unsorted[2].host_offset = unsorted[1].host_offset;
  EXPECT_FALSE(EncodeRecoveryTable(unsorted, kLayout, &table));
  auto misaligned = entries;
  misaligned[1].guest_offset += 2;
  EXPECT_FALSE(EncodeRecoveryTable(misaligned, kLayout, &table));
  auto outside = entries;
  outside[0].slots[0] = {LocationKind::kSpill, Type::kI64, 252, {}};
  EXPECT_FALSE(EncodeRecoveryTable(outside, kLayout, &table));
  auto vector_in_gpr = entries;
  vector_in_gpr[0].slots[40] = {LocationKind::kGpr, Type::kV128, 4, {}};
  EXPECT_FALSE(EncodeRecoveryTable(vector_in_gpr, kLayout, &table));
  EXPECT_TRUE(table.empty());
}

// Corrupt bytes must fail or decode to a valid record, never read out of bounds.
TEST(RecoveryTableTest, CorruptTablesFailSafely) {
  auto entries = Drifting(40, 3, 11);
  std::vector<uint8_t> table;
  ASSERT_TRUE(EncodeRecoveryTable(entries, kLayout, &table));
  for (size_t size = 0; size < table.size(); ++size) {
    std::vector<uint8_t> truncated(table.begin(), table.begin() + size);
    RecoveryTableEntry decoded;
    EXPECT_FALSE(DecodeRecoveryTable(truncated, entries.back().host_offset, &decoded)) << size;
  }
  uint64_t seed = 5;
  for (unsigned trial = 0; trial < 2000; ++trial) {
    auto corrupt = table;
    corrupt[Next(seed) % corrupt.size()] ^= 1 << (Next(seed) % 8);
    for (const auto& e : entries) {
      RecoveryTableEntry decoded;
      if (!DecodeRecoveryTable(corrupt, e.host_offset, &decoded)) continue;
      RecoveryRecord check;
      check.code_version = 1;
      check.host_begin = decoded.host_offset;
      check.host_end = decoded.host_offset + 4;
      check.guest_pc = uint64_t(decoded.guest_offset);
      check.slots = decoded.slots;
      EXPECT_TRUE(ValidateRecovery(check, kLayout));
    }
  }
}

// A code object ends with the table, the link and the shared tail.
TEST(RecoveryTableTest, TailLinkLocatesTheTable) {
  auto entries = Drifting(20, 2, 13);
  std::vector<uint8_t> code(entries.back().host_offset + 4, 0);
  const uint32_t table_offset = code.size();
  ASSERT_TRUE(EncodeRecoveryTable(entries, kLayout, &code));
  const uint32_t table_bytes = code.size() - table_offset;
  while (code.size() % 4) code.push_back(0);
  const uint32_t tail = code.size() + kRecoveryLinkBytes;
  for (uint32_t word : {table_offset, table_bytes, tail})
    code.insert(
        code.end(), reinterpret_cast<uint8_t*>(&word), reinterpret_cast<uint8_t*>(&word) + 4);
  code.resize(code.size() + 16);  // The tail's instructions.
  EXPECT_TRUE(ValidateRecoveryTail(code, tail));
  EXPECT_FALSE(ValidateRecoveryTail(code, tail + 4));
  EXPECT_FALSE(ValidateRecoveryTail(code, tail - 2));
  EXPECT_FALSE(ValidateRecoveryTail(std::span(code).first(tail - 1), tail));
  const auto start = reinterpret_cast<uintptr_t>(code.data());
  for (const auto& e : entries) {
    RecoveryTableEntry decoded;
    ASSERT_TRUE(LookupRecoveryAtTail(start + tail, start + e.host_offset, &decoded));
    ExpectEqual(e, decoded);
  }
  RecoveryTableEntry decoded;
  EXPECT_FALSE(LookupRecoveryAtTail(start + tail, start - 4, &decoded));
  EXPECT_FALSE(LookupRecoveryAtTail(start + tail, start + tail, &decoded));
  auto bad = code;
  bad[tail - 4] ^= 4;  // Another tail offset.
  EXPECT_FALSE(ValidateRecoveryTail(bad, tail));
  bad = code;
  const uint32_t too_long = tail - kRecoveryLinkBytes - table_offset + 4;  // Into the link.
  memcpy(&bad[tail - 8], &too_long, 4);
  EXPECT_FALSE(ValidateRecoveryTail(bad, tail));
  EXPECT_FALSE(
      LookupRecoveryAtTail(reinterpret_cast<uintptr_t>(bad.data()) + tail,
                           reinterpret_cast<uintptr_t>(bad.data()) + entries[0].host_offset,
                           &decoded));
}

}  // namespace
}  // namespace berberis::opt
