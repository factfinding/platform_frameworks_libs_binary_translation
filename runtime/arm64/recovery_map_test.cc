// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/recovery_map.h"
#include <array>
#include <thread>
#include <vector>
#include "gtest/gtest.h"

namespace berberis::opt {
namespace {
RecoveryRecord HomeRecord() {
  RecoveryRecord r;
  r.code_version = 73;
  r.host_begin = 12;
  r.host_end = 16;
  r.guest_pc = 0x4008;
  for (unsigned i = 0; i < kStateSlots; ++i) r.slots[i] = {LocationKind::kHome, SlotType(i), i, {}};
  return r;
}
TEST(RecoveryMapTest, ReconstructsAllLocationsAndReadsBeforeOverwritingHomes) {
  auto r = HomeRecord();
  GuestState state;
  for (unsigned i = 0; i < kStateSlots; ++i)
    state.slots[i] = {i + 10u, SlotType(i) == Type::kV128 ? i + 20u : 0};
  const auto original = state;
  std::array<uint64_t, 32> gprs{};
  gprs[5] = 0xfedcba9876543210;
  std::array<Bits, 32> vectors{};
  vectors[6] = {0x0123456789abcdef, 0xfedcba9876543210};
  std::array<std::byte, 40> spills{};
  for (unsigned i = 0; i < spills.size(); ++i) spills[i] = std::byte(i);
  std::swap(r.slots[0], r.slots[1]);  // Destination aliases the source homes.
  r.slots[2] = {LocationKind::kGpr, Type::kI64, 5, {}};
  r.slots[3] = {LocationKind::kVector, Type::kI64, 6, {}};
  r.slots[4] = {LocationKind::kSpill, Type::kI64, 1, {}};
  r.slots[5] = {LocationKind::kConstant, Type::kI64, 0, {0xabc, 0}};
  r.slots[32] = {LocationKind::kVector, Type::kV128, 6, {}};
  r.slots[33] = {LocationKind::kSpill, Type::kV128, 16, {}};
  r.slots[34] = {LocationKind::kConstant, Type::kV128, 0, {12, 34}};
  ASSERT_EQ(Restore(r, {73, 12, state, gprs, vectors, spills}, state), RecoveryStatus::kOk);
  EXPECT_EQ(state.pc, 0x4008u);
  EXPECT_TRUE(state.slots[0] == original.slots[1]);
  EXPECT_TRUE(state.slots[1] == original.slots[0]);
  EXPECT_EQ(state.slots[2].low, gprs[5]);
  EXPECT_EQ(state.slots[3].low, vectors[6].low);
  EXPECT_EQ(state.slots[3].high, 0u);
  EXPECT_EQ(state.slots[4].low, 0x0807060504030201u);
  EXPECT_EQ(state.slots[5].low, 0xabcu);
  EXPECT_TRUE(state.slots[32] == vectors[6]);
  EXPECT_EQ(state.slots[33].low, 0x1716151413121110u);
  EXPECT_EQ(state.slots[33].high, 0x1f1e1d1c1b1a1918u);
  EXPECT_TRUE(state.slots[34] == (Bits{12, 34}));
  for (unsigned i = 35; i < kStateSlots; ++i) EXPECT_TRUE(state.slots[i] == original.slots[i]);
}
TEST(RecoveryMapTest, RejectsIncompleteAllocationAndPreservesPreLoadValue) {
  const std::array<uint32_t, 2> words{0x91000400, 0xf9400020};
  auto b = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(b.region);
  const auto& r = *b.region;
  ASSERT_EQ(r.snapshots.size(), 1u);
  std::vector<std::optional<ValueLocation>> allocation(r.values.size());
  for (unsigned i = 0; i < kStateSlots; ++i)
    allocation[r.snapshots[0].values[i]] = ValueLocation{LocationKind::kHome, SlotType(i), i, {}};
  // x0 after ADD but before LDR lives in a host register, homes still contain the old x0.
  allocation[r.snapshots[0].values[0]] = ValueLocation{LocationKind::kGpr, Type::kI64, 5, {}};
  auto record = LowerRecovery(r, 0, allocation, 73, 12, 16, {});
  ASSERT_TRUE(record);
  GuestState homes;
  homes.slots[0].low = 100;
  std::array<uint64_t, 32> regs{};
  regs[5] = 101;
  GuestState restored;
  EXPECT_EQ(Restore(*record, {73, 12, homes, regs, {}, {}}, restored), RecoveryStatus::kOk);
  EXPECT_EQ(restored.pc, 0x4004u);
  EXPECT_EQ(restored.slots[0].low, 101u);
  allocation[r.snapshots[0].values[0]].reset();
  EXPECT_FALSE(LowerRecovery(r, 0, allocation, 73, 12, 16, {}));
  EXPECT_FALSE(LowerRecovery(r, 1, allocation, 73, 12, 16, {}));
}
TEST(RecoveryMapTest, BadVersionPCTypeAndBoundsNeverPartiallyPublish) {
  const auto good = HomeRecord();
  GuestState state;
  state.slots[0].low = 99;
  state.pc = 123;
  const auto old = state;
  std::array<uint64_t, 32> gprs{};
  std::array<Bits, 32> vectors{};
  std::array<std::byte, 16> spills{};
  RecoveryContext context{73, 12, state, gprs, vectors, spills};
  auto r = good;
  r.code_version++;
  EXPECT_EQ(Restore(r, context, state), RecoveryStatus::kWrongVersion);
  EXPECT_TRUE(state == old);
  r = good;
  r.format_version++;
  EXPECT_EQ(Restore(r, context, state), RecoveryStatus::kWrongVersion);
  EXPECT_TRUE(state == old);
  context.host_offset = 16;
  EXPECT_EQ(Restore(good, context, state), RecoveryStatus::kWrongPC);
  EXPECT_TRUE(state == old);
  context.host_offset = 12;
  const std::array<ValueLocation, 6> invalid{{
      {LocationKind::kGpr, Type::kI64, 32, {}},
      {LocationKind::kHome, Type::kI64, 32, {}},
      {LocationKind::kVector, Type::kI64, 32, {}},
      {LocationKind::kSpill, Type::kI64, UINT32_MAX, {}},
      {LocationKind::kSpill, Type::kI64, 9, {}},
      {LocationKind::kConstant, Type::kI64, 0, {1, 2}},
  }};
  for (const auto& loc : invalid) {
    r = good;
    r.slots[66] = loc;  // Error after many valid slots must still be atomic.
    EXPECT_EQ(Restore(r, context, state), RecoveryStatus::kInvalidLocation);
    EXPECT_TRUE(state == old);
  }
  r = good;
  r.slots[32] = {LocationKind::kGpr, Type::kV128, 0, {}};
  EXPECT_EQ(Restore(r, context, state), RecoveryStatus::kInvalidLocation);
  EXPECT_TRUE(state == old);
}
TEST(RecoveryMapTest, TableOwnershipBoundariesGapsAndOverlaps) {
  std::array<RecoveryRecord, 2> table{HomeRecord(), HomeRecord()};
  table[1].host_begin = 24;
  table[1].host_end = 28;
  EXPECT_TRUE(ValidateRecoveryTable(table, 73, 32, {}));
  EXPECT_EQ(FindRecovery(table, 12), &table[0]);
  EXPECT_EQ(FindRecovery(table, 15), &table[0]);
  EXPECT_EQ(FindRecovery(table, 24), &table[1]);
  for (unsigned gap : {0u, 11u, 16u, 23u, 28u, UINT32_MAX})
    EXPECT_EQ(FindRecovery(table, gap), nullptr);
  EXPECT_FALSE(ValidateRecoveryTable(table, 74, 32, {}));
  EXPECT_FALSE(ValidateRecoveryTable(table, 73, 24, {}));
  table[1].host_begin = 12;
  EXPECT_FALSE(ValidateRecoveryTable(table, 73, 32, {}));
  table[1].host_begin = 17;
  EXPECT_FALSE(ValidateRecoveryTable(table, 73, 32, {}));
}
TEST(RecoveryMapTest, IndependentActivationsDoNotShareSpills) {
  auto r = HomeRecord();
  r.slots[0] = {LocationKind::kSpill, Type::kI64, 0, {}};
  auto work = [&](unsigned value) {
    GuestState homes, out;
    std::array<std::byte, 8> spill{};
    spill[0] = std::byte(value);
    for (unsigned iteration = 0; iteration < 1000; ++iteration) {
      EXPECT_EQ(Restore(r, {73, 12, homes, {}, {}, spill}, out), RecoveryStatus::kOk);
      EXPECT_EQ(out.slots[0].low, value);
    }
  };
  std::thread other(work, 42);
  work(99);
  other.join();
}
}  // namespace
}  // namespace berberis::opt
