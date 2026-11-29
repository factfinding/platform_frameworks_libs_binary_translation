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
// berberis.lazy_fp_upper: a scalar result keeps stale bits above its low 32
// or 64 in its register; the guest sees them as zero.
TEST(RecoveryMapTest, RestoresTheLowBitsOfAVectorRegister) {
  auto r = HomeRecord();
  GuestState state;
  std::array<uint64_t, 32> gprs{};
  std::array<Bits, 32> vectors{};
  vectors[6] = {0x0123456789abcdef, 0xfedcba9876543210};
  std::array<std::byte, 16> spills{};
  r.slots[32] = {LocationKind::kVector, Type::kV128, 6, {64, 0}};
  r.slots[33] = {LocationKind::kVector, Type::kV128, 6, {32, 0}};
  r.slots[34] = {LocationKind::kVector, Type::kV128, 6, {}};
  ASSERT_EQ(Restore(r, {73, 12, state, gprs, vectors, spills}, state), RecoveryStatus::kOk);
  EXPECT_TRUE(state.slots[32] == (Bits{0x0123456789abcdef, 0}));
  EXPECT_TRUE(state.slots[33] == (Bits{0x89abcdef, 0}));
  EXPECT_TRUE(state.slots[34] == vectors[6]);
  const auto old = state;
  for (const auto& loc : {ValueLocation{LocationKind::kVector, Type::kV128, 6, {16, 0}},
                          ValueLocation{LocationKind::kVector, Type::kV128, 6, {64, 1}}}) {
    r.slots[35] = loc;
    EXPECT_EQ(Restore(r, {73, 12, state, gprs, vectors, spills}, state),
              RecoveryStatus::kInvalidLocation);
    EXPECT_TRUE(state == old);
  }
  r.slots[35] = {LocationKind::kHome, Type::kV128, 35, {}};
  r.slots[3] = {LocationKind::kVector, Type::kI64, 6, {64, 0}};  // Only V128 values.
  EXPECT_EQ(Restore(r, {73, 12, state, gprs, vectors, spills}, state),
            RecoveryStatus::kInvalidLocation);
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

// berberis.lazy_flags. ARM NZCV of lhs op rhs from 128-bit arithmetic.
uint8_t ReferenceFlags(FlagsOp op, bool wide, uint64_t lhs, uint64_t rhs) {
  const unsigned bits = wide ? 64 : 32;
  const uint64_t mask = wide ? UINT64_MAX : UINT32_MAX;
  lhs &= mask;
  rhs &= mask;
  auto as_signed = [&](uint64_t v) -> __int128 {
    return wide ? __int128(int64_t(v)) : __int128(int32_t(uint32_t(v)));
  };
  unsigned __int128 unsigned_result;
  __int128 signed_result;
  if (op == FlagsOp::kSub) {
    unsigned_result = (unsigned __int128)lhs - rhs;
    signed_result = as_signed(lhs) - as_signed(rhs);
  } else if (op == FlagsOp::kAdd) {
    unsigned_result = (unsigned __int128)lhs + rhs;
    signed_result = as_signed(lhs) + as_signed(rhs);
  } else {
    unsigned_result = lhs;
    signed_result = as_signed(lhs);
  }
  const uint64_t result = uint64_t(unsigned_result) & mask;
  const unsigned n = (result >> (bits - 1)) & 1, z = result == 0;
  unsigned c = 0, v = 0;
  if (op == FlagsOp::kSub) c = lhs >= rhs;
  if (op == FlagsOp::kAdd) c = (unsigned_result >> bits) != 0;
  if (op != FlagsOp::kLogical) v = signed_result != as_signed(result);
  return uint8_t(n << 3 | z << 2 | c << 1 | v);
}

std::vector<uint64_t> FlagsOperandValues() {
  std::vector<uint64_t> values = {0,
                                  1,
                                  2,
                                  0x7fffffff,
                                  0x80000000,
                                  0xffffffff,
                                  0x100000000,
                                  0x7fffffffffffffff,
                                  0x8000000000000000,
                                  0xffffffffffffffff,
                                  0xffffffff00000000,
                                  0x00000001ffffffff};
  uint64_t seed = 0x243f6a8885a308d3;
  for (unsigned i = 0; i < 52; ++i) {
    seed ^= seed << 13;
    seed ^= seed >> 7;
    seed ^= seed << 17;
    values.push_back(i % 2 ? seed : seed >> (seed & 63));
  }
  return values;
}

TEST(RecoveryMapTest, EvaluateFlagsMatchesArmSemantics) {
  const auto values = FlagsOperandValues();
  for (FlagsOp op : {FlagsOp::kSub, FlagsOp::kAdd, FlagsOp::kLogical})
    for (bool wide : {false, true})
      for (uint64_t lhs : values)
        for (uint64_t rhs : values) {
          const uint8_t expected = ReferenceFlags(op, wide, lhs, rhs);
          ASSERT_EQ(EvaluateFlags({op, wide, false}, lhs, rhs), expected)
              << int(op) << " " << wide << " " << std::hex << lhs << " " << rhs;
          if (op == FlagsOp::kLogical) continue;
          // Result form: the result (upper bits as a 32-bit result leaves
          // them, clear) and the second operand.
          const uint64_t mask = wide ? UINT64_MAX : UINT32_MAX;
          const uint64_t result = (op == FlagsOp::kSub ? lhs - rhs : lhs + rhs) & mask;
          ASSERT_EQ(EvaluateFlags({op, wide, true}, result, rhs), expected)
              << int(op) << " " << wide << " " << std::hex << lhs << " " << rhs;
        }
}

#if defined(__loongarch__)
// The unified backend's LBT sequence (Flags in unified_native.cc): the LBT
// operation, ARMMFFLAG 0x39, bits 31:28, and the carry inverted for a
// subtraction.
uint8_t LbtFlags(FlagsOp op, bool wide, uint64_t lhs, uint64_t rhs) {
  register uint64_t a asm("$t0") = lhs;
  register uint64_t b asm("$t1") = rhs;
  register uint64_t out asm("$t2");
  if (op == FlagsOp::kSub && wide)
    asm volatile(".word 0x003f000b | (12 << 5) | (13 << 10)" : : "r"(a), "r"(b));
  else if (op == FlagsOp::kSub)
    asm volatile(".word 0x0037801e | (12 << 5) | (13 << 10)" : : "r"(a), "r"(b));
  else if (wide)
    asm volatile(".word 0x003f0007 | (12 << 5) | (13 << 10)" : : "r"(a), "r"(b));
  else
    asm volatile(".word 0x0037001e | (12 << 5) | (13 << 10)" : : "r"(a), "r"(b));
  asm volatile(".word 0x005c0040 | (0x39 << 10) | 14" : "=r"(out));
  uint64_t flags = (out >> 28) & 15;
  if (op == FlagsOp::kSub) flags ^= 2;
  return uint8_t(flags);
}

TEST(RecoveryMapTest, EvaluateFlagsMatchesTheLbtSequence) {
  const auto values = FlagsOperandValues();
  for (FlagsOp op : {FlagsOp::kSub, FlagsOp::kAdd})
    for (bool wide : {false, true})
      for (uint64_t lhs : values)
        for (uint64_t rhs : values)
          ASSERT_EQ(EvaluateFlags({op, wide, false}, lhs, rhs), LbtFlags(op, wide, lhs, rhs))
              << int(op) << " " << wide << " " << std::hex << lhs << " " << rhs;
}
#endif

TEST(RecoveryMapTest, FlagsLocationsRoundTripAndRejectWhatTheyCannotHold) {
  const ValueLocation gpr{LocationKind::kGpr, Type::kI64, 9, {}};
  const ValueLocation spill{LocationKind::kSpill, Type::kI64, 2024, {}};
  const ValueLocation home{LocationKind::kHome, Type::kI64, 17, {}};
  const ValueLocation constant{LocationKind::kConstant, Type::kI64, 0, {0x123456789, 0}};
  const FlagsOperands cases[] = {
      {{FlagsOp::kSub, true, true}, false, gpr, constant, {}},
      {{FlagsOp::kAdd, false, false}, false, home, spill, {}},
      {{FlagsOp::kLogical, false, false}, false, spill, {}, {}},
      {{FlagsOp::kSub, false, false},
       true,
       constant,
       gpr,
       {LocationKind::kGpr, Type::kI64, 20, {}}},
      {{FlagsOp::kSub, true, false}, true, gpr, home, spill},
  };
  for (const auto& flags : cases) {
    const auto loc = FlagsLocation(flags);
    ASSERT_TRUE(loc);
    FlagsOperands decoded;
    ASSERT_TRUE(DecodeFlagsLocation(*loc, &decoded));
    EXPECT_TRUE(decoded.recipe == flags.recipe);
    EXPECT_EQ(decoded.tagged, flags.tagged);
    auto same = [](const ValueLocation& x, const ValueLocation& y) {
      return x.kind == y.kind && x.index == y.index && x.constant == y.constant;
    };
    EXPECT_TRUE(same(decoded.a, flags.a));
    if (flags.recipe.op != FlagsOp::kLogical) EXPECT_TRUE(same(decoded.b, flags.b));
    if (flags.tagged) EXPECT_TRUE(same(decoded.tag, flags.tag));
  }
  // Two constants, an index that does not fit, a tag that is not a register
  // or spill slot.
  EXPECT_FALSE(FlagsLocation({{FlagsOp::kSub, true, false}, false, constant, constant, {}}));
  EXPECT_FALSE(FlagsLocation({{FlagsOp::kSub, true, false},
                              false,
                              {LocationKind::kSpill, Type::kI64, 8192, {}},
                              gpr,
                              {}}));
  EXPECT_FALSE(FlagsLocation({{FlagsOp::kSub, true, false}, true, gpr, gpr, home}));
  // Not canonical: a constant value without a constant operand.
  auto loc = *FlagsLocation({{FlagsOp::kSub, true, false}, false, gpr, home, {}});
  FlagsOperands decoded;
  loc.constant.low = 1;
  EXPECT_FALSE(DecodeFlagsLocation(loc, &decoded));
}

TEST(RecoveryMapTest, RestoresLazyAndTaggedFlags) {
  auto r = HomeRecord();
  GuestState state;
  std::array<uint64_t, 32> gprs{};
  gprs[4] = 5;  // cmp x4, #7: negative with a borrow, so N alone.
  gprs[6] = kFlagsTag;
  gprs[7] = 0b1010;
  std::array<std::byte, 16> spills{};
  const ValueLocation x4{LocationKind::kGpr, Type::kI64, 4, {}};
  const ValueLocation seven{LocationKind::kConstant, Type::kI64, 0, {7, 0}};
  auto slot_with = [&](bool tagged, unsigned tag) {
    auto record = r;
    record.slots[kNzcvSlot] = *FlagsLocation({{FlagsOp::kSub, true, false},
                                              tagged,
                                              x4,
                                              seven,
                                              {LocationKind::kGpr, Type::kI64, tag, {}}});
    EXPECT_TRUE(ValidateRecovery(record, {32, 32, 16}));
    GuestState out;
    EXPECT_EQ(Restore(record, {73, 12, state, gprs, {}, spills}, out), RecoveryStatus::kOk);
    return out.slots[kNzcvSlot].low;
  };
  EXPECT_EQ(slot_with(false, 0), 0b1000u);
  EXPECT_EQ(slot_with(true, 6), 0b1000u);  // The tag: by the recipe.
  EXPECT_EQ(slot_with(true, 7), 0b1010u);  // NZCV itself.
  // A kFlags location is only valid where an I64 value is.
  auto record = r;
  record.slots[32] = *FlagsLocation({{FlagsOp::kSub, true, false}, false, x4, seven, {}});
  record.slots[32].type = Type::kV128;
  EXPECT_FALSE(ValidateRecovery(record, {32, 32, 16}));
  record = r;
  record.slots[kNzcvSlot] = *FlagsLocation(
      {{FlagsOp::kSub, true, false}, false, {LocationKind::kGpr, Type::kI64, 31, {}}, seven, {}});
  EXPECT_FALSE(ValidateRecovery(record, {16, 32, 16}));
}
}  // namespace
}  // namespace berberis::opt
