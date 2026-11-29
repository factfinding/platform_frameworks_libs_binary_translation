// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/optimizing_translator/live_range_split.h"
#include "berberis/optimizing_translator/machine_ir.h"
#include "berberis/optimizing_translator/native_allocation.h"
#include "berberis/optimizing_translator/region_ir.h"
#include "berberis/optimizing_translator/region_optimizer.h"
#include "gtest/gtest.h"

namespace berberis::opt {
namespace {
class BoundedMemory : public Memory {
 public:
  uint64_t base = 0x1000;
  std::array<uint8_t, 64> bytes{};
  bool Load(uint64_t address, unsigned count, uint64_t& value) override {
    if (address < base || address - base > bytes.size() || count > bytes.size() - (address - base))
      return false;
    value = 0;
    for (unsigned i = 0; i < count; ++i) value |= uint64_t{bytes[address - base + i]} << (8 * i);
    return true;
  }
  bool Store(uint64_t address, unsigned count, uint64_t value) override {
    if (address < base || address - base > bytes.size() || count > bytes.size() - (address - base))
      return false;
    for (unsigned i = 0; i < count; ++i) bytes[address - base + i] = value >> (8 * i);
    return true;
  }
};
uint64_t Random(uint64_t& seed) {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  return seed ^= seed << 17;
}
GuestState FromCpu(const CPUState& cpu) {
  GuestState s;
  for (unsigned i = 0; i < 31; ++i) s.slots[i].low = cpu.x[i];
  s.slots[31].low = cpu.sp;
  for (unsigned i = 0; i < 32; ++i)
    s.slots[32 + i] = {uint64_t(cpu.v[i]), uint64_t(cpu.v[i] >> 64)};
  s.slots[64].low = cpu.flags;
  s.slots[65].low = cpu.cached_fpcr;
  s.slots[66].low = cpu.emulated_fpsr;
  s.pc = cpu.insn_addr;
  return s;
}
uint32_t Branch(int offset) {
  return 0x14000000u | (uint32_t(offset) & 0x3ffffff);
}
uint32_t CompareBranch(unsigned reg, int offset, bool nonzero = true) {
  return 0xb4000000u | (uint32_t(nonzero) << 24) | ((uint32_t(offset) & 0x7ffff) << 5) | reg;
}
void CheckInterpreter(const std::vector<uint32_t>& words, unsigned trials) {
  const uint64_t begin = ToGuestAddr(words.data());
  auto build = BuildArm64Region(words, begin);
  ASSERT_TRUE(build.region);
  ASSERT_FALSE(Verify(*build.region));
  auto optimized = *build.region;
  OptimizationStats optimization;
  ASSERT_TRUE(OptimizeRegion(optimized, {}, &optimization)) << optimization.rejection;
  ASSERT_TRUE(ScheduleLoongArchIntegers(optimized));
  auto machine = LowerLoongArch(optimized);
  ASSERT_TRUE(machine);
  ASSERT_FALSE(VerifyMachineIR(optimized, *machine));
  uint64_t seed = 0x843691d3074528;
  for (unsigned trial = 0; trial < trials; ++trial) {
    SCOPED_TRACE(trial);
    ThreadState expected{};
    for (auto& x : expected.cpu.x) x = Random(seed);
    expected.cpu.x[8] = trial % 2;
    expected.cpu.x[9] = trial % 8 + 1;
    expected.cpu.sp = Random(seed);
    for (auto& v : expected.cpu.v) v = (__uint128_t{Random(seed)} << 64) | Random(seed);
    expected.cpu.flags = Random(seed) & 15;
    expected.cpu.cached_fpcr = 0x1000000;
    expected.cpu.emulated_fpsr = 0x800001f;
    expected.cpu.insn_addr = begin;
    auto actual = FromCpu(expected.cpu);
    auto optimized_actual = actual;
    for (unsigned steps = 0;
         expected.cpu.insn_addr >= begin && expected.cpu.insn_addr < begin + words.size() * 4;
         ++steps) {
      ASSERT_LT(steps, 10000u);
      InterpretInsn(&expected);
    }
    BoundedMemory memory;
    EXPECT_EQ(Execute(*build.region, actual, memory).status, ExecuteStatus::kExit);
    EXPECT_TRUE(actual == FromCpu(expected.cpu));
    EXPECT_EQ(Execute(optimized, optimized_actual, memory).status, ExecuteStatus::kExit);
    EXPECT_TRUE(optimized_actual == FromCpu(expected.cpu));
  }
}
TEST(UnifiedIRTest, LiveRangeSplittingReallocatesAndKeepsRecoveryStateAvailable) {
  std::vector<uint32_t> words(32, 0x4e22cc20u);
  words.push_back(0xf9400149u);
  auto b = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(b.region);
  const std::array<unsigned, 5> regs{4, 5, 6, 14, 15};
  const std::array<unsigned, 5> vectors{9, 10, 11, 17, 18};
  auto allocation = AllocateNative(*b.region, regs, vectors);
  ASSERT_TRUE(allocation);
  const auto old_values = b.region->values.size();
  auto splits = SplitNativeLiveRanges(*b.region, *allocation);
  ASSERT_TRUE(splits);
  EXPECT_GT(*splits, 0u);
  EXPECT_LE(*splits, 4u);
  EXPECT_GT(b.region->values.size(), old_values);
  EXPECT_FALSE(Verify(*b.region));
  allocation = AllocateNative(*b.region, regs, vectors);
  ASSERT_TRUE(allocation);
  for (const auto& snapshot : b.region->snapshots)
    for (unsigned slot = 0; slot < kStateSlots; ++slot)
      EXPECT_TRUE(allocation->locations[snapshot.values[slot]]);
}
TEST(UnifiedIRTest, OptimizationRejectsBudgetAndMalformedInputWithoutMutation) {
  auto b = BuildArm64Region(std::array<uint32_t, 2>{0xd2800020, 0x91000401}, 0x4000);
  ASSERT_TRUE(b.region);
  const auto count = b.region->values.size(), nodes = b.region->blocks[1].nodes.size();
  OptimizationOptions options;
  options.max_visits = 0;
  OptimizationStats stats;
  EXPECT_FALSE(OptimizeRegion(*b.region, options, &stats));
  EXPECT_TRUE(stats.budget_exhausted);
  EXPECT_EQ(b.region->values.size(), count);
  EXPECT_EQ(b.region->blocks[1].nodes.size(), nodes);
  EXPECT_FALSE(Verify(*b.region));
  b.region->blocks[1].nodes[0].output = kInvalid;
  EXPECT_FALSE(OptimizeRegion(*b.region, {}, &stats));
  EXPECT_FALSE(stats.rejection.empty());
  EXPECT_EQ(b.region->blocks[1].nodes[0].output, kInvalid);
}
// A function-level unit has further entries (BuildArm64Region `entries`).
// Blocks reached only from one of them stay reachable: the optimizer keeps
// and analyzes them, and every entry computes what it did before.
TEST(UnifiedIRTest, OptimizationKeepsEveryEntry) {
  // add x3,x1,x2; b +16; entry: add x3,x1,x1; mov w6,#0x21fb;
  // movk w6,#0x3fe9,lsl #16; add x4,x3,x2; add x5,x3,x2
  const std::array<uint32_t, 7> words{
      0x8b020023, 0x14000004, 0x8b010023, 0x52843f66, 0x72a7fd26, 0x8b020064, 0x8b020065};
  const uint64_t begin = 0x4000;
  const std::array<uint64_t, 1> entries{begin + 8};
  auto b = BuildArm64Region(words, begin, words.size(), {}, entries);
  ASSERT_TRUE(b.region);
  ASSERT_EQ(b.region->entry_count, 2u);
  auto optimized = *b.region;
  OptimizationStats stats;
  ASSERT_TRUE(OptimizeRegion(optimized, {}, &stats)) << stats.rejection;
  EXPECT_EQ(optimized.entry_count, 2u);
  EXPECT_GT(stats.folded + stats.expressions + stats.edge_expressions, 0u);
  uint64_t seed = 0x5eed;
  for (unsigned entry = 0; entry < 2; ++entry)
    for (unsigned trial = 0; trial < 64; ++trial) {
      SCOPED_TRACE(testing::Message() << "entry " << entry << " trial " << trial);
      GuestState state;
      for (unsigned i = 0; i < 31; ++i) state.slots[i].low = Random(seed);
      auto before = state, after = state;
      BoundedMemory memory;
      ASSERT_EQ(Execute(*b.region, before, memory, 10000, entry).status, ExecuteStatus::kExit);
      ASSERT_EQ(Execute(optimized, after, memory, 10000, entry).status, ExecuteStatus::kExit);
      EXPECT_TRUE(before == after);
    }
}
TEST(UnifiedIRTest, CrossBlockExpressionRequiresEveryIncomingValue) {
  for (bool changed : {false, true}) {
    const std::array<uint32_t, 4> words{0x8b020023, 0xb400004a, changed ? 0xcb020023u : 0x8b020023u,
                                        0x8b020024};
    auto b = BuildArm64Region(words, 0x4000);
    ASSERT_TRUE(b.region);
    OptimizationStats stats;
    ASSERT_TRUE(OptimizeRegion(*b.region, {}, &stats)) << stats.rejection;
    if (!changed) EXPECT_GT(stats.edge_expressions, 0u);
    CheckInterpreter({words.begin(), words.end()}, 128);
  }
}
TEST(UnifiedIRTest, IntegerAliasesZeroRegisterStackAndWidthsMatchInterpreter) {
  CheckInterpreter({0x910003ff,
                    0x110007ff,
                    0x910007e3,
                    0x8b03007f,
                    0x528001e4,
                    0x92800005,
                    0xf2e12345,
                    0x72824685,
                    0x8b010020,
                    0xcb000021,
                    0x0b010001},
                   128);
}
TEST(UnifiedIRTest, RandomArithmeticMatchesIndependentInterpreter) {
  uint64_t seed = 0xa0294db1f42;
  for (unsigned program = 0; program < 200; ++program) {
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 40; ++i) {
      uint64_t bits = Random(seed);
      unsigned rd = bits & 31, rn = (bits >> 5) & 31, rm = (bits >> 10) & 31;
      uint32_t width = (bits & (1u << 15)) ? 0x80000000u : 0;
      uint32_t sub = (bits & (1u << 16)) ? 0x40000000u : 0;
      switch ((bits >> 17) % 3) {
        case 0:
          words.push_back(width | sub | 0x0b000000u | (rm << 16) | (rn << 5) | rd);
          break;
        case 1:
          words.push_back(width | sub | 0x11000000u | (((bits >> 20) & 4095) << 10) | (rn << 5) |
                          rd);
          break;
        default:
          words.push_back(width | 0x52800000u | (((bits >> 20) & 65535) << 5) | rd);
          break;
      }
    }
    SCOPED_TRACE(program);
    CheckInterpreter(words, 4);
  }
}
TEST(UnifiedIRTest, DiamondsRootBackedgesNestedLoopsAndMultipleExits) {
  CheckInterpreter({CompareBranch(8, 3, false), 0x91000400, Branch(2), 0xd1000400, 0x8b000021},
                   128);
  // Loop reaches the first real block, distinct from the synthetic entry.
  CheckInterpreter({0x91000400, 0xd1000529, CompareBranch(9, -2)}, 32);
  // Explicit nested loops, and values that exchange roles at the backedge.
  CheckInterpreter({0xd2800069,
                    0xd280004a,
                    0x8b1f0002,
                    0x8b1f0020,
                    0x8b1f0041,
                    0xd100054a,
                    CompareBranch(10, -4),
                    0xd1000529,
                    CompareBranch(9, -7)},
                   32);
  CheckInterpreter({CompareBranch(8, 8), 0x91000400, Branch(8)}, 32);
}
TEST(UnifiedIRTest, BudgetExitMaterializesStateAndRejectsUnsupportedEffects) {
  std::vector<uint32_t> words{0x91000400, Branch(-1)};
  auto b = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(b.region);
  GuestState state;
  BoundedMemory memory;
  EXPECT_EQ(Execute(*b.region, state, memory, 4).status, ExecuteStatus::kBudget);
  EXPECT_EQ(state.slots[0].low, 3u);
  EXPECT_EQ(state.pc, 0x4000u);
  for (uint32_t unsupported : {0xd4200000u, 0xffffffffu, 0xf8408421u, 0x487f0820u, 0xd69f03e0u}) {
    auto failed = BuildArm64Region(std::span(&unsupported, 1), 0x4000);
    EXPECT_FALSE(failed.region);
    EXPECT_EQ(failed.failure, BuildFailure::kUnsupportedInstruction);
  }
  EXPECT_EQ(BuildArm64Region(words, 1).failure, BuildFailure::kInvalidRange);
  EXPECT_EQ(BuildArm64Region(words, UINT64_MAX - 3).failure, BuildFailure::kInvalidRange);
  EXPECT_EQ(BuildArm64Region(words, 0x4000, 1).failure, BuildFailure::kBudget);
  EXPECT_EQ(BuildArm64Region({}, 0x4000).failure, BuildFailure::kInvalidRange);
  auto original = b.region->source;
  words[0] = 0;
  EXPECT_EQ(b.region->source, original);
}
TEST(UnifiedIRTest, FaultRestoresBeforeLoadAndRetainsEarlierCommittedStore) {
  std::vector<uint32_t> words{0x91000400, 0xf9000020, 0xf9400040, 0x91000400};
  auto b = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(b.region);
  GuestState state;
  for (unsigned i = 0; i < kStateSlots; ++i)
    state.slots[i] = {i + 100u, SlotType(i) == Type::kV128 ? i + 200u : 0};
  state.slots[1].low = 0x1000;
  state.slots[2].low = 0x1040;
  const auto old = state;
  BoundedMemory memory;
  auto result = Execute(*b.region, state, memory);
  EXPECT_EQ(result.status, ExecuteStatus::kMemoryFault);
  EXPECT_EQ(result.fault_address, 0x1040u);
  EXPECT_EQ(state.pc, 0x4008u);
  EXPECT_EQ(state.slots[0].low, 101u);
  for (unsigned i = 1; i < kStateSlots; ++i) EXPECT_TRUE(state.slots[i] == old.slots[i]);
  uint64_t stored = 0;
  ASSERT_TRUE(memory.Load(0x1000, 8, stored));
  EXPECT_EQ(stored, 101u);
  // Retrying just the faulting instruction after resolving the address succeeds.
  state.slots[2].low = 0x1000;
  auto retry = BuildArm64Region(std::span(words).subspan(2), 0x4008);
  ASSERT_TRUE(retry.region);
  EXPECT_EQ(Execute(*retry.region, state, memory).status, ExecuteStatus::kExit);
  EXPECT_EQ(state.slots[0].low, 102u);
}
TEST(UnifiedIRTest, ScalarAccessWidthsNegativeOffsetsAndZeroDestination) {
  for (unsigned size = 0; size < 4; ++size) {
    // STUR x0/w0, [x1, #-1]; LDUR x2/w2, [x1, #-1]; load to ZR still faults.
    std::vector<uint32_t> words{(size << 30) | 0x381ff020u, (size << 30) | 0x385ff022u};
    auto b = BuildArm64Region(words, 0x4000);
    ASSERT_TRUE(b.region);
    GuestState state;
    state.slots[0].low = 0xfedcba9876543210;
    state.slots[1].low = 0x1001;
    BoundedMemory memory;
    EXPECT_EQ(Execute(*b.region, state, memory).status, ExecuteStatus::kExit);
    const unsigned bits = (1u << size) * 8;
    EXPECT_EQ(state.slots[2].low,
              state.slots[0].low & (bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1));
  }
  const uint32_t word = 0xf940003f;
  auto b = BuildArm64Region(std::span(&word, 1), 0x4000);
  ASSERT_TRUE(b.region);
  GuestState state;
  BoundedMemory memory;
  EXPECT_EQ(Execute(*b.region, state, memory).status, ExecuteStatus::kMemoryFault);
}
TEST(UnifiedIRTest, TypedVectorLanesMemoryAndMalformedGraphs) {
  CheckInterpreter({0x4e181c00, 0x4e183c02, 0x4e080c43, 0x0e010404}, 256);
  const uint32_t words[]{0x4e181c00, 0x3cc10420, 0x3c800020};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  unsigned insert = 0, load = 0, store = 0;
  const auto& nodes = built.region->blocks[1].nodes;
  for (unsigned i = 0; i < nodes.size(); ++i) {
    if (nodes[i].op == Op::kVectorInsert) insert = i;
    if (nodes[i].op == Op::kVectorLoad) load = i;
    if (nodes[i].op == Op::kVectorStore) store = i;
  }
  for (unsigned mutation = 0; mutation < 7; ++mutation) {
    auto bad = *built.region;
    auto& n = bad.blocks[1].nodes;
    switch (mutation) {
      case 0:
        n[insert].immediate = 24;
        break;
      case 1:
        n[insert].shift = 2;
        break;
      case 2:
        n[insert].inputs[0] = bad.blocks[1].parameters[0];
        break;
      case 3:
        n[load].access_bytes = 32;
        break;
      case 4:
        n[load].width = 64;
        break;
      case 5:
        n[store].inputs[1] = bad.blocks[1].parameters[0];
        break;
      case 6:
        n[load].signed_load = true;
        break;
    }
    EXPECT_TRUE(Verify(bad)) << mutation;
  }
  // Only the upper Q half faults. Prior lane insertion survives, and post-index
  // writeback plus the new Q destination are both withheld.
  BoundedMemory memory;
  GuestState state;
  state.slots[0].low = 0x12345678;
  state.slots[1].low = memory.base + memory.bytes.size() - 8;
  state.slots[32] = {0xfedcba98, 0x11111111};
  const auto address = state.slots[1].low;
  auto result = Execute(*built.region, state, memory);
  EXPECT_EQ(result.status, ExecuteStatus::kMemoryFault);
  EXPECT_EQ(result.fault_address, memory.base + memory.bytes.size());
  EXPECT_EQ(state.slots[1].low, address);
  EXPECT_EQ(state.slots[32].low, 0xfedcba98u);
  EXPECT_EQ(state.slots[32].high, 0x12345678u);
  EXPECT_EQ(state.pc, 0x4004u);
}
TEST(UnifiedIRTest, VerifierRejectsBadDominanceTypesEffectsAndSnapshots) {
  const std::array<uint32_t, 3> words{0xf9400020, 0xf9000020, 0x91000400};
  auto b = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(b.region);
  const auto original = *b.region;
  auto broken = original;
  broken.blocks[1].nodes.back().inputs[0] = broken.blocks[0].parameters[0];
  EXPECT_TRUE(Verify(broken));
  broken = original;
  broken.values[broken.blocks[1].parameters[0]].type = Type::kV128;
  EXPECT_TRUE(Verify(broken));
  broken = original;
  for (auto& n : broken.blocks[1].nodes)
    if (n.op == Op::kStore) n.memory_in = broken.blocks[1].parameters[kMemorySlot];
  EXPECT_TRUE(Verify(broken));
  broken = original;
  broken.snapshots[0].values[0] = broken.blocks[1].nodes.back().output;
  EXPECT_TRUE(Verify(broken));
  broken = original;
  broken.snapshots[0].pc += 4;
  EXPECT_TRUE(Verify(broken));
  broken = original;
  broken.blocks[1].successors[0].arguments[kMemorySlot] = broken.blocks[1].parameters[kMemorySlot];
  EXPECT_TRUE(Verify(broken));
  GuestState state;
  state.slots[0].low = 77;
  const auto old = state;
  BoundedMemory memory;
  EXPECT_EQ(Execute(broken, state, memory).status, ExecuteStatus::kInvalidIR);
  EXPECT_TRUE(state == old);
}
TEST(UnifiedIRTest, BarrierEffectsStayOrderedBetweenMemoryOperations) {
  class OrderedMemory : public Memory {
   public:
    uint64_t value = 0;
    std::vector<unsigned> events;
    bool Load(uint64_t, unsigned, uint64_t& v) override {
      events.push_back(2);
      v = value;
      return true;
    }
    bool Store(uint64_t, unsigned, uint64_t v) override {
      events.push_back(1);
      value = v;
      return true;
    }
    void Barrier(unsigned kind, unsigned option) override {
      events.push_back(10 + kind);
      EXPECT_EQ(option, 15u);
    }
  } memory;
  const uint32_t words[]{0xf9000020, 0xd5033fbf, 0xf9400022, 0xd5033f9f, 0xd5033fdf};
  auto ir = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(ir.region);
  ASSERT_FALSE(Verify(*ir.region));
  GuestState state;
  state.slots[0].low = 123;
  state.slots[1].low = 0x1000;
  ASSERT_EQ(Execute(*ir.region, state, memory).status, ExecuteStatus::kExit);
  EXPECT_EQ(state.slots[2].low, 123u);
  EXPECT_EQ(memory.events, (std::vector<unsigned>{1, 11, 2, 10, 12}));
  for (auto& node : ir.region->blocks[1].nodes)
    if (node.op == Op::kBarrier) {
      auto saved = node;
      node.immediate = 16;
      EXPECT_TRUE(Verify(*ir.region));
      node = saved;
      node.shift = 3;
      EXPECT_TRUE(Verify(*ir.region));
      node = saved;
      node.memory_in = kInvalid;
      EXPECT_TRUE(Verify(*ir.region));
      node = saved;
      node.snapshot = 0;
      EXPECT_TRUE(Verify(*ir.region));
      node = saved;
    }
}
TEST(UnifiedIRTest, PairFaultSnapshotsDeferRegistersButKeepCommittedMemory) {
  for (bool load : {false, true})
    for (unsigned mode : {1u, 2u, 3u}) {
      uint32_t op =
          0xa8000000u | (mode << 23) | (unsigned(load) << 22) | (1u << 15) | (1u << 10) | (2u << 5);
      std::vector<uint32_t> words{0x91000400, op, 0x91000400, 0xd503201f};
      auto ir = BuildArm64Region(words, 0x4000);
      ASSERT_TRUE(ir.region);
      ASSERT_FALSE(Verify(*ir.region));
      BoundedMemory mem;
      mem.bytes.fill(0xab);
      GuestState state;
      state.slots[0].low = 100;
      state.slots[1].low = 200;
      const uint64_t base = mem.base + 56 - (mode == 1 ? 0 : 8);
      state.slots[2].low = base;
      auto result = Execute(*ir.region, state, mem);
      EXPECT_EQ(result.status, ExecuteStatus::kMemoryFault);
      EXPECT_EQ(result.fault_address, mem.base + 64);
      EXPECT_EQ(state.pc, 0x4004u);
      EXPECT_EQ(state.slots[0].low, 101u);
      EXPECT_EQ(state.slots[1].low, 200u);
      EXPECT_EQ(state.slots[2].low, base);
      uint64_t first;
      ASSERT_TRUE(mem.Load(mem.base + 56, 8, first));
      EXPECT_EQ(first, load ? 0xababababababababULL : 101u);
    }
}

TEST(UnifiedIRTest, FloatingPointHasIndependentResultAndOrderedStatusWithRecovery) {
  const std::array<uint32_t, 4> words{0x6e22dc20, 0x4e22cc20, 0xf9400020, 0xd53b4423};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  const auto& r = *built.region;
  ASSERT_FALSE(Verify(r));
  const auto& nodes = r.blocks[1].nodes;
  ASSERT_EQ(nodes[0].op, Op::kFloat);
  ASSERT_EQ(nodes[1].op, Op::kFloat);
  EXPECT_EQ(nodes[1].fpsr_in, nodes[0].fpsr_out);
  EXPECT_EQ(r.snapshots[0].values[kFpsrSlot], nodes[1].fpsr_out);
  EXPECT_EQ(r.values[nodes[0].output].type, Type::kV128);
  EXPECT_EQ(r.values[nodes[0].fpsr_out].type, Type::kI64);
  const std::array<unsigned, 2> regs{4, 5};
  auto plan = AllocateNative(r, regs, regs);
  ASSERT_TRUE(plan);
  ASSERT_TRUE(plan->locations[nodes[1].fpsr_out]);
  EXPECT_TRUE(LowerRecovery(r, 0, plan->locations, 7, 100, 104, {32, 32, plan->spill_bytes}));
  auto invalid = r;
  invalid.blocks[1].nodes[1].fpsr_in = r.blocks[1].parameters[kFpsrSlot];
  EXPECT_TRUE(Verify(invalid));
  invalid = r;
  invalid.blocks[1].successors[0].arguments[kFpsrSlot] = r.blocks[1].parameters[kFpsrSlot];
  EXPECT_TRUE(Verify(invalid));
  invalid = r;
  invalid.blocks[1].nodes[0].fpsr_out = invalid.blocks[1].nodes[0].output;
  EXPECT_TRUE(Verify(invalid));
  GuestState state, saved;
  BoundedMemory memory;
  EXPECT_EQ(Execute(r, state, memory).status, ExecuteStatus::kUnsupportedFloatingPoint);
  EXPECT_EQ(state, saved);  // Never silently use host C++ float semantics.
}

TEST(UnifiedIRTest, FpControlStatusWritesAreExplicitAndSnapshotsCannotUseStaleValues) {
  const std::array<uint32_t, 4> words{0xd51b4400, 0xd51b4421, 0xf9400043, 0xd53b4404};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  const auto& r = *built.region;
  ASSERT_FALSE(Verify(r));
  GuestState state;
  state.slots[0].low = 0xdeadbeef03c00000ULL;
  state.slots[1].low = 0xdeadbeef08000093ULL;
  BoundedMemory memory;
  state.slots[2].low = memory.base + 64;
  EXPECT_EQ(Execute(r, state, memory).status, ExecuteStatus::kMemoryFault);
  EXPECT_EQ(state.slots[kFpcrSlot].low, 0x03c00000u);
  EXPECT_EQ(state.slots[kFpsrSlot].low, 0x08000093u);
  auto bad = r;
  bad.snapshots[0].values[kFpcrSlot] = r.blocks[1].parameters[kFpcrSlot];
  EXPECT_TRUE(Verify(bad));
  bad = r;
  bad.snapshots[0].values[kFpsrSlot] = r.blocks[1].parameters[kFpsrSlot];
  EXPECT_TRUE(Verify(bad));
}

TEST(UnifiedIRTest, ScalarFusedUsesIndependentAddendAndRejectsInvalidShapes) {
  const std::array<uint32_t, 4> words{0x1f420c20, 0x1f620c20, 0x1f628c20, 0x1e6618a4};
  auto r = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(r.region);
  ASSERT_FALSE(Verify(*r.region));
  const auto& block = r.region->blocks[1];
  EXPECT_EQ(block.nodes[0].inputs[2], block.parameters[35]);
  EXPECT_FALSE(block.nodes[0].fp.negate_addend);
  EXPECT_TRUE(block.nodes[1].fp.negate_addend);
  EXPECT_EQ(block.nodes[1].fp.operation, FpOperation::kFms);
  EXPECT_EQ(block.nodes[2].fp.operation, FpOperation::kFma);
  EXPECT_EQ(block.nodes[3].fp.operation, FpOperation::kDiv);
  auto bad = *r.region;
  bad.blocks[1].nodes[3].fp.negate_addend = true;
  EXPECT_TRUE(Verify(bad));
  for (uint32_t reserved : {0x1f820c20u, 0x1fc20c20u, 0x1ee21820u, 0x2e62fc20u})
    EXPECT_FALSE(SupportsArm64(reserved, 0x4000));
}
TEST(UnifiedIRTest, GeneralIntegerToFloatUsesTypedTransferAndRejectsBadScale) {
  const std::array<uint32_t, 1> words{0x9e030020};  // UCVTF S0,X1,#64.
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  const auto& r = *built.region;
  ASSERT_FALSE(Verify(r));
  const auto& block = r.blocks[1];
  ASSERT_EQ(block.nodes.size(), 2u);
  EXPECT_EQ(block.nodes[0].op, Op::kVectorSplat);
  EXPECT_EQ(block.nodes[0].inputs[0], block.parameters[1]);
  EXPECT_EQ(block.nodes[1].inputs[0], block.nodes[0].output);
  EXPECT_TRUE(block.nodes[1].fp.from_general);
  EXPECT_EQ(block.nodes[1].fp.int_width, 64u);
  EXPECT_EQ(block.nodes[1].fp.fractional, 64u);
  auto bad = r;
  bad.blocks[1].nodes[1].fp.int_width = 32;
  EXPECT_TRUE(Verify(bad));
  bad = r;
  bad.blocks[1].nodes[1].fp.lanes = 2;
  EXPECT_TRUE(Verify(bad));
  bad = r;
  bad.blocks[1].nodes[1].fp.operation = FpOperation::kDiv;
  EXPECT_TRUE(Verify(bad));
  for (uint32_t invalid : {0x1e020020u, 0x1ea20020u, 0x1ee20020u, 0x9ea30020u})
    EXPECT_FALSE(SupportsArm64(invalid, 0x4000));
}
TEST(UnifiedIRTest, PrecisionConversionKeepsOldHalfAndRejectsInvalidLayouts) {
  const std::array<uint32_t, 1> words{0x4e616820};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  const auto& r = *built.region;
  ASSERT_FALSE(Verify(r));
  const auto& n = r.blocks[1].nodes[0];
  EXPECT_EQ(n.fp.operation, FpOperation::kConvert);
  EXPECT_EQ(n.width, 64u);
  EXPECT_EQ(n.fp.output_width, 32u);
  EXPECT_TRUE(n.fp.high);
  EXPECT_EQ(n.inputs[2], r.blocks[1].parameters[32]);
  auto bad = r;
  bad.blocks[1].nodes[0].fp.output_width = 16;
  EXPECT_TRUE(Verify(bad));
  bad = r;
  bad.blocks[1].nodes[0].fp.lanes = 1;
  EXPECT_TRUE(Verify(bad));
  bad = r;
  bad.blocks[1].nodes[0].fp.operation = FpOperation::kMul;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, FpCompareHasIndependentIntegerFlagsAndStatusResults) {
  const std::array<uint32_t, 4> words{0x1e222020, 0x1e240478, 0x1e664ca0, 0xf9400149};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  const auto& r = *built.region;
  ASSERT_FALSE(Verify(r));
  const auto& block = r.blocks[1];
  EXPECT_EQ(block.nodes[0].fp.operation, FpOperation::kCompareFlags);
  EXPECT_EQ(r.values[block.nodes[0].output].type, Type::kI64);
  EXPECT_EQ(r.values[block.nodes[0].fpsr_out].type, Type::kI64);
  auto bad = r;
  bad.blocks[1].nodes[0].fp.general = false;
  EXPECT_TRUE(Verify(bad));
  bad = r;
  bad.blocks[1].nodes[0].fp.fallback_nzcv = 16;
  EXPECT_TRUE(Verify(bad));
  for (uint32_t reserved : {0x1ee22020u, 0x1e222028u, 0x1ee20c20u})
    EXPECT_FALSE(SupportsArm64(reserved, 0x4000));
}
TEST(UnifiedIRTest, FixedIntegerConversionValidatesPrecisionScaleAndRounding) {
  const std::array<uint32_t, 1> words{0x9e590020};  // FCVTZU X0,D1,#64.
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  const auto& r = *built.region;
  ASSERT_FALSE(Verify(r));
  const auto& n = r.blocks[1].nodes[0];
  EXPECT_EQ(n.op, Op::kFloat);
  EXPECT_TRUE(n.fp.general);
  EXPECT_EQ(n.fp.int_width, 64u);
  EXPECT_EQ(n.fp.fractional, 64u);
  EXPECT_EQ(n.fp.rounding, 3u);
  auto bad = r;
  bad.blocks[1].nodes[0].fp.int_width = 32;
  EXPECT_TRUE(Verify(bad));
  bad = r;
  bad.blocks[1].nodes[0].fp.rounding = 0;
  EXPECT_TRUE(Verify(bad));
  bad = r;
  bad.blocks[1].nodes[0].fp.fractional = 65;
  EXPECT_TRUE(Verify(bad));
  for (uint32_t invalid : {0x1e180020u, 0x1ed8fc20u, 0x0f40fc20u, 0x0f10fc20u})
    EXPECT_FALSE(SupportsArm64(invalid, 0x4000)) << std::hex << invalid;
  // Q=0 scalar shift-shaped bits instead encode valid FNMSUB S0,S1,S0,S31.
  EXPECT_TRUE(SupportsArm64(0x1f20fc20u, 0x4000));
}
TEST(UnifiedIRTest, FpReductionIsOneAtomicStatusEffectAndRejectsOtherModes) {
  const std::array<uint32_t, 1> words{0x6e30f820};
  auto b = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(b.region);
  ASSERT_FALSE(Verify(*b.region));
  const auto& n = b.region->blocks[1].nodes[0];
  EXPECT_TRUE(n.fp.reduction);
  EXPECT_EQ(n.fp.lanes, 1u);
  EXPECT_EQ(n.width, 32u);
  auto bad = *b.region;
  bad.blocks[1].nodes[0].fp.pair = true;
  EXPECT_TRUE(Verify(bad));
  bad = *b.region;
  bad.blocks[1].nodes[0].width = 64;
  EXPECT_TRUE(Verify(bad));
  bad = *b.region;
  bad.blocks[1].nodes[0].fp.operation = FpOperation::kAdd;
  EXPECT_TRUE(Verify(bad));
  for (uint32_t invalid : {0x2f00f400u, 0x1ea01000u}) EXPECT_FALSE(SupportsArm64(invalid, 0x4000));
}
TEST(UnifiedIRTest, StructureMemoryRejectsReservedFormsAndDelaysDestinationPublication) {
  // LD4 V30.16B..V1.16B,[X2],#64: one snapshot per byte; none publishes partial vectors.
  const std::array<uint32_t, 1> words{0x4cdf005e};
  auto b = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(b.region);
  ASSERT_FALSE(Verify(*b.region));
  ASSERT_EQ(b.region->snapshots.size(), 64u);
  for (const auto& snapshot : b.region->snapshots)
    for (unsigned i = 0; i < kStateSlots; ++i)
      EXPECT_EQ(snapshot.values[i], b.region->blocks[1].parameters[i]);
  for (uint32_t invalid : {0x0c600000u,
                           0x0c401000u,
                           0x0c400c00u,
                           0x0d404400u,
                           0x0d408800u,
                           0x0d409400u,
                           0x0d40d000u,
                           0x0d00c000u})
    EXPECT_FALSE(SupportsArm64(invalid, 0x4000)) << std::hex << invalid;
}
TEST(UnifiedIRTest, IntegerVectorNodesRemainTypedAndRejectUnsafeMetadata) {
  const std::array<uint32_t, 1> words{0x4e228420};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  const auto& n = built.region->blocks[1].nodes[0];
  EXPECT_EQ(n.op, Op::kVectorAlu);
  EXPECT_EQ(n.vector_op, VectorOperation::kAdd);
  EXPECT_EQ(n.immediate, 8u);
  EXPECT_EQ(n.width, 128u);
  EXPECT_EQ(n.fpsr_out, kInvalid);
  auto bad = *built.region;
  bad.blocks[1].nodes[0].immediate = 7;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].vector_op = VectorOperation::kNone;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].vector_op = VectorOperation::kClz;
  bad.blocks[1].nodes[0].immediate = 64;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].vector_op = VectorOperation::kShl;
  bad.blocks[1].nodes[0].shift = 8;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].vector_op = VectorOperation::kZip1;
  bad.blocks[1].nodes[0].width = 64;
  bad.blocks[1].nodes[0].immediate = 64;
  EXPECT_TRUE(Verify(bad));
  for (uint32_t invalid : {0x0ee28420u, 0x4ee29c20u, 0x4ee04820u, 0x2e000420u})
    EXPECT_FALSE(SupportsArm64(invalid, 0x4000)) << std::hex << invalid;
}
TEST(UnifiedIRTest, IntegerVectorSaturationHasOrderedStatusAndNoFpControl) {
  const std::array<uint32_t, 2> words{0x5e220c20, 0x7e203820};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  auto& nodes = built.region->blocks[1].nodes;
  ASSERT_EQ(nodes.size(), 2u);
  EXPECT_EQ(nodes[0].width, 8u);
  EXPECT_EQ(nodes[0].fpsr_in, built.region->blocks[1].parameters[kFpsrSlot]);
  EXPECT_EQ(nodes[1].fpsr_in, nodes[0].fpsr_out);
  EXPECT_EQ(nodes[0].fpcr_in, kInvalid);
  auto bad = *built.region;
  bad.blocks[1].nodes[0].fpsr_in = kInvalid;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[1].fpsr_in = bad.blocks[1].parameters[kFpsrSlot];
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].fpsr_out = kInvalid;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].fpcr_in = bad.blocks[1].parameters[kFpcrSlot];
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].immediate = 16;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].vector_op = VectorOperation::kAdd;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorReductionRejectsWrongLaneCounts) {
  const std::array<uint32_t, 1> words{0x4e31b820};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  const auto& n = built.region->blocks[1].nodes[0];
  EXPECT_EQ(n.vector_op, VectorOperation::kAddv);
  auto bad = *built.region;
  bad.blocks[1].nodes[0].width = 64;
  bad.blocks[1].nodes[0].immediate = 64;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].vector_op = VectorOperation::kSmaxv;
  bad.blocks[1].nodes[0].immediate = 64;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].vector_op = VectorOperation::kShsub;
  bad.blocks[1].nodes[0].immediate = 64;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorWideNarrowRejectsInvalidElementWidthsAndShifts) {
  const std::array<uint32_t, 1> words{0x0e228020};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  EXPECT_EQ(built.region->blocks[1].nodes[0].vector_op, VectorOperation::kSmlal);
  auto bad = *built.region;
  bad.blocks[1].nodes[0].immediate = 64;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].width = 64;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].shift = 1;
  EXPECT_TRUE(Verify(bad));
  const std::array<uint32_t, 1> narrow{0x4f088c20};
  built = BuildArm64Region(narrow, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  EXPECT_EQ(built.region->blocks[1].nodes[0].vector_op, VectorOperation::kRshrn2);
  bad = *built.region;
  bad.blocks[1].nodes[0].shift = 0;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].width = 64;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorSaturatingNarrowScalarShapeAndStatusAreVerified) {
  const std::array<uint32_t, 1> words{0x5e214820};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  const auto& n = built.region->blocks[1].nodes[0];
  EXPECT_EQ(n.vector_op, VectorOperation::kSqxtn);
  EXPECT_EQ(n.width, 8u);
  EXPECT_NE(n.fpsr_out, kInvalid);
  auto bad = *built.region;
  bad.blocks[1].nodes[0].width = 16;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].vector_op = VectorOperation::kSqxtn2;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].shift = 1;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].fpsr_in = kInvalid;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorLongPairAndHighNarrowRejectInvalidShapes) {
  const std::array<uint32_t, 1> words{0x0e202820};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  EXPECT_TRUE(VectorPairLong(built.region->blocks[1].nodes[0].vector_op));
  auto bad = *built.region;
  bad.blocks[1].nodes[0].immediate = 64;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].vector_op = VectorOperation::kSaddlv;
  bad.blocks[1].nodes[0].immediate = 32;
  EXPECT_TRUE(Verify(bad));
  const std::array<uint32_t, 1> hn{0x0e224020};
  built = BuildArm64Region(hn, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  EXPECT_TRUE(VectorHighNarrow(built.region->blocks[1].nodes[0].vector_op));
  bad = *built.region;
  bad.blocks[1].nodes[0].shift = 1;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorModifiedImmediateReadModifyWriteUsesTypedNodes) {
  const std::array<uint32_t, 1> words{0x4f001420};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  const auto& nodes = built.region->blocks[1].nodes;
  ASSERT_EQ(nodes.back().op, Op::kVectorAlu);
  EXPECT_EQ(nodes.back().vector_op, VectorOperation::kOr);
  EXPECT_EQ(nodes.back().inputs[0], built.region->blocks[1].parameters[32]);
  EXPECT_EQ(nodes.back().fpsr_out, kInvalid);
  for (uint32_t reserved : {0x2f00f400u, 0x0f000c00u, 0x8f000400u})
    EXPECT_FALSE(SupportsArm64(reserved, 0x4000));
}
TEST(UnifiedIRTest, IntegerVectorIndexedMultiplyBroadcastIsTypedAndRejectsInvalidLane) {
  const std::array<uint32_t, 1> words{0x4f7f2800};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  const auto& nodes = built.region->blocks[1].nodes;
  ASSERT_EQ(nodes.size(), 2u);
  EXPECT_EQ(nodes[0].op, Op::kVectorBroadcast);
  EXPECT_EQ(nodes[0].immediate, 16u);
  EXPECT_EQ(nodes[0].shift, 7u);
  EXPECT_EQ(nodes[0].inputs[0], built.region->blocks[1].parameters[47]);
  EXPECT_EQ(nodes[1].vector_op, VectorOperation::kSmlal2);
  EXPECT_EQ(nodes[1].inputs[1], nodes[0].output);
  auto bad = *built.region;
  bad.blocks[1].nodes[0].shift = 8;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].inputs[0] = bad.blocks[1].parameters[0];
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].immediate = 0;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorSaturatingMultiplyHighRequiresHalfOrWordAndOrderedQc) {
  const std::array<uint32_t, 1> words{0x5e62b420};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  const auto& n = built.region->blocks[1].nodes[0];
  EXPECT_EQ(n.vector_op, VectorOperation::kSqdmulh);
  EXPECT_NE(n.fpsr_out, kInvalid);
  auto bad = *built.region;
  bad.blocks[1].nodes[0].immediate = 8;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].fpsr_in = bad.blocks[1].parameters[kFpcrSlot];
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorTableLookupHasBoundedTypedTables) {
  const std::array<uint32_t, 1> words{0x4e1f6000};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  auto bad = *built.region;
  unsigned tables = 0;
  for (auto& n : bad.blocks[1].nodes)
    if (n.vector_op == VectorOperation::kTable) {
      ++tables;
      n.shift = 17;
    }
  EXPECT_EQ(tables, 2u);
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  for (auto& n : bad.blocks[1].nodes)
    if (n.vector_op == VectorOperation::kTable) n.immediate = 16;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorDotRequiresWordsAndNoFpStatus) {
  const std::array<uint32_t, 1> words{0x4e829420};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  const auto& n = built.region->blocks[1].nodes[0];
  EXPECT_EQ(n.vector_op, VectorOperation::kSdot);
  EXPECT_EQ(n.fpsr_out, kInvalid);
  auto bad = *built.region;
  bad.blocks[1].nodes[0].immediate = 8;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].width = 32;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorTableSpillSpaceTracksPeakLivenessInsteadOfTotalDefinitions) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e1f6000u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x0e1f7000u | (r << 5) | r);
  words.push_back(0xf9400380);
  auto built = BuildArm64Region(words, 0x4000, 64);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  const std::array<unsigned, 15> regs{4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18};
  const auto plan = AllocateNative(*built.region, regs, regs);
  ASSERT_TRUE(plan);
  // Keep real spill pressure while allowing improved global allocation.
  EXPECT_GT(plan->spilled_values, 0u);
  EXPECT_LT(plan->spilled_values, 128u);
  EXPECT_LT(plan->spill_bytes, 1024u);
  // Independent per-point interference check: all assigned inputs, snapshot
  // values retain distinct slots before reads and after writes; dying operands
  // may share a result slot only across those two phases.
  for (const auto& block : built.region->blocks) {
    std::vector<int> last(built.region->values.size(), -1);
    auto use = [&](ValueId id, int point) {
      if (id != kInvalid) last[id] = std::max(last[id], point);
    };
    for (unsigned i = 0; i < block.nodes.size(); ++i) {
      const auto& n = block.nodes[i];
      if (!HasMemoryEffect(n.op) && (!plan->locations[n.output]) &&
          (n.fpsr_out == kInvalid || !plan->locations[n.fpsr_out]))
        continue;
      for (auto id : Inputs(n)) use(id, i);
      if (n.snapshot != kInvalid)
        for (unsigned s = 0; s < kStateSlots; ++s)
          use(built.region->snapshots[n.snapshot].values[s], i);
    }
    for (const auto& edge : block.successors)
      for (unsigned s = 0; s < kStateSlots; ++s) use(edge.arguments[s], block.nodes.size());
    use(block.condition, block.nodes.size());
    use(block.dynamic_target, block.nodes.size());
    for (unsigned phase = 0; phase <= block.nodes.size() * 2; ++phase) {
      const unsigned point = phase / 2;
      std::vector<ValueId> live;
      for (ValueId id = 0; id < built.region->values.size(); ++id) {
        const auto& value = built.region->values[id];
        const auto& loc = plan->locations[id];
        if (value.block != (&block - built.region->blocks.data()) ||
            value.definition * 2 + 1 > int(phase) || last[id] * 2 < int(phase) || !loc ||
            loc->kind != LocationKind::kSpill)
          continue;
        for (auto other : live) {
          const auto& previous = *plan->locations[other];
          const unsigned bytes = loc->type == Type::kV128 ? 16 : 8,
                         previous_bytes = previous.type == Type::kV128 ? 16 : 8;
          EXPECT_TRUE(loc->index + bytes <= previous.index ||
                      previous.index + previous_bytes <= loc->index)
              << point << ":" << id << "," << other;
        }
        live.push_back(id);
      }
    }
  }
}
TEST(UnifiedIRTest, IntegerVectorPolynomialRejectsInvalidWideShapes) {
  const std::array<uint32_t, 1> words{0x0ee2e020};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  EXPECT_EQ(built.region->blocks[1].nodes[0].vector_op, VectorOperation::kPmull);
  auto bad = *built.region;
  bad.blocks[1].nodes[0].immediate = 16;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[0].width = 64;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorAesSeparatesKeyXorAndRejectsPartialWidths) {
  const std::array<uint32_t, 1> words{0x4e284820};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  const auto& nodes = built.region->blocks[1].nodes;
  ASSERT_EQ(nodes.size(), 2u);
  EXPECT_EQ(nodes[0].vector_op, VectorOperation::kXor);
  EXPECT_EQ(nodes[1].vector_op, VectorOperation::kAesSubShift);
  EXPECT_EQ(nodes[0].inputs[0], built.region->blocks[1].parameters[33]);
  EXPECT_EQ(nodes[0].inputs[1], built.region->blocks[1].parameters[32]);
  auto bad = *built.region;
  bad.blocks[1].nodes[1].width = 64;
  EXPECT_TRUE(Verify(bad));
  bad = *built.region;
  bad.blocks[1].nodes[1].immediate = 16;
  EXPECT_TRUE(Verify(bad));
}
TEST(UnifiedIRTest, IntegerVectorShaRoundsLowerToWordSsaAndScalarClearsUnusedLanes) {
  const std::array<uint32_t, 1> words{0x5e024020};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  unsigned rotates = 0, adds = 0;
  for (const auto& n : built.region->blocks[1].nodes) {
    rotates += n.op == Op::kRor;
    adds += n.op == Op::kAdd;
    EXPECT_EQ(n.fpsr_out, kInvalid);
    EXPECT_FALSE(HasMemoryEffect(n.op));
    EXPECT_NE(n.op, Op::kFloat);
    if (n.op == Op::kRor || n.op == Op::kAdd || n.op == Op::kXor || n.op == Op::kAnd)
      EXPECT_EQ(n.width, 32u);
  }
  EXPECT_GT(rotates, 0u);
  EXPECT_GT(adds, 0u);
  const std::array<uint32_t, 1> scalar{0x5e280820};
  built = BuildArm64Region(scalar, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  EXPECT_EQ(built.region->blocks[1].nodes.back().op, Op::kVectorSplat);
  EXPECT_EQ(built.region->blocks[1].nodes.back().width, 64u);
}

TEST(UnifiedIRTest, IntegerCrcRejectsReservedWidthsAndMalformedMetadata) {
  for (uint32_t bad : {0x9ac04020u, 0x1ac04c20u, 0x2ee13820u, 0x6ee13820u})
    EXPECT_FALSE(BuildArm64Region(std::array<uint32_t, 1>{bad}, 0x4000).region);
  auto built = BuildArm64Region(std::array<uint32_t, 1>{0x9ac14c00u}, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  auto& n = built.region->blocks[1].nodes.back();
  ASSERT_EQ(n.op, Op::kCrc32);
  n.width = 64;
  EXPECT_TRUE(Verify(*built.region));
  n.width = 32;
  n.access_bytes = 3;
  EXPECT_TRUE(Verify(*built.region));
  n.access_bytes = 8;
  n.immediate = 2;
  EXPECT_TRUE(Verify(*built.region));
}

TEST(UnifiedIRTest, RuntimeTerminatorsExposeStateAndRejectMalformedEffects) {
  const std::array<uint32_t, 4> words{0x91000400, 0x91000421, 0x91000442, 0xd53be047};
  auto built = BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  auto& block = built.region->blocks[1];
  EXPECT_EQ(block.runtime, RuntimeOperation::kReadCounter);
  EXPECT_EQ(block.runtime_pc, 0x400cu);
  EXPECT_EQ(block.successors[0].target, kInvalid);
  auto saved = block.runtime_operand;
  block.runtime_operand = kInvalid;
  EXPECT_TRUE(Verify(*built.region));
  block.runtime_operand = saved;
  block.runtime_pc += 4;
  EXPECT_TRUE(Verify(*built.region));
  block.runtime_pc -= 4;
  GuestState state;
  BoundedMemory memory;
  EXPECT_EQ(Execute(*built.region, state, memory).status, ExecuteStatus::kRuntimeBoundary);
  EXPECT_EQ(state.pc, 0x400cu);
  EXPECT_EQ(state.slots[0].low, 1u);
}

TEST(UnifiedIRTest, OrderedMemoryBarriersAreOnTheCorrectSideOfAccess) {
  const std::array<uint32_t, 4> words{0xc89ffc20, 0xc8dffc62, 0xd503201f, 0xd503201f};
  auto r = BuildArm64Region(words, 0x1000);
  ASSERT_TRUE(r.region);
  ASSERT_FALSE(Verify(*r.region));
  std::vector<Op> effects;
  for (const auto& n : r.region->blocks[1].nodes)
    if (HasMemoryEffect(n.op)) effects.push_back(n.op);
  const std::vector<Op> expected{Op::kBarrier, Op::kStore, Op::kLoad, Op::kBarrier};
  EXPECT_EQ(effects, expected);
}
TEST(UnifiedIRTest, MemoryTagBlockEncodingsRejectReservedImmediate) {
  for (unsigned opc : {0u, 2u, 3u}) EXPECT_FALSE(SupportsArm64(0xd9201000u | (opc << 22), 0x1000));
  EXPECT_TRUE(SupportsArm64(0xd9601000u, 0x1000));
}

TEST(UnifiedIRTest, AtomicEffectsRequireSnapshotWidthAndOrderedMemoryChain) {
  const std::array<uint32_t, 4> words{0xf8210002, 0xc8a27c01, 0xd503201f, 0xd503201f};
  auto built = BuildArm64Region(words, 0x1000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  auto& nodes = built.region->blocks[1].nodes;
  for (auto& n : nodes)
    if (n.op == Op::kAtomic) {
      auto saved = n;
      n.snapshot = kInvalid;
      EXPECT_TRUE(Verify(*built.region));
      n = saved;
      n.access_bytes = 16;
      EXPECT_TRUE(Verify(*built.region));
      n = saved;
      n.immediate = 6;
      EXPECT_TRUE(Verify(*built.region));
      n = saved;
      n.shift = 4;
      EXPECT_TRUE(Verify(*built.region));
      n = saved;
      n.inputs[2] = kInvalid;
      EXPECT_TRUE(Verify(*built.region));
      n = saved;
    }
}

TEST(UnifiedIRTest, ExclusiveMonitorInputsAndRecoveryAreExplicit) {
  const std::array<uint32_t, 4> words{0xc85f7c01, 0x91000421, 0xc8027c01, 0xd5033f5f};
  auto built = BuildArm64Region(words, 0x1000);
  ASSERT_TRUE(built.region);
  ASSERT_FALSE(Verify(*built.region));
  for (auto& n : built.region->blocks[1].nodes)
    if (n.op == Op::kStoreExclusive) {
      EXPECT_EQ(built.region->snapshots[n.snapshot].values[kReservationAddressSlot],
                n.reservation_in[0]);
      const auto saved = n.reservation_in;
      n.reservation_in[0] = kInvalid;
      EXPECT_TRUE(Verify(*built.region));
      n.reservation_in = saved;
    }
  const std::array<uint32_t, 4> ordered{0xc8dffc01, 0xc89ffc01, 0xd503201f, 0xd503201f};
  auto plain = BuildArm64Region(ordered, 0x2000);
  ASSERT_TRUE(plain.region);
  const auto& block = plain.region->blocks[1];
  EXPECT_EQ(block.successors[0].arguments[kReservationAddressSlot],
            block.parameters[kReservationAddressSlot]);
}
}  // namespace
}  // namespace berberis::opt
