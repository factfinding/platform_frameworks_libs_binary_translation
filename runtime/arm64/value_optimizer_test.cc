// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdint>
#include <vector>

#include "berberis/lite_translator/arm64_extended_value_ir.h"
#include "gtest/gtest.h"

namespace berberis::arm64 {
namespace {
using Registers = std::array<uint64_t, 32>;

uint64_t Next(uint64_t& state) {
  state ^= state << 13;
  state ^= state >> 7;
  return state ^= state << 17;
}

// Integer semantics for checking optimized dataflow; independent of allocation
// and expression-table identities. Unsigned operations implement wraparound.
uint64_t Evaluate(const IntegerIRInsn& x, uint64_t a, uint64_t b) {
  uint64_t result = 0;
  switch (x.op) {
    case IntegerIROp::kConstant:
      result = x.immediate;
      break;
    case IntegerIROp::kAddImmediate:
      result = a + x.immediate;
      break;
    case IntegerIROp::kInsert16:
      result = (a & ~(UINT64_C(0xffff) << x.shift)) | x.immediate;
      break;
    case IntegerIROp::kShiftImmediate:
      result = IntegerIRShift(a, x.shift_type, x.shift, x.is_64bit);
      break;
    case IntegerIROp::kRegister:
      b = IntegerIRShift(b, x.shift_type, x.shift, x.is_64bit);
      if (x.invert) b = ~b;
      if (!x.logical)
        result = x.opcode ? a - b : a + b;
      else if (x.opcode == 0)
        result = a & b;
      else if (x.opcode == 1)
        result = a | b;
      else
        result = a ^ b;
      break;
    default:
      ADD_FAILURE() << "Non-integer expression";
  }
  return x.is_64bit ? result : result & UINT32_MAX;
}

Registers RunLinear(const std::vector<IntegerIRInsn>& code, Registers regs) {
  for (const auto& x : code) {
    const auto a = x.src == 31 && x.op != IntegerIROp::kAddImmediate ? 0 : regs[x.src];
    const auto b = x.src2 == 31 ? 0 : regs[x.src2];
    const auto value = Evaluate(x, a, b);
    if (x.dst != 31 || x.dst_is_sp) regs[x.dst] = value;
  }
  return regs;
}

std::vector<IntegerIRInsn> Decode(const std::vector<uint32_t>& words) {
  std::vector<IntegerIRInsn> code;
  for (unsigned i = 0; i < words.size(); ++i) {
    auto x = DecodeIntegerIR(words[i], 0x1000 + 4 * i, true, false, true);
    code.push_back(x.value_or(
        IntegerIRInsn{.pc = 0x1000 + 4 * i, .op = IntegerIROp::kLite, .original_code = words[i]}));
  }
  return code;
}

TEST(ValueOptimizerTest, CommonExpressionsRetainWidthSpZeroAndOperandVersions) {
  auto code = Decode({0x8b020c20,
                      0x8b020c23,
                      0x91000421,
                      0x8b020c24,
                      0x0b020c25,
                      0x0b020c26,
                      0x910043e7,
                      0x910043e8,
                      0x910007ff,
                      0x910043e9,
                      0x8b1f03ea});
  auto optimized = code;
  EXPECT_GE(EliminateCommonIntegerExpressions(optimized), 3u);
  uint64_t seed = 0x982713abcdef;
  for (unsigned trial = 0; trial < 1000; ++trial) {
    Registers regs;
    for (auto& value : regs) value = Next(seed);
    EXPECT_EQ(RunLinear(code, regs), RunLinear(optimized, regs));
  }
}

TEST(ValueOptimizerTest, RandomExpressionsAndOverwritesPreserveAllArchitecturalResults) {
  uint64_t seed = 0x51ab2356879;
  unsigned removed = 0;
  for (unsigned program = 0; program < 2000; ++program) {
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 48; ++i) {
      uint32_t word;
      if (!words.empty() && Next(seed) % 3 == 0)
        word = (words[Next(seed) % words.size()] & ~31u) | (Next(seed) % 32);
      else {
        const bool wide = Next(seed) & 1;
        word = 0x0a000000u | (uint32_t(wide) << 31) | ((Next(seed) % 3) << 29) |
               ((Next(seed) % 4) << 22) | ((Next(seed) & 1) << 21) | ((Next(seed) % 32) << 16) |
               ((Next(seed) % (wide ? 64 : 32)) << 10) | ((Next(seed) % 32) << 5) |
               (Next(seed) % 32);
      }
      words.push_back(word);
    }
    auto code = Decode(words), optimized = code;
    removed += EliminateCommonIntegerExpressions(optimized);
    Registers regs;
    for (auto& value : regs) value = Next(seed);
    ASSERT_EQ(RunLinear(code, regs), RunLinear(optimized, regs)) << program;
  }
  EXPECT_GT(removed, 100u);
}

// Execute the allocated register schedule (including edge shuffles), checking
// the register contract separately from the LA64 machine-code emitter.
Registers RunPlan(const std::vector<IntegerIRInsn>& code,
                  Registers homes,
                  const ExtendedValuePlan* plan = nullptr) {
  std::array<uint64_t, 9> slots{};
  auto operand = [&](int id) { return id < 0 ? 0 : slots[plan->values[id].slot]; };
  if (plan) {
    for (const auto& v : plan->values)
      if (v.live && v.entry_input) slots[v.slot] = homes[v.home];
    for (unsigned i = 0; i < code.size(); ++i) {
      const auto& n = plan->nodes[i];
      if (n.invariant)
        slots[plan->values[n.result].slot] =
            Evaluate(code[i], operand(n.sources[0]), operand(n.sources[1]));
    }
  }
  unsigned index = 0, predecessor = UINT32_MAX;
  for (unsigned steps = 0; index < code.size(); ++steps) {
    if (steps > 2000) {
      ADD_FAILURE() << "Loop did not terminate";
      break;
    }
    const auto& x = code[index];
    const auto control = DecodeValueControl(x);
    if (plan) {
      const auto previous = slots;
      for (const auto& phi : plan->phis) {
        const auto& v = plan->values[phi.value];
        if (!v.live || v.materialize != static_cast<int>(index)) continue;
        for (auto [edge, source] : phi.predecessors)
          if (edge == predecessor) slots[v.slot] = previous[plan->values[source].slot];
      }
      for (const auto& v : plan->values)
        if (v.live && !v.edge_phi && v.input >= 0 && !v.entry_input &&
            v.first == static_cast<int>(index))
          slots[v.slot] = homes[v.home];
    }
    if (control == ValueControl::kConditional) {
      const uint64_t value =
          plan ? operand(plan->nodes[index].sources[0]) : homes[x.original_code & 31];
      const bool bit_branch = (x.original_code & 0x7e000000u) == 0x36000000u;
      const unsigned bit = ((x.original_code >> 26) & 32) | ((x.original_code >> 19) & 31);
      const uint64_t tested = bit_branch                ? ((value >> bit) & 1)
                              : (x.original_code >> 31) ? value
                                                        : value & UINT32_MAX;
      const bool taken = (x.original_code & (1u << 24)) ? tested != 0 : tested == 0;
      if (taken) {
        unsigned target = (ValueBranchTarget(x) - code[0].pc) / 4;
        if (plan && target == 0) {
          auto previous = slots;
          for (auto [entry, source] : plan->loop_moves)
            if (plan->values[entry].live)
              slots[plan->values[entry].slot] = previous[plan->values[source].slot];
        }
        predecessor = index;
        index = target;
        continue;
      }
    } else if (plan) {
      const auto& n = plan->nodes[index];
      if (n.result >= 0 && plan->values[n.result].live) {
        auto& result = slots[plan->values[n.result].slot];
        if (!n.invariant) result = Evaluate(x, operand(n.sources[0]), operand(n.sources[1]));
        if (n.publish) homes[n.destination] = result;
      }
    } else {
      const auto a = x.src == 31 && x.op != IntegerIROp::kAddImmediate ? 0 : homes[x.src];
      const auto value = Evaluate(x, a, x.src2 == 31 ? 0 : homes[x.src2]);
      if (x.dst != 31 || x.dst_is_sp) homes[x.dst] = value;
    }
    predecessor = index;
    ++index;
  }
  return homes;
}

TEST(ValueOptimizerTest, JoinedLoopAndInvariantSchedulesMatchOriginalControlFlow) {
  const auto code = Decode({0x8b160eb5,    // x21 = x21 + x22<<3: loop carried
                            0x8b140e77,    // x23 = x19 + x20<<3: invariant
                            0xb400008a,    // cbz x10,+16
                            0x91000400,    // x0 += 1
                            0x91000401,    // x1 = x0 + 1
                            0x91000800,    // x0 += 2
                            0x8b010002,    // x2 = x0 + x1: joined versions
                            0xd1000529,    // x9 -= 1
                            0xb5ffff09});  // cbnz x9,loop
  for (bool fast : {false, true}) {
    auto plan = BuildExtendedValuePlan(code, true, fast);
    ASSERT_TRUE(plan.allocated);
    EXPECT_TRUE(plan.loop && plan.forward);
    EXPECT_GT(plan.invariants, 0u);
    uint64_t seed = 0xa35bbcc87;
    for (unsigned trial = 0; trial < 1000; ++trial) {
      Registers regs;
      for (auto& value : regs) value = Next(seed);
      regs[9] = trial % 9 + 1;
      regs[10] = trial % 2;
      ASSERT_EQ(RunPlan(code, regs), RunPlan(code, regs, &plan)) << trial;
    }
  }
}

TEST(ValueOptimizerTest, RandomJoinedLoopSchedulesPreserveSkippedDefinitions) {
  uint64_t seed = 0x194abcd617;
  unsigned accepted = 0;
  for (unsigned trial = 0; trial < 1000; ++trial) {
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 18; ++i) {
      if (i == 3 || i == 10) words.push_back(0x36000089);  // alternate skip-three edges
      const unsigned rd = Next(seed) % 6, rn = Next(seed) % 6;
      words.push_back(0x91000000 | ((Next(seed) % 64) << 10) | (rn << 5) | rd);
    }
    words.push_back(0xd1000529);
    words.push_back(0xb5000009u | (((0u - words.size()) & 0x7ffff) << 5));
    auto code = Decode(words);
    auto plan = BuildExtendedValuePlan(code);
    if (!plan.allocated) continue;
    ++accepted;
    Registers regs;
    for (auto& value : regs) value = Next(seed);
    regs[9] = trial % 8 + 1;
    ASSERT_EQ(RunPlan(code, regs), RunPlan(code, regs, &plan)) << trial;
  }
  EXPECT_GT(accepted, 500u);
}

TEST(ValueOptimizerTest, CrossingSummaryHasIdenticalAllocationToLinearAnalysis) {
  const auto code = Decode({0x91000400,
                            0xf9400162,
                            0x91000403,
                            0x4e22cc20,
                            0x91000464,
                            0x91000485,
                            0xd1000529,
                            0xb5ffff29});
  auto fast = BuildExtendedValuePlan(code, true, true);
  auto slow = BuildExtendedValuePlan(code, true, false);
  ASSERT_EQ(fast.values.size(), slow.values.size());
  EXPECT_EQ(fast.allocated, slow.allocated);
  EXPECT_EQ(fast.fp_crossings, slow.fp_crossings);
  EXPECT_EQ(fast.memory_crossings, slow.memory_crossings);
  EXPECT_EQ(fast.branch_crossings, slow.branch_crossings);
  for (unsigned i = 0; i < fast.values.size(); ++i) {
    EXPECT_EQ(fast.values[i].allowed, slow.values[i].allowed);
    EXPECT_EQ(fast.values[i].slot, slow.values[i].slot);
  }
}
}  // namespace
}  // namespace berberis::arm64
