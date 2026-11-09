// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_VALUE_IR_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_VALUE_IR_H_

#include <algorithm>
#include <array>
#include <span>
#include <vector>

#include "berberis/lite_translator/arm64_integer_ir.h"

namespace berberis::arm64 {

// A single-entry, nonfaulting integer span. Every definition has its own value
// number, even when it overwrites the same architectural register. ZR is not a
// value; architectural slot 31 is exclusively SP. No FP, flags, memory, helpers
// or control edges may occur inside this plan.
inline bool IsValueIRInstruction(const IntegerIRInsn& insn) {
  switch (insn.op) {
    case IntegerIROp::kConstant:
    case IntegerIROp::kInsert16:
    case IntegerIROp::kAddImmediate:
    case IntegerIROp::kRegister:
    case IntegerIROp::kShiftImmediate:
    case IntegerIROp::kMultiply:
    case IntegerIROp::kBitfield:
      return true;
    default:
      return false;
  }
}

// Local value numbering over a single-entry span. Keys name operand versions,
// never just architectural register numbers. Memory remains ordered and loads
// invalidate their destination only. No memory or FP operation is eliminated.
inline unsigned EliminateCommonIntegerExpressions(std::span<IntegerIRInsn> insns) {
  unsigned candidates = 0;
  // Constant/ADD-immediate-only chains already have cheap lowering and value
  // forwarding. Ignore dead definitions as well: the value allocator removes
  // them without expression numbering. Two live nontrivial expressions admit
  // the span; most useful spans finish this prepass after just a few nodes.
  uint32_t live = UINT32_MAX;
  for (size_t i = insns.size(); i-- > 0;) {
    const auto& x = insns[i];
    if (!IsValueIRInstruction(x)) {
      live = UINT32_MAX;  // Effects may expose every architectural definition.
      continue;
    }
    if ((x.dst == 31 && !x.dst_is_sp) || !(live & (uint32_t{1} << x.dst))) continue;
    live &= ~(uint32_t{1} << x.dst);
    if (x.op != IntegerIROp::kConstant && (x.src != 31 || x.op == IntegerIROp::kAddImmediate))
      live |= uint32_t{1} << x.src;
    if (HasSecondIntegerValue(x) && x.src2 != 31) live |= uint32_t{1} << x.src2;
    if (HasThirdIntegerValue(x) && x.src3 != 31) live |= uint32_t{1} << x.src3;
    if (x.op != IntegerIROp::kConstant && x.op != IntegerIROp::kAddImmediate && ++candidates == 2)
      break;
  }
  if (candidates < 2) return 0;
  using Key = std::array<uint64_t, 5>;
  struct Entry {
    Key key{};
    unsigned value = 0;
  };
  // Bounded open addressing avoids allocator work in the compilation path.
  std::array<Entry, 128> table{};
  std::array<unsigned, 32> versions;
  unsigned next = 1, removed = 0;
  for (auto& v : versions) v = next++;
  for (auto& x : insns) {
    if (!IsValueIRInstruction(x)) {
      if (x.op == IntegerIROp::kMemory) {
        if (x.memory.opc && x.memory.reg != 31) versions[x.memory.reg] = next++;
      } else {
        for (auto& v : versions) v = next++;
      }
      continue;
    }
    auto read = [&](unsigned reg, bool sp) { return reg == 31 && !sp ? 0 : versions[reg]; };
    const unsigned lhs =
        x.op == IntegerIROp::kConstant ? 0 : read(x.src, x.op == IntegerIROp::kAddImmediate);
    const unsigned rhs = HasSecondIntegerValue(x) ? read(x.src2, false) : 0;
    const unsigned third = HasThirdIntegerValue(x) ? read(x.src3, false) : 0;
    const Key key{static_cast<unsigned>(x.op) | (uint64_t{x.is_64bit} << 8) |
                      (uint64_t{x.shift} << 9) | (uint64_t{x.shift_type} << 16) |
                      (uint64_t{x.opcode} << 20) | (uint64_t{x.logical} << 24) |
                      (uint64_t{x.invert} << 25),
                  x.immediate,
                  lhs,
                  rhs,
                  third};
    uint64_t hash = 0;
    for (uint64_t part : key) hash = (hash ^ part) * UINT64_C(0x9e3779b97f4a7c15);
    Entry* entry = nullptr;
    for (unsigned probe = 0; probe < table.size(); ++probe) {
      auto& e = table[(hash + probe) & (table.size() - 1)];
      if (!e.value || e.key == key) {
        entry = &e;
        break;
      }
    }
    unsigned result = entry && entry->value ? entry->value : next++;
    if (entry && entry->value && x.op != IntegerIROp::kConstant) {
      for (unsigned reg = 0; reg < versions.size(); ++reg) {
        if (versions[reg] != result) continue;
        // ADD #0 expresses a width-preserving copy and can read SP explicitly.
        x.op = IntegerIROp::kAddImmediate;
        x.src = reg;
        x.immediate = 0;
        x.shift = x.shift_type = x.opcode = 0;
        x.src2 = 31;
        x.logical = x.invert = false;
        ++removed;
        break;
      }
    }
    if (entry) *entry = {key, result};
    if (x.dst != 31 || x.dst_is_sp) versions[x.dst] = result;
  }
  return removed;
}

struct IntegerValue {
  int input = -1;  // Architectural live-in, or -1 for an instruction result.
  int first = -1;
  int last = -1;
  int slot = -1;
  bool live = false;
};

struct IntegerValueNode {
  int lhs = -1;
  int rhs = -1;
  int third = -1;
  int result = -1;
  bool publish = false;  // The final definition of an architectural register.
};

struct IntegerValuePlan {
  // These slots are allocated only to caller-saved temporaries. The Lite
  // architectural caches and ThreadState/PC/TP/ART registers remain reserved.
  static constexpr unsigned kRegisterCount = 9;
  std::vector<IntegerValue> values;
  std::vector<IntegerValueNode> nodes;
  unsigned dead = 0;
  unsigned coalesced = 0;
  unsigned peak = 0;
  bool allocated = false;
};

inline IntegerValuePlan BuildIntegerValuePlan(std::span<const IntegerIRInsn> insns) {
  IntegerValuePlan plan;
  plan.values.reserve(insns.size() + 32);
  plan.nodes.reserve(insns.size());
  std::array<int, 32> current;
  current.fill(-1);
  std::array<int, 32> final_node;
  final_node.fill(-1);
  auto read = [&](unsigned reg, bool sp) {
    if (reg == 31 && !sp) return -1;
    if (current[reg] < 0) {
      current[reg] = plan.values.size();
      plan.values.push_back({.input = static_cast<int>(reg)});
    }
    return current[reg];
  };
  for (const auto& insn : insns) {
    if (!IsValueIRInstruction(insn)) return {};
    IntegerValueNode node;
    if (insn.op != IntegerIROp::kConstant)
      node.lhs = read(insn.src, insn.op == IntegerIROp::kAddImmediate);
    if (HasSecondIntegerValue(insn)) node.rhs = read(insn.src2, false);
    if (HasThirdIntegerValue(insn)) node.third = read(insn.src3, false);
    node.result = plan.values.size();
    plan.values.emplace_back();
    if (insn.dst != 31 || insn.dst_is_sp) {
      current[insn.dst] = node.result;
      final_node[insn.dst] = plan.nodes.size();
    }
    plan.nodes.push_back(node);
  }
  // All final architectural definitions are live, even when this translator
  // cannot see their next use. Only overwritten, pure intermediate results die.
  for (int index : final_node) {
    if (index < 0) continue;
    auto& node = plan.nodes[index];
    node.publish = true;
    plan.values[node.result].live = true;
  }
  for (int i = static_cast<int>(plan.nodes.size()) - 1; i >= 0; --i) {
    const auto& node = plan.nodes[i];
    if (!plan.values[node.result].live) {
      ++plan.dead;
      continue;
    }
    for (int source : {node.lhs, node.rhs, node.third})
      if (source >= 0) plan.values[source].live = true;
  }
  for (unsigned i = 0; i < plan.nodes.size(); ++i) {
    const auto& node = plan.nodes[i];
    auto& result = plan.values[node.result];
    if (!result.live) continue;
    result.first = result.last = i;
  }
  for (unsigned i = 0; i < plan.nodes.size(); ++i) {
    const auto& node = plan.nodes[i];
    if (!plan.values[node.result].live) continue;
    for (int source : {node.lhs, node.rhs, node.third}) {
      if (source < 0) continue;
      auto& value = plan.values[source];
      if (value.first < 0) value.first = i;
      value.last = i;
    }
  }
  // Linear scan, consuming operands before defining the result. Reuse a dying
  // source slot; the emitter computes destructive multi-op forms in scratch
  // first. Pressure overflow keeps the existing lowering for the whole span,
  // rather than introducing an unaudited spill stack or partial publication.
  std::array<int, IntegerValuePlan::kRegisterCount> slots;
  slots.fill(-1);
  auto allocate = [&](int id) {
    auto free = std::find(slots.begin(), slots.end(), -1);
    if (free == slots.end()) return false;
    int slot = free - slots.begin();
    slots[slot] = id;
    plan.values[id].slot = slot;
    plan.peak = std::max(plan.peak,
                         static_cast<unsigned>(std::count_if(
                             slots.begin(), slots.end(), [](int v) { return v >= 0; })));
    return true;
  };
  for (unsigned i = 0; i < plan.nodes.size(); ++i) {
    const auto& node = plan.nodes[i];
    if (!plan.values[node.result].live) continue;
    for (auto& id : slots)
      if (id >= 0 && plan.values[id].last < static_cast<int>(i)) id = -1;
    for (int source : {node.lhs, node.rhs, node.third}) {
      if (source >= 0 && plan.values[source].slot < 0 && !allocate(source)) return plan;
    }
    int reused = -1;
    for (int source : {node.lhs, node.rhs, node.third}) {
      if (source >= 0 && plan.values[source].last == static_cast<int>(i)) {
        reused = plan.values[source].slot;
        break;
      }
    }
    if (reused >= 0) {
      slots[reused] = node.result;
      plan.values[node.result].slot = reused;
      ++plan.coalesced;
    } else if (!allocate(node.result)) {
      return plan;
    }
  }
  plan.allocated = true;
  return plan;
}

}  // namespace berberis::arm64
#endif
