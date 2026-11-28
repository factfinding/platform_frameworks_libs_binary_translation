// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/lazy_flags.h"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <utility>

namespace berberis::opt {

std::optional<LazyFlags> RenameFlags(const Region& r,
                                     const StateValues& arguments,
                                     BlockId target,
                                     const LazyFlags& flags) {
  if (target == kInvalid || target >= r.blocks.size()) return std::nullopt;
  const auto& parameters = r.blocks[target].parameters;
  auto rename = [&](const FlagsValue& v, FlagsValue* out) {
    if (v.value == kInvalid) {
      *out = v;
      return true;
    }
    // The lowest GPR slot that passes the value on.
    for (unsigned s = 0; s < kNzcvSlot; ++s)
      if (SlotType(s) == Type::kI64 && arguments[s] == v.value) {
        *out = {parameters[s], 0};
        return true;
      }
    return false;
  };
  LazyFlags out{flags.recipe, {}, {}, false};
  if (!rename(flags.a, &out.a)) return std::nullopt;
  if (flags.recipe.op != FlagsOp::kLogical && !rename(flags.b, &out.b)) return std::nullopt;
  return out;
}

std::vector<std::optional<LazyFlags>> AnalyzeLazyFlags(const Region& r,
                                                       std::span<const unsigned> frequency) {
  const unsigned count = r.values.size();
  std::vector<std::optional<LazyFlags>> out(count);
  // Values that a node other than kCondition, or a block's control, reads as
  // a number: the carry of ADC/SBC, CCMP's selection, MRS NZCV.
  std::vector<bool> numeric(count);
  for (const auto& b : r.blocks) {
    for (const auto& n : b.nodes)
      if (n.op != Op::kCondition)
        for (ValueId v : Inputs(n))
          if (v != kInvalid && v < count) numeric[v] = true;
    for (ValueId v : {b.condition, b.dynamic_target, b.runtime_operand})
      if (v != kInvalid && v < count) numeric[v] = true;
  }
  // Values that anything reads: a CMP's or TST's result, written to the zero
  // register, has no reader and is never computed.
  std::vector<bool> referenced(count);
  auto reference = [&](ValueId v) {
    if (v != kInvalid && v < count) referenced[v] = true;
  };
  for (const auto& b : r.blocks) {
    for (const auto& n : b.nodes) {
      for (ValueId v : Inputs(n)) reference(v);
      if (n.snapshot != kInvalid)
        for (unsigned s = 0; s < kStateSlots; ++s) reference(r.snapshots[n.snapshot].values[s]);
    }
    for (const auto& e : b.successors)
      for (unsigned s = 0; s < kStateSlots; ++s) reference(e.arguments[s]);
    for (ValueId v : {b.condition, b.dynamic_target, b.runtime_operand}) reference(v);
  }
  // A constant operand needs no value (the allocator rematerializes constants
  // with these bits).
  auto operand = [&](ValueId v) -> FlagsValue {
    const auto& info = r.values[v];
    if (info.definition >= 0) {
      const Node& n = r.blocks[info.block].nodes[info.definition];
      if (n.op == Op::kConstant && n.output == v)
        return {kInvalid, n.immediate & (n.width == 32 ? UINT32_MAX : UINT64_MAX)};
    }
    return {v, 0};
  };
  // The first position in its block at which each NZCV value is read: the
  // snapshot (before) or condition at node i, or an edge at the block's end.
  std::vector<int> first_use(count, INT_MAX);
  for (const auto& b : r.blocks) {
    for (unsigned i = 0; i < b.nodes.size(); ++i) {
      const Node& n = b.nodes[i];
      if (n.snapshot != kInvalid) {
        const ValueId v = r.snapshots[n.snapshot].values[kNzcvSlot];
        if (v != kInvalid) first_use[v] = std::min(first_use[v], int(i));
      }
      if (n.op == Op::kCondition && n.inputs[0] != kInvalid)
        first_use[n.inputs[0]] = std::min(first_use[n.inputs[0]], int(i));
    }
    for (const auto& e : b.successors) {
      const ValueId v = e.arguments[kNzcvSlot];
      if (v != kInvalid) first_use[v] = std::min(first_use[v], int(b.nodes.size()));
    }
  }
  // Flag-setting nodes. SUBS and ADDS keep their result, which a back edge
  // passes on, instead of the first operand, which they overwrite; the result
  // must be read anyway and computed before the flags are first read
  // (SinkPureNodes can move it down). CMP and CMN keep their operands.
  for (BlockId bi = r.entry_count; bi < r.blocks.size(); ++bi) {
    const auto& b = r.blocks[bi];
    for (unsigned i = 0; i < b.nodes.size(); ++i) {
      const Node& n = b.nodes[i];
      const bool arithmetic = n.op == Op::kSubFlags || n.op == Op::kAddFlags;
      if ((!arithmetic && n.op != Op::kLogicalFlags) || n.output == kInvalid || numeric[n.output] ||
          (n.width != 32 && n.width != 64))
        continue;
      LazyFlags flags;
      flags.recipe.wide = n.width == 64;
      flags.a = operand(n.inputs[0]);
      if (!arithmetic) {
        flags.recipe.op = FlagsOp::kLogical;
        if (flags.a.value == kInvalid) continue;
        out[n.output] = flags;
        continue;
      }
      flags.recipe.op = n.op == Op::kSubFlags ? FlagsOp::kSub : FlagsOp::kAdd;
      flags.b = operand(n.inputs[1]);
      const Op result = n.op == Op::kSubFlags ? Op::kSub : Op::kAdd;
      for (unsigned j = 0; j < b.nodes.size(); ++j) {
        const Node& m = b.nodes[j];
        if (m.op == result && m.output != kInvalid && m.inputs[0] == n.inputs[0] &&
            m.inputs[1] == n.inputs[1] && m.width == n.width && referenced[m.output] &&
            int(j) < first_use[n.output]) {
          flags.recipe.result_form = true;
          flags.a = {m.output, 0};
          break;
        }
      }
      if (flags.a.value == kInvalid && flags.b.value == kInvalid) continue;
      out[n.output] = flags;
    }
  }
  // NZCV block parameters, optimistically lazy until an incoming edge
  // disagrees. States only move down: unknown, lazy, tagged, kept.
  enum : uint8_t { kUnknown, kLazy, kTagged, kKept };
  std::vector<uint8_t> state(r.blocks.size(), kUnknown);
  std::vector<std::vector<std::pair<BlockId, const Edge*>>> into(r.blocks.size());
  for (BlockId bi = 0; bi < r.blocks.size(); ++bi)
    for (const auto& e : r.blocks[bi].successors)
      if (e.target != kInvalid && e.target < r.blocks.size()) into[e.target].push_back({bi, &e});
  for (BlockId bi = 0; bi < r.blocks.size(); ++bi)
    if (bi < r.entry_count || into[bi].empty() || numeric[r.blocks[bi].parameters[kNzcvSlot]])
      state[bi] = kKept;
  auto weight = [&](BlockId from, BlockId to) -> uint64_t {
    return frequency.size() == r.blocks.size() ? std::min(frequency[from], frequency[to]) : 1;
  };
  struct Incoming {
    std::optional<LazyFlags> flags;
    uint64_t weight;
    bool tagged;
  };
  std::vector<Incoming> incoming;
  for (bool changed = true; changed;) {
    changed = false;
    for (BlockId bi = r.entry_count; bi < r.blocks.size(); ++bi) {
      if (state[bi] == kKept) continue;
      const ValueId p = r.blocks[bi].parameters[kNzcvSlot];
      incoming.clear();
      for (auto [from, e] : into[bi]) {
        const ValueId x = e->arguments[kNzcvSlot];
        // Not yet known: the NZCV parameter of a source block not reached.
        if (r.values[x].definition < 0 && r.values[x].block == from && state[from] == kUnknown)
          continue;
        Incoming in{std::nullopt, weight(from, bi), false};
        if (out[x]) {
          in.flags = RenameFlags(r, e->arguments, bi, *out[x]);
          in.tagged = out[x]->tagged;
        }
        incoming.push_back(in);
      }
      // The recipe, once chosen, stays: the hottest incoming one.
      std::optional<LazyFlags> recipe = out[p];
      uint64_t best = 0;
      if (!recipe)
        for (const auto& in : incoming)
          if (in.flags && (!recipe || in.weight > best)) {
            recipe = in.flags;
            best = in.weight;
          }
      uint8_t next = kKept;
      if (recipe) {
        uint64_t same = 0, other = 0;
        bool lazy = true;
        for (const auto& in : incoming)
          if (in.flags && in.flags->Computes(*recipe)) {
            same += in.weight;
            lazy &= !in.tagged;
          } else {
            other += in.weight;
            lazy = false;
          }
        next = lazy ? kLazy : same > other ? kTagged : kKept;
      }
      next = std::max(next, state[bi]);
      if (next == state[bi] && next != kUnknown) continue;
      state[bi] = next;
      if (next == kKept) {
        out[p].reset();
      } else {
        recipe->tagged = next == kTagged;
        out[p] = recipe;
      }
      changed = true;
    }
  }
  for (BlockId bi = r.entry_count; bi < r.blocks.size(); ++bi)
    if (state[bi] == kUnknown) out[r.blocks[bi].parameters[kNzcvSlot]].reset();
  return out;
}

}  // namespace berberis::opt
