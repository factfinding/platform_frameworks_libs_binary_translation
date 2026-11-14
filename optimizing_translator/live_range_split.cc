// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/live_range_split.h"

#include <algorithm>
#include <climits>
#include <numeric>
namespace berberis::opt {
std::optional<unsigned> SplitNativeLiveRanges(Region& region, const NativeAllocation& allocation,
                                              unsigned max_splits, std::string* error) {
  if (Verify(region) || allocation.locations.size() != region.values.size() ||
      allocation.last_use.size() != region.values.size() || max_splits > 16)
    return std::nullopt;
  Region candidate = region;
  const unsigned original_values = region.values.size();
  std::vector<bool> special(original_values);
  // FP control/status remain an explicit ordered chain. Merely copying one of
  // these values cannot advance that chain; never rewrite its identity here.
  for (const auto& b : region.blocks) {
    special[b.parameters[kFpcrSlot]] = special[b.parameters[kFpsrSlot]] = true;
    for (const auto& n : b.nodes)
      for (auto id : {n.fpcr_in, n.fpsr_in, n.fpsr_out})
        if (id != kInvalid) special[id] = true;
    for (const auto& e : b.successors) {
      special[e.arguments[kFpcrSlot]] = special[e.arguments[kFpsrSlot]] = true;
    }
  }
  std::vector<ValueId> alias(original_values);
  std::iota(alias.begin(), alias.end(), 0);
  auto map = [&](ValueId& id) {
    if (id != kInvalid && id < original_values) id = alias[id];
  };
  auto state = [&](StateValues& s) {
    for (auto& id : s) map(id);
  };
  unsigned splits = 0;
  for (BlockId bi = 1; bi < candidate.blocks.size(); ++bi) {
    auto& b = candidate.blocks[bi];
    std::vector<Node> nodes;
    auto append = [&](Node n) {
      for (auto id : {n.output, n.memory_out, n.fpsr_out})
        if (id != kInvalid) candidate.values[id].definition = nodes.size();
      nodes.push_back(n);
    };
    auto fresh = [&](Type type) {
      ValueId id = candidate.values.size();
      candidate.values.push_back({type, bi, -1});
      return id;
    };
    auto copy = [&](ValueId source, uint64_t pc) {
      Type type = candidate.values[source].type;
      Node n{.op = type == Type::kI64 ? Op::kAdd : Op::kVectorAlu,
             .inputs = {source, source, kInvalid},
             .output = fresh(type),
             .pc = pc};
      if (type == Type::kI64) {
        ValueId zero = fresh(Type::kI64);
        append(Node{.op = Op::kConstant, .output = zero, .pc = pc, .immediate = 0});
        n.inputs[1] = zero;
      } else {
        n.inputs[2] = source;  // VectorAlu has an explicit, unused accumulator operand.
        n.vector_op = VectorOperation::kOr;
        n.width = 128;
        n.immediate = 8;
      }
      append(n);
      return n.output;
    };
    for (unsigned position = 0; position < b.nodes.size(); ++position) {
      auto n = b.nodes[position];
      ValueId split = kInvalid;
      if (n.op == Op::kFloat && splits < max_splits && position >= 4 &&
          position + 4 < b.nodes.size()) {
        unsigned longest = 0;
        for (ValueId id = 0; id < original_values; ++id) {
          const auto& value = region.values[id];
          if (value.block != bi || special[id] || alias[id] != id ||
              value.definition >= int(position) - 3 ||
              allocation.last_use[id] <= int(position) + 3 || !allocation.locations[id])
            continue;
          const auto kind = allocation.locations[id]->kind;
          if (kind != LocationKind::kGpr && kind != LocationKind::kVector) continue;
          // Only split a value whose next actual computation is after the call.
          // Recovery/edge-only values do not justify new copies in the hot body.
          bool later_use = false;
          for (unsigned j = position + 1; j < b.nodes.size() && !later_use; ++j)
            for (auto input : Inputs(b.nodes[j])) later_use |= input == id;
          if (!later_use) continue;
          unsigned span = allocation.last_use[id] - value.definition;
          if (span > longest) {
            longest = span;
            split = id;
          }
        }
      }
      if (split != kInvalid) alias[split] = copy(split, n.pc);
      for (auto& id : n.inputs) map(id);
      for (auto& id : n.reservation_in) map(id);
      map(n.fpcr_in);
      map(n.fpsr_in);
      map(n.memory_in);
      if (n.snapshot != kInvalid) state(candidate.snapshots[n.snapshot].values);
      append(n);
      if (split != kInvalid) {
        alias[split] = copy(alias[split], n.pc);
        ++splits;
      }
    }
    b.nodes = std::move(nodes);
    map(b.condition);
    map(b.dynamic_target);
    map(b.runtime_operand);
    for (auto& edge : b.successors) state(edge.arguments);
  }
  if (auto failure = Verify(candidate)) {
    if (error) *error = *failure;
    return std::nullopt;
  }
  region = std::move(candidate);
  return splits;
}
std::optional<unsigned> SinkPureNodes(Region& region, std::string* error) {
  if (Verify(region)) return std::nullopt;
  Region candidate = region;
  const unsigned count = candidate.values.size();
  constexpr int kNever = INT_MAX;
  // Per block: first and last use position of each value. Node positions are
  // indices; the block's size stands for its condition, runtime operand and
  // edge arguments. Snapshot references count as uses at their node.
  std::vector<int> first_use(count, kNever), last_use(count, -1);
  std::vector<ValueId> touched;
  auto sinkable = [](const Node& n) {
    switch (n.op) {
      case Op::kAdd:
      case Op::kSub:
      case Op::kAnd:
      case Op::kOr:
      case Op::kXor:
      case Op::kShl:
      case Op::kLsr:
      case Op::kAsr:
      case Op::kRor:
      case Op::kNot:
      case Op::kSignExtend:
        return n.snapshot == kInvalid && n.output != kInvalid && n.memory_in == kInvalid &&
               n.memory_out == kInvalid && n.fpsr_out == kInvalid;
      default:
        return false;
    }
  };
  unsigned moved_nodes = 0;
  for (BlockId bi = 1; bi < candidate.blocks.size(); ++bi) {
    auto& b = candidate.blocks[bi];
    const int end = b.nodes.size();
    for (auto id : touched) {
      first_use[id] = kNever;
      last_use[id] = -1;
    }
    touched.clear();
    auto use = [&](ValueId id, int at) {
      if (id == kInvalid || id >= count) return;
      if (last_use[id] < 0) touched.push_back(id);
      first_use[id] = std::min(first_use[id], at);
      last_use[id] = std::max(last_use[id], at);
    };
    for (int i = 0; i < end; ++i) {
      const auto& n = b.nodes[i];
      for (auto id : Inputs(n)) use(id, i);
      use(n.memory_in, i);
      if (n.snapshot != kInvalid)
        for (auto id : candidate.snapshots[n.snapshot].values) use(id, i);
    }
    use(b.condition, end);
    use(b.dynamic_target, end);
    use(b.runtime_operand, end);
    for (const auto& e : b.successors)
      for (auto id : e.arguments) use(id, end);
    auto constant = [&](ValueId id) {
      const int at = candidate.values[id].definition;
      return candidate.values[id].block == bi && at >= 0 && b.nodes[at].op == Op::kConstant;
    };
    // Decide from the bottom up, so a node never moves after one that moves.
    std::vector<int> after(end, -1);
    bool any = false;
    for (int i = end - 1; i >= 0; --i) {
      const auto& n = b.nodes[i];
      if (!sinkable(n) || first_use[n.output] == kNever) continue;
      int target = -1;
      bool blocked = false;
      for (auto id : n.inputs) {
        if (id == kInvalid || constant(id)) continue;
        const int last = last_use[id];
        // An operand dying here would live longer if the node moved.
        if (last <= i) {
          blocked = true;
          break;
        }
        if (last < end && last < first_use[n.output]) target = std::max(target, last);
      }
      if (blocked || target < 0 || after[target] >= 0) continue;
      after[i] = target;
      any = true;
      ++moved_nodes;
    }
    if (!any) continue;
    std::vector<std::vector<int>> moved_after(end);
    for (int i = 0; i < end; ++i)
      if (after[i] >= 0) moved_after[after[i]].push_back(i);
    std::vector<Node> nodes;
    nodes.reserve(end);
    auto append = [&](const Node& n) {
      for (auto id : {n.output, n.memory_out, n.fpsr_out})
        if (id != kInvalid) candidate.values[id].definition = nodes.size();
      nodes.push_back(n);
    };
    for (int i = 0; i < end; ++i) {
      if (after[i] < 0) append(b.nodes[i]);
      for (auto moved : moved_after[i]) append(b.nodes[moved]);
    }
    b.nodes = std::move(nodes);
  }
  if (!moved_nodes) return 0;
  if (auto failure = Verify(candidate)) {
    if (error) *error = *failure;
    return std::nullopt;
  }
  region = std::move(candidate);
  return moved_nodes;
}
}  // namespace berberis::opt
