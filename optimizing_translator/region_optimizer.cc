// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/region_optimizer.h"

#include <algorithm>
#include <bit>
#include <map>
#include <numeric>
#include <tuple>

namespace berberis::opt {
namespace {
// A reachable value has a set of known zero/one bits. Bottom means no executed
// incoming definition yet, not an arbitrary integer that may be folded to zero.
struct Fact {
  bool defined = false;
  uint64_t zero = 0, one = 0;
  bool operator==(const Fact&) const = default;
  static Fact Any() { return {true, 0, 0}; }
  static Fact Constant(uint64_t x) { return {true, ~x, x}; }
  std::optional<uint64_t> Constant() const {
    if (defined && (zero | one) == UINT64_MAX) return one;
    return std::nullopt;
  }
};
Fact Join(Fact a, Fact b) {
  if (!a.defined) return b;
  if (!b.defined) return a;
  return {true, a.zero & b.zero, a.one & b.one};
}
uint64_t Mask(unsigned width) { return width == 32 ? UINT32_MAX : UINT64_MAX; }
bool Integer(const Node& n) {
  // PC-relative addresses must retain their relocation, including after AOT
  // remapping. State writes, loads and FP operations are deliberately excluded.
  return n.op <= Op::kCondition && n.op != Op::kPcAddress;
}
bool Commutative(Op op) {
  return op == Op::kAdd || op == Op::kMul || op == Op::kAnd || op == Op::kOr || op == Op::kXor ||
         op == Op::kEqual;
}
std::optional<uint64_t> Evaluate(const Node& n, const std::array<uint64_t, 3>& a) {
  const uint64_t mask = Mask(n.width), x = a[0] & mask, y = a[1] & mask;
  uint64_t result;
  switch (n.op) {
    case Op::kConstant:
      result = n.immediate;
      break;
    case Op::kInsert16:
      result = (a[0] & ~(uint64_t{0xffff} << n.shift)) | n.immediate;
      break;
    case Op::kAdd:
      result = x + y;
      break;
    case Op::kSub:
      result = x - y;
      break;
    case Op::kMul:
      result = x * y;
      break;
    case Op::kAnd:
      result = x & y;
      break;
    case Op::kOr:
      result = x | y;
      break;
    case Op::kXor:
      result = x ^ y;
      break;
    case Op::kNot:
      result = ~x;
      break;
    case Op::kUlt:
      result = x < y;
      break;
    case Op::kEqual:
      result = x == y;
      break;
    case Op::kSelect:
      result = a[0] ? a[1] : a[2];
      break;
    case Op::kSignExtend: {
      const uint64_t sign = uint64_t{1} << (n.immediate - 1);
      result = ((x & (sign | (sign - 1))) ^ sign) - sign;
      break;
    }
    case Op::kShl:
      result = x << (y & (n.width - 1));
      break;
    case Op::kLsr:
      result = x >> (y & (n.width - 1));
      break;
    case Op::kRor: {
      unsigned shift = y & (n.width - 1);
      result = shift ? (x >> shift) | (x << (n.width - shift)) : x;
      break;
    }
    case Op::kAsr: {
      unsigned shift = y & (n.width - 1);
      result = x >> shift;
      if (shift && (x >> (n.width - 1))) result |= mask << (n.width - shift);
      break;
    }
    case Op::kUnsignedDivide:
      result = y ? x / y : 0;
      break;
    case Op::kSignedDivide: {
      const bool nx = x >> (n.width - 1), ny = y >> (n.width - 1);
      const uint64_t ax = nx ? -x & mask : x, ay = ny ? -y & mask : y;
      result = ay ? ax / ay : 0;
      if (nx != ny) result = -result;
      break;
    }
    case Op::kMulHighUnsigned:
      result = (__uint128_t{x} * y) >> 64;
      break;
    case Op::kMulHighSigned:
      result = static_cast<__uint128_t>(__int128_t{std::bit_cast<int64_t>(x)} *
                                        std::bit_cast<int64_t>(y)) >>
               64;
      break;
    case Op::kReverseBits:
      result = 0;
      for (unsigned i = 0; i < n.width; ++i) result |= ((x >> i) & 1) << (n.width - 1 - i);
      break;
    case Op::kReverseBytes:
      result = 0;
      for (unsigned i = 0; i < n.width; i += 8)
        result |= ((x >> i) & 255)
                  << ((i / n.immediate) * n.immediate + n.immediate - 8 - i % n.immediate);
      break;
    case Op::kCountLeadingZeros:
      result = std::countl_zero(x) - (64 - n.width);
      break;
    case Op::kCountLeadingSigns: {
      uint64_t bits = (x >> (n.width - 1)) ? x ^ mask : x;
      result = std::countl_zero(bits) - (64 - n.width) - 1;
      break;
    }
    case Op::kLogicalFlags:
    case Op::kAddFlags:
    case Op::kSubFlags: {
      const bool logical = n.op == Op::kLogicalFlags, sub = n.op == Op::kSubFlags;
      const uint64_t value = logical ? x : (sub ? x - y : x + y) & mask;
      const bool carry = !logical && (sub ? x >= y : value < x);
      const uint64_t overflow =
          logical ? 0 : (((x ^ value) & (sub ? x ^ y : ~(x ^ y))) >> (n.width - 1)) & 1;
      result = ((value >> (n.width - 1)) << 3) | ((value == 0) << 2) | (carry << 1) | overflow;
      break;
    }
    case Op::kCondition: {
      const bool negative = x & 8, zero = x & 4, carry = x & 2, overflow = x & 1;
      switch (n.immediate >> 1) {
        case 0:
          result = zero;
          break;
        case 1:
          result = carry;
          break;
        case 2:
          result = negative;
          break;
        case 3:
          result = overflow;
          break;
        case 4:
          result = carry && !zero;
          break;
        case 5:
          result = negative == overflow;
          break;
        case 6:
          result = negative == overflow && !zero;
          break;
        default:
          result = 1;
          break;
      }
      if ((n.immediate & 1) && n.immediate != 15) result ^= 1;
      break;
    }
    // CRC remains available for CSE, but does not justify compile-time work here.
    default:
      return std::nullopt;
  }
  return result & mask;
}
Fact Compute(const Node& n, const std::vector<Fact>& facts, bool known_bits) {
  if (!Integer(n)) return Fact::Any();
  std::array<uint64_t, 3> args{};
  bool constant = true;
  for (unsigned i = 0; i < 3; ++i) {
    if (n.inputs[i] == kInvalid) continue;
    const auto& f = facts[n.inputs[i]];
    if (!f.defined) return {};
    auto c = f.Constant();
    constant &= c.has_value();
    if (c) args[i] = *c;
  }
  if (constant)
    if (auto value = Evaluate(n, args)) return Fact::Constant(*value);
  Fact f = Fact::Any();
  const uint64_t mask = Mask(n.width);
  if (known_bits && n.inputs[0] != kInvalid) {
    const Fact x = facts[n.inputs[0]],
               y = n.inputs[1] == kInvalid ? Fact::Any() : facts[n.inputs[1]];
    switch (n.op) {
      case Op::kAnd:
        f = {true, x.zero | y.zero, x.one & y.one};
        break;
      case Op::kOr:
        f = {true, x.zero & y.zero, x.one | y.one};
        break;
      case Op::kXor:
        f = {true, (x.zero & y.zero) | (x.one & y.one), (x.zero & y.one) | (x.one & y.zero)};
        break;
      case Op::kNot:
        f = {true, x.one, x.zero};
        break;
      case Op::kSelect: {
        auto condition = x.Constant();
        f = condition ? facts[n.inputs[*condition ? 1 : 2]]
                      : Join(facts[n.inputs[1]], facts[n.inputs[2]]);
        break;
      }
      case Op::kUlt:
      case Op::kEqual:
      case Op::kCondition:
        f.zero = ~uint64_t{1};
        break;
      case Op::kShl:
      case Op::kLsr: {
        if (auto shift_value = y.Constant()) {
          unsigned shift = *shift_value & (n.width - 1);
          if (n.op == Op::kShl)
            f = {true, (x.zero << shift) | ((uint64_t{1} << shift) - 1), x.one << shift};
          else
            f = {true, ((x.zero | ~mask) >> shift) | ~(mask >> shift), (x.one & mask) >> shift};
        }
        break;
      }
      default:
        break;
    }
  }
  f.zero |= ~mask;
  f.one &= mask;
  return f;
}
struct Analysis {
  std::vector<Fact> facts;
  std::vector<bool> reachable;
  std::vector<std::array<bool, 2>> edges;
};
bool Analyze(const Region& r, const OptimizationOptions& options, OptimizationStats& stats,
             Analysis& a) {
  a.facts.resize(r.values.size());
  a.reachable.resize(r.blocks.size());
  a.edges.resize(r.blocks.size());
  // Every entry block: a function-level unit's further entries reach
  // blocks that its first entry may not.
  for (BlockId b = 0; b < r.entry_count; ++b) {
    a.reachable[b] = true;
    for (auto v : r.blocks[b].parameters) a.facts[v] = Fact::Any();
  }
  bool changed = true;
  auto merge = [&](ValueId id, Fact fact) {
    auto next = Join(a.facts[id], fact);
    if (!(next == a.facts[id])) {
      a.facts[id] = next;
      changed = true;
    }
  };
  while (changed) {
    changed = false;
    for (BlockId bi = 0; bi < r.blocks.size(); ++bi) {
      if (!a.reachable[bi]) continue;
      const auto& b = r.blocks[bi];
      for (const auto& n : b.nodes) {
        if (++stats.visits > options.max_visits) return false;
        if (n.output != kInvalid) merge(n.output, Compute(n, a.facts, options.known_bits));
        if (n.fpsr_out != kInvalid) merge(n.fpsr_out, Fact::Any());
        if (n.memory_out != kInvalid) merge(n.memory_out, Fact::Any());
      }
      Fact condition = b.condition == kInvalid ? Fact::Constant(0) : a.facts[b.condition];
      if (!condition.defined) continue;
      const uint64_t mask = Mask(b.condition_width);
      const bool nonzero = (condition.one & mask) != 0, zero = (condition.zero & mask) == mask;
      for (unsigned ei = 0; ei < b.successors.size(); ++ei) {
        if (b.condition != kInvalid && ((nonzero && ei == 0) || (zero && ei == 1))) continue;
        const auto& e = b.successors[ei];
        if (!a.edges[bi][ei]) {
          a.edges[bi][ei] = true;
          changed = true;
        }
        if (e.target == kInvalid) continue;
        if (!a.reachable[e.target]) {
          a.reachable[e.target] = true;
          changed = true;
        }
        for (unsigned s = 0; s < kSlots; ++s) {
          if (++stats.visits > options.max_visits) return false;
          merge(r.blocks[e.target].parameters[s], a.facts[e.arguments[s]]);
        }
      }
    }
  }
  return true;
}
// Includes every semantic field of scalar integer operations. PC is omitted
// only because PC-relative instructions are never admitted to this table.
using Key = std::tuple<Op, std::array<ValueId, 3>, uint64_t, uint8_t, uint8_t, uint8_t>;
Key Expression(const Node& n) {
  auto inputs = n.inputs;
  if (Commutative(n.op) && inputs[1] < inputs[0]) std::swap(inputs[0], inputs[1]);
  return {n.op, inputs, n.immediate, n.width, n.shift, n.access_bytes};
}
void MapInputs(Node& n, const std::vector<ValueId>& map) {
  auto apply = [&](ValueId& id) {
    if (id != kInvalid) id = map[id];
  };
  for (auto& v : n.inputs) apply(v);
  for (auto& v : n.reservation_in) apply(v);
  apply(n.fpcr_in);
  apply(n.fpsr_in);
  apply(n.memory_in);
}
void MapState(StateValues& state, const std::vector<ValueId>& map) {
  for (auto& v : state) v = map[v];
}
void Rewrite(Region& r, const Analysis& a, const OptimizationOptions& options,
             OptimizationStats& stats) {
  std::vector<ValueId> alias(r.values.size());
  std::iota(alias.begin(), alias.end(), 0);
  for (auto& b : r.blocks) {
    std::map<Key, ValueId> expressions;
    for (auto& n : b.nodes) {
      MapInputs(n, alias);
      if (n.snapshot != kInvalid) MapState(r.snapshots[n.snapshot].values, alias);
      if (!Integer(n)) continue;
      if (options.constants && n.op != Op::kConstant)
        if (auto constant = a.facts[n.output].Constant()) {
          n = Node{.op = Op::kConstant,
                   .output = n.output,
                   .pc = n.pc,
                   .immediate = *constant,
                   .width = n.width};
          ++stats.folded;
        }
      ValueId identity = kInvalid;
      auto constant = [&](unsigned i, uint64_t x) {
        return n.inputs[i] != kInvalid && a.facts[n.inputs[i]].Constant() == x;
      };
      if (options.known_bits) {
        if (n.op == Op::kAdd || n.op == Op::kOr || n.op == Op::kXor) {
          if (constant(0, 0)) identity = n.inputs[1];
          if (constant(1, 0)) identity = n.inputs[0];
        } else if (n.op == Op::kSub && constant(1, 0))
          identity = n.inputs[0];
        else if (n.op == Op::kAnd) {
          for (unsigned i = 0; i < 2; ++i)
            if (n.inputs[i] != kInvalid &&
                (a.facts[n.inputs[1 - i]].zero | a.facts[n.inputs[i]].one) == UINT64_MAX)
              identity = n.inputs[1 - i];
        } else if (n.op == Op::kSelect) {
          if (auto c = a.facts[n.inputs[0]].Constant())
            identity = n.inputs[*c ? 1 : 2];
          else if (n.inputs[1] == n.inputs[2])
            identity = n.inputs[1];
        }
        if (identity != kInvalid && (a.facts[identity].zero & ~Mask(n.width)) == ~Mask(n.width)) {
          alias[n.output] = identity;
          ++stats.identities;
          continue;
        }
      }
      if (options.expressions) {
        auto [it, fresh] = expressions.emplace(Expression(n), n.output);
        if (!fresh) {
          alias[n.output] = it->second;
          ++stats.expressions;
        }
      }
    }
    for (auto& e : b.successors) MapState(e.arguments, alias);
    if (b.condition != kInvalid) b.condition = alias[b.condition];
    if (b.dynamic_target != kInvalid) b.dynamic_target = alias[b.dynamic_target];
    if (b.runtime_operand != kInvalid) b.runtime_operand = alias[b.runtime_operand];
  }
  if (!options.branches) return;
  for (BlockId bi = 0; bi < r.blocks.size(); ++bi) {
    auto& b = r.blocks[bi];
    if (b.condition == kInvalid || !a.reachable[bi]) continue;
    const auto f = a.facts[b.condition];
    const uint64_t mask = Mask(b.condition_width);
    const bool one = (f.one & mask) != 0, zero = (f.zero & mask) == mask;
    if (!f.defined || (!one && !zero)) continue;
    Edge selected = b.successors[one ? 1 : 0];
    b.successors = {selected};
    b.condition = kInvalid;
    ++stats.branches;
  }
}
// Reuse an expression already carried in the same architectural slot by ALL
// incoming edges. This is cross-block CSE without assuming that a predecessor's
// SSA value is directly available in the successor. Backedges are excluded:
// cyclic congruences need a separate, validated fixed-point value numbering.
bool EdgeExpressions(Region& r, const Analysis& a, const OptimizationOptions& options,
                     OptimizationStats& stats) {
  std::vector<std::vector<std::pair<BlockId, unsigned>>> incoming(r.blocks.size());
  for (BlockId bi = 0; bi < r.blocks.size(); ++bi)
    for (unsigned ei = 0; ei < r.blocks[bi].successors.size(); ++ei) {
      const auto& e = r.blocks[bi].successors[ei];
      if (e.target != kInvalid) incoming[e.target].push_back({bi, ei});
    }
  std::vector<ValueId> alias(r.values.size());
  std::iota(alias.begin(), alias.end(), 0);
  for (BlockId bi = 1; bi < r.blocks.size(); ++bi) {
    auto& b = r.blocks[bi];
    const auto& predecessors = incoming[bi];
    if (predecessors.empty() || std::any_of(predecessors.begin(), predecessors.end(),
                                            [&](auto p) { return p.first >= bi; }))
      continue;
    std::vector<int> slot(r.values.size(), -1);
    for (unsigned s = 0; s < kSlots; ++s) slot[b.parameters[s]] = s;
    for (auto& n : b.nodes) {
      MapInputs(n, alias);
      if (n.snapshot != kInvalid) MapState(r.snapshots[n.snapshot].values, alias);
      if (!Integer(n) || n.op == Op::kConstant) continue;
      auto matches = [&](const Edge& e, ValueId value) {
        if (++stats.visits > options.max_visits) return false;
        const auto& def = r.values[value];
        if (def.definition < 0) return false;
        const auto& other = r.blocks[def.block].nodes[def.definition];
        Node x = n, y = other;
        x.inputs.fill(kInvalid);
        y.inputs.fill(kInvalid);
        if (Expression(x) != Expression(y)) return false;
        auto operand = [&](unsigned i, unsigned j) {
          auto local = n.inputs[i], previous = other.inputs[j];
          if (local == kInvalid || previous == kInvalid) return local == previous;
          if (slot[local] >= 0) local = e.arguments[slot[local]];
          if (local == previous) return true;
          const auto c = a.facts[local].Constant(), d = a.facts[previous].Constant();
          return c && d && *c == *d;
        };
        return (operand(0, 0) && operand(1, 1) && operand(2, 2)) ||
               (Commutative(n.op) && operand(0, 1) && operand(1, 0) && operand(2, 2));
      };
      for (unsigned s = 0; s < kStateSlots; ++s) {
        if (SlotType(s) != Type::kI64) continue;
        bool available = true;
        for (auto [predecessor, ei] : predecessors) {
          const auto& e = r.blocks[predecessor].successors[ei];
          if (!matches(e, e.arguments[s])) {
            available = false;
            break;
          }
        }
        if (stats.visits > options.max_visits) return false;
        if (available) {
          alias[n.output] = b.parameters[s];
          ++stats.edge_expressions;
          break;
        }
      }
    }
    for (auto& e : b.successors) MapState(e.arguments, alias);
    if (b.condition != kInvalid) b.condition = alias[b.condition];
    if (b.dynamic_target != kInvalid) b.dynamic_target = alias[b.dynamic_target];
    if (b.runtime_operand != kInvalid) b.runtime_operand = alias[b.runtime_operand];
  }
  return true;
}
// Compact all IDs together: node order changes must update definitions, edges,
// effect chains AND every recovery snapshot. Do not leave tombstone values.
void Compact(Region& r, bool remove_dead, bool prune_blocks, OptimizationStats& stats) {
  std::vector<bool> reachable(r.blocks.size(), !prune_blocks);
  std::vector<BlockId> todo;
  for (BlockId b = 0; b < r.entry_count; ++b) {
    reachable[b] = true;
    todo.push_back(b);
  }
  if (prune_blocks) {
    for (size_t i = 0; i < todo.size(); ++i)
      for (const auto& edge : r.blocks[todo[i]].successors)
        if (edge.target != kInvalid && !reachable[edge.target]) {
          reachable[edge.target] = true;
          todo.push_back(edge.target);
        }
  }
  std::vector<bool> live(r.values.size());
  auto root = [&](ValueId id) {
    if (id != kInvalid) live[id] = true;
  };
  auto roots = [&](const StateValues& state) {
    for (auto id : state) root(id);
  };
  for (BlockId bi = 0; bi < r.blocks.size(); ++bi) {
    if (!reachable[bi]) continue;
    auto& b = r.blocks[bi];
    root(b.condition);
    root(b.dynamic_target);
    root(b.runtime_operand);
    for (const auto& edge : b.successors) roots(edge.arguments);
    for (auto it = b.nodes.rbegin(); it != b.nodes.rend(); ++it) {
      bool keep = !remove_dead || !Integer(*it) || (it->output != kInvalid && live[it->output]);
      if (!keep) continue;
      for (auto id : Inputs(*it)) root(id);
      root(it->memory_in);
      if (it->snapshot != kInvalid) roots(r.snapshots[it->snapshot].values);
    }
  }
  std::vector<ValueId> ids(r.values.size(), kInvalid);
  std::vector<BlockId> blocks(r.blocks.size(), kInvalid);
  std::vector<Value> values;
  std::vector<Block> output;
  std::vector<Snapshot> snapshots;
  for (BlockId bi = 0; bi < r.blocks.size(); ++bi) {
    if (!reachable[bi]) {
      ++stats.removed_blocks;
      continue;
    }
    const BlockId next = output.size();
    blocks[bi] = next;
    Block b = r.blocks[bi];
    auto define = [&](ValueId& id, int position) {
      if (id == kInvalid) return;
      auto old = id;
      id = values.size();
      ids[old] = id;
      values.push_back({r.values[old].type, next, position});
    };
    for (auto& id : b.parameters) define(id, -1);
    std::vector<Node> nodes;
    for (auto n : b.nodes) {
      if (remove_dead && Integer(n) && n.output != kInvalid && !live[n.output]) {
        ++stats.removed_nodes;
        continue;
      }
      const int position = nodes.size();
      define(n.output, position);
      define(n.fpsr_out, position);
      define(n.memory_out, position);
      if (n.snapshot != kInvalid) {
        snapshots.push_back(r.snapshots[n.snapshot]);
        n.snapshot = snapshots.size() - 1;
      }
      nodes.push_back(n);
    }
    b.nodes = std::move(nodes);
    output.push_back(std::move(b));
  }
  for (auto& b : output) {
    for (auto& n : b.nodes) MapInputs(n, ids);
    for (auto& e : b.successors) {
      MapState(e.arguments, ids);
      if (e.target != kInvalid) e.target = blocks[e.target];
    }
    if (b.condition != kInvalid) b.condition = ids[b.condition];
    if (b.dynamic_target != kInvalid) b.dynamic_target = ids[b.dynamic_target];
    if (b.runtime_operand != kInvalid) b.runtime_operand = ids[b.runtime_operand];
  }
  for (auto& s : snapshots) MapState(s.values, ids);
  r.blocks = std::move(output);
  r.values = std::move(values);
  r.snapshots = std::move(snapshots);
}
}  // namespace
bool OptimizeRegion(Region& region, const OptimizationOptions& options, OptimizationStats* output) {
  OptimizationStats stats;
  auto done = [&](bool success) {
    if (output) *output = std::move(stats);
    return success;
  };
  if (region.values.size() > options.max_values) {
    stats.budget_exhausted = true;
    return done(false);
  }
  if (auto error = Verify(region)) {
    stats.rejection = "input: " + *error;
    return done(false);
  }
  Analysis analysis;
  if (!Analyze(region, options, stats, analysis)) {
    stats.budget_exhausted = true;
    return done(false);
  }
  Region candidate = region;
  Rewrite(candidate, analysis, options, stats);
  if (options.expressions && !EdgeExpressions(candidate, analysis, options, stats)) {
    stats.budget_exhausted = true;
    return done(false);
  }
  Compact(candidate, options.dead_values, options.branches, stats);
  if (auto error = Verify(candidate)) {
    stats.rejection = "output: " + *error;
    return done(false);
  }
  region = std::move(candidate);
  return done(true);
}
}  // namespace berberis::opt
