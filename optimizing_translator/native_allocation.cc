// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/native_allocation.h"
#include <algorithm>
#include <array>
#include <bit>
#include <iterator>
#include <map>
#include <numeric>
#include <queue>
#include <set>
namespace berberis::opt {
std::vector<int8_t> HomeSlots(const Region& r) {
  std::vector<int8_t> home(r.values.size(), -1);
  // Optimistic: every parameter equals its slot's home, until an edge passes
  // it anything else (loops reach the fixed point from above).
  for (const auto& b : r.blocks)
    for (unsigned s = 0; s < kStateSlots; ++s) home[b.parameters[s]] = static_cast<int8_t>(s);
  for (bool changed = true; changed;) {
    changed = false;
    for (const auto& b : r.blocks)
      for (const auto& e : b.successors) {
        if (e.target == kInvalid) continue;
        const auto& parameters = r.blocks[e.target].parameters;
        for (unsigned s = 0; s < kStateSlots; ++s)
          if (home[parameters[s]] == int(s) && home[e.arguments[s]] != int(s)) {
            home[parameters[s]] = -1;
            changed = true;
          }
      }
  }
  return home;
}

namespace {
const Node* Definition(const Region& r, ValueId v) {
  if (v == kInvalid || v >= r.values.size() || r.values[v].definition < 0) return nullptr;
  return &r.blocks[r.values[v].block].nodes[r.values[v].definition];
}
}  // namespace

unsigned FoldPcRelativeAddresses(Region& r) {
  unsigned folded = 0;
  for (auto& b : r.blocks)
    for (auto& n : b.nodes) {
      if ((n.op != Op::kAdd && n.op != Op::kSub) || n.width != 64 || n.output == kInvalid) continue;
      const Node* base = Definition(r, n.inputs[0]);
      const Node* addend = Definition(r, n.inputs[1]);
      if (n.op == Op::kAdd && base && base->op == Op::kConstant) std::swap(base, addend);
      if (!base || !addend || base->op != Op::kPcAddress || addend->op != Op::kConstant) continue;
      const uint64_t constant = addend->immediate & (addend->width == 32 ? UINT32_MAX : UINT64_MAX);
      // Values are defined before their uses in the same block, so a base
      // that was itself an addition has already been folded.
      n = Node{
          .op = Op::kPcAddress,
          .output = n.output,
          .pc = base->pc,
          .immediate = n.op == Op::kAdd ? base->immediate + constant : base->immediate - constant,
          .shift = base->shift};
      ++folded;
    }
  return folded;
}

bool PcRelativeAccess(const Region& r, const Node& n) {
  if (n.op != Op::kLoad && n.op != Op::kStore && n.op != Op::kVectorLoad &&
      n.op != Op::kVectorStore)
    return false;
  const Node* address = Definition(r, n.inputs[0]);
  return address && address->op == Op::kPcAddress;
}

namespace {
// With call_returns (EstimateBlockFrequencies): the block a call that ends
// block b returns to, or kInvalid. The call exits with x30 set by its own
// kPcAddress node to the next instruction, which must be an entry.
BlockId ReturnBlock(const Region& r, BlockId b) {
  const auto& block = r.blocks[b];
  for (const auto& e : block.successors) {
    const ValueId link = e.arguments[30];
    if (e.target != kInvalid || link == kInvalid || r.values[link].block != b ||
        r.values[link].definition < 0)
      continue;
    const Node& n = block.nodes[r.values[link].definition];
    if (n.op != Op::kPcAddress || n.immediate != 4) continue;
    for (BlockId entry = 1; entry < r.entry_count; ++entry)
      if (r.blocks[entry].pc == n.pc + 4) return r.blocks[entry].successors[0].target;
  }
  return kInvalid;
}
}  // namespace

std::vector<unsigned> EstimateBlockFrequencies(const Region& r, bool call_returns) {
  constexpr unsigned kMaxLoopDepth = 3;
  const unsigned n = r.blocks.size();
  std::vector<std::vector<BlockId>> predecessors(n);
  for (BlockId b = 0; b < n; ++b)
    for (const auto& e : r.blocks[b].successors)
      if (e.target != kInvalid && e.target < n) predecessors[e.target].push_back(b);
  // One natural loop per header: the union over its back edges. Blocks before
  // the header are never part of it, so an entry that bypasses the header
  // (irreducible flow) cannot pull the whole region into the loop.
  auto loop_depths = [&] {
    std::vector<unsigned> depth(n, 0);
    std::vector<bool> body(n);
    std::vector<BlockId> work;
    for (BlockId h = 0; h < n; ++h) {
      std::fill(body.begin(), body.end(), false);
      body[h] = true;
      work.clear();
      bool loop = false;
      for (auto p : predecessors[h])
        if (p >= h) {
          loop = true;
          if (!body[p]) {
            body[p] = true;
            work.push_back(p);
          }
        }
      if (!loop) continue;
      while (!work.empty()) {
        const auto b = work.back();
        work.pop_back();
        for (auto p : predecessors[b])
          if (p > h && !body[p]) {
            body[p] = true;
            work.push_back(p);
          }
      }
      for (BlockId b = h; b < n; ++b) depth[b] += body[b];
    }
    return depth;
  };
  auto depth = loop_depths();
  if (call_returns) {
    // A call leaves the region and comes back at its return address. When
    // that is an entry (a function-level unit), the call's block precedes the
    // entry's block, so a loop around the call is a loop and the loops inside
    // it nest in it: an inner loop otherwise looked no hotter than the outer
    // blocks around it. The calling block itself keeps its depth without
    // these edges, as before: a call in a loop is often on a rare path (a
    // buffer refill, an error), and weighing it like the loop body cost the
    // loop's own values registers (lzma Bt4_MatchFinder_Skip, +12%).
    std::vector<BlockId> calls;
    for (BlockId b = r.entry_count; b < n; ++b)
      if (const BlockId target = ReturnBlock(r, b); target != kInvalid && target < n) {
        predecessors[target].push_back(b);
        calls.push_back(b);
      }
    if (!calls.empty()) {
      const auto plain = depth;
      depth = loop_depths();
      for (auto b : calls) depth[b] = plain[b];
    }
  }
  std::vector<unsigned> frequency(n);
  for (BlockId b = 0; b < n; ++b) frequency[b] = 1u << (3 * std::min(depth[b], kMaxLoopDepth));
  return frequency;
}
std::optional<NativeAllocation> AllocateNative(const Region& r,
                                               std::span<const unsigned> regs,
                                               std::span<const unsigned> vector_regs,
                                               NativeAllocationOptions options) {
  if (Verify(r) || regs.empty()) return std::nullopt;
  std::set<unsigned> unique;
  for (auto reg : regs)
    if (reg >= 32 || !unique.insert(reg).second) return std::nullopt;
  unique.clear();
  for (auto reg : vector_regs)
    if (reg >= 32 || !unique.insert(reg).second) return std::nullopt;
  NativeAllocation out;
  const bool scalable = options.scalable;
  const unsigned count = r.values.size();
  out.locations.resize(count);
  out.last_use.assign(count, -1);
  std::vector<bool> live(count), candidate(count);
  // lazy_flags (NativeAllocationOptions): a use of a lazy or tagged NZCV
  // value also uses its operands, values of the same block.
  std::vector<std::optional<LazyFlags>> lazy;
  if (options.lazy_flags)
    lazy = AnalyzeLazyFlags(r, EstimateBlockFrequencies(r, options.call_return_frequency));
  auto operands = [&](ValueId v) {
    std::array<ValueId, 2> result{kInvalid, kInvalid};
    if (v != kInvalid && !lazy.empty() && lazy[v]) result = {lazy[v]->a.value, lazy[v]->b.value};
    return result;
  };
  // Lazy values without a register; a tagged parameter has one.
  auto stateless = [&](ValueId v) { return !lazy.empty() && lazy[v] && !lazy[v]->tagged; };
  auto root = [&](ValueId v) {
    if (v == kInvalid) return;
    live[v] = true;
    for (ValueId o : operands(v))
      if (o != kInvalid) live[o] = true;
  };
  for (const auto& b : r.blocks) {
    root(b.condition);
    root(b.dynamic_target);
    root(b.runtime_operand);
    for (const auto& e : b.successors)
      for (unsigned s = 0; s < kStateSlots; ++s) root(e.arguments[s]);
    for (const auto& n : b.nodes)
      if (n.snapshot != kInvalid)
        for (unsigned s = 0; s < kStateSlots; ++s) root(r.snapshots[n.snapshot].values[s]);
  }
  auto observable = [&](const Node& n) {
    return HasMemoryEffect(n.op) || (n.output != kInvalid && live[n.output]) ||
           (n.fpsr_out != kInvalid && live[n.fpsr_out]);
  };
  // pc_relative_addresses: the emitter does not read the address of a
  // PC-relative access.
  auto uses = [&](const Node& n) {
    auto inputs = Inputs(n);
    if (options.pc_relative_addresses && PcRelativeAccess(r, n)) inputs[0] = kInvalid;
    return inputs;
  };
  for (const auto& b : r.blocks)
    for (auto i = b.nodes.rbegin(); i != b.nodes.rend(); ++i)
      if (observable(*i))
        for (auto v : uses(*i)) root(v);
  std::vector<int> parameter_slot(count, -1);
  for (const auto& b : r.blocks)
    for (unsigned s = 0; s < kStateSlots; ++s) parameter_slot[b.parameters[s]] = s;
  std::array<unsigned, kStateSlots> scores{};
  auto score = [&](ValueId v) {
    if (v != kInvalid && parameter_slot[v] >= 0) ++scores[parameter_slot[v]];
  };
  for (const auto& b : r.blocks) {
    score(b.condition);
    score(b.dynamic_target);
    score(b.runtime_operand);
    for (const auto& n : b.nodes)
      if (observable(n))
        for (auto v : uses(n)) score(v);
  }
  // A changed architectural value can be needed only by a later fault or
  // signal snapshot. Keeping it in a register across internal edges avoids
  // an unconditional home store on every iteration, even without a normal use.
  for (const auto& b : r.blocks)
    for (const auto& e : b.successors)
      if (e.target != kInvalid)
        for (unsigned s = 0; s < kStateSlots; ++s)
          if (r.values[e.arguments[s]].definition >= 0) ++scores[s];
  std::vector<unsigned> weight(count, 1), clobbers(count);
  std::vector<std::vector<ValueId>> conflict(count), affinity(count);
  const auto frequency = options.loop_frequency
                             ? EstimateBlockFrequencies(r, options.call_return_frequency)
                             : std::vector<unsigned>{};
  // home_residency (NativeAllocationOptions). Not GPR/vector slots: NZCV and
  // the FP control and status words have special lowerings, and the exclusive
  // monitor is rarely live.
  std::vector<bool> resident(count);
  if (options.home_residency) {
    const auto freq =
        frequency.empty() ? EstimateBlockFrequencies(r, options.call_return_frequency) : frequency;
    const auto homes = HomeSlots(r);
    std::vector<bool> computed(count);
    for (const auto& b : r.blocks) {
      for (const auto& n : b.nodes)
        if (observable(n))
          for (auto v : uses(n))
            if (v != kInvalid) computed[v] = true;
      for (auto v : {b.condition, b.dynamic_target, b.runtime_operand})
        if (v != kInvalid) computed[v] = true;
    }
    auto forwarding = [&](unsigned bi, unsigned s) {
      return bi >= r.entry_count && s < kNzcvSlot && scores[s] &&
             !computed[r.blocks[bi].parameters[s]];
    };
    std::vector<ValueId> chain(count);
    std::iota(chain.begin(), chain.end(), 0);
    auto find = [&](ValueId v) {
      while (chain[v] != v) {
        chain[v] = chain[chain[v]];
        v = chain[v];
      }
      return v;
    };
    for (unsigned bi = r.entry_count; bi < r.blocks.size(); ++bi)
      for (const auto& e : r.blocks[bi].successors)
        if (e.target != kInvalid)
          for (unsigned s = 0; s < kNzcvSlot; ++s)
            if (forwarding(bi, s) && forwarding(e.target, s) &&
                e.arguments[s] == r.blocks[bi].parameters[s])
              chain[find(r.blocks[e.target].parameters[s])] = find(r.blocks[bi].parameters[s]);
    // Per chain: what residency saves (exit write-backs of values not equal
    // to their homes, and entry imports) against what it costs (stores where
    // another value enters the chain, loads where the chain's value leaves it
    // for a candidate), each at its block's estimated frequency.
    std::vector<uint64_t> gain(count), cost(count);
    std::vector<bool> entered(r.blocks.size());
    for (unsigned e = 0; e < r.entry_count; ++e) entered[r.blocks[e].successors[0].target] = true;
    for (unsigned bi = r.entry_count; bi < r.blocks.size(); ++bi) {
      const auto& b = r.blocks[bi];
      unsigned exits = b.runtime != RuntimeOperation::kNone || b.dynamic_target != kInvalid;
      if (!exits)
        for (const auto& e : b.successors) exits += e.target == kInvalid;
      for (unsigned s = 0; s < kNzcvSlot; ++s) {
        const auto p = b.parameters[s];
        if (forwarding(bi, s)) {
          const auto root = find(p);
          if (homes[p] != int(s) || !options.home_values) gain[root] += uint64_t(exits) * freq[bi];
          if (entered[bi]) gain[root] += freq[bi];
          for (const auto& e : b.successors)
            if (e.target != kInvalid && e.arguments[s] == p && !forwarding(e.target, s))
              cost[root] += freq[bi];
        }
        for (const auto& e : b.successors) {
          if (e.target == kInvalid || !forwarding(e.target, s)) continue;
          const auto a = e.arguments[s];
          const bool inside = a == p && forwarding(bi, s);
          if (!inside && !(options.home_values && homes[a] == int(s)))
            cost[find(r.blocks[e.target].parameters[s])] += freq[bi];
        }
      }
    }
    for (unsigned bi = r.entry_count; bi < r.blocks.size(); ++bi)
      for (unsigned s = 0; s < kNzcvSlot; ++s)
        if (forwarding(bi, s)) {
          const auto root = find(r.blocks[bi].parameters[s]);
          resident[r.blocks[bi].parameters[s]] = gain[root] > cost[root];
        }
  }
  // Dying-operand reuse inside a block, weighted like a forward edge copy of
  // the same frequency: either way a missed preference costs one move there.
  std::map<std::pair<ValueId, ValueId>, unsigned> reuse_weights;
  // Scalable: interference and reuse pairs in one flat list each instead of
  // per-value vectors and an ordered map.
  std::vector<std::pair<ValueId, ValueId>> conflict_pairs;
  std::vector<std::pair<std::pair<ValueId, ValueId>, unsigned>> reuse_list;
  for (unsigned bi = 0; bi < r.blocks.size(); ++bi) {
    const auto& b = r.blocks[bi];
    unsigned loop_weight = 1;
    if (options.loop_frequency)
      loop_weight = frequency[bi];
    else
      for (const auto& edge : b.successors)
        if (edge.target != kInvalid && edge.target <= bi) loop_weight = 8;
    auto use = [&](ValueId v, int point, unsigned profit = 1) {
      if (v != kInvalid) {
        out.last_use[v] = std::max(out.last_use[v], point);
        weight[v] += profit * loop_weight;
        for (ValueId o : operands(v))
          if (o != kInvalid) out.last_use[o] = std::max(out.last_use[o], point);
      }
    };
    auto state = [&](const StateValues& s, int point) {
      for (unsigned i = 0; i < kStateSlots; ++i) use(s[i], point, 0);
    };
    for (unsigned i = 0; i < b.nodes.size(); ++i) {
      const auto& n = b.nodes[i];
      if (!observable(n)) continue;
      for (auto v : uses(n)) use(v, i);
      if (n.snapshot != kInvalid) state(r.snapshots[n.snapshot].values, i);
    }
    use(b.condition, b.nodes.size());
    use(b.dynamic_target, b.nodes.size());
    use(b.runtime_operand, b.nodes.size());
    for (const auto& e : b.successors) state(e.arguments, b.nodes.size());
    std::vector<ValueId> ordered;
    for (unsigned s = 0; s < kStateSlots; ++s) {
      auto id = b.parameters[s];
      out.locations[id] = ValueLocation{LocationKind::kHome, SlotType(s), s, {}};
      // Only parameters actually used by computations merit a location. Merely
      // forwarding an untouched architectural register keeps its existing home.
      // There is no fixed half-bank reservation; pressure decides which values spill.
      // Entry blocks receive the guest state from outside, in its homes.
      if (bi >= r.entry_count && scores[s] && out.last_use[id] >= 0 && !resident[id] &&
          !stateless(id)) {
        candidate[id] = true;
        ordered.push_back(id);
      } else if (!lazy.empty() && lazy[id] && lazy[id]->tagged) {
        // A tagged parameter needs its register; without one, it keeps NZCV.
        lazy[id].reset();
      }
    }
    for (unsigned i = 0; i < b.nodes.size(); ++i) {
      const auto& n = b.nodes[i];
      if (n.output != kInvalid && n.op == Op::kConstant)
        out.locations[n.output] =
            ValueLocation{LocationKind::kConstant,
                          Type::kI64,
                          0,
                          {n.immediate & (n.width == 32 ? UINT32_MAX : UINT64_MAX), 0}};
      for (auto id : {n.fpsr_out, n.output})
        if (id != kInvalid && out.last_use[id] >= 0 && !(id == n.output && n.op == Op::kConstant) &&
            !stateless(id)) {
          candidate[id] = true;
          ordered.push_back(id);
        }
    }
    // Count call-clobbering operations once. Every value queries an interval
    // of this same block; rescanning the nodes per value makes compilation
    // unnecessarily quadratic for long-lived values and recovery snapshots.
    std::vector<unsigned> clobber_prefix(b.nodes.size() + 1);
    for (unsigned i = 0; i < b.nodes.size(); ++i)
      clobber_prefix[i + 1] =
          clobber_prefix[i] + (b.nodes[i].op == Op::kFloat || b.nodes[i].op == Op::kAtomic ||
                               b.nodes[i].op == Op::kStoreExclusive);
    std::vector<ValueId> active;
    for (auto id : ordered) {
      const int point = r.values[id].definition;
      active.erase(
          std::remove_if(
              active.begin(), active.end(), [&](auto v) { return out.last_use[v] < point; }),
          active.end());
      // These scalar lowerings consume every source before publishing their
      // single result, and cannot fault. Reusing a dying operand at this exact
      // position is safe; memory/vector multi-step operations stay conservative.
      const Node* defining = point >= 0 ? &b.nodes[point] : nullptr;
      const bool delayed_load =
          defining && defining->output == id &&
          (defining->op == Op::kLoad || defining->op == Op::kVectorLoad ||
           defining->op == Op::kAtomic || defining->op == Op::kStoreExclusive);
      bool can_reuse = false;
      if (defining && defining->output == id && defining->snapshot == kInvalid) {
        switch (defining->op) {
          case Op::kFloat:
          case Op::kAdd:
          case Op::kSub:
          case Op::kAnd:
          case Op::kOr:
          case Op::kXor:
          case Op::kMul:
          case Op::kMulHighSigned:
          case Op::kMulHighUnsigned:
          case Op::kShl:
          case Op::kLsr:
          case Op::kAsr:
          case Op::kRor:
          case Op::kNot:
          case Op::kSignExtend:
          case Op::kInsert16:
          case Op::kEqual:
          case Op::kUlt:
          case Op::kSelect:
          case Op::kCondition:
          case Op::kSignedDivide:
          case Op::kUnsignedDivide:
            can_reuse = true;
            break;
          default:
            break;
        }
      }
      for (auto v : active)
        if (r.values[v].type == r.values[id].type) {
          bool reused = delayed_load && out.last_use[v] == point;
          // FP lowerings stage/consume the incoming sticky status before
          // publishing it, including the general-integer result fast paths.
          if (defining && defining->op == Op::kFloat && id == defining->fpsr_out &&
              v == defining->fpsr_in && out.last_use[v] == point)
            reused = true;
          if (can_reuse && out.last_use[v] == point) {
            for (auto input : Inputs(*defining))
              if (input == v) reused = true;
          }
          if (reused) {
            affinity[v].push_back(id);
            affinity[id].push_back(v);
            if (options.loop_frequency) {
              if (scalable)
                reuse_list.push_back({std::minmax(v, id), 64 * frequency[bi]});
              else
                reuse_weights[std::minmax(v, id)] += 64 * frequency[bi];
            }
          } else if (scalable) {
            conflict_pairs.push_back({v, id});
          } else {
            conflict[v].push_back(id);
            conflict[id].push_back(v);
          }
        }
      active.push_back(id);
      const int first = std::max(0, point + 1);
      const int end = std::min(out.last_use[id], int(b.nodes.size()));
      if (first < end) clobbers[id] += (clobber_prefix[end] - clobber_prefix[first]) * loop_weight;
    }
  }
  // Edge arguments are parallel copies, so predecessor and successor values
  // may share locations when they do not interfere. Keep these preferences
  // across the entire CFG, including back edges and join parameters.
  for (const auto& b : r.blocks)
    for (const auto& e : b.successors)
      if (e.target != kInvalid)
        for (unsigned s = 0; s < kStateSlots; ++s) {
          auto a = e.arguments[s], z = r.blocks[e.target].parameters[s];
          if (a != z && candidate[a] && candidate[z]) {
            affinity[a].push_back(z);
            affinity[z].push_back(a);
          }
        }
  // Coalesce copy-connected values before coloring. A color preference alone
  // cannot reconcile already-colored cliques on opposite sides of a CFG edge.
  // The conservative high-degree-neighbor test avoids introducing spills into
  // an otherwise colorable graph. Recovery interference is never removed.
  std::vector<ValueId> representative(count);
  std::iota(representative.begin(), representative.end(), 0);
  const auto original_candidate = candidate;
  auto root_of = [&](ValueId v) {
    while (representative[v] != v) {
      representative[v] = representative[representative[v]];
      v = representative[v];
    }
    return v;
  };
  // home_values: a value equal to its slot's home (HomeSlots) stays equal
  // while the region does not write that home. Inside a region a home is
  // written only by an edge into a parameter left in its home (before
  // coloring, every parameter that is not a candidate) and the FPSR home by
  // settling deferred host Flags: such slots are dropped. Spilling a home
  // value costs only its reloads: no store, no import, no slot. Coalesced
  // groups of one slot's home values are therefore ordered for spilling by
  // their uses alone, without one base weight per member: a chain of LR
  // parameters through a function, read once by its return, otherwise
  // outweighed values used in the function's loops.
  std::vector<int8_t> home, home_group;
  std::vector<unsigned> members;
  if (options.home_values) {
    home = HomeSlots(r);
    std::array<bool, kStateSlots> written{};
    written[kFpsrSlot] = true;
    for (const auto& b : r.blocks)
      for (const auto& e : b.successors) {
        if (e.target == kInvalid) continue;
        const auto& parameters = r.blocks[e.target].parameters;
        for (unsigned s = 0; s < kStateSlots; ++s)
          if (!candidate[parameters[s]] && home[e.arguments[s]] != int(s)) written[s] = true;
      }
    for (auto& slot : home)
      if (slot >= 0 && written[slot]) slot = -1;
    home_group = home;
    members.assign(count, 1);
  }
  auto merge_home = [&](ValueId a, ValueId z) {
    if (home.empty()) return;
    members[a] += members[z];
    if (home_group[a] != home_group[z]) home_group[a] = -1;
  };
  // Scalable: interference is a bit matrix over the candidates, numbered
  // densely in ValueId order. Membership tests, the unions and neighbor scans
  // of coalescing are word operations, and neighbor lists come out sorted.
  std::vector<uint32_t> dense;
  std::vector<ValueId> dense_ids;
  if (scalable) {
    dense.assign(count, kInvalid);
    for (ValueId v = 0; v < count; ++v)
      if (candidate[v]) {
        dense[v] = dense_ids.size();
        dense_ids.push_back(v);
      }
  }
  const bool matrix = scalable && dense_ids.size() <= options.matrix_limit;
  if (scalable && !matrix)
    for (auto [v, id] : conflict_pairs) {
      conflict[v].push_back(id);
      conflict[id].push_back(v);
    }
  const size_t words = matrix ? (dense_ids.size() + 63) / 64 : 0;
  std::vector<uint64_t> bits(matrix ? dense_ids.size() * words : 0);
  // Current degree of each matrix node, as graph[v].size() below.
  std::vector<unsigned> matrix_degree(matrix ? dense_ids.size() : 0);
  auto row = [&](uint32_t i) { return bits.data() + i * words; };
  auto test = [&](uint32_t i, uint32_t j) { return (row(i)[j / 64] >> (j % 64)) & 1; };
  auto set_bit = [&](uint32_t i, uint32_t j) { row(i)[j / 64] |= uint64_t{1} << (j % 64); };
  if (matrix) {
    for (auto [v, id] : conflict_pairs) {
      const uint32_t i = dense[v], j = dense[id];
      if (test(i, j)) continue;
      set_bit(i, j);
      set_bit(j, i);
      ++matrix_degree[i];
      ++matrix_degree[j];
    }
  }
  conflict_pairs = {};
  // Adjacency is a sorted unique vector. Coalescing repeatedly forms unions
  // of these small sets; tree nodes caused an allocation/free per neighbor on
  // every attempted merge, including merges that the pressure check rejects.
  auto graph = std::move(conflict);
  if (!matrix)
    for (auto& neighbors : graph) {
      std::sort(neighbors.begin(), neighbors.end());
      neighbors.erase(std::unique(neighbors.begin(), neighbors.end()), neighbors.end());
    }
  std::map<std::pair<ValueId, ValueId>, unsigned> copy_weights;
  // Copies in pair order with their summed weights: copy_weights, or with
  // scalable, sorted and merged here.
  std::vector<std::pair<std::pair<ValueId, ValueId>, unsigned>> copy_list;
  auto prefer = [&](ValueId a, ValueId z, unsigned score) {
    if (a == z || !candidate[a] || !candidate[z]) return;
    if (scalable)
      copy_list.push_back({std::minmax(a, z), score});
    else
      copy_weights[std::minmax(a, z)] += score;
  };
  if (options.loop_frequency) {
    if (scalable)
      for (auto [pair, score] : reuse_list) prefer(pair.first, pair.second, score);
    else
      for (auto [pair, score] : reuse_weights) prefer(pair.first, pair.second, score);
  } else {
    for (ValueId v = 0; v < count; ++v)
      for (auto z : affinity[v])
        if (v < z) prefer(v, z, 1);
  }
  for (unsigned bi = r.entry_count; bi < r.blocks.size(); ++bi)
    for (const auto& e : r.blocks[bi].successors)
      if (e.target != kInvalid) {
        // An edge runs about as often as the colder of its two blocks: a
        // loop's own back edge at the loop's frequency, its entry and exit
        // edges at the enclosing frequency.
        const unsigned edge_frequency =
            options.loop_frequency ? std::min(frequency[bi], frequency[e.target]) : 1;
        const unsigned edge_score = (e.target <= bi ? 128 : 64) * edge_frequency;
        for (unsigned s = 0; s < kStateSlots; ++s)
          prefer(e.arguments[s], r.blocks[e.target].parameters[s], edge_score);
      }
  if (scalable) {
    std::sort(copy_list.begin(), copy_list.end());
    size_t merged = 0;
    for (const auto& copy : copy_list)
      if (merged && copy_list[merged - 1].first == copy.first)
        copy_list[merged - 1].second += copy.second;
      else
        copy_list[merged++] = copy;
    copy_list.resize(merged);
  } else {
    copy_list.assign(copy_weights.begin(), copy_weights.end());
  }
  std::vector<std::pair<unsigned, std::pair<ValueId, ValueId>>> copies;
  for (auto [pair, score] : copy_list) copies.push_back({score, pair});
  std::sort(copies.rbegin(), copies.rend());
  std::vector<ValueId> neighbors;
  // Merges the groups of `first` and `second` unless they interfere or, when
  // `conservative`, the Briggs and George tests reject the merge.
  auto merge = [&](ValueId first, ValueId second, bool conservative) {
    auto a = root_of(first), z = root_of(second);
    if (a == z) return;
    const unsigned k = r.values[a].type == Type::kV128 ? vector_regs.size() : regs.size();
    if (matrix) {
      // The same Briggs/George decisions and merge as below, on matrix rows.
      const uint32_t ia = dense[a], iz = dense[z];
      if (test(ia, iz)) return;
      uint64_t* ra = row(ia);
      uint64_t* rz = row(iz);
      unsigned high = 0;
      for (size_t w = 0; conservative && w < words; ++w)
        for (uint64_t m = ra[w] | rz[w]; m; m &= m - 1)
          high += matrix_degree[w * 64 + std::countr_zero(m)] >= k;
      if (conservative && high >= k) {
        auto covered = [&](const uint64_t* x, const uint64_t* y) {
          for (size_t w = 0; w < words; ++w)
            for (uint64_t m = x[w] & ~y[w]; m; m &= m - 1)
              if (matrix_degree[w * 64 + std::countr_zero(m)] >= k) return false;
          return true;
        };
        if (!options.george_coalescing || !(covered(ra, rz) || covered(rz, ra))) return;
      }
      representative[z] = a;
      candidate[z] = false;
      weight[a] += weight[z];
      clobbers[a] += clobbers[z];
      merge_home(a, z);
      for (size_t w = 0; w < words; ++w)
        for (uint64_t m = rz[w]; m; m &= m - 1) {
          const uint32_t t = w * 64 + std::countr_zero(m);
          row(t)[iz / 64] &= ~(uint64_t{1} << (iz % 64));
          if (test(t, ia))
            --matrix_degree[t];
          else
            set_bit(t, ia);
        }
      unsigned degree_a = 0;
      for (size_t w = 0; w < words; ++w) {
        ra[w] |= rz[w];
        rz[w] = 0;
        degree_a += std::popcount(ra[w]);
      }
      matrix_degree[ia] = degree_a;
      matrix_degree[iz] = 0;
      return;
    }
    if (std::binary_search(graph[a].begin(), graph[a].end(), z)) return;
    neighbors.clear();
    neighbors.reserve(graph[a].size() + graph[z].size());
    std::set_union(graph[a].begin(),
                   graph[a].end(),
                   graph[z].begin(),
                   graph[z].end(),
                   std::back_inserter(neighbors));
    unsigned high = 0;
    for (auto v : neighbors)
      if (conservative && graph[v].size() >= k) ++high;
    if (high >= k) {
      // George: merging is also safe when every significant neighbor of one
      // side already interferes with the other; the merged node is then no
      // harder to color than that other side. Under high pressure the Briggs
      // count rejects almost everything, including a loop variable whose old
      // and new values never overlap while loop invariants fill the block.
      auto covered = [&](ValueId x, ValueId y) {
        for (auto t : graph[x])
          if (graph[t].size() >= k && !std::binary_search(graph[y].begin(), graph[y].end(), t))
            return false;
        return true;
      };
      if (!options.george_coalescing || !(covered(a, z) || covered(z, a))) return;
    }
    representative[z] = a;
    candidate[z] = false;
    weight[a] += weight[z];
    clobbers[a] += clobbers[z];
    merge_home(a, z);
    for (auto v : graph[z]) {
      auto& adjacent = graph[v];
      auto old = std::lower_bound(adjacent.begin(), adjacent.end(), z);
      if (old != adjacent.end() && *old == z) adjacent.erase(old);
      auto replacement = std::lower_bound(adjacent.begin(), adjacent.end(), a);
      if (replacement == adjacent.end() || *replacement != a) adjacent.insert(replacement, a);
    }
    graph[a].swap(neighbors);
    graph[z].clear();
  };
  // trivial_parameters (NativeAllocationOptions): these copies keep their
  // place in the order but skip the conservative tests.
  std::vector<std::pair<ValueId, ValueId>> trivial;
  if (options.trivial_parameters) {
    std::vector<unsigned> incoming(r.blocks.size());
    for (const auto& b : r.blocks)
      for (const auto& e : b.successors)
        if (e.target != kInvalid) ++incoming[e.target];
    for (const auto& b : r.blocks)
      for (const auto& e : b.successors)
        if (e.target != kInvalid && incoming[e.target] == 1)
          for (unsigned s = 0; s < kStateSlots; ++s) {
            const auto a = e.arguments[s], z = r.blocks[e.target].parameters[s];
            if (a != z && candidate[a] && candidate[z]) trivial.push_back(std::minmax(a, z));
          }
    std::sort(trivial.begin(), trivial.end());
  }
  for (const auto& [score, pair] : copies)
    merge(pair.first, pair.second, !std::binary_search(trivial.begin(), trivial.end(), pair));
  if (matrix) {
    for (uint32_t i = 0; i < dense_ids.size(); ++i) {
      if (!candidate[dense_ids[i]]) continue;
      auto& list = graph[dense_ids[i]];
      list.reserve(matrix_degree[i]);
      for (size_t w = 0; w < words; ++w)
        for (uint64_t m = row(i)[w]; m; m &= m - 1)
          list.push_back(dense_ids[w * 64 + std::countr_zero(m)]);
    }
    bits = {};
  }
  conflict = std::move(graph);
  for (auto& values : affinity) values.clear();
  // Parallel to affinity: the copy weight behind each preference.
  std::vector<std::vector<unsigned>> affinity_weight(count);
  for (auto [pair, score] : copy_list) {
    auto a = root_of(pair.first), z = root_of(pair.second);
    if (a != z) {
      affinity[a].push_back(z);
      affinity[z].push_back(a);
      affinity_weight[a].push_back(score);
      affinity_weight[z].push_back(score);
    }
  }
  // Color the region interference graph. Simplification prioritizes values
  // with inexpensive spills; reverse selection preserves hot values. Types
  // have independent register/spill banks, including at CFG joins.
  std::vector<bool> remaining = candidate;
  std::vector<unsigned> degree(count);
  // The spill order's weight; home groups count their uses only.
  std::vector<unsigned> order_weight = weight;
  for (ValueId v = 0; !home.empty() && v < count; ++v)
    if (candidate[v] && home_group[v] >= 0)
      order_weight[v] = std::max(1u, weight[v] - std::min(weight[v], members[v]));
  std::vector<ValueId> stack;
  for (unsigned i = 0; i < count; ++i) degree[i] = conflict[i].size();
  // Most SSA IDs are untouched architectural block parameters. Restrict the
  // repeated selection scan to actual allocation candidates, in the original
  // ValueId order so all score ties and resulting machine code stay identical.
  std::vector<ValueId> candidates;
  for (ValueId v = 0; v < count; ++v)
    if (candidate[v]) candidates.push_back(v);
  unsigned left = candidates.size();
  if (scalable) {
    // The scan below picks the first value, in ValueId order, that is easy
    // (degree < k) before any hard one, with the least weight/(degree + 1).
    // A heap ordered the same way picks the same value. Degrees only fall,
    // which only raises the key of a hard value, so an entry with an outdated
    // degree is a lower bound and is pushed again when it surfaces. Becoming
    // easy lowers the key, so that pushes a new entry at once.
    std::vector<uint8_t> k_of(count);
    for (ValueId v : candidates)
      k_of[v] = r.values[v].type == Type::kV128 ? vector_regs.size() : regs.size();
    struct Entry {
      ValueId id;
      unsigned degree;
    };
    auto after = [&](const Entry& x, const Entry& y) {  // y is picked before x.
      const bool easy_x = x.degree < k_of[x.id], easy_y = y.degree < k_of[y.id];
      if (easy_x != easy_y) return easy_y;
      const uint64_t px = uint64_t(order_weight[x.id]) * (y.degree + 1),
                     py = uint64_t(order_weight[y.id]) * (x.degree + 1);
      if (px != py) return py < px;
      return y.id < x.id;
    };
    std::priority_queue<Entry, std::vector<Entry>, decltype(after)> heap(after);
    std::vector<unsigned> queued(count);  // Degree of the live entry of a value.
    for (ValueId v : candidates) {
      heap.push({v, degree[v]});
      queued[v] = degree[v];
    }
    while (left) {
      const Entry e = heap.top();
      heap.pop();
      if (!remaining[e.id] || e.degree != queued[e.id]) continue;  // Superseded.
      if (e.degree != degree[e.id]) {
        heap.push({e.id, degree[e.id]});
        queued[e.id] = degree[e.id];
        continue;
      }
      remaining[e.id] = false;
      --left;
      stack.push_back(e.id);
      for (auto v : conflict[e.id])
        if (remaining[v] && --degree[v] + 1 == k_of[v]) {
          heap.push({v, degree[v]});
          queued[v] = degree[v];
        }
    }
  }
  while (left) {
    ValueId pick = kInvalid;
    bool low = false;
    for (ValueId v : candidates)
      if (remaining[v]) {
        unsigned k = r.values[v].type == Type::kV128 ? vector_regs.size() : regs.size();
        bool easy = degree[v] < k;
        if (pick == kInvalid || (easy && !low) ||
            (easy == low && uint64_t(order_weight[v]) * (degree[pick] + 1) <
                                uint64_t(order_weight[pick]) * (degree[v] + 1))) {
          pick = v;
          low = easy;
        }
      }
    remaining[pick] = false;
    --left;
    stack.push_back(pick);
    for (auto v : conflict[pick])
      if (remaining[v]) --degree[v];
  }
  uint32_t scalar_spill_bytes = 0, vector_spill_bytes = 0;
  // Scalable selection: interfering registers as a mask, interfering spill
  // slots (byte offsets, all multiples of 8) as reusable marks, and the copy
  // bonus of each register summed once.
  std::vector<uint8_t> slot_marks;
  std::vector<uint32_t> marked_slots;
  std::array<unsigned, 32> bonus{};
  for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
    auto id = *it;
    const auto type = r.values[id].type;
    const bool vector = type == Type::kV128;
    auto bank = vector ? vector_regs : regs;
    const auto kind = vector ? LocationKind::kVector : LocationKind::kGpr;
    std::set<unsigned> unavailable, unavailable_spills;
    uint32_t unavailable_mask = 0;
    for (auto v : conflict[id])
      if (out.locations[v]) {
        auto loc = *out.locations[v];
        if (scalable) {
          if (loc.kind == kind) unavailable_mask |= uint32_t{1} << loc.index;
          if (loc.kind == LocationKind::kSpill) {
            const uint32_t mark = loc.index / 8;
            if (mark >= slot_marks.size()) slot_marks.resize(mark + 1);
            if (!slot_marks[mark]) {
              slot_marks[mark] = 1;
              marked_slots.push_back(mark);
            }
          }
          continue;
        }
        if (loc.kind == kind) unavailable.insert(loc.index);
        if (loc.kind == LocationKind::kSpill) unavailable_spills.insert(loc.index);
      }
    auto register_taken = [&](unsigned reg) {
      return scalable ? ((unavailable_mask >> reg) & 1) != 0 : unavailable.count(reg) != 0;
    };
    auto slot_taken = [&](uint32_t slot) {
      return scalable ? slot / 8 < slot_marks.size() && slot_marks[slot / 8]
                      : unavailable_spills.count(slot) != 0;
    };
    if (scalable) {
      bonus.fill(0);
      for (unsigned j = 0; j < affinity[id].size(); ++j) {
        const auto v = affinity[id][j];
        if (out.locations[v] && out.locations[v]->kind == kind)
          bonus[out.locations[v]->index] +=
              options.loop_frequency ? affinity_weight[id][j] / 4 : 16;
      }
    }
    unsigned selected = 32, best = 0;
    for (auto reg : bank)
      if (!register_taken(reg)) {
        unsigned score = 1;
        // The shared precise FP body clobbers t2..t8 and vr9..vr16.
        // Prefer registers preserved by those bodies for values spanning calls;
        // callee-saved $s0..$s8 (r23..r31) survive every call.
        if (vector ? reg >= 17 : reg < 14 || reg >= 23) score += clobbers[id] * 4;
        // A copy partner already in this register removes that copy. With
        // loop_frequency the bonus follows the copy's weight (16 for a
        // forward edge outside loops), so a hot back edge outweighs cold ones.
        if (scalable) score += bonus[reg];
        for (unsigned j = 0; !scalable && j < affinity[id].size(); ++j) {
          const auto v = affinity[id][j];
          if (out.locations[v] && out.locations[v]->kind == kind && out.locations[v]->index == reg)
            score += options.loop_frequency ? affinity_weight[id][j] / 4 : 16;
        }
        if (selected == 32 || score > best) {
          selected = reg;
          best = score;
        }
      }
    if (selected != 32)
      out.locations[id] = ValueLocation{kind, type, selected, {}};
    else {
      unsigned bytes = vector ? 16 : 8, slot = 0;
      // Prefer the same spill location on edges, subject to interference.
      bool chosen = false;
      for (auto v : affinity[id])
        if (out.locations[v] && out.locations[v]->kind == LocationKind::kSpill &&
            !slot_taken(out.locations[v]->index)) {
          slot = out.locations[v]->index;
          chosen = true;
          break;
        }
      if (!chosen)
        while (slot_taken(slot)) slot += bytes;
      out.locations[id] = ValueLocation{LocationKind::kSpill, type, slot, {}};
      ++out.spilled_values;
      auto& total = vector ? vector_spill_bytes : scalar_spill_bytes;
      total = std::max(total, slot + bytes);
    }
    for (auto mark : marked_slots) slot_marks[mark] = 0;
    marked_slots.clear();
  }
  if (options.coalesce_spill_slots) {
    // Spilled roots join one group across a copy affinity (hottest first)
    // unless a member of one interferes with a member of the other. Values
    // are block-local, so a chain of spilled block parameters for the same
    // architectural register usually becomes one group: one slot, and no
    // load/store pair on the edges between its members. Each group then
    // gets the lowest slot that no interfering group of its type uses.
    auto spilled = [&](ValueId v) {
      return out.locations[v] && out.locations[v]->kind == LocationKind::kSpill;
    };
    std::vector<ValueId> group(count);
    std::iota(group.begin(), group.end(), 0);
    auto find = [&](ValueId v) {
      while (group[v] != v) {
        group[v] = group[group[v]];
        v = group[v];
      }
      return v;
    };
    std::vector<std::vector<ValueId>> members(count);
    std::vector<ValueId> roots;
    for (auto id : stack)
      if (spilled(id)) {
        members[id] = {id};
        roots.push_back(id);
      }
    std::vector<uint32_t> mark(count, 0);
    uint32_t epoch = 0;
    for (const auto& [score, pair] : copies) {
      auto a = root_of(pair.first), z = root_of(pair.second);
      if (a == z || !spilled(a) || !spilled(z) || r.values[a].type != r.values[z].type) continue;
      auto ga = find(a), gz = find(z);
      if (ga == gz) continue;
      ++epoch;
      for (auto m : members[gz]) mark[m] = epoch;
      bool interferes = false;
      for (auto m : members[ga]) {
        for (auto v : conflict[m])
          if (mark[v] == epoch) {
            interferes = true;
            break;
          }
        if (interferes) break;
      }
      if (interferes) continue;
      if (members[ga].size() < members[gz].size()) std::swap(ga, gz);
      group[gz] = ga;
      members[ga].insert(members[ga].end(), members[gz].begin(), members[gz].end());
      members[gz].clear();
    }
    std::vector<ValueId> groups;
    std::vector<uint64_t> group_weight(count, 0);
    for (auto id : roots) {
      group_weight[find(id)] += weight[id];
      if (find(id) == id) groups.push_back(id);
    }
    std::stable_sort(groups.begin(), groups.end(), [&](ValueId x, ValueId y) {
      return group_weight[x] > group_weight[y];
    });
    std::vector<int64_t> slot_of(count, -1);
    scalar_spill_bytes = vector_spill_bytes = 0;
    for (auto g : groups) {
      const bool vector = r.values[g].type == Type::kV128;
      const unsigned bytes = vector ? 16 : 8;
      std::set<int64_t> taken;
      for (auto m : members[g])
        for (auto v : conflict[m])
          if (spilled(v)) taken.insert(slot_of[find(v)]);
      unsigned slot = 0;
      while (taken.count(slot)) slot += bytes;
      slot_of[g] = slot;
      for (auto m : members[g]) out.locations[m]->index = slot;
      auto& total = vector ? vector_spill_bytes : scalar_spill_bytes;
      total = std::max(total, slot + bytes);
    }
  }
  out.spilled_values = 0;
  for (ValueId v = 0; v < count; ++v)
    if (original_candidate[v]) {
      out.locations[v] = out.locations[root_of(v)];
      if (out.locations[v]->kind == LocationKind::kSpill) ++out.spilled_values;
    }
  if (options.home_values) {
    // `home` dropped the slots whose home the region writes (above). A
    // spilled home value is already in its home: no slot, no store.
    // Only whole coalesced groups move: a member alone would need copies on
    // the edges it shared a slot across.
    for (ValueId v = 0; v < count; ++v) {
      auto& loc = out.locations[v];
      if (loc && loc->kind == LocationKind::kSpill && home[v] >= 0 &&
          home_group[root_of(v)] == home[v])
        loc = ValueLocation{LocationKind::kHome, loc->type, unsigned(home[v]), {}};
    }
    scalar_spill_bytes = vector_spill_bytes = 0;
    out.spilled_values = 0;
    for (const auto& loc : out.locations)
      if (loc && loc->kind == LocationKind::kSpill) {
        ++out.spilled_values;
        const bool vector = loc->type == Type::kV128;
        auto& total = vector ? vector_spill_bytes : scalar_spill_bytes;
        total = std::max(total, loc->index + (vector ? 16u : 8u));
      }
    out.home_slots = std::move(home);
  }
  uint32_t vector_base = (scalar_spill_bytes + 15) & ~15u;
  for (auto& loc : out.locations)
    if (loc && loc->kind == LocationKind::kSpill && loc->type == Type::kV128)
      loc->index += vector_base;
  out.spill_bytes = vector_base + vector_spill_bytes;
  if (!lazy.empty()) {
    // Each lazy or tagged value's kFlags location from its operands' final
    // locations, which hold them wherever the value is live.
    auto location = [&](const FlagsValue& v) -> std::optional<ValueLocation> {
      if (v.value == kInvalid)
        return ValueLocation{LocationKind::kConstant, Type::kI64, 0, {v.constant, 0}};
      return out.locations[v.value];
    };
    for (ValueId v = 0; v < count; ++v) {
      if (!lazy[v]) continue;
      FlagsOperands flags{lazy[v]->recipe, lazy[v]->tagged, {}, {}, {}};
      const auto a = location(lazy[v]->a);
      const auto b =
          lazy[v]->recipe.op == FlagsOp::kLogical ? ValueLocation{} : location(lazy[v]->b);
      if (!a || !b || (flags.tagged && !out.locations[v])) {
        // Only an unused value lacks operands; it needs no location.
        if (out.last_use[v] >= 0) return std::nullopt;
        lazy[v].reset();
        continue;
      }
      flags.a = *a;
      flags.b = *b;
      if (flags.tagged) flags.tag = *out.locations[v];
      const auto encoded = FlagsLocation(flags);
      if (!encoded) return std::nullopt;
      out.locations[v] = *encoded;
    }
    out.lazy_flags = std::move(lazy);
  }
  return out;
}
}  // namespace berberis::opt
