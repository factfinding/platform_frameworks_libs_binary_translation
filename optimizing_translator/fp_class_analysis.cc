// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/fp_class_analysis.h"

#include <algorithm>
namespace berberis::opt {
namespace {
struct Known {
  bool defined = false;
  Bits zero{}, one{};
  bool operator==(const Known&) const = default;
  static Known Any() { return {true, {}, {}}; }
};
Known Join(Known x, Known y) {
  if (!x.defined) return y;
  if (!y.defined) return x;
  return {true,
          {x.zero.low & y.zero.low, x.zero.high & y.zero.high},
          {x.one.low & y.one.low, x.one.high & y.one.high}};
}
uint64_t Lane(Bits b, unsigned bits, unsigned lane) {
  const unsigned position = bits * lane;
  return ((position < 64 ? b.low : b.high) >> (position % 64)) &
         (bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1);
}
void Put(Bits& b, uint64_t value, unsigned bits, unsigned lane) {
  const unsigned position = bits * lane;
  uint64_t mask = bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1;
  auto& half = position < 64 ? b.low : b.high;
  half = (half & ~(mask << (position % 64))) | ((value & mask) << (position % 64));
}
Known Compute(const Node& n, const std::vector<Known>& values) {
  Known out = Known::Any();
  if (n.op == Op::kConstant) {
    const uint64_t c = n.immediate & (n.width == 32 ? UINT32_MAX : UINT64_MAX);
    return {true, {~c, UINT64_MAX}, {c, 0}};
  }
  // Bit construction is independent of FPCR/FPSR. In particular MOVK must
  // retain the known bits from prior MOVZ/MOVK without requiring the separate
  // RegionIR optimizer to be enabled.
  const bool unary = n.op == Op::kInsert16 || n.op == Op::kNot;
  const bool binary = n.op == Op::kAnd || n.op == Op::kOr || n.op == Op::kXor || n.op == Op::kShl ||
                      n.op == Op::kLsr;
  if (unary || binary) {
    if (!values[n.inputs[0]].defined || (binary && !values[n.inputs[1]].defined)) return {};
    const auto& a = values[n.inputs[0]];
    uint64_t zero = 0, one = 0;
    const uint64_t mask = n.width == 32 ? UINT32_MAX : UINT64_MAX;
    if (n.op == Op::kInsert16) {
      const uint64_t field = uint64_t{0xffff} << n.shift;
      zero = (a.zero.low & ~field) | (~n.immediate & field);
      one = (a.one.low & ~field) | (n.immediate & field);
    } else if (n.op == Op::kNot) {
      zero = a.one.low;
      one = a.zero.low;
    } else {
      const auto& b = values[n.inputs[1]];
      if (n.op == Op::kAnd) {
        zero = a.zero.low | b.zero.low;
        one = a.one.low & b.one.low;
      } else if (n.op == Op::kOr) {
        zero = a.zero.low & b.zero.low;
        one = a.one.low | b.one.low;
      } else if (n.op == Op::kXor) {
        zero = (a.zero.low & b.zero.low) | (a.one.low & b.one.low);
        one = (a.zero.low & b.one.low) | (a.one.low & b.zero.low);
        if (n.inputs[0] == n.inputs[1]) {
          zero = UINT64_MAX;
          one = 0;
        }
      } else if ((b.zero.low | b.one.low) == UINT64_MAX) {
        const unsigned shift = b.one.low & (n.width - 1);
        if (n.op == Op::kShl) {
          zero = (a.zero.low << shift) | ((uint64_t{1} << shift) - 1);
          one = a.one.low << shift;
        } else {
          zero = ((a.zero.low & mask) >> shift) | (mask ^ (mask >> shift));
          one = (a.one.low & mask) >> shift;
        }
      }
    }
    return {true, {zero | ~mask, UINT64_MAX}, {one & mask, 0}};
  }
  const bool copy = n.op == Op::kVectorSplat || n.op == Op::kVectorInsert ||
                    n.op == Op::kVectorExtract || n.op == Op::kVectorBroadcast;
  if (!copy) return out;
  for (auto id : n.inputs)
    if (id != kInvalid && !values[id].defined) return {};
  const auto& input = values[n.inputs[0]];
  if (n.op == Op::kVectorInsert) {
    out = input;
    Put(out.zero, values[n.inputs[1]].zero.low, n.immediate, n.shift);
    Put(out.one, values[n.inputs[1]].one.low, n.immediate, n.shift);
  } else if (n.op == Op::kVectorExtract) {
    const uint64_t mask = n.immediate == 64 ? UINT64_MAX : (uint64_t{1} << n.immediate) - 1;
    out.zero = {Lane(input.zero, n.immediate, n.shift) | ~mask, UINT64_MAX};
    out.one = {Lane(input.one, n.immediate, n.shift), 0};
  } else {
    const auto zero =
        n.op == Op::kVectorSplat ? input.zero.low : Lane(input.zero, n.immediate, n.shift);
    const auto one =
        n.op == Op::kVectorSplat ? input.one.low : Lane(input.one, n.immediate, n.shift);
    out.zero = {0, n.width == 64 ? UINT64_MAX : 0};
    out.one = {};
    for (unsigned lane = 0; lane < n.width / n.immediate; ++lane) {
      Put(out.zero, zero, n.immediate, lane);
      Put(out.one, one, n.immediate, lane);
    }
  }
  return out;
}
uint8_t Classify(uint64_t zero, uint64_t one, unsigned width) {
  const unsigned fraction = width == 32 ? 23 : 52;
  const uint64_t frac = (uint64_t{1} << fraction) - 1;
  const uint64_t exponent = (width == 32 ? uint64_t{255} : uint64_t{2047}) << fraction;
  const uint64_t quiet = uint64_t{1} << (fraction - 1), payload = frac ^ quiet;
  const bool exp_zero = !(one & exponent), exp_nonzero = (zero & exponent) != exponent;
  const bool exp_ones = !(zero & exponent), exp_not_ones = (one & exponent) != exponent;
  const bool frac_zero = !(one & frac), frac_nonzero = (zero & frac) != frac;
  uint8_t classes = 0;
  if (exp_zero && frac_zero) classes |= kFpZero;
  if (exp_zero && frac_nonzero) classes |= kFpSubnormal;
  if (exp_nonzero && exp_not_ones) classes |= kFpNormal;
  if (exp_ones && frac_zero) classes |= kFpInfinity;
  if (exp_ones && !(zero & quiet)) classes |= kFpQuietNaN;
  if (exp_ones && !(one & quiet) && (zero & payload) != payload) classes |= kFpSignalingNaN;
  return classes;
}
}  // namespace
bool FpClassFacts::Within(ValueId value, unsigned width, unsigned lanes, uint8_t allowed) const {
  if ((width != 32 && width != 64) || !lanes || lanes > 128 / width || value >= single.size())
    return false;
  for (unsigned i = 0; i < lanes; ++i) {
    auto classes = width == 32 ? single[value][i] : dual[value][i];
    if (!classes || (classes & ~allowed)) return false;
  }
  return true;
}
std::optional<FpClassFacts> AnalyzeFpClasses(const Region& region, unsigned max_visits) {
  if (Verify(region)) return std::nullopt;
  std::vector<Known> values(region.values.size());
  std::vector<bool> reachable(region.blocks.size());
  reachable[0] = true;
  for (BlockId b = 0; b < region.entry_count; ++b)
    for (auto id : region.blocks[b].parameters) values[id] = Known::Any();
  bool changed = true;
  unsigned visits = 0;
  auto merge = [&](ValueId id, Known value) {
    auto next = Join(values[id], value);
    if (next != values[id]) {
      values[id] = next;
      changed = true;
    }
  };
  while (changed) {
    changed = false;
    for (unsigned bi = 0; bi < region.blocks.size(); ++bi) {
      if (!reachable[bi]) continue;
      const auto& b = region.blocks[bi];
      for (const auto& n : b.nodes) {
        if (++visits > max_visits) return std::nullopt;
        if (n.output != kInvalid) merge(n.output, Compute(n, values));
        if (n.fpsr_out != kInvalid) merge(n.fpsr_out, Known::Any());
        if (n.memory_out != kInvalid) merge(n.memory_out, Known::Any());
      }
      for (const auto& e : b.successors) {
        if (e.target == kInvalid) continue;
        if (!reachable[e.target]) {
          reachable[e.target] = true;
          changed = true;
        }
        for (unsigned s = 0; s < kSlots; ++s) {
          if (++visits > max_visits) return std::nullopt;
          merge(region.blocks[e.target].parameters[s], values[e.arguments[s]]);
        }
      }
    }
  }
  FpClassFacts out;
  out.single.resize(values.size());
  out.dual.resize(values.size());
  for (unsigned id = 0; id < values.size(); ++id) {
    for (unsigned lane = 0; lane < 4; ++lane)
      out.single[id][lane] = values[id].defined ? Classify(Lane(values[id].zero, 32, lane),
                                                           Lane(values[id].one, 32, lane), 32)
                                                : kFpAny;
    for (unsigned lane = 0; lane < 2; ++lane)
      out.dual[id][lane] = values[id].defined ? Classify(Lane(values[id].zero, 64, lane),
                                                         Lane(values[id].one, 64, lane), 64)
                                              : kFpAny;
  }
  return out;
}
}  // namespace berberis::opt
