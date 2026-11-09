// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/machine_ir.h"

#include <algorithm>
#include <bit>
#include <numeric>
namespace berberis::opt {
namespace {
using M = MachineInstruction;
using O = M::Opcode;
M Select(const Region& r, const Node& n) {
  M m;
  m.output = n.output;
  if (n.op == Op::kConstant) {
    m.opcode = O::kRematerialize;
    m.barrier = false;
    m.latency = 0;
    return m;
  }
  if (n.op != Op::kAdd && n.op != Op::kSub && n.op != Op::kAnd && n.op != Op::kOr &&
      n.op != Op::kXor && n.op != Op::kMul &&
      !(n.width == 64 && (n.op == Op::kShl || n.op == Op::kLsr || n.op == Op::kAsr)))
    return m;
  auto constant = [&](ValueId id) -> std::optional<uint64_t> {
    const auto& value = r.values[id];
    if (value.definition < 0) return std::nullopt;
    const auto& node = r.blocks[value.block].nodes[value.definition];
    if (node.op != Op::kConstant) return std::nullopt;
    return node.immediate & (node.width == 32 ? UINT32_MAX : UINT64_MAX);
  };
  m.inputs = {n.inputs[0], n.inputs[1]};
  auto right = constant(m.inputs[1]);
  if (!right && (n.op == Op::kAdd || n.op == Op::kAnd || n.op == Op::kOr || n.op == Op::kXor)) {
    if (auto left = constant(m.inputs[0])) {
      std::swap(m.inputs[0], m.inputs[1]);
      right = left;
    }
  }
  m.zero_extend_word = n.width == 32;
  if (n.op == Op::kAdd || n.op == Op::kSub) {
    m.opcode = n.op == Op::kAdd ? O::kAddD : O::kSubD;
    if (right) {
      const uint64_t delta = n.op == Op::kSub ? -*right : *right;
      const int64_t signed_delta = std::bit_cast<int64_t>(delta);
      if (signed_delta >= -2048 && signed_delta <= 2047) {
        m.opcode = O::kAddiD;
        m.immediate = delta;
        m.inputs[1] = kInvalid;
      }
    }
  } else if (n.op == Op::kMul) {
    m.opcode = O::kMulD;
    m.latency = 4;
  } else if (n.op == Op::kAnd || n.op == Op::kOr || n.op == Op::kXor) {
    m.opcode = n.op == Op::kAnd ? O::kAnd : n.op == Op::kOr ? O::kOr : O::kXor;
    if (right && n.op == Op::kAnd && *right && *right != UINT64_MAX && !(*right & (*right + 1))) {
      m.opcode = O::kBstrpickD;
      m.immediate = 63 - std::countl_zero(*right);
      m.inputs[1] = kInvalid;
    } else if (right && *right < 4096) {
      m.opcode = n.op == Op::kAnd ? O::kAndi : n.op == Op::kOr ? O::kOri : O::kXori;
      m.immediate = *right;
      m.inputs[1] = kInvalid;
    }
  } else {
    if (!right) return M{.output = n.output};
    m.opcode = n.op == Op::kShl ? O::kSlliD : n.op == Op::kLsr ? O::kSrliD : O::kSraiD;
    m.immediate = *right & 63;
    m.inputs[1] = kInvalid;
  }
  // Fixed scratch locations used only for home/spill/constant materialization.
  // They are outside the native allocator bank; no hidden allocated clobbers.
  m.scratch_gpr = (uint32_t{1} << 12) | (uint32_t{1} << 13);
  m.barrier = false;
  return m;
}
}  // namespace
std::optional<MachineIR> LowerLoongArch(const Region& region) {
  if (Verify(region)) return std::nullopt;
  MachineIR out;
  for (const auto& b : region.blocks) {
    auto& instructions = out.blocks.emplace_back();
    for (const auto& n : b.nodes) {
      auto m = Select(region, n);
      if (m.opcode == O::kOpaque)
        ++out.opaque;
      else
        ++out.selected;
      instructions.push_back(m);
    }
  }
  return out;
}
std::optional<std::string> VerifyMachineIR(const Region& region, const MachineIR& machine) {
  if (auto error = Verify(region)) return error;
  if (region.blocks.size() != machine.blocks.size()) return "machine block count";
  for (unsigned b = 0; b < region.blocks.size(); ++b) {
    if (region.blocks[b].nodes.size() != machine.blocks[b].size())
      return "machine instruction count";
    for (unsigned i = 0; i < region.blocks[b].nodes.size(); ++i)
      if (machine.blocks[b][i] != Select(region, region.blocks[b].nodes[i]))
        return "machine selection/constraint mismatch";
  }
  return std::nullopt;
}
std::optional<SchedulingStats> ScheduleLoongArchIntegers(Region& region, unsigned max_window) {
  if (max_window < 2 || max_window > 128) return std::nullopt;
  auto machine = LowerLoongArch(region);
  if (!machine) return std::nullopt;
  auto candidate = region;
  SchedulingStats stats;
  for (unsigned bi = 0; bi < candidate.blocks.size(); ++bi) {
    auto& b = candidate.blocks[bi];
    const auto& instructions = machine->blocks[bi];
    for (unsigned begin = 0; begin < b.nodes.size();) {
      if (instructions[begin].barrier) {
        ++begin;
        continue;
      }
      unsigned end = begin;
      while (end < b.nodes.size() && end - begin < max_window && !instructions[end].barrier) ++end;
      const unsigned count = end - begin;
      if (count > 1) {
        std::vector<std::vector<unsigned>> next(count);
        std::vector<unsigned> degree(count), height(count), remaining_uses(candidate.values.size());
        std::vector<int> local(candidate.values.size(), -1);
        for (unsigned i = 0; i < count; ++i) local[b.nodes[begin + i].output] = i;
        for (unsigned i = 0; i < count; ++i)
          for (auto input : Inputs(b.nodes[begin + i]))
            if (input != kInvalid) {
              ++remaining_uses[input];
              if (local[input] >= 0) {
                next[local[input]].push_back(i);
                ++degree[i];
              }
            }
        for (unsigned i = count; i-- > 0;) {
          for (auto target : next[i]) height[i] = std::max(height[i], height[target]);
          height[i] += instructions[begin + i].latency;
        }
        std::vector<Node> ordered;
        std::vector<bool> emitted(count);
        for (unsigned position = 0; position < count; ++position) {
          int selected = -1, best = -1000000;
          for (unsigned i = 0; i < count; ++i) {
            if (emitted[i] || degree[i]) continue;
            int score = 4 * height[i];
            for (auto input : Inputs(b.nodes[begin + i]))
              if (input != kInvalid && remaining_uses[input] == 1) score += 2;
            if (selected < 0 || score > best) {
              selected = i;
              best = score;
            }
          }
          if (selected < 0) return std::nullopt;
          emitted[selected] = true;
          if (unsigned(selected) != position) ++stats.moved;
          const auto& n = b.nodes[begin + selected];
          for (auto input : Inputs(n))
            if (input != kInvalid) --remaining_uses[input];
          for (auto target : next[selected]) --degree[target];
          ordered.push_back(n);
        }
        std::copy(ordered.begin(), ordered.end(), b.nodes.begin() + begin);
        ++stats.windows;
      }
      begin = end;
    }
    for (unsigned i = 0; i < b.nodes.size(); ++i)
      for (auto id : {b.nodes[i].output, b.nodes[i].memory_out, b.nodes[i].fpsr_out})
        if (id != kInvalid) candidate.values[id].definition = i;
  }
  if (Verify(candidate)) return std::nullopt;
  region = std::move(candidate);
  return stats;
}
}  // namespace berberis::opt
