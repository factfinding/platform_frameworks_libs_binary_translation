// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_LITE_TRANSLATOR_ARM64_EXTENDED_VALUE_IR_H_
#define BERBERIS_LITE_TRANSLATOR_ARM64_EXTENDED_VALUE_IR_H_

#include <bit>
#include "berberis/lite_translator/translation_diagnostics.h"

#include "berberis/lite_translator/arm64_value_ir.h"

namespace berberis::arm64 {

enum class ValueControl { kNone, kConditional, kJump, kFlags };
inline ValueControl DecodeValueControl(const IntegerIRInsn& x) {
  if (x.op != IntegerIROp::kLite) return ValueControl::kNone;
  const uint32_t w = x.original_code;
  if ((w & 0x7e000000u) == 0x34000000u || (w & 0x7e000000u) == 0x36000000u ||
      (w & 0xff000010u) == 0x54000000u)
    return ValueControl::kConditional;
  if ((w & 0xfc000000u) == 0x14000000u) return ValueControl::kJump;
  if (auto add = DecodeAddSubImmediate(w); add && add->set_flags) return ValueControl::kFlags;
  if (auto cmp = DecodeShiftedRegister(w, false);
      cmp && cmp->set_flags && cmp->dst == 31 && cmp->shift_type == 0 && cmp->shift_amount == 0)
    return ValueControl::kFlags;
  return ValueControl::kNone;
}
inline GuestAddr ValueBranchTarget(const IntegerIRInsn& x) {
  const uint32_t w = x.original_code;
  const unsigned width = (w & 0xfc000000u) == 0x14000000u   ? 26
                         : (w & 0x7e000000u) == 0x36000000u ? 14
                                                            : 19;
  const uint64_t bits = width == 26 ? w & 0x3ffffffu : (w >> 5) & ((1u << width) - 1);
  const uint64_t sign = uint64_t{1} << (width - 1);
  return x.pc + ((bits ^ sign) - sign) * 4;
}

// Narrow scalar sign operations have no FP environment/exception effects and
// write a complete architectural vector (inactive lanes become zero).
inline MathFpInsn DecodeValueFp(uint32_t code) {
  auto x = DecodeFpSpan(code);
  if (x.op != MathFpOp::kNone) return x;
  x = DecodeMathFp(code);
  if (!x.general && !x.pair && x.lanes == 1 && (x.op == MathFpOp::kAbs || x.op == MathFpOp::kNeg))
    return x;
  return {};
}

inline bool IsExtendedValueIRInstruction(const IntegerIRInsn& x) {
  return DecodeValueControl(x) != ValueControl::kNone || IsValueIRInstruction(x) ||
         x.op == IntegerIROp::kMemory || x.op == IntegerIROp::kSimd ||
         (x.op == IntegerIROp::kFp && DecodeValueFp(x.original_code).op != MathFpOp::kNone);
}

struct ExtendedValue : IntegerValue {
  int home = -1;
  int materialize = -1;
  bool entry_input = false;
  bool hoisted = false;
  bool edge_phi = false;
  bool last_on_edge = false;
  bool prefer_preserved = false;
  int next_input = -1;
  bool vector = false;
  unsigned allowed = 0x1ff;
};
struct ExtendedValueNode {
  std::array<int, 3> sources{-1, -1, -1};
  int result = -1;
  int destination = -1;  // 0..31 GPR/SP, 32..63 full-width vectors.
  bool publish = false;
  bool effect = false;
  bool invariant = false;
  ValueControl control = ValueControl::kNone;
  MathFpInsn fp{};
  int first_input = -1;
  bool join = false;
  std::vector<std::pair<int, int>> fp_preserves;  // GPR slot -> spare LSX slot.
};
struct ExtendedValuePhi {
  int value;
  std::vector<std::pair<unsigned, int>> predecessors;  // instruction, source value
};
struct ExtendedValuePlan {
  std::vector<ExtendedValue> values;
  std::vector<ExtendedValueNode> nodes;
  std::vector<ExtendedValuePhi> phis;
  unsigned dead = 0, coalesced = 0, invariants = 0;
  bool forward = false;
  unsigned memory_crossings = 0, fp_crossings = 0;
  unsigned branch_crossings = 0;
  bool loop = false, control = false;
  std::vector<std::pair<int, int>> loop_moves;  // Entry value <- current backedge value.
  bool allocated = false;
  OptimizationRejection rejection = OptimizationRejection::kUnsupportedInstruction;
};

// Memory checkpoints keep all reaching architectural definitions observable.
// Publishing those versions through the existing cache protocol lets its exact
// pre-access recovery snapshot remain authoritative; successful execution can
// still consume the same allocated values without reloading their homes.
inline ExtendedValuePlan BuildExtendedValuePlan(std::span<const IntegerIRInsn> insns,
                                                bool loop_joins = true,
                                                bool fast_analysis = true,
                                                bool invariants = true,
                                                bool preserve_fp_values = true,
                                                bool edge_phis = true) {
  ExtendedValuePlan p;
  std::vector<std::vector<std::pair<unsigned, std::array<int, 64>>>> incoming(insns.size());
  auto reject = [&](OptimizationRejection reason) {
    ExtendedValuePlan rejected;
    rejected.rejection = reason;
    return rejected;
  };
  bool forward = false;
  p.nodes.resize(insns.size());
  for (unsigned i = 0; i < insns.size(); ++i) {
    auto& node = p.nodes[i];
    const auto kind = node.control = DecodeValueControl(insns[i]);
    if (insns[i].op == IntegerIROp::kFp) node.fp = DecodeValueFp(insns[i].original_code);
    if (kind == ValueControl::kNone && !IsValueIRInstruction(insns[i]) &&
        insns[i].op != IntegerIROp::kMemory && insns[i].op != IntegerIROp::kSimd &&
        node.fp.op == MathFpOp::kNone)
      return reject(OptimizationRejection::kUnsupportedInstruction);
    if (kind == ValueControl::kNone || kind == ValueControl::kFlags) continue;
    p.control = true;
    const auto target = ValueBranchTarget(insns[i]);
    if (target <= insns[i].pc) {
      if (i + 1 != insns.size() || target != insns[0].pc)
        return reject(OptimizationRejection::kControlShape);
      p.loop = true;
    } else {
      if (kind == ValueControl::kJump || target >= insns[0].pc + insns.size() * 4)
        return reject(OptimizationRejection::kControlShape);
      forward = true;
    }
  }
  p.forward = forward;
  if (p.loop && forward && !loop_joins) return reject(OptimizationRejection::kStatePolicy);
  p.values.reserve(insns.size() + 64);
  p.nodes.reserve(insns.size());
  std::array<int, 64> current, last_definition;
  current.fill(-1);
  last_definition.fill(-1);
  auto read = [&](int reg) {
    if (reg < 0) return -1;
    if (current[reg] < 0) {
      current[reg] = p.values.size();
      ExtendedValue v;
      v.input = reg;
      v.home = reg;
      v.entry_input = true;
      v.vector = reg >= 32;
      v.allowed = v.vector ? 0x7f : 0x1ff;
      p.values.push_back(v);
    }
    return current[reg];
  };
  auto checkpoint = [&] {
    for (int n : last_definition) {
      if (n < 0) continue;
      p.nodes[n].publish = true;
      p.values[p.nodes[n].result].live = true;
    }
    last_definition.fill(-1);
  };
  auto zr = [](unsigned r) { return r == 31 ? -1 : static_cast<int>(r); };
  for (unsigned index = 0; index < insns.size(); ++index) {
    const auto& x = insns[index];
    if (!incoming[index].empty()) {
      p.nodes[index].join = true;
      checkpoint();
      for (unsigned reg = 0; reg < current.size(); ++reg) {
        bool equal = true;
        for (const auto& predecessor : incoming[index])
          equal &= predecessor.second[reg] == current[reg];
        if (equal) continue;
        // Known incoming versions can use parallel edge moves. If either
        // predecessor has no SSA value, reconcile through the architectural
        // cache/home. Unchanged versions keep their allocated register.
        ExtendedValue phi;
        phi.input = phi.home = reg;
        phi.materialize = index;
        phi.vector = reg >= 32;
        phi.allowed = phi.vector ? 0x7f : 0x1ff;
        if (edge_phis && current[reg] >= 0 &&
            std::all_of(incoming[index].begin(), incoming[index].end(), [&](const auto& pred) {
              return pred.second[reg] >= 0;
            })) {
          phi.edge_phi = true;
          ExtendedValuePhi edges{static_cast<int>(p.values.size()), {{index - 1, current[reg]}}};
          for (const auto& [predecessor, versions] : incoming[index])
            edges.predecessors.emplace_back(predecessor, versions[reg]);
          p.phis.push_back(std::move(edges));
        }
        current[reg] = p.values.size();
        p.values.push_back(phi);
      }
    }
    auto& n = p.nodes[index];
    const auto control = n.control;
    if (control != ValueControl::kNone) {
      n.effect = true;
      if (control == ValueControl::kFlags) {
        if (const auto add = DecodeAddSubImmediate(x.original_code)) {
          n.sources[0] = read(add->src);
          n.destination = zr(add->dst);
        } else {
          const auto cmp = *DecodeShiftedRegister(x.original_code, false);
          n.sources[0] = read(zr(cmp.src1));
          n.sources[1] = read(zr(cmp.src2));
        }
      } else {
        checkpoint();
        if ((x.original_code & 0xff000010u) != 0x54000000u && control != ValueControl::kJump)
          n.sources[0] = read(zr(x.original_code & 31));
        const auto target = ValueBranchTarget(x);
        if (target > x.pc) incoming[(target - insns[0].pc) / 4].emplace_back(index, current);
      }
    } else if (x.op == IntegerIROp::kMemory) {
      checkpoint();
      n.effect = true;
      const auto& m = x.memory;
      if (!m.absolute) {
        n.sources[0] = read(m.base);
        if (m.register_offset) n.sources[1] = read(zr(m.index));
      }
      if (!m.opc) {
        if (!m.store_value) n.sources[2] = read(zr(m.reg));
      } else {
        n.destination = zr(m.reg);
      }
    } else if (x.op == IntegerIROp::kSimd) {
      const auto& v = x.simd;
      const unsigned count = SimdIRSourceCount(v.op);
      if (count) n.sources[0] = read(32 + v.src);
      if (count == 2) n.sources[1] = read(32 + v.src2);
      n.destination = 32 + v.dst;
    } else if (x.op == IntegerIROp::kFp) {
      n.effect = true;  // FPSR effects remain live even if the result is overwritten.
      const auto& f = n.fp;
      n.sources[0] = read(32 + f.rn);
      if (f.op != MathFpOp::kAbs && f.op != MathFpOp::kNeg && f.op != MathFpOp::kSqrt && !f.zero)
        n.sources[1] = read(32 + f.rm);
      if (f.op == MathFpOp::kFma || f.op == MathFpOp::kFms) n.sources[2] = read(32 + f.rd);
      n.destination = 32 + f.rd;
    } else {
      if (x.op != IntegerIROp::kConstant)
        n.sources[0] = read(x.op == IntegerIROp::kAddImmediate ? x.src : zr(x.src));
      if (HasSecondIntegerValue(x)) n.sources[1] = read(zr(x.src2));
      if (HasThirdIntegerValue(x)) n.sources[2] = read(zr(x.src3));
      n.destination = x.dst_is_sp ? x.dst : zr(x.dst);
    }
    if (n.destination >= 0) {
      n.result = p.values.size();
      ExtendedValue v;
      v.home = n.destination;
      v.vector = n.destination >= 32;
      v.allowed = v.vector ? 0x7f : 0x1ff;
      v.live = n.effect;
      p.values.push_back(v);
      current[n.destination] = n.result;
      last_definition[n.destination] = index;
    }
  }
  checkpoint();
  if (p.loop) {
    for (unsigned id = 0; id < p.values.size(); ++id) {
      auto& v = p.values[id];
      if (!v.entry_input) continue;
      p.loop_moves.emplace_back(id, current[v.home]);
      p.values[current[v.home]].live = true;
    }
  }
  for (int i = static_cast<int>(p.nodes.size()) - 1; i >= 0; --i) {
    const auto& n = p.nodes[i];
    if (!n.effect && (n.result < 0 || !p.values[n.result].live)) {
      ++p.dead;
    } else {
      for (int source : n.sources)
        if (source >= 0) p.values[source].live = true;
    }
    // The join instruction itself may be the first consumer of a phi.
    for (const auto& phi : p.phis) {
      if (p.values[phi.value].materialize != i || !p.values[phi.value].live) continue;
      for (const auto& [predecessor, source] : phi.predecessors) p.values[source].live = true;
    }
  }
  if (p.loop && invariants) {
    uint64_t written = 0;
    for (const auto& n : p.nodes)
      if (n.destination >= 0) written |= uint64_t{1} << n.destination;
    std::vector<bool> stable(p.values.size());
    for (unsigned i = 0; i < p.values.size(); ++i)
      stable[i] = p.values[i].entry_input && !(written & (uint64_t{1} << p.values[i].home));
    for (auto& n : p.nodes) {
      if (n.effect || n.result < 0 || p.values[n.result].vector || !p.values[n.result].live)
        continue;
      n.invariant = std::all_of(n.sources.begin(), n.sources.end(), [&](int source) {
        return source < 0 || stable[source];
      });
      stable[n.result] = n.invariant;
      p.invariants += n.invariant;
    }
  }
  for (unsigned i = 0; i < p.nodes.size(); ++i) {
    int result = p.nodes[i].result;
    if (result >= 0 && p.values[result].live) p.values[result].first = p.values[result].last = i;
  }
  for (unsigned i = 0; i < p.nodes.size(); ++i) {
    const auto& n = p.nodes[i];
    if (!n.effect && (n.result < 0 || !p.values[n.result].live)) continue;
    for (int source : n.sources) {
      if (source < 0) continue;
      auto& v = p.values[source];
      if (v.first < 0) v.first = i;
      v.last = i;
    }
  }
  for (const auto& phi : p.phis) {
    if (!p.values[phi.value].live) continue;
    for (const auto& [predecessor, source] : phi.predecessors) {
      auto& v = p.values[source];
      if (v.first < 0) v.first = predecessor;
      if (v.last <= static_cast<int>(predecessor)) {
        v.last = predecessor;
        v.last_on_edge = true;
      }
      if (!v.vector && p.nodes[predecessor].control != ValueControl::kNone)
        v.allowed &= 0x1fe;  // The edge move executes after the branch's t3 scratch.
    }
  }
  for (auto& v : p.values) {
    if (v.live && v.input >= 0 && p.control) v.first = v.entry_input ? 0 : v.materialize;
  }
  // Inputs used exclusively by preheader computations die before the loop.
  // Keeping them in the backedge shuffle would unnecessarily pin registers
  // across every flag/FP clobber in the body.
  std::erase_if(p.loop_moves, [&](const auto& move) {
    const auto [entry, source] = move;
    if (entry != source) return false;
    bool preheader_use = false;
    for (const auto& n : p.nodes) {
      if (!n.effect && (n.result < 0 || !p.values[n.result].live)) continue;
      if (std::find(n.sources.begin(), n.sources.end(), entry) == n.sources.end()) continue;
      if (!n.invariant) return false;
      preheader_use = true;
    }
    if (preheader_use) p.values[entry].last = 0;
    return preheader_use;
  });
  for (auto [entry, source] : p.loop_moves) {
    if (!p.values[entry].live) continue;
    p.values[source].last = insns.size();
  }
  for (const auto& n : p.nodes) {
    if (!n.invariant) continue;
    p.values[n.result].hoisted = true;
    p.values[n.result].first = 0;
    p.values[n.result].last = insns.size();
  }
  // The software NZCV lowering continues reading its lhs after using t3/t4
  // as scratch. Its operand must survive even when this is the last use.
  for (unsigned i = 0; i < p.nodes.size(); ++i)
    if (p.nodes[i].control == ValueControl::kFlags)
      for (int source : p.nodes[i].sources)
        if (source >= 0) p.values[source].allowed &= 0x1c0;
  struct Crossings {
    unsigned memory = 0, fp = 0, branch = 0, flags = 0;
  };
  std::vector<Crossings> prefix(insns.size() + 1);
  for (unsigned i = 0; i < insns.size(); ++i) {
    prefix[i + 1] = prefix[i];
    prefix[i + 1].memory += insns[i].op == IntegerIROp::kMemory;
    prefix[i + 1].fp += insns[i].op == IntegerIROp::kFp;
    prefix[i + 1].branch += p.nodes[i].control != ValueControl::kNone;
    prefix[i + 1].flags += p.nodes[i].control == ValueControl::kFlags;
  }
  for (auto& v : p.values) {
    if (!v.live) continue;
    const int begin = v.first + (v.input < 0 && !v.hoisted);
    // Edge operands remain live after the predecessor instruction, including
    // its FP/flags scratch clobbers. Ordinary final operands die within it.
    const int end = std::min(v.last + v.last_on_edge, static_cast<int>(insns.size()));
    Crossings c;
    if (begin < end) {
      if (fast_analysis) {
        c = {prefix[end].memory - prefix[begin].memory,
             prefix[end].fp - prefix[begin].fp,
             prefix[end].branch - prefix[begin].branch,
             prefix[end].flags - prefix[begin].flags};
      } else {
        for (int i = begin; i < end; ++i) {
          c.memory += insns[i].op == IntegerIROp::kMemory;
          c.fp += insns[i].op == IntegerIROp::kFp;
          c.branch += p.nodes[i].control != ValueControl::kNone;
          c.flags += p.nodes[i].control == ValueControl::kFlags;
        }
      }
    }
    p.memory_crossings += c.memory;
    p.fp_crossings += c.fp;
    p.branch_crossings += c.branch;
    if (!v.vector) {
      v.prefer_preserved = c.fp != 0;
      if (c.branch) v.allowed &= 0x1fe;
      if (c.flags || (c.fp && !preserve_fp_values)) v.allowed &= 0x1c0;
    }
  }
  p.rejection = OptimizationRejection::kRegisterPressure;
  std::array<std::array<int, 9>, 2> slots;
  // Stable per-instruction input lists replace repeated scans of every value
  // during both allocation and emission. Reverse insertion preserves ordering.
  for (int id = static_cast<int>(p.values.size()) - 1; id >= 0; --id) {
    auto& v = p.values[id];
    if (!v.live || v.input < 0) continue;
    v.next_input = p.nodes[v.first].first_input;
    p.nodes[v.first].first_input = id;
  }
  for (auto& s : slots) s.fill(-1);
  auto allocate = [&](int id) {
    auto& v = p.values[id];
    auto& bank = slots[v.vector];
    for (unsigned order = 0; order < bank.size(); ++order) {
      const unsigned slot = v.prefer_preserved ? (order + 6) % 9 : order;
      if (bank[slot] < 0 && (v.allowed & (1u << slot))) {
        bank[slot] = id;
        v.slot = slot;
        return true;
      }
    }
    return false;
  };
  for (unsigned i = 0; i < p.nodes.size(); ++i) {
    const auto& n = p.nodes[i];
    for (auto& bank : slots)
      for (auto& id : bank)
        if (id >= 0 && p.values[id].last < static_cast<int>(i)) id = -1;
    if (fast_analysis) {
      for (int id = n.first_input; id >= 0; id = p.values[id].next_input)
        if (!allocate(id)) return p;
    } else {
      for (unsigned id = 0; id < p.values.size(); ++id) {
        const auto& v = p.values[id];
        if (v.live && v.input >= 0 && v.first == static_cast<int>(i) && !allocate(id)) return p;
      }
    }
    if (i == 0) {
      for (const auto& invariant : p.nodes)
        if (invariant.invariant && !allocate(invariant.result)) return p;
    }
    if (!n.effect && (n.result < 0 || !p.values[n.result].live)) continue;
    for (int source : n.sources)
      if (source >= 0 && p.values[source].slot < 0 && !allocate(source)) return p;
    if (n.result < 0 || !p.values[n.result].live || n.invariant) continue;
    auto& dst = p.values[n.result];
    for (int source : n.sources) {
      if (source < 0) continue;
      const auto& v = p.values[source];
      if (v.vector == dst.vector && v.last == static_cast<int>(i) && !v.last_on_edge &&
          (dst.allowed & (1u << v.slot))) {
        dst.slot = v.slot;
        slots[dst.vector][dst.slot] = n.result;
        ++p.coalesced;
        break;
      }
    }
    if (dst.slot < 0 && !allocate(n.result)) return p;
  }
  if (preserve_fp_values) {
    for (unsigned i = 0; i < p.nodes.size(); ++i) {
      auto& n = p.nodes[i];
      if (n.fp.op == MathFpOp::kNone) continue;
      unsigned available = 0x7f;
      for (const auto& v : p.values)
        if (v.live && v.vector && v.first <= static_cast<int>(i) && v.last >= static_cast<int>(i))
          available &= ~(1u << v.slot);
      for (const auto& v : p.values) {
        const int begin = v.first + (v.input < 0 && !v.hoisted);
        if (!v.live || v.vector || v.slot >= 6 || begin > static_cast<int>(i) ||
            v.last + v.last_on_edge <= static_cast<int>(i))
          continue;
        // Sign-only instructions don't clobber GPR values. Their first use
        // also does not open an environment.
        if (n.fp.op == MathFpOp::kAbs || n.fp.op == MathFpOp::kNeg) continue;
        if (!available)
          return BuildExtendedValuePlan(
              insns, loop_joins, fast_analysis, invariants, false, edge_phis);
        const int slot = std::countr_zero(available);
        available &= ~(1u << slot);
        n.fp_preserves.emplace_back(v.slot, slot);
      }
    }
  }
  p.allocated = true;
  p.rejection = OptimizationRejection::kNone;
  return p;
}
}  // namespace berberis::arm64
#endif
