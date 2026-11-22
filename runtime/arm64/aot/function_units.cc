// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "function_units.h"

#include <algorithm>
#include <optional>
#include <set>
#include <utility>

#include "berberis/lite_translator/guest_code_view.h"
#include "berberis/lite_translator/unified_native.h"

namespace berberis::aot {
namespace {

constexpr uint64_t kMaxUnitWords = 32768;
constexpr uint64_t kMinSplitWords = 16;

// How control leaves one instruction, as the region builder sees it: B and
// BL never fall through (a call exits; its return point is a new entry), the
// conditional branches do, and register branches and runtime boundaries end
// the block without an edge inside the region.
struct Flow {
  bool falls_through = true;
  bool ends_block = false;
  std::optional<GuestAddr> target;
  bool call = false;  // BL, BLR: the callee returns to pc + 4 through the dispatcher.
};

Flow Classify(uint32_t word, GuestAddr pc) {
  auto offset = [](uint32_t field, unsigned bits) {
    return int64_t(uint64_t(field) << (64 - bits)) >> (64 - bits);
  };
  if ((word & 0x7c000000u) == 0x14000000u)  // B, BL
    return {false, true, pc + offset(word & 0x3ffffffu, 26) * 4, (word >> 31) != 0};
  if ((word & 0xff000010u) == 0x54000000u || (word & 0x7e000000u) == 0x34000000u)  // B.cond, CBZ
    return {true, true, pc + offset((word >> 5) & 0x7ffffu, 19) * 4};
  if ((word & 0x7e000000u) == 0x36000000u)  // TBZ, TBNZ
    return {true, true, pc + offset((word >> 5) & 0x3fffu, 14) * 4};
  const uint32_t register_branch = word & 0xfffffc1fu;
  if (register_branch == 0xd61f0000u || register_branch == 0xd63f0000u ||
      register_branch == 0xd65f0000u)  // BR, BLR, RET
    return {false, true, std::nullopt, register_branch == 0xd63f0000u};
  if (UnifiedNativeRuntimeBoundary(word)) return {false, true, std::nullopt};
  return {};
}

}  // namespace

std::vector<GuestAddr> FunctionUnitEntries(std::span<const uint32_t> words, GuestAddr start) {
  const GuestAddr end = start + words.size() * 4;
  std::set<GuestAddr> leaders, reached, returns;
  for (size_t i = 0; i < words.size(); ++i) {
    const GuestAddr pc = start + i * 4;
    const Flow flow = Classify(words[i], pc);
    if (flow.target && *flow.target >= start && *flow.target < end) {
      leaders.insert(*flow.target);
      reached.insert(*flow.target);
    }
    if (flow.ends_block && pc + 4 < end) {
      leaders.insert(pc + 4);
      if (flow.falls_through) reached.insert(pc + 4);
      if (flow.call) returns.insert(pc + 4);
    }
  }
  // A call's return point is entered from outside every time the callee
  // returns, even where a branch of the window also targets it (the join of
  // `if (x) f();`); without an entry there the rest of the function ran in
  // JIT. In Genshin's libyuanshen.so all 48,531 recorded misses at return
  // points were such joins.
  std::vector<GuestAddr> entries;
  for (GuestAddr leader : leaders)
    if (leader != start && (!reached.contains(leader) || returns.contains(leader)))
      entries.push_back(leader);
  return entries;
}

std::vector<FunctionUnit> CompileFunctionUnits(GuestAddr start,
                                               GuestAddr end,
                                               const LiteTranslateParams& params,
                                               FunctionUnitStats* stats) {
  FunctionUnitStats unused;
  FunctionUnitStats& s = stats ? *stats : unused;
  std::vector<FunctionUnit> units;
  if (!params.source || start % 4 || end <= start) return units;
  const GuestCodeView& view = *params.source;
  // Maximal runs of supported instructions; the others stay with the JIT.
  std::vector<std::pair<GuestAddr, GuestAddr>> work;
  GuestAddr run = start;
  for (GuestAddr pc = start; pc + 4 <= end; pc += 4) {
    auto word = view.ReadInstruction(pc);
    if (word && UnifiedNativeSupports(*word, pc)) continue;
    if (pc > run) work.push_back({run, pc});
    run = pc + 4;
    ++s.unsupported;
  }
  if (end > run) work.push_back({run, end});
  std::reverse(work.begin(), work.end());  // A stack, popped in address order.
  std::vector<uint32_t> words;
  while (!work.empty()) {
    auto [a, b] = work.back();
    work.pop_back();
    if (b <= a) continue;
    const uint64_t count = (b - a) / 4;
    auto split = [&] {
      const GuestAddr middle = a + count / 2 * 4;
      work.push_back({middle, b});
      work.push_back({a, middle});
      ++s.splits;
    };
    if (count > kMaxUnitWords) {
      split();
      continue;
    }
    ++s.windows;
    words.clear();
    for (GuestAddr pc = a; pc < b; pc += 4) words.push_back(*view.ReadInstruction(pc));
    const auto entries = FunctionUnitEntries(words, a);
    auto local = params;
    local.end_pc = b;
    local.unit_entries = &entries;
    std::unique_ptr<TranslationDiagnostics> diagnostics;
    if (params.diagnostics) {
      diagnostics = std::make_unique<TranslationDiagnostics>();
      local.diagnostics = diagnostics.get();
    }
    auto code = std::make_unique<MachineCode>();
    code->RecordCodeReferences(params.symbolic_references);
    auto [ok, stop] = TryLiteTranslateRegion(a, code.get(), local);
    if (ok && stop == b) {
      s.entries += 1 + entries.size();
      ++s.units;
      units.push_back({a, b, std::move(code), std::move(diagnostics)});
    } else if (stop > a && stop < b) {
      // Rejected at one instruction after all: leave it out and go on.
      ++s.unsupported;
      work.push_back({stop + 4, b});
      work.push_back({a, stop});
    } else if (count >= 2 * kMinSplitWords) {
      split();
    } else {
      s.dropped += count;
    }
  }
  return units;
}

}  // namespace berberis::aot
