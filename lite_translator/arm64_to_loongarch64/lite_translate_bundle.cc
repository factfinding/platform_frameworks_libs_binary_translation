// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include "berberis/lite_translator/lite_translate_region.h"

#include <algorithm>
#include <memory>
#include <set>

#include "berberis/base/checks.h"

namespace berberis {

std::tuple<bool, GuestAddr> TryLiteTranslateRegionBundle(GuestAddr start_pc,
                                                         MachineCode* machine_code,
                                                         LiteTranslateParams params) {
  if (!params.enable_region_bundles || params.enable_self_profiling) {
    return TryLiteTranslateRegion(start_pc, machine_code, params);
  }
  CHECK_EQ(machine_code->install_size(), 0u);
  CHECK(machine_code->entry_points().empty());
  CHECK_GT(params.end_pc, start_pc);
  // Bound both speculative translation and the existing persistent format.
  constexpr size_t kMaxEntries = 16;
  constexpr size_t kMaxCodeBytes = 64 * 1024;
  const GuestAddr end_pc = std::min(params.end_pc, start_pc + 1024);
  size_t remaining = (end_pc - start_pc) / 4;
  GuestAddr covered_end = start_pc;
  std::set<GuestAddr> pending{start_pc};
  std::set<GuestAddr> visited;
  auto covered = [&](GuestAddr pc) {
    for (const auto& entry : machine_code->entry_points()) {
      if (pc >= start_pc + entry.guest_offset &&
          pc - start_pc - entry.guest_offset < entry.guest_size)
        return true;
    }
    return false;
  };
  auto enqueue = [&](GuestAddr pc) {
    if (pc >= start_pc && pc < end_pc && pc % 4 == 0 && !visited.contains(pc) && !covered(pc))
      pending.insert(pc);
  };
  while (!pending.empty() && remaining && machine_code->entry_points().size() < kMaxEntries) {
    GuestAddr pc = *pending.begin();
    pending.erase(pending.begin());
    if (!visited.insert(pc).second || covered(pc)) continue;
    auto local = params;
    local.end_pc = std::min(end_pc, pc + remaining * 4);
    // A separately queued entry must keep its own prologue and range. This
    // also prevents a continuation from duplicating a queued branch target.
    if (auto next = pending.upper_bound(pc); next != pending.end())
      local.end_pc = std::min(local.end_pc, *next);
    for (const auto& entry : machine_code->entry_points()) {
      if (start_pc + entry.guest_offset > pc)
        local.end_pc = std::min(local.end_pc, start_pc + entry.guest_offset);
    }
    auto part = std::make_unique<MachineCode>();
    part->RecordCodeReferences(machine_code->recording_code_references());
    auto [ok, stop] = TryLiteTranslateRegion(pc, part.get(), local);
    if (!ok) {
      // Preserve the runtime's existing rejection/prefix handling at the root.
      // Speculative secondary entries must never reject a working root.
      if (pc == start_pc) return {false, stop};
      if (stop == pc) continue;
      local.end_pc = stop;
      part = std::make_unique<MachineCode>();
      part->RecordCodeReferences(machine_code->recording_code_references());
      std::tie(ok, stop) = TryLiteTranslateRegion(pc, part.get(), local);
      CHECK(ok);
    }
    CHECK_GT(stop, pc);
    const uint32_t host_offset = machine_code->install_size();
    if (host_offset + part->install_size() > kMaxCodeBytes && host_offset) break;
    const uint32_t guest_offset = pc - start_pc;
    machine_code->AddSequence(part->AddrAs<uint8_t>(0), part->install_size());
    for (const auto& rel : part->relocations()) {
      CHECK(rel.type == RelocationType::RelocRecoveryPoint);
      machine_code->AddRelocation(0, rel.type, rel.pc + host_offset, rel.data + host_offset);
    }
    for (auto ref : part->code_references()) {
      if (ref.kind == CodeReferenceKind::kGuestPc || ref.kind == CodeReferenceKind::kDispatchSlot)
        ref.value += guest_offset;
      machine_code->AddCodeReference(ref.offset + host_offset, ref.kind, ref.value);
    }
    for (auto load : part->dispatch_slot_loads())
      machine_code->AddDispatchSlotLoad(load.offset + host_offset, load.slot);
    machine_code->AddEntryPoint(
        {guest_offset, static_cast<uint32_t>(stop - pc), host_offset, part->install_size()});
    remaining -= (stop - pc) / 4;
    covered_end = std::max(covered_end, stop);

    // Discover only control-flow successors of successfully translated code.
    // Calls enqueue the return site, not an arbitrary callee outside the
    // bounded source window. Indirect targets keep the usual runtime lookup.
    for (GuestAddr insn_pc = pc; insn_pc < stop; insn_pc += 4) {
      auto snapshot_insn = params.source ? params.source->ReadInstruction(insn_pc)
                                         : std::optional<uint32_t>{};
      CHECK(!params.source || snapshot_insn.has_value());
      uint32_t insn = params.source ? *snapshot_insn : *ToHostAddr<const uint32_t>(insn_pc);
      auto target = [&](unsigned bits, unsigned shift) {
        int64_t offset = static_cast<int32_t>(insn << (32 - bits - shift)) >> (32 - bits);
        enqueue(insn_pc + offset * 4);
      };
      if ((insn & 0x7c000000u) == 0x14000000u) {
        if (insn >> 31)
          enqueue(insn_pc + 4);  // BL.
        else
          target(26, 0);  // B.
      } else if ((insn & 0xfffffc1fu) == 0xd63f0000u) {
        enqueue(insn_pc + 4);  // BLR.
      } else if ((insn & 0x7e000000u) == 0x34000000u || (insn & 0xff000010u) == 0x54000000u) {
        target(19, 5);  // CBZ/CBNZ, B.cond.
      } else if ((insn & 0x7e000000u) == 0x36000000u) {
        target(14, 5);  // TBZ/TBNZ.
      }
    }
    // If an entry ended at a queued boundary, that successor is already in
    // pending. Window/budget exits and runtime operations are not speculated.
  }
  return {true, covered_end};
}

}  // namespace berberis
