// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_MACHINE_IR_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_MACHINE_IR_H_
#include "berberis/optimizing_translator/region_ir.h"
namespace berberis::opt {
// Target-specific scalar selection. Complex operations remain explicit opaque
// barriers until their full scratch/FCSR/LBT/fault contracts are lowered here.
// No opaque operation may be scheduled or speculated by this initial stage.
struct MachineInstruction {
  enum class Opcode : uint8_t {
    kOpaque,
    kRematerialize,
    kAddD,
    kAddiD,
    kSubD,
    kMulD,
    kAnd,
    kAndi,
    kOr,
    kOri,
    kXor,
    kXori,
    kBstrpickD,
    kSlliD,
    kSrliD,
    kSraiD
  };
  Opcode opcode = Opcode::kOpaque;
  std::array<ValueId, 2> inputs{kInvalid, kInvalid};
  ValueId output = kInvalid;
  uint64_t immediate = 0;
  uint32_t scratch_gpr = 0;
  unsigned latency = 1;
  bool zero_extend_word = false;
  bool barrier = true;
  bool operator==(const MachineInstruction&) const = default;
};
struct MachineIR {
  std::vector<std::vector<MachineInstruction>> blocks;
  unsigned selected = 0, opaque = 0;
};
struct SchedulingStats {
  unsigned windows = 0, moved = 0;
};
std::optional<MachineIR> LowerLoongArch(const Region& region);
std::optional<std::string> VerifyMachineIR(const Region& region, const MachineIR& machine);
// Bounded list scheduling of selected, non-faulting scalar operations only.
// Runs BEFORE allocation; refreshes SSA definitions and checks recovery uses.
// Never moves across a memory/FP/flags/opaque operation or block boundary.
// Experimental and separately disabled by default, independent of selection.
std::optional<SchedulingStats> ScheduleLoongArchIntegers(Region& region, unsigned max_window = 64);
}  // namespace berberis::opt
#endif
