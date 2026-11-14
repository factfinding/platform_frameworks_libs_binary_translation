// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_NATIVE_ALLOCATION_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_NATIVE_ALLOCATION_H_
#include "berberis/optimizing_translator/recovery_map.h"
namespace berberis::opt {
struct NativeAllocation {
  std::vector<std::optional<ValueLocation>> locations;
  // Last required node position in the defining block, including fault snapshots.
  std::vector<int> last_use;
  uint32_t spill_bytes = 0;
  uint32_t spilled_values = 0;
};
// GPR and vector banks are disjoint. V128 spills are 16-byte aligned.
// An empty vector bank spills vector results; it never aliases scalar locations.
// Region-wide interference allocation with CFG edge affinities and shared spill
// coloring. Register banks are not partitioned into fixed parameter/result halves.
// Call-spanning values prefer preserved registers. Snapshot uses participate in
// interference; edge copies are coalesced only when locations do not conflict.
// Snapshot/exit uses keep even unchanged dirty parameters alive. Dying operands
// can share results only for lowerings that read before writing; memory outputs
// commit after the final faulting access, with Q loads staged when necessary. Constants are
// rematerialized, not stored in spill slots.
struct NativeAllocationOptions {
  // After coloring, give copy-connected spilled values one shared slot
  // whenever no member of one group interferes with a member of the other.
  // CFG edges between them then need no memory-to-memory copy; register
  // coloring is unchanged.
  bool coalesce_spill_slots = false;
};
// GPRs r23..r31 ($s0..$s8) are callee-saved: values spanning calls prefer
// them, like the vector registers that the shared FP bodies leave alone.
std::optional<NativeAllocation> AllocateNative(const Region& region,
                                               std::span<const unsigned> registers,
                                               std::span<const unsigned> vector_registers = {},
                                               NativeAllocationOptions options = {});
}  // namespace berberis::opt
#endif
