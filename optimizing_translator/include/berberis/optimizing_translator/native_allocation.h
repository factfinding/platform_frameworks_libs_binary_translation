// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_NATIVE_ALLOCATION_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_NATIVE_ALLOCATION_H_
#include "berberis/optimizing_translator/lazy_flags.h"
#include "berberis/optimizing_translator/recovery_map.h"
namespace berberis::opt {
struct NativeAllocation {
  std::vector<std::optional<ValueLocation>> locations;
  // Last required node position in the defining block, including fault snapshots.
  std::vector<int> last_use;
  uint32_t spill_bytes = 0;
  uint32_t spilled_values = 0;
  // home_values: per value, the architectural slot whose ThreadState home
  // holds the same bits wherever the value is live, or -1. Empty when off.
  std::vector<int8_t> home_slots;
  // lazy_flags: AnalyzeLazyFlags of the region, per value; empty when off.
  // Lazy values have kFlags locations and no register; a tagged parameter's
  // kFlags location names the register or spill slot that holds its tag.
  std::vector<std::optional<LazyFlags>> lazy_flags;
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
  // Weigh uses, call spans and copies by the estimated execution frequency
  // of their block or edge (EstimateBlockFrequencies). Copies on the hottest
  // edges are coalesced first and dominate register preferences; without
  // this, only a block ending in a back edge counts as hot (x8), and every
  // back edge or forward edge weighs the same wherever it is in a loop nest.
  bool loop_frequency = false;
  // When the conservative Briggs test rejects a copy merge, accept it if the
  // George test passes: every neighbor of degree >= k of one side already
  // interferes with the other side.
  bool george_coalescing = false;
  // Compute the identical allocation with scalable data structures:
  // interference as a bit matrix over the candidates for coalescing, a
  // priority queue instead of a scan of all candidates per simplified value,
  // and bit sets instead of ordered sets for register and slot selection.
  bool scalable = true;
  // Values equal to their architectural register's home: the parameters of a
  // register the region has not changed on any path into them (HomeSlots).
  // A spilled one lives in its home, with no import, store or slot, and
  // home_slots lets the emitter skip writing them back. A function-level unit
  // keeps registers such as LR or callee-saved ones it only passes through,
  // and entering or leaving it moved all of them.
  bool home_values = false;
  // Leaves a chain of forwarding parameters of one GPR or vector slot in its
  // home (no candidate) when the region exits and entries along it would move
  // the value more often than entering and leaving the chain does. A
  // forwarding parameter has no computation use in its block; the chain links
  // the ones an edge passes on unchanged. A value used before and after a loop
  // that calls out of a function-level unit otherwise went back to its home
  // at every call and came back at every return.
  bool home_residency = false;
  // Estimate block frequencies (loop_frequency, home_residency) with
  // call_returns: a loop that calls out of a function-level unit and comes
  // back at a return entry is a loop, and the loops inside it nest in it.
  bool call_return_frequency = false;
  // A block entered by a single edge has parameters that only copy that
  // edge's arguments (every block has one parameter per slot). Merge each with
  // its argument without the Briggs and George tests, in the same order of
  // copy weights: values live only within their block, so the two never
  // interfere (the merge still checks), and the merge is copy propagation,
  // which adds no live value at any point. The conservative tests refused
  // these merges where pressure was high, and the two sides then got separate
  // colors: in the lzma match finder's byte loop the body block, whose one
  // predecessor is the loop header, swapped two values with the header on
  // both edges. Merged ahead of the other copies instead, the larger groups
  // made the tests refuse the copies of hotter back edges (sor).
  bool trivial_parameters = false;
  // NZCV values that no instruction computes (AnalyzeLazyFlags): no
  // location of their own, while every use of one is a use of its recipe's
  // operands. Only for hosts that can compute them where needed (LBT).
  bool lazy_flags = false;
  // The address of a PC-relative access (PcRelativeAccess) is no use: the
  // emitter addresses the access from the region's guest PC register or from
  // another PC-relative value still in a register.
  bool pc_relative_addresses = false;
  // With scalable: candidates up to which interference is a bit matrix
  // (2 MiB at 4096); a larger region keeps sorted adjacency vectors.
  uint32_t matrix_limit = 4096;
};
// Static frequency estimate per block: 8^depth, with depth the number of
// natural loops (capped at 3) containing the block. A back edge is an edge to
// the same or an earlier block; its loop is the header plus the blocks at or
// after the header that reach the latch without passing through the header.
// With call_returns, a block that calls (BL or BLR: it exits with x30 set to
// the address after it) also precedes the block of the entry at that return
// address, if there is one: the call comes back there. That block itself
// keeps its depth without these edges (calls in loops are often rare paths).
std::vector<unsigned> EstimateBlockFrequencies(const Region& region, bool call_returns = false);
// Per value: the slot s if the value is a parameter of slot s that every path
// into its block leaves equal to the entry value of s (the external entry
// parameters and their unchanged forwardings), else -1. This is about the IR
// only; whether the home still holds it also depends on where the allocation
// keeps parameters (AllocateNative with home_values).
std::vector<int8_t> HomeSlots(const Region& region);
// berberis.pc_relative_addresses: rewrites every 64-bit addition or
// subtraction of a constant to a kPcAddress value into a kPcAddress node of
// its own, with the base's pc and shift and the combined immediate. ADRP + ADD
// and the addresses of ADRP + LDR/STR [Xn, #imm] and LDR (literal) then are
// kPcAddress values. Every value is unchanged; the base stays as it was and
// may become dead. Returns the number of rewritten nodes.
unsigned FoldPcRelativeAddresses(Region& region);
// A kLoad, kStore, kVectorLoad or kVectorStore whose address is a kPcAddress
// value.
bool PcRelativeAccess(const Region& region, const Node& n);
// GPRs r23..r31 ($s0..$s8) are callee-saved: values spanning calls prefer
// them, like the vector registers that the shared FP bodies leave alone.
std::optional<NativeAllocation> AllocateNative(const Region& region,
                                               std::span<const unsigned> registers,
                                               std::span<const unsigned> vector_registers = {},
                                               NativeAllocationOptions options = {});
}  // namespace berberis::opt
#endif
