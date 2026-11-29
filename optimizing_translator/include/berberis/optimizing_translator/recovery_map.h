// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_RECOVERY_MAP_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_RECOVERY_MAP_H_
#include <cstddef>
#include <optional>
#include <span>
#include "berberis/optimizing_translator/region_ir.h"

namespace berberis::opt {
// kFlags (berberis.lazy_flags): an NZCV value that no instruction computed;
// see FlagsOperands. Its `constant` holds the encoding of FlagsLocation.
enum class LocationKind : uint8_t { kHome, kGpr, kVector, kSpill, kConstant, kFlags };
struct ValueLocation {
  LocationKind kind = LocationKind::kHome;
  Type type = Type::kI64;
  uint32_t index =
      0;  // Register/architectural slot index, or byte offset in this activation's spills.
  Bits constant{};
};
// berberis.lazy_fp_upper: a V128 kVector location whose `constant.low` is 32
// or 64 holds a scalar result in that many low bits of the register; the bits
// above are stale and read as zero. 0 is the whole register.
inline Bits VectorLocationValue(const ValueLocation& loc, Bits reg) noexcept {
  if (loc.constant.low == 32) reg.low &= UINT32_MAX;
  if (loc.constant.low) reg.high = 0;
  return reg;
}

// berberis.lazy_flags: how to compute the canonical NZCV (N:3, Z:2, C:1,
// V:0) of one flag-setting operation from two 64-bit values.
enum class FlagsOp : uint8_t { kSub, kAdd, kLogical };
struct FlagsRecipe {
  FlagsOp op = FlagsOp::kSub;
  bool wide = true;  // 64-bit operation; else on the low 32 bits.
  // a is the operation's result and b its second operand (SUBS, ADDS: the
  // first operand is a + b or a - b); else a and b are the operands (CMP,
  // CMN). A logical recipe (ANDS, TST) reads only a, the result.
  bool result_form = false;
  bool operator==(const FlagsRecipe&) const = default;
};
uint8_t EvaluateFlags(FlagsRecipe recipe, uint64_t a, uint64_t b) noexcept;
// A tagged NZCV value is kept in a register or spill slot: either NZCV
// itself (0 to 15) or kFlagsTag, which stands for the recipe.
inline constexpr uint64_t kFlagsTag = 16;
struct FlagsOperands {
  FlagsRecipe recipe;
  bool tagged = false;
  // a and b: I64 locations (home, GPR, vector, spill or constant), at most one
  // of them constant; b is unused by a logical recipe. tag: GPR or spill.
  ValueLocation a, b, tag;
};
// The kFlags location of `flags`, or nullopt if it cannot be encoded (an
// index of 8192 or more, two constants).
std::optional<ValueLocation> FlagsLocation(const FlagsOperands& flags);
bool DecodeFlagsLocation(const ValueLocation& loc, FlagsOperands* flags) noexcept;
struct RecoveryRecord {
  static constexpr uint32_t kFormatVersion = 1;
  uint32_t format_version = kFormatVersion;
  uint64_t code_version = 0;  // Runtime code identity, NOT the format version or a guest PC.
  uint32_t host_begin = 0, host_end = 0;  // Half-open offsets relative to the owning code object.
  uint64_t guest_pc = 0;  // Instruction to retry; this record describes its pre-access state.
  std::array<ValueLocation, kStateSlots> slots{};
};
struct RecoveryLayout {
  uint32_t gprs = 32, vectors = 32, spill_bytes = 0;
};
struct RecoveryContext {
  uint64_t code_version;
  uint32_t host_offset;
  const GuestState& homes;
  std::span<const uint64_t> gprs;
  std::span<const Bits> vectors;
  std::span<const std::byte> spills;  // Per-activation storage: never a shared TLS scratch area.
};
enum class RecoveryStatus { kOk, kWrongVersion, kWrongPC, kInvalidLocation };

// Allocation-to-recovery bridge. Missing live values reject code publication.
// This is an in-memory model, not a persistent-cache serialization format.
// `verified`: the caller has verified the region (AllocateNative does), so the
// whole-region Verify is skipped; an emitter lowers one record per memory
// access, and verifying each time makes emission quadratic in the region.
std::optional<RecoveryRecord> LowerRecovery(
    const Region& region,
    uint32_t snapshot,
    std::span<const std::optional<ValueLocation>> allocation,
    uint64_t code_version,
    uint32_t host_begin,
    uint32_t host_end,
    RecoveryLayout layout,
    bool verified = false);
bool ValidateRecovery(const RecoveryRecord& record, RecoveryLayout layout) noexcept;
// Stack-only reconstruction; every source is read before publishing any state.
// The caller owns/pins the code object and immutable record for the entire call.
// Native signal-context decoding and runtime publication are separate integration work.
RecoveryStatus Restore(const RecoveryRecord& record,
                       const RecoveryContext& context,
                       GuestState& destination) noexcept;
// Sorted, nonoverlapping records. Gaps are legal and mean no recovery recipe.
bool ValidateRecoveryTable(std::span<const RecoveryRecord> records,
                           uint64_t code_version,
                           uint32_t code_bytes,
                           RecoveryLayout layout) noexcept;
const RecoveryRecord* FindRecovery(std::span<const RecoveryRecord> records,
                                   uint32_t host_offset) noexcept;
}  // namespace berberis::opt
#endif
