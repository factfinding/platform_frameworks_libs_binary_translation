// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_LAZY_FLAGS_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_LAZY_FLAGS_H_
#include <optional>
#include <span>
#include <vector>

#include "berberis/optimizing_translator/recovery_map.h"

namespace berberis::opt {
// berberis.lazy_flags (docs/BERBERIS_LAZY_FLAGS_DESIGN_20261128.zh-CN.md in
// the integration repository): NZCV values that no instruction computes. A
// lazy value is the NZCV of `recipe` applied to two values of its own block
// (or constants), computed only where something needs the number: a region
// exit, an edge into a block that keeps NZCV, the signal handler. A tagged
// value is an NZCV block parameter kept in a register or spill slot that holds
// either NZCV itself or kFlagsTag, which stands for the recipe: a loop header
// entered with a known NZCV from outside and a recipe along its back edge.
struct FlagsValue {
  ValueId value = kInvalid;  // kInvalid: the constant.
  uint64_t constant = 0;
  bool operator==(const FlagsValue&) const = default;
};
struct LazyFlags {
  FlagsRecipe recipe;
  FlagsValue a, b;  // b is unused by a logical recipe.
  bool tagged = false;
  // The same recipe on the same operands (tagged is not compared).
  bool Computes(const LazyFlags& other) const {
    return recipe == other.recipe && a == other.a &&
           (recipe.op == FlagsOp::kLogical || b == other.b);
  }
};
// `flags` of an edge's source block in terms of the parameters of `target`,
// the edge's target, when the edge passes each operand on in some slot
// (constants need none); nullopt otherwise. The result is not tagged.
std::optional<LazyFlags> RenameFlags(const Region& region,
                                     const StateValues& arguments,
                                     BlockId target,
                                     const LazyFlags& flags);
// Per value: flag-setting outputs and NZCV block parameters that are lazy or
// tagged; nullopt for the others, which keep NZCV as a number. Only kCondition
// nodes read these values; their snapshot, edge and exit uses read the
// operands instead, so an allocator must keep those live (and a tagged
// parameter in a register or spill slot). `frequency` is the estimated
// frequency of each block (EstimateBlockFrequencies): a join whose incoming
// edges disagree is tagged when its hottest recipe outweighs the rest.
std::vector<std::optional<LazyFlags>> AnalyzeLazyFlags(const Region& region,
                                                       std::span<const unsigned> frequency);
}  // namespace berberis::opt
#endif
