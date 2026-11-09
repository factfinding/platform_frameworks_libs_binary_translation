// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_REGION_OPTIMIZER_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_REGION_OPTIMIZER_H_
#include "berberis/optimizing_translator/region_ir.h"

namespace berberis::opt {
struct OptimizationOptions {
  bool constants = true;
  bool known_bits = true;
  bool expressions = true;
  bool branches = true;
  bool dead_values = true;
  unsigned max_visits = 200000;
  unsigned max_values = 65536;
};
struct OptimizationStats {
  unsigned visits = 0, folded = 0, identities = 0, expressions = 0;
  unsigned branches = 0, removed_blocks = 0, removed_nodes = 0;
  unsigned edge_expressions = 0;
  bool budget_exhausted = false;
  std::string rejection;
};
// Transactional: on invalid input, budget exhaustion or failed verification,
// leave the original region untouched. Never fold guest-PC-relative addresses,
// speculate memory operations or change floating-point/status semantics.
bool OptimizeRegion(Region& region, const OptimizationOptions& options = {},
                    OptimizationStats* stats = nullptr);
}  // namespace berberis::opt
#endif
