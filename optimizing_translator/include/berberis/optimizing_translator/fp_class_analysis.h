// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_FP_CLASS_ANALYSIS_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_FP_CLASS_ANALYSIS_H_
#include "berberis/optimizing_translator/region_ir.h"
namespace berberis::opt {
// Possible classes, not a successful-fast-path bitmap. Facts survive joins
// only by union; unknown values contain every class. No FP arithmetic is
// executed by this analysis, and no host FP mode is assumed.
constexpr uint8_t kFpZero = 1, kFpNormal = 2, kFpSubnormal = 4, kFpInfinity = 8, kFpQuietNaN = 16,
                  kFpSignalingNaN = 32, kFpAny = 63;
struct FpClassFacts {
  std::vector<std::array<uint8_t, 4>> single;
  std::vector<std::array<uint8_t, 2>> dual;
  bool Within(ValueId value, unsigned width, unsigned lanes, uint8_t allowed) const;
};
std::optional<FpClassFacts> AnalyzeFpClasses(const Region& region, unsigned max_visits = 200000);
}  // namespace berberis::opt
#endif
