// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_HOST_FCSR_CONTRACT_H_
#define BERBERIS_RUNTIME_ARM64_HOST_FCSR_CONTRACT_H_

#include <cstdint>

#include "gtest/gtest.h"

namespace berberis {

// Host FCSR after generated code: rounding mode and trap enables (0x31f) are
// restored exactly, pre-existing sticky Flags (bits 16-20) are never cleared,
// and guest arithmetic may only add Flags or leave a per-operation Cause
// (bits 24-28). Guest FPSR is tracked separately, so skipping a serializing
// FCSR write that would only rewrite Flags/Cause is allowed.
inline ::testing::AssertionResult HostFcsrPreserved(uint64_t after, uint64_t before) {
  const bool control = (after & 0x31f) == (before & 0x31f);
  const bool flags_kept = (after & before & 0x1f0000) == (before & 0x1f0000);
  const bool only_status = ((after ^ before) & ~uint64_t{0x1f1f0000}) == 0;
  if (control && flags_kept && only_status) return ::testing::AssertionSuccess();
  return ::testing::AssertionFailure() << std::hex << "host FCSR 0x" << after
                                       << " violates contract for 0x" << before;
}

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_ARM64_HOST_FCSR_CONTRACT_H_
