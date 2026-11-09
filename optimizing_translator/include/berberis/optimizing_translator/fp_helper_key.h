// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_FP_HELPER_KEY_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_FP_HELPER_KEY_H_
#include "berberis/optimizing_translator/region_ir.h"
namespace berberis::opt {
struct FpHelperDescriptor {
  FpDescriptor operation;
  unsigned width;
  bool hardware_environment;
  bool operator==(const FpHelperDescriptor&) const = default;
};
// ABI v1: a7 points at the caller's 320-byte, 16-byte-aligned FP area.
// Inputs V128[3] at +192/+208/+224, FPCR u32 at +256, FPSR u32 at +264.
// Output V128 at +240, updated FPSR at +264. sp is NEVER raised into the
// activation: a signal frame must not overwrite spills/saved registers.
// a7, a0..a6, vr4..vr8 and vr17..vr31 are preserved. Clobbers t0..t8,
// vr0..vr3/vr9..vr16, FCSR/FCC. Caller saves ra, live clobbers and old a7.
// Key includes ABI version, every FP semantic field, width, and FCSR policy;
// it never contains an address, padding, instruction registers or guest PC.
std::optional<uint64_t> EncodeFpHelperKey(const FpHelperDescriptor& descriptor);
std::optional<FpHelperDescriptor> DecodeFpHelperKey(uint64_t key);
}  // namespace berberis::opt
#endif
