// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/fp_helper_key.h"
namespace berberis::opt {
namespace {
constexpr uint64_t kPrefix = uint64_t{0x4601} << 48;
bool Valid(const FpHelperDescriptor& d) {
  if (!d.hardware_environment && d.operation.operation != FpOperation::kToInt) return false;
  // Reuse the exact IR semantic verifier, including all conversion/lane/mode
  // constraints, instead of introducing a weaker artifact-only decoder.
  if (d.width != 16 && d.width != 32 && d.width != 64) return false;
  const std::array<uint32_t, 1> code{0x4e22d420};  // FADD V0.4S,V1.4S,V2.4S
  auto built = BuildArm64Region(code, 0x1000);
  if (!built.region) return false;
  auto& r = *built.region;
  auto& b = r.blocks[1];
  Node* fp = nullptr;
  for (auto& n : b.nodes)
    if (n.op == Op::kFloat) {
      fp = &n;
      break;
    }
  if (!fp) return false;
  fp->fp = d.operation;
  fp->width = d.width;
  r.values[fp->output].type = ResultType(*fp);
  // The output can be scalar or vector; it is not required by this verifier
  // fixture's exit. The ordered FPSR result must still be propagated.
  b.successors[0].arguments = b.parameters;
  b.successors[0].arguments[kFpsrSlot] = fp->fpsr_out;
  return !Verify(r);
}
uint64_t Pack(const FpHelperDescriptor& d) {
  uint64_t result = kPrefix;
  unsigned shift = 0;
  auto put = [&](unsigned value, unsigned bits) {
    result |= uint64_t{value} << shift;
    shift += bits;
  };
  const auto& f = d.operation;
  put(static_cast<unsigned>(f.operation), 6);
  put(d.width == 16 ? 0 : d.width == 32 ? 1 : 2, 2);
  put(f.lanes == 1 ? 0 : f.lanes == 2 ? 1 : 2, 2);
  put(f.element, 2);
  for (bool flag : {f.absolute, f.zero, f.indexed, f.pair, f.general, f.uns, f.exact}) put(flag, 1);
  put(f.rounding, 3);
  put(f.int_width == 64, 1);
  put(f.fractional, 7);
  put(f.negate_addend, 1);
  put(f.from_general, 1);
  put(f.output_width == 0 ? 0 : f.output_width == 16 ? 1 : f.output_width == 32 ? 2 : 3, 2);
  put(f.high, 1);
  put(f.reduction, 1);
  put(f.conditional, 1);
  put(f.fallback_nzcv, 4);
  put(d.hardware_environment, 1);
  return result;
}
}  // namespace
std::optional<uint64_t> EncodeFpHelperKey(const FpHelperDescriptor& d) {
  if (!Valid(d)) return std::nullopt;
  return Pack(d);
}
std::optional<FpHelperDescriptor> DecodeFpHelperKey(uint64_t key) {
  if ((key & (UINT64_MAX << 48)) != kPrefix) return std::nullopt;
  unsigned shift = 0;
  auto get = [&](unsigned bits) {
    unsigned value = (key >> shift) & ((uint64_t{1} << bits) - 1);
    shift += bits;
    return value;
  };
  FpHelperDescriptor d{};
  auto& f = d.operation;
  f.operation = static_cast<FpOperation>(get(6));
  unsigned width = get(2), lanes = get(2);
  if (width == 3 || lanes == 3) return std::nullopt;
  d.width = 16u << width;
  f.lanes = 1u << lanes;
  f.element = get(2);
  f.absolute = get(1);
  f.zero = get(1);
  f.indexed = get(1);
  f.pair = get(1);
  f.general = get(1);
  f.uns = get(1);
  f.exact = get(1);
  f.rounding = get(3);
  f.int_width = get(1) ? 64 : 32;
  f.fractional = get(7);
  f.negate_addend = get(1);
  f.from_general = get(1);
  unsigned output = get(2);
  f.output_width = output ? (8u << output) : 0;
  f.high = get(1);
  f.reduction = get(1);
  f.conditional = get(1);
  f.fallback_nzcv = get(4);
  d.hardware_environment = get(1);
  if (Pack(d) != key || !Valid(d)) return std::nullopt;
  return d;
}
}  // namespace berberis::opt
