// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_OPTIMIZING_TRANSLATOR_VECTOR_CRYPTO_H_
#define BERBERIS_OPTIMIZING_TRANSLATOR_VECTOR_CRYPTO_H_
#include <array>
#include <cstdint>
namespace berberis::opt {
constexpr uint8_t AesMultiply(uint8_t a, uint8_t b) {
  uint8_t result = 0;
  for (unsigned i = 0; i < 8; ++i) {
    if (b & 1) result ^= a;
    a = uint8_t((a << 1) ^ ((a & 128) ? 0x1b : 0));
    b >>= 1;
  }
  return result;
}
constexpr auto MakeAesTables() {
  std::array<std::array<uint8_t, 256>, 2> tables{};
  for (unsigned i = 0; i < 256; ++i) {
    uint8_t inverse = 1, power = i;
    for (unsigned e = 254; e; e >>= 1) {
      if (e & 1) inverse = AesMultiply(inverse, power);
      power = AesMultiply(power, power);
    }
    uint8_t s = inverse ^ 0x63;
    for (unsigned shift = 1; shift <= 4; ++shift)
      s ^= uint8_t((inverse << shift) | (inverse >> (8 - shift)));
    tables[0][i] = s;
    tables[1][s] = i;
  }
  return tables;
}
// Fixed-address row scans in native code; guest data never chooses a load address.
alignas(16) inline constexpr auto kAesTables = MakeAesTables();
alignas(16) inline constexpr uint8_t kAesRows[2][16] = {
    {0, 5, 10, 15, 4, 9, 14, 3, 8, 13, 2, 7, 12, 1, 6, 11},
    {0, 13, 10, 7, 4, 1, 14, 11, 8, 5, 2, 15, 12, 9, 6, 3}};
}  // namespace berberis::opt
#endif
