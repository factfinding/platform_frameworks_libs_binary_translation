// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_DECODER_ARM64_MEMORY_ACCESSES_H_
#define BERBERIS_DECODER_ARM64_MEMORY_ACCESSES_H_

#include <cstdint>
#include <optional>

namespace berberis::arm64 {

// Ordinary integer accesses only: no writeback, ordering, exclusive monitor,
// prefetch, vector or tag side effects. Register 31 is SP as base, ZR elsewhere.
struct MemoryAccess {
  uint64_t offset = 0;
  uint64_t address = 0;
  uint8_t base = 0;
  uint8_t reg = 0;
  uint8_t index = 31;
  uint8_t size = 0;
  uint8_t opc = 0;
  uint8_t extend = 3;
  uint8_t shift = 0;
  bool register_offset = false;
  bool absolute = false;
  std::optional<uint64_t> store_value;
};

inline std::optional<MemoryAccess> DecodeMemoryAccess(uint32_t code) {
  const bool scaled = (code & 0x3f00'0000u) == 0x3900'0000u;
  const bool unscaled = (code & 0x3f20'0c00u) == 0x3800'0000u;
  const bool indexed = (code & 0x3f20'0c00u) == 0x3820'0800u;
  if (!scaled && !unscaled && !indexed) return std::nullopt;
  MemoryAccess mem;
  mem.size = code >> 30;
  mem.opc = (code >> 22) & 3;
  // opc 2 with size 3 is prefetch; opc 3 with size >= 2 is reserved.
  if ((mem.opc == 2 && mem.size == 3) || (mem.opc == 3 && mem.size >= 2)) return std::nullopt;
  mem.base = (code >> 5) & 31;
  mem.reg = code & 31;
  if (scaled) {
    mem.offset = uint64_t{(code >> 10) & 4095} << mem.size;
  } else if (unscaled) {
    mem.offset = uint64_t{((code >> 12) & 511) ^ 256} - 256;
  } else {
    mem.register_offset = true;
    mem.index = (code >> 16) & 31;
    mem.extend = (code >> 13) & 7;
    mem.shift = (code & (1u << 12)) ? mem.size : 0;
    if ((mem.extend & 3) != 2 && (mem.extend & 3) != 3) return std::nullopt;
  }
  return mem;
}

inline uint64_t MemoryIndexOffset(const MemoryAccess& mem, uint64_t index) {
  if (mem.extend == 2) index = static_cast<uint32_t>(index);
  if (mem.extend == 6) {
    index = ((index & UINT32_MAX) ^ UINT64_C(0x80000000)) - UINT64_C(0x80000000);
  }
  return index << mem.shift;
}

}  // namespace berberis::arm64
#endif
