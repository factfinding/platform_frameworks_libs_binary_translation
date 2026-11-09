// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_DECODER_ARM64_INTEGER_IMMEDIATES_H_
#define BERBERIS_DECODER_ARM64_INTEGER_IMMEDIATES_H_

#include <cstdint>
#include <optional>

namespace berberis::arm64 {

// Shared by the interpreter decoder, Lite emitter, and the experimental IR.
// Register 31 is interpreted by the operation: SP for ADD/SUB sources and
// non-flag-setting destinations, ZR for wide moves and flag-setting destinations.
struct AddSubImmediate {
  uint32_t imm;
  uint8_t dst;
  uint8_t src;
  bool is_64bit;
  bool is_sub;
  bool set_flags;
};

inline std::optional<AddSubImmediate> DecodeAddSubImmediate(uint32_t code) {
  if ((code & 0x1f80'0000u) != 0x1100'0000u) return std::nullopt;
  return AddSubImmediate{((code >> 10) & 0xfff) << (((code >> 22) & 1) * 12),
                         static_cast<uint8_t>(code & 31),
                         static_cast<uint8_t>((code >> 5) & 31),
                         (code >> 31) != 0,
                         (code & (1u << 30)) != 0,
                         (code & (1u << 29)) != 0};
}

struct MoveWide {
  uint16_t imm;
  uint8_t dst;
  uint8_t shift;
  uint8_t opcode;  // 0=MOVN, 2=MOVZ, 3=MOVK; 1 is unallocated.
  bool is_64bit;
};

inline std::optional<MoveWide> DecodeMoveWide(uint32_t code) {
  if ((code & 0x1f80'0000u) != 0x1280'0000u) return std::nullopt;
  const bool wide = (code >> 31) != 0;
  const uint8_t opcode = (code >> 29) & 3;
  const uint8_t hw = (code >> 21) & 3;
  if (opcode == 1 || (!wide && hw >= 2)) return std::nullopt;
  return MoveWide{static_cast<uint16_t>((code >> 5) & 0xffff),
                  static_cast<uint8_t>(code & 31),
                  static_cast<uint8_t>(hw * 16),
                  opcode,
                  wide};
}

}  // namespace berberis::arm64
#endif
