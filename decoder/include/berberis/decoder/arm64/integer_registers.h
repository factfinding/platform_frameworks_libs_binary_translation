// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_DECODER_ARM64_INTEGER_REGISTERS_H_
#define BERBERIS_DECODER_ARM64_INTEGER_REGISTERS_H_

#include <cstdint>
#include <optional>

namespace berberis::arm64 {

// Dispatch prefilter only. The family-specific decoder still validates every
// fixed bit and reserved field; SIMD, memory and branches reject immediately.
inline bool IsIntegerDataProcessingCandidate(uint32_t code) {
  switch (code & 0x1f00'0000u) {
    case 0x0a00'0000u:
    case 0x0b00'0000u:
    case 0x1100'0000u:
    case 0x1200'0000u:
    case 0x1300'0000u:
      return true;
    default:
      return false;
  }
}

// Shared field/validity checks for the interpreter, Lite and IR. Register 31
// denotes ZR for all operands of these shifted-register and bitfield families.
struct ShiftedRegister {
  uint8_t dst;
  uint8_t src1;
  uint8_t src2;
  uint8_t shift_type;
  uint8_t shift_amount;
  bool is_64bit;
  uint8_t opcode;  // ADD/SUB: 0=add, 1=sub. Logical: 0=and, 1=or, 2=xor, 3=ands.
  bool set_flags;
  bool invert;
};

inline std::optional<ShiftedRegister> DecodeShiftedRegister(uint32_t code, bool logical) {
  const uint32_t mask = logical ? 0x1f00'0000u : 0x1f20'0000u;
  const uint32_t value = logical ? 0x0a00'0000u : 0x0b00'0000u;
  if ((code & mask) != value) return std::nullopt;
  const bool wide = code >> 31;
  const uint8_t shift = (code >> 22) & 3;
  const uint8_t amount = (code >> 10) & 63;
  if ((!logical && shift == 3) || (!wide && amount >= 32)) return std::nullopt;
  const uint8_t opcode = logical ? (code >> 29) & 3 : (code >> 30) & 1;
  return ShiftedRegister{static_cast<uint8_t>(code & 31),
                         static_cast<uint8_t>((code >> 5) & 31),
                         static_cast<uint8_t>((code >> 16) & 31),
                         shift,
                         amount,
                         wide,
                         opcode,
                         logical ? opcode == 3 : (code & (1u << 29)) != 0,
                         logical && (code & (1u << 21)) != 0};
}

struct Bitfield {
  uint8_t dst;
  uint8_t src;
  uint8_t immr;
  uint8_t imms;
  uint8_t opcode;
  bool is_64bit;
};

inline std::optional<Bitfield> DecodeBitfield(uint32_t code) {
  if ((code & 0x1f80'0000u) != 0x1300'0000u) return std::nullopt;
  const bool wide = code >> 31;
  const bool n = (code >> 22) & 1;
  const uint8_t opcode = (code >> 29) & 3;
  const uint8_t immr = (code >> 16) & 63;
  const uint8_t imms = (code >> 10) & 63;
  if (opcode == 3 || n != wide || (!wide && (immr >= 32 || imms >= 32))) return std::nullopt;
  return Bitfield{static_cast<uint8_t>(code & 31),
                  static_cast<uint8_t>((code >> 5) & 31),
                  immr,
                  imms,
                  opcode,
                  wide};
}

}  // namespace berberis::arm64
#endif
