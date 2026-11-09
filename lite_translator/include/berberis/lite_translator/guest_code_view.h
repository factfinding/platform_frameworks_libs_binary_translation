// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_LITE_TRANSLATOR_GUEST_CODE_VIEW_H_
#define BERBERIS_LITE_TRANSLATOR_GUEST_CODE_VIEW_H_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>

#include "berberis/guest_state/guest_addr.h"

namespace berberis {

// A borrowed immutable snapshot. Its semantic guest address is independent of
// the address of the storage; the caller owns the bytes throughout compilation.
// In particular, an ELF virtual address is never dereferenced by this view.
struct GuestCodeView {
  GuestAddr address = 0;
  std::span<const uint8_t> bytes;

  bool Contains(GuestAddr pc, size_t size) const {
    return pc >= address && pc - address <= bytes.size() && size <= bytes.size() - (pc - address);
  }

  std::optional<uint32_t> ReadInstruction(GuestAddr pc) const {
    if ((pc & 3) || !Contains(pc, sizeof(uint32_t))) return std::nullopt;
    uint32_t result;
    memcpy(&result, bytes.data() + (pc - address), sizeof(result));
    return result;
  }
};

}  // namespace berberis

#endif  // BERBERIS_LITE_TRANSLATOR_GUEST_CODE_VIEW_H_
