// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_RUNTIME_IMAGE_IDENTITY_H_
#define BERBERIS_RUNTIME_ARM64_RUNTIME_IMAGE_IDENTITY_H_
#include <elf.h>
#include <link.h>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>
#include "berberis/lite_translator/lite_translate_region.h"
namespace berberis {
struct RuntimeImageIdentity {
  std::vector<uint8_t> build_id;
  std::vector<std::pair<uintptr_t, uintptr_t>> segments;
  uintptr_t anchor = reinterpret_cast<uintptr_t>(&TryLiteTranslateRegion);
  bool Contains(uintptr_t address) const {
    for (auto [begin, end] : segments)
      if (address >= begin && address < end) return true;
    return false;
  }
  RuntimeImageIdentity() {
    dl_iterate_phdr(
        [](dl_phdr_info* info, size_t, void* opaque) {
          auto* self = static_cast<RuntimeImageIdentity*>(opaque);
          bool match = false;
          for (size_t i = 0; i < info->dlpi_phnum; ++i) {
            const auto& h = info->dlpi_phdr[i];
            if (h.p_type == PT_LOAD && self->anchor >= info->dlpi_addr + h.p_vaddr &&
                self->anchor < info->dlpi_addr + h.p_vaddr + h.p_memsz)
              match = true;
          }
          if (!match) return 0;
          for (size_t i = 0; i < info->dlpi_phnum; ++i) {
            const auto& h = info->dlpi_phdr[i];
            if (h.p_type == PT_LOAD)
              self->segments.emplace_back(info->dlpi_addr + h.p_vaddr,
                                          info->dlpi_addr + h.p_vaddr + h.p_memsz);
            if (h.p_type != PT_NOTE || h.p_memsz > 65536) continue;
            const auto* data = reinterpret_cast<const uint8_t*>(info->dlpi_addr + h.p_vaddr);
            size_t offset = 0;
            while (offset + sizeof(Elf64_Nhdr) <= h.p_memsz) {
              Elf64_Nhdr note;
              memcpy(&note, data + offset, sizeof(note));
              offset += sizeof(note);
              size_t name_size = (uint64_t{note.n_namesz} + 3) & ~uint64_t{3};
              size_t desc_size = (uint64_t{note.n_descsz} + 3) & ~uint64_t{3};
              if (name_size > h.p_memsz - offset || desc_size > h.p_memsz - offset - name_size)
                break;
              if (note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
                  !memcmp(data + offset, "GNU", 4) && note.n_descsz <= 64)
                self->build_id.assign(data + offset + name_size,
                                      data + offset + name_size + note.n_descsz);
              offset += name_size + desc_size;
            }
          }
          return 1;
        },
        this);
  }
};

}  // namespace berberis
#endif
