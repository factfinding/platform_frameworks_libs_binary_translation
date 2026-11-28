/*
 * Copyright (C) 2014 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

//
// Generated machine code.

#ifndef BERBERIS_ASSEMBLER_MACHINE_CODE_H_
#define BERBERIS_ASSEMBLER_MACHINE_CODE_H_

#include <bit>
#include <cstdint>
#include <string>
#include <vector>

#include "berberis/base/arena_alloc.h"
#include "berberis/base/arena_vector.h"
#include "berberis/base/bit_util.h"
#include "berberis/base/forever_map.h"
#include "berberis/base/macros.h"  // DISALLOW_COPY_AND_ASSIGN

#if defined(__riscv)
#include <sys/cachectl.h>
#endif

namespace berberis {

enum class InstructionSize {
  // x86 assembly has 1 byte instructions.
  OneByte,
  // riscv and arm64 assembly have 4 bytes instructions.
  FourBytes,
};

enum class RelocationType {
  // Convert absolute address to PC-relative displacement.
  // Ensure displacement fits in 32-bit value.
  RelocAbsToDisp32,
  // Add recovery point and recovery code to global recovery code map.
  // TODO(eaeltsin): have recovery map for each region instead!
  RelocRecoveryPoint,
};

using RecoveryMap = ForeverMap<uintptr_t, uintptr_t>;

// Generated machine code for host architecture. Used by trampolines
// and JIT translator.
// NOTE: this class is not intended for concurrent usage by multiple threads.
// Symbolic references in fixed-width LA64 Li sequences. These are metadata
// only: ordinary installation still uses the already resolved instructions.
enum class CodeReferenceKind : uint32_t {
  kGuestPc,
  kHostAddress,
  kDispatchSlot,
  kDispatchTable,
  kCounter,
  kSharedFpHelper,
};
struct CodeReference {
  uint32_t offset;
  CodeReferenceKind kind;
  uint64_t value;
};

class MachineCode {
 public:
  // Independently callable regions emitted into one allocation. Guest offsets
  // are relative to the translation ticket, host offsets to this code buffer.
  struct EntryPoint {
    uint32_t guest_offset;
    uint32_t guest_size;
    uint32_t host_offset;
    uint32_t host_size;
    bool operator==(const EntryPoint&) const = default;
  };
  const auto& entry_points() const { return entry_points_; }
  void AddEntryPoint(EntryPoint entry) { entry_points_.push_back(entry); }
  struct Relocation {
    uint32_t dst;
    RelocationType type;
    uint32_t pc;
    intptr_t data;
  };
  const auto& relocations() const { return relocations_; }
  const auto& code_references() const { return code_references_; }
  void RecordCodeReferences(bool enable) { record_code_references_ = enable; }
  bool recording_code_references() const { return record_code_references_; }
  void AddCodeReference(uint32_t offset, CodeReferenceKind kind, uint64_t value) {
    if (record_code_references_) code_references_.push_back({offset, kind, value});
  }
  // LA64 direct region exit: the fixed four-word Li of a dispatch slot address
  // at `offset`, then `ld.d $t0, $t0, 0` and `jirl $zero, $t0, 0`. With
  // berberis.short_dispatch, installation rewrites the first four words to
  // lu12i.w/lu32i.d/ld.d/jirl: a user-space slot needs no lu52i.d, and its
  // low 12 bits fit the load offset. The last two words stay dead. The buffer
  // itself is never rewritten, so persistent cache records keep the Li.
  struct DispatchSlotLoad {
    uint32_t offset;
    uint64_t slot;
  };
  const auto& dispatch_slot_loads() const { return dispatch_slot_loads_; }
  void AddDispatchSlotLoad(uint32_t offset, uint64_t slot) {
    dispatch_slot_loads_.push_back({offset, slot});
  }
  static void EnableShortDispatch(bool enable);
  [[nodiscard]] static bool short_dispatch_enabled();
  struct ShortDispatchStats {
    uint64_t rewritten;
    uint64_t rejected;
  };
  [[nodiscard]] static ShortDispatchStats short_dispatch_stats();
  // The four words that replace the Li, or false if the slot needs bits 63:51
  // or the code there is not the expected exit.
  [[nodiscard]] bool ShortDispatchWords(uint32_t index, uint32_t words[4]) const;

  MachineCode() : code_(&arena_), relocations_(&arena_) {
    // The amount is chosen according to the performance of spec2000 benchmarks.
    code_.reserve(1024);
  }

  Arena* arena() { return &arena_; }

  // What an emitter has added since mark() can be discarded with Rewind().
  struct Mark {
    uint32_t code, relocations, references, slot_loads, entries;
  };
  [[nodiscard]] Mark mark() const {
    return {uint32_t(code_.size()),
            uint32_t(relocations_.size()),
            uint32_t(code_references_.size()),
            uint32_t(dispatch_slot_loads_.size()),
            uint32_t(entry_points_.size())};
  }
  void Rewind(const Mark& mark) {
    code_.erase(code_.begin() + mark.code, code_.end());
    relocations_.erase(relocations_.begin() + mark.relocations, relocations_.end());
    code_references_.erase(code_references_.begin() + mark.references, code_references_.end());
    dispatch_slot_loads_.erase(dispatch_slot_loads_.begin() + mark.slot_loads,
                               dispatch_slot_loads_.end());
    entry_points_.erase(entry_points_.begin() + mark.entries, entry_points_.end());
  }

  // TODO(eaeltsin): this will include const pool size when supported.
  [[nodiscard]] uint32_t install_size() const { return code_.size(); }

  [[nodiscard]] uint32_t code_offset() const { return code_.size(); }

  template <typename T>
  [[nodiscard]] T* AddrAs(uint32_t offset) {
    return bit_cast<T*>(AddrOf(offset));
  }

  template <typename T>
  [[nodiscard]] const T* AddrAs(uint32_t offset) const {
    return bit_cast<const T*>(AddrOf(offset));
  }

  template <typename T>
  void Add(const T& v) {
    memcpy(AddrAs<T>(Grow(sizeof(T))), &v, sizeof(T));
  }

  template <typename T>
  void AddSequence(const T* v, uint32_t count) {
    memcpy(AddrAs<T>(Grow(sizeof(T) * count)), v, sizeof(T) * count);
  }

  void AddU8(uint8_t v) { code_.push_back(v); }

  void AsString(std::string* result, InstructionSize insn_size) const;

  void AddRelocation(uint32_t dst, RelocationType type, uint32_t pc, intptr_t data) {
    relocations_.push_back(Relocation{dst, type, pc, data});
  }

  // Install to executable memory.
  template <typename ExecRegionType>
  void Install(ExecRegionType* exec, const uint8_t* code, RecoveryMap* recovery_map) {
    PerformRelocations(code, recovery_map);
    exec->Write(code, AddrAs<uint8_t>(0), code_.size());
    if (short_dispatch_enabled()) {
      for (uint32_t i = 0; i < dispatch_slot_loads_.size(); ++i) {
        uint32_t words[4];
        const uint32_t offset = dispatch_slot_loads_[i].offset;
        if (ShortDispatchWords(i, words)) exec->Write(code + offset, words, sizeof(words));
      }
    }
#if defined(__riscv)
    __riscv_flush_icache((void*)code, (void*)(code + code_.size()), 0);
#elif defined(__loongarch__)
    __builtin___clear_cache(reinterpret_cast<char*>(const_cast<uint8_t*>(code)),
                            reinterpret_cast<char*>(const_cast<uint8_t*>(code + code_.size())));
#endif
  }

  // Install to writable memory.
  void InstallUnsafe(uint8_t* code, RecoveryMap* recovery_map) {
    PerformRelocations(code, recovery_map);
    memcpy(code, AddrAs<uint8_t>(0), code_.size());
    if (short_dispatch_enabled()) {
      for (uint32_t i = 0; i < dispatch_slot_loads_.size(); ++i) {
        uint32_t words[4];
        const uint32_t offset = dispatch_slot_loads_[i].offset;
        if (ShortDispatchWords(i, words)) memcpy(code + offset, words, sizeof(words));
      }
    }
  }

  // Print generated code to stderr.
  void DumpCode(InstructionSize insn_size) const;

 private:
  using RelocationList = ArenaVector<Relocation>;

  [[nodiscard]] uint8_t* AddrOf(uint32_t offset);
  [[nodiscard]] const uint8_t* AddrOf(uint32_t offset) const;
  uint32_t Grow(uint32_t count);

  // Relocate the code, in assumption it is to be installed at address 'code'.
  void PerformRelocations(const uint8_t* code, RecoveryMap* recovery_map);

  Arena arena_;
  ArenaVector<uint8_t> code_;
  RelocationList relocations_;
  bool record_code_references_ = false;
  std::vector<CodeReference> code_references_;
  std::vector<DispatchSlotLoad> dispatch_slot_loads_;
  std::vector<EntryPoint> entry_points_;

  DISALLOW_COPY_AND_ASSIGN(MachineCode);
};

}  // namespace berberis

#endif  // BERBERIS_ASSEMBLER_MACHINE_CODE_H_
