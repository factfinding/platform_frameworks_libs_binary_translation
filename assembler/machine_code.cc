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

#include "berberis/assembler/machine_code.h"

#include <atomic>
#include <bit>
#include <cstring>
#include <string>

#include "berberis/base/bit_util.h"
#include "berberis/base/tracing.h"

namespace berberis {

namespace {

std::atomic<bool> g_short_dispatch{false};
std::atomic<uint64_t> g_short_dispatch_rewritten{0};
std::atomic<uint64_t> g_short_dispatch_rejected{0};

// LA64 encodings with $t0 = r12.
constexpr uint32_t kRi20T0Mask = 0xfe00'001f;
constexpr uint32_t kLu12iT0 = 0x1400'000c;  // lu12i.w $t0, 0
constexpr uint32_t kLu32iT0 = 0x1600'000c;  // lu32i.d $t0, 0
constexpr uint32_t kLdT0T0 = 0x28c0'018c;   // ld.d $t0, $t0, 0
constexpr uint32_t kJirlT0 = 0x4c00'0180;   // jirl $zero, $t0, 0

}  // namespace

void MachineCode::EnableShortDispatch(bool enable) {
  g_short_dispatch.store(enable, std::memory_order_relaxed);
}

bool MachineCode::short_dispatch_enabled() {
  return g_short_dispatch.load(std::memory_order_relaxed);
}

MachineCode::ShortDispatchStats MachineCode::short_dispatch_stats() {
  return {g_short_dispatch_rewritten.load(std::memory_order_relaxed),
          g_short_dispatch_rejected.load(std::memory_order_relaxed)};
}

bool MachineCode::ShortDispatchWords(uint32_t index, uint32_t words[4]) const {
  const auto& load = dispatch_slot_loads_[index];
  uint32_t old[6];
  if (load.offset % 4 || load.offset + sizeof(old) > code_.size()) return false;
  memcpy(old, &code_[load.offset], sizeof(old));
  if ((old[0] & kRi20T0Mask) != kLu12iT0 || old[4] != kLdT0T0 || old[5] != kJirlT0) return false;
  // ld.d adds the signed low 12 bits, so the upper part is rounded at 0x800.
  // lu12i.w sets bits 31:12 and lu32i.d bits 51:32, each sign-extending its
  // top bit: bits 63:51 of the rounded address must be clear.
  const uint64_t upper = load.slot + 0x800;
  if (upper >> 51 || upper < load.slot) {
    g_short_dispatch_rejected.fetch_add(1, std::memory_order_relaxed);
    return false;
  }
  words[0] = kLu12iT0 | ((static_cast<uint32_t>(upper >> 12) & 0xfffff) << 5);
  words[1] = kLu32iT0 | ((static_cast<uint32_t>(upper >> 32) & 0xfffff) << 5);
  words[2] = kLdT0T0 | ((static_cast<uint32_t>(load.slot) & 0xfff) << 10);
  words[3] = kJirlT0;
  g_short_dispatch_rewritten.fetch_add(1, std::memory_order_relaxed);
  return true;
}

uint8_t* MachineCode::AddrOf(uint32_t offset) {
  CHECK_LT(offset, code_.size());
  return &code_[offset];
}

const uint8_t* MachineCode::AddrOf(uint32_t offset) const {
  CHECK_LT(offset, code_.size());
  return &code_[offset];
}

uint32_t MachineCode::Grow(uint32_t count) {
  size_t old_size = code_.size();
  code_.resize(old_size + count);
  return old_size;
}

inline char print_halfbyte(uint8_t b) {
  return b < 0xa ? b + '0' : (b - 0xa) + 'a';
}

inline std::string print_byte(uint8_t b) {
  std::string byte_str = "";
  byte_str += print_halfbyte(b >> 4);
  byte_str += print_halfbyte(b & 0xf);
  return byte_str;
}

void MachineCode::AsString(std::string* result, InstructionSize insn_size) const {
  if (insn_size == InstructionSize::OneByte) {
    for (uint8_t insn : code_) {
      *result += print_byte(insn);
      *result += ' ';
    }
  } else {
    for (uint32_t i = 0; i + 3 < code_.size(); i += 4) {
      *result += print_byte(code_[i + 3]);
      *result += print_byte(code_[i + 2]);
      *result += print_byte(code_[i + 1]);
      *result += print_byte(code_[i]);
      *result += ' ';
    }
  }
}

void MachineCode::PerformRelocations(const uint8_t* code, RecoveryMap* recovery_map) {
  for (const auto& rel : relocations_) {
    switch (rel.type) {
      case RelocationType::RelocAbsToDisp32: {
        intptr_t start = bit_cast<intptr_t>(code);
        intptr_t pc = start + rel.pc;
        intptr_t disp = rel.data - pc;
        CHECK(IsInRange<int32_t>(disp));
        *AddrAs<int32_t>(rel.dst) = disp;
        break;
      }
      case RelocationType::RelocRecoveryPoint: {
        uintptr_t start = bit_cast<uintptr_t>(code);
        uintptr_t fault_addr = start + rel.pc;
        uintptr_t recovery_addr = start + rel.data;
        (*recovery_map)[fault_addr] = recovery_addr;
        break;
      }
    }
  }
}

void MachineCode::DumpCode(InstructionSize insn_size) const {
  std::string code_str;
  AsString(&code_str, insn_size);
  TRACE("%s\n", code_str.c_str());
}

}  // namespace berberis
