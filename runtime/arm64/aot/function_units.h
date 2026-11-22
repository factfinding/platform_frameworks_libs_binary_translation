// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_FUNCTION_UNITS_H_
#define BERBERIS_RUNTIME_ARM64_AOT_FUNCTION_UNITS_H_

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/translation_diagnostics.h"

namespace berberis::aot {

// Second-tier P1 function-level units (LiteTranslateParams::unit_entries).

// The further entries of a unit over `words` at `start`: every return point
// of a call (BL, BLR), and the other leaders (direct branch targets inside
// the window and instructions after a branch, return or runtime boundary)
// that no instruction of the window falls through into or branches to, such
// as code after a RET reached only through a register branch. Sorted,
// without `start`.
std::vector<GuestAddr> FunctionUnitEntries(std::span<const uint32_t> words, GuestAddr start);

struct FunctionUnit {
  GuestAddr start = 0, end = 0;
  std::unique_ptr<MachineCode> code;
  // Only when params.diagnostics requested them: this unit's own emission
  // diagnostics, without those of failed attempts.
  std::unique_ptr<TranslationDiagnostics> diagnostics;
};

struct FunctionUnitStats {
  uint64_t windows = 0;      // Compilation attempts.
  uint64_t units = 0;        // Compiled units.
  uint64_t entries = 0;      // Entries of the compiled units, starts included.
  uint64_t unsupported = 0;  // Words left out because they are not supported.
  uint64_t splits = 0;       // Windows split in two after a failed attempt.
  uint64_t dropped = 0;      // Words of windows too small to split further.
};

// Compiles [start, end) of params.source, typically one function, as
// function-level units: each maximal run of supported instructions, at most
// 32768 of them, is one unit if it compiles; a run that does not (frame or
// allocation limits) is split in two at its middle, recursively, down to runs
// of 16 instructions, which stay with the JIT. Units are returned in address
// order. `params` must carry the source view; end_pc and unit_entries are set
// here. Code references are recorded when params.symbolic_references is set.
// A non-null params.diagnostics is only a request: each unit carries its own
// (FunctionUnit::diagnostics) and *params.diagnostics is left alone.
std::vector<FunctionUnit> CompileFunctionUnits(GuestAddr start,
                                               GuestAddr end,
                                               const LiteTranslateParams& params,
                                               FunctionUnitStats* stats = nullptr);

}  // namespace berberis::aot

#endif  // BERBERIS_RUNTIME_ARM64_AOT_FUNCTION_UNITS_H_
