// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_LITE_TRANSLATOR_TRANSLATION_DIAGNOSTICS_H_
#define BERBERIS_LITE_TRANSLATOR_TRANSLATION_DIAGNOSTICS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "berberis/assembler/machine_code.h"

namespace berberis {

enum class OptimizationRejection : uint8_t {
  kNone,
  kTooShort,
  kStatePolicy,
  kInsufficientSavings,
  kUnsupportedInstruction,
  kControlShape,
  kRegisterPressure,
  kExternalEntry,
  kCount
};
inline constexpr const char* kOptimizationRejectionNames[] = {"accepted",
                                                              "too_short",
                                                              "state_policy",
                                                              "insufficient_savings",
                                                              "unsupported_instruction",
                                                              "control_shape",
                                                              "register_pressure",
                                                              "external_entry"};
enum class CodeArea : uint8_t { kEntry, kBody, kFpCold, kRecovery, kControl, kCount };
inline constexpr const char* kCodeAreaNames[] = {"entry", "body", "fp_cold", "recovery", "control"};
enum class CodeCost : uint8_t {
  kOther,
  kStateAccess,
  kFpEnvironment,
  kFpInputGuard,
  kFpResultGuard,
  kFpArithmetic,
  kCount
};
inline constexpr const char* kCodeCostNames[] = {"other",
                                                 "state_access_and_moves",
                                                 "fp_environment",
                                                 "fp_input_guard",
                                                 "fp_result_guard",
                                                 "fp_arithmetic"};

// Compile-time diagnostics only. Counts are attempts, including prefix retries,
// NOT executed blocks, guest instructions, or application failure counts.
struct OptimizationAttempt {
  uint64_t guest_pc;
  uint32_t instructions;
  bool extended;
  OptimizationRejection result;
};
struct CodeCostRange {
  uint32_t begin, end, unit;
  CodeArea area;
  CodeCost cost;
};
struct EmissionUnit {
  uint64_t guest_pc;
  uint32_t begin, end;
  bool complete = false;
};
struct TranslationDiagnostics {
  // Offsets are local to each MachineCode. Separate bundle parts and abandoned
  // compilations must not be mistaken for one installed contiguous region.
  std::vector<EmissionUnit> units;
  std::vector<OptimizationAttempt> attempts;
  std::vector<CodeCostRange> ranges;
  std::array<std::array<uint64_t, static_cast<size_t>(CodeCost::kCount)>,
             static_cast<size_t>(CodeArea::kCount)>
      bytes{};
  void Attempt(uint64_t pc, size_t instructions, bool extended, OptimizationRejection result) {
    attempts.push_back({pc, static_cast<uint32_t>(instructions), extended, result});
  }
};

// Nested attribution partitions emitted bytes exactly, in two independent
// dimensions. A recovery-state store remains in the recovery area. Unannotated
// code is explicitly "other"; no inference about runtime frequency is made.
class EmissionCostTracker {
 public:
  EmissionCostTracker(TranslationDiagnostics* diagnostics, MachineCode* code, uint64_t guest_pc = 0)
      : diagnostics_(diagnostics), code_(code), offset_(code->code_offset()) {
    if (diagnostics_) {
      unit_ = diagnostics_->units.size();
      diagnostics_->units.push_back({guest_pc, offset_, offset_, false});
    }
  }
  ~EmissionCostTracker() { Flush(); }
  EmissionCostTracker(const EmissionCostTracker&) = delete;
  EmissionCostTracker& operator=(const EmissionCostTracker&) = delete;
  void Finish() {
    Flush();
    if (diagnostics_) diagnostics_->units[unit_].complete = true;
  }
  void Flush() {
    if (!diagnostics_) return;
    const uint32_t end = code_->code_offset();
    diagnostics_->units[unit_].end = end;
    if (end == offset_) return;
    diagnostics_->bytes[static_cast<size_t>(area_)][static_cast<size_t>(cost_)] += end - offset_;
    auto& ranges = diagnostics_->ranges;
    if (!ranges.empty() && ranges.back().unit == unit_ && ranges.back().end == offset_ &&
        ranges.back().area == area_ && ranges.back().cost == cost_) {
      ranges.back().end = end;
    } else {
      ranges.push_back({offset_, end, unit_, area_, cost_});
    }
    offset_ = end;
  }
  void Area(CodeArea area) {
    Flush();
    area_ = area;
  }
  CodeCost Cost(CodeCost cost) {
    Flush();
    const auto previous = cost_;
    cost_ = cost;
    return previous;
  }

 private:
  TranslationDiagnostics* diagnostics_;
  MachineCode* code_;
  uint32_t offset_;
  uint32_t unit_ = 0;
  CodeArea area_ = CodeArea::kEntry;
  CodeCost cost_ = CodeCost::kOther;
};
class ScopedEmissionCost {
 public:
  ScopedEmissionCost(EmissionCostTracker& tracker, CodeCost cost)
      : tracker_(tracker), previous_(tracker.Cost(cost)) {}
  ~ScopedEmissionCost() { tracker_.Cost(previous_); }
  ScopedEmissionCost(const ScopedEmissionCost&) = delete;
  ScopedEmissionCost& operator=(const ScopedEmissionCost&) = delete;

 private:
  EmissionCostTracker& tracker_;
  CodeCost previous_;
};

}  // namespace berberis
#endif
