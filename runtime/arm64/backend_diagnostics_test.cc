// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "berberis/lite_translator/arm64_extended_value_ir.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/translation_diagnostics.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

struct CorpusEntry {
  const char* name;
  std::vector<uint32_t> words;
};
const std::vector<CorpusEntry> kCorpus = {
#include "backend_hot_corpus.inc"
};

TEST(BackendDiagnosticsTest, NestedCostsPartitionBytesInBothDimensions) {
  MachineCode code;
  TranslationDiagnostics d;
  EmissionCostTracker tracker(&d, &code);
  code.Add(uint32_t{});
  tracker.Area(CodeArea::kBody);
  {
    ScopedEmissionCost state(tracker, CodeCost::kStateAccess);
    code.Add(uint32_t{});
    {
      ScopedEmissionCost fp(tracker, CodeCost::kFpEnvironment);
      code.Add(uint32_t{});
    }
    code.Add(uint32_t{});
  }
  tracker.Area(CodeArea::kRecovery);
  code.Add(uint32_t{});
  tracker.Flush();
  EXPECT_EQ(d.bytes[0][0], 4u);
  EXPECT_EQ(d.bytes[1][1], 8u);
  EXPECT_EQ(d.bytes[1][2], 4u);
  EXPECT_EQ(d.bytes[3][0], 4u);
  uint32_t end = 0;
  for (auto r : d.ranges) {
    EXPECT_EQ(r.begin, end);
    end = r.end;
  }
  EXPECT_EQ(end, code.install_size());
}

TEST(BackendDiagnosticsTest, KeepsSeparateUnitsAndMarksAbandonedCompilation) {
  TranslationDiagnostics d;
  MachineCode a, b;
  {
    EmissionCostTracker first(&d, &a, 0x1000);
    a.Add(uint32_t{});
    first.Finish();
  }
  {
    EmissionCostTracker second(&d, &b, 0x2000);
    b.Add(uint64_t{});
  }
  ASSERT_EQ(d.units.size(), 2u);
  EXPECT_TRUE(d.units[0].complete);
  EXPECT_FALSE(d.units[1].complete);
  EXPECT_EQ(d.units[0].end, 4u);
  EXPECT_EQ(d.units[1].end, 8u);
  ASSERT_EQ(d.ranges.size(), 2u);
  EXPECT_EQ(d.ranges[0].unit, 0u);
  EXPECT_EQ(d.ranges[1].unit, 1u);
  EXPECT_EQ(d.bytes[0][0], 12u);
}

TEST(BackendDiagnosticsTest, SeparatesControlRejectionFromPressure) {
  using namespace arm64;
  std::vector<IntegerIRInsn> control = {
      {.pc = 0x1000, .op = IntegerIROp::kConstant},
      {.pc = 0x1004, .op = IntegerIROp::kLite, .original_code = 0x17ffffff},
      {.pc = 0x1008, .op = IntegerIROp::kConstant}};
  auto plan = BuildExtendedValuePlan(control);
  EXPECT_FALSE(plan.allocated);
  EXPECT_TRUE(plan.values.empty());  // Preserve old retry/pressure behavior.
  EXPECT_EQ(plan.rejection, OptimizationRejection::kControlShape);
  std::vector<IntegerIRInsn> pressure;
  for (unsigned i = 0; i < 16; ++i)
    pressure.push_back(*DecodeIntegerIR(0x91000400 | (20u << 5) | i, 0x1000 + i * 4));
  for (unsigned i = 0; i < 16; ++i)
    pressure.push_back(*DecodeIntegerIR(0x8b000000 | (i << 16) | (18u << 5) | 18, 0x1040 + i * 4));
  plan = BuildExtendedValuePlan(pressure);
  EXPECT_FALSE(plan.allocated);
  EXPECT_EQ(plan.rejection, OptimizationRejection::kRegisterPressure);
}

TEST(BackendDiagnosticsTest, CapturedHotspotsKeepIdenticalCodeAndCompleteAccounting) {
  InitHostEntries();
  for (const auto& fixture : kCorpus) {
    SCOPED_TRACE(fixture.name);
    auto pc = ToGuestAddr(fixture.words.data());
    LiteTranslateParams p;
    p.end_pc = pc + fixture.words.size() * 4;
    p.allow_dispatch = false;
    p.enable_integer_ir = true;
    p.enable_forward_links = true;
    MachineCode plain, diagnosed;
    auto a = TryLiteTranslateRegion(pc, &plain, p);
    TranslationDiagnostics d;
    p.diagnostics = &d;
    auto b = TryLiteTranslateRegion(pc, &diagnosed, p);
    ASSERT_EQ(a, b);
    ASSERT_EQ(d.units.size(), 1u);
    EXPECT_TRUE(d.units[0].complete);
    ASSERT_TRUE(std::get<0>(a));
    ASSERT_EQ(plain.install_size(), diagnosed.install_size());
    EXPECT_EQ(memcmp(plain.AddrAs<uint8_t>(0), diagnosed.AddrAs<uint8_t>(0), plain.install_size()),
              0);
    uint64_t sum = 0;
    for (auto area : d.bytes)
      for (auto bytes : area) sum += bytes;
    EXPECT_EQ(sum, diagnosed.install_size());
    uint32_t end = 0;
    for (auto r : d.ranges) {
      EXPECT_EQ(r.begin, end);
      EXPECT_GT(r.end, r.begin);
      end = r.end;
    }
    EXPECT_EQ(end, diagnosed.install_size());
    if (!getenv("BERBERIS_BACKEND_DIAGNOSTICS")) continue;
    printf(
        "BACKEND_COST "
        "{\"name\":\"%s\",\"guest_instructions\":%zu,\"translated_instructions\":%llu,\"bytes\":%u,"
        "\"areas\":{",
        fixture.name,
        fixture.words.size(),
        (unsigned long long)((std::get<1>(a) - pc) / 4),
        diagnosed.install_size());
    for (size_t area = 0; area < d.bytes.size(); ++area) {
      printf("%s\"%s\":{", area ? "," : "", kCodeAreaNames[area]);
      for (size_t kind = 0; kind < d.bytes[area].size(); ++kind)
        printf("%s\"%s\":%llu",
               kind ? "," : "",
               kCodeCostNames[kind],
               (unsigned long long)d.bytes[area][kind]);
      printf("}");
    }
    printf("},\"attempts\":[");
    for (size_t i = 0; i < d.attempts.size(); ++i) {
      auto t = d.attempts[i];
      printf("%s{\"offset\":%llu,\"instructions\":%u,\"extended\":%s,\"result\":\"%s\"}",
             i ? "," : "",
             (unsigned long long)(t.guest_pc - pc),
             t.instructions,
             t.extended ? "true" : "false",
             kOptimizationRejectionNames[static_cast<size_t>(t.result)]);
    }
    printf("]}\n");
  }
}
}  // namespace
}  // namespace berberis
