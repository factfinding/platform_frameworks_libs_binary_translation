// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// berberis.call_inlining: small leaf callees of direct BLs run inside the
// caller's unified region, and the translation cache invalidates the caller
// together with the inlined code.
#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <iterator>
#include <utility>
#include <vector>

#include "gtest/gtest.h"

#include "berberis/assembler/machine_code.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_codegen_options.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/translation_metrics.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/execute_guest.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"

namespace berberis {
namespace {

// A translation that embeds guest code outside its own range is invalidated
// with that code; a later translation of the same pc starts without the
// earlier dependencies.
TEST(CallInliningTest, CodeDependenciesInvalidateDependents) {
  TranslationCache tc;
  constexpr GuestAddr kCaller = 0x1000, kOther = 0x2000, kCallee = 0x8000, kCallee2 = 0x9000;
  auto translate = [&](GuestAddr pc, std::initializer_list<TranslationCache::CodeRange> deps) {
    GuestCodeEntry* entry = tc.AddAndLockForTranslation(pc, 0);
    ASSERT_TRUE(entry);
    tc.SetTranslatedAndUnlock(
        pc, entry, 16, GuestCodeEntry::Kind::kLiteOptimized, {kEntryNoExec, 4}, deps);
  };
  auto translated = [&](GuestAddr pc) { return tc.GetHostCodePtr(pc)->load() == kEntryNoExec; };
  translate(kCaller, {{kCallee, kCallee + 32}});
  translate(kOther, {});
  EXPECT_FALSE(tc.InvalidateGuestRange(kCallee + 32, kCallee + 64));
  EXPECT_FALSE(tc.InvalidateGuestRange(kCallee - 32, kCallee));
  EXPECT_TRUE(translated(kCaller));
  EXPECT_TRUE(tc.InvalidateGuestRange(kCallee + 8, kCallee + 12));
  EXPECT_FALSE(translated(kCaller));
  EXPECT_TRUE(translated(kOther));

  // Invalidated through its own range: its dependencies go with it.
  translate(kCaller, {{kCallee, kCallee + 32}});
  EXPECT_TRUE(tc.InvalidateGuestRange(kCaller, kCaller + 4));
  translate(kCaller, {{kCallee2, kCallee2 + 16}});
  EXPECT_FALSE(tc.InvalidateGuestRange(kCallee, kCallee + 32));
  EXPECT_TRUE(translated(kCaller));
  EXPECT_TRUE(tc.InvalidateGuestRange(kCallee2 + 12, kCallee2 + 16));
  EXPECT_FALSE(translated(kCaller));
  EXPECT_TRUE(translated(kOther));
}

// One callee with an early return, inlined at both of its call sites: each
// copy returns after its own BL, with x30 as the second call left it.
TEST(CallInliningTest, InlinesLeafCalleeAtEachCallSite) {
  static const uint32_t kCode[] = {
      0xd2800002,  //  0: mov x2, #0
      0x94000007,  //  1: bl 8
      0x8b000042,  //  2: add x2, x2, x0
      0x94000005,  //  3: bl 8
      0x8b000042,  //  4: add x2, x2, x0
      0xd503201f,  //  5: (window end)
      0xd503201f,
      0xd503201f,
      0xb4000061,  //  8: cbz x1, 11
      0x8b010000,  //  9: add x0, x0, x1
      0xd65f03c0,  // 10: ret
      0xd28000e0,  // 11: mov x0, #7
      0xd65f03c0,  // 12: ret
  };
  const GuestAddr code = ToGuestAddr(&kCode[0]);
  InitHostEntries();
  for (bool inline_calls : {false, true}) {
    SCOPED_TRACE(inline_calls);
    std::vector<std::pair<GuestAddr, GuestAddr>> inlined;
    LiteTranslateParams p;
    p.allow_dispatch = false;
    p.enable_integer_ir = true;
    p.enable_unified_native = true;
    p.enable_forward_links = true;
    p.enable_call_inlining = inline_calls;
    p.inlined_code = &inlined;
    p.code_readable = [](GuestAddr, size_t) { return true; };
    p.end_pc = code + 5 * 4;
    TranslationMetrics m;
    p.metrics = &m;
    MachineCode machine_code;
    auto [ok, end] = TryLiteTranslateRegion(code, &machine_code, p);
    ASSERT_TRUE(ok);
    ASSERT_EQ(m.unified_native_regions, 1u);
    if (!inline_calls) {
      // Without inlining the region ends at the first BL out of the window.
      EXPECT_EQ(end, code + 2 * 4);
      EXPECT_TRUE(inlined.empty());
      continue;
    }
    ASSERT_EQ(end, p.end_pc);
    ASSERT_EQ(inlined.size(), 2u);
    for (const auto& range : inlined) {
      EXPECT_EQ(range.first, code + 8 * 4);
      EXPECT_EQ(range.second, code + 13 * 4);
    }
    ScopedExecRegion region(&machine_code);
    for (uint64_t x1 : {0, 5}) {
      ThreadState state{};
      state.cpu.x[0] = 100;
      state.cpu.x[1] = x1;
      state.cpu.x[30] = 0xdead;
      state.cpu.insn_addr = code;
      SetResidence(state, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&state, AsHostCode(region.GetHostCodeAddr()));
      EXPECT_EQ(state.cpu.x[0], x1 ? 110u : 7u) << x1;
      EXPECT_EQ(state.cpu.x[2], x1 ? 215u : 14u) << x1;
      EXPECT_EQ(state.cpu.x[30], code + 4 * 4) << x1;
      EXPECT_EQ(state.cpu.insn_addr, code + 5 * 4) << x1;
    }
  }
}

// Through the dispatcher: a loop calls a leaf callee; once the callee is
// rewritten and its range invalidated, the caller must run the new code.
// With berberis.call_inlining the caller's region holds a copy of the callee.
uint32_t g_code[128];

TEST(CallInliningTest, CallerFollowsRewrittenCallee) {
  constexpr uint32_t kLoop[] = {
      0xd2800002,  // 0: mov x2, #0
      0xd2800803,  // 1: mov x3, #64
      0x9400003e,  // 2: bl 64
      0x8b000042,  // 3: add x2, x2, x0
      0xf1000463,  // 4: subs x3, x3, #1
      0x54ffffa1,  // 5: b.ne 2
      0xd61f0280,  // 6: br x20
      0xd503201f,  // 7: stop
  };
  std::copy(std::begin(kLoop), std::end(kLoop), g_code);
  g_code[64] = 0x91000400;  // add x0, x0, #1
  g_code[65] = 0xd65f03c0;  // ret
  InitBerberis();
  const GuestAddr code = ToGuestAddr(&g_code[0]);
  auto* shadow = GuestMapShadow::GetInstance();
  shadow->SetExecutable(code, sizeof(g_code));
  auto* cache = TranslationCache::GetInstance();
  const GuestAddr stop = code + 7 * 4;
  ASSERT_TRUE(cache->SetStop(stop));
  ThreadState* state = GetCurrentGuestThread()->state();
  const CPUState saved = state->cpu;
  auto run = [&](uint64_t step) {
    for (unsigned i = 0; i < 2000; ++i) {
      state->cpu.x[0] = 0;
      state->cpu.x[20] = stop;
      state->cpu.insn_addr = code;
      ExecuteGuest(state);
      ASSERT_EQ(state->cpu.x[0], 64 * step) << "run " << i;
      ASSERT_EQ(state->cpu.x[2], 2080 * step) << "run " << i;
    }
  };
  run(1);
  auto* entry = cache->LookupGuestCodeEntryUnsafeForTesting(code);
  ASSERT_TRUE(entry);
  EXPECT_EQ(entry->kind, GuestCodeEntry::Kind::kLiteOptimized);
  g_code[64] = 0x91000800;  // add x0, x0, #2
  cache->InvalidateGuestRange(code + 64 * 4, code + 65 * 4);
  run(2);
  cache->TestingClearStop(stop);
  state->cpu = saved;
  shadow->ClearExecutable(code, sizeof(g_code));
}

TEST(CallInliningTest, DisabledByDefaultAndKeyed) {
  LiteTranslateParams p;
  EXPECT_FALSE(p.enable_call_inlining);
  EXPECT_EQ(p.inlined_code, nullptr);
  bool keyed = false;
  for (auto member : kLiteCodegenOptions)
    keyed |= member == &LiteTranslateParams::enable_call_inlining;
  EXPECT_TRUE(keyed);
}

}  // namespace
}  // namespace berberis
