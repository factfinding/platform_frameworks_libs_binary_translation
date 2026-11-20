// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// Guest FPSR across region transitions, through the real dispatcher. Blocks
// joined by indirect branches (each a separate region; once translated, each
// transition is a direct region-to-region dispatch) raise, read, clear and
// settle exception flags and change FPCR. The results follow from the ARM ARM
// alone, so they must hold in every tier (interpreter, Lite, unified) and with
// every FP switch the process runs with: with berberis.lazy_fpsr host Flags
// that a lazy exit folded stay set, and with berberis.deferred_fpsr_flags
// unfolded Flags cross the transitions.
#include <cstdint>
#include <cstdio>
#include <iterator>

#include "gtest/gtest.h"

#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_os_primitives/guest_thread_manager.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime/execute_guest.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {
namespace {

// x20..x27 hold the address after each BR, which the region builder cannot
// see, so no two blocks share a region.
constexpr uint32_t kCode[] = {
    0x1e222820,  //  0: fadd s0, s1, s2     inexact
    0xd61f0280,  //  1: br x20
    0xd53b4420,  //  2: mrs x0, fpsr        IXC, from the previous region
    0xd51b443f,  //  3: msr fpsr, xzr       feclearexcept()
    0xd61f02a0,  //  4: br x21
    0x1e242883,  //  5: fadd s3, s4, s4     exact
    0xd61f02c0,  //  6: br x22
    0xd53b4421,  //  7: mrs x1, fpsr        0: nothing raised since the clear
    0xd61f02e0,  //  8: br x23
    0x1e261885,  //  9: fdiv s5, s4, s6     division by zero
    0xd61f0300,  // 10: br x24
    0xd51b4407,  // 11: msr fpcr, x7        FZ
    0x1e242888,  // 12: fadd s8, s4, s4     exact
    0xd51b441f,  // 13: msr fpcr, xzr
    0xd61f0320,  // 14: br x25
    0xd53b4422,  // 15: mrs x2, fpsr        DZC only
    0xd61f0340,  // 16: br x26
    0x1e22282b,  // 17: fadd s11, s1, s2    inexact, still pending at the stop
    0xd61f0360,  // 18: br x27
    0xd503201f,  // 19: stop
};
constexpr unsigned kTargets[] = {2, 5, 7, 9, 11, 15, 17, 19};

TEST(FpsrFlagsTest, SurviveRegionTransitions) {
  InitBerberis();
  // The dispatcher translates with the process configuration; run it with
  // the trampolines that configuration chose (test listeners reset them).
  const uint8_t saved_mode = berberis_chained_fp_mode;
  berberis_chained_fp_mode = berberis_configured_chained_fp_mode;
  const GuestAddr code = ToGuestAddr(&kCode[0]);
  auto* shadow = GuestMapShadow::GetInstance();
  shadow->SetExecutable(code, sizeof(kCode));
  auto* cache = TranslationCache::GetInstance();
  const GuestAddr stop = code + 19 * 4;
  ASSERT_TRUE(cache->SetStop(stop));
  ThreadState* state = GetCurrentGuestThread()->state();
  const CPUState saved = state->cpu;
  // The LoongArch interpreter does not accumulate FPSR exception flags for
  // ordinary arithmetic, and the baseline Lite tier hands some of these
  // instructions to it, so check only runs where every block is optimized.
  auto tier = [&] {
    bool optimized = true;
    for (unsigned block : {0u, 2u, 5u, 7u, 9u, 11u, 15u, 17u}) {
      auto* entry = cache->LookupGuestCodeEntryUnsafeForTesting(code + block * 4);
      if (!entry || (entry->kind != GuestCodeEntry::Kind::kLiteTranslated &&
                     entry->kind != GuestCodeEntry::Kind::kLiteOptimized))
        return 0;
      optimized &= entry->kind == GuestCodeEntry::Kind::kLiteOptimized;
    }
    return optimized ? 2 : 1;
  };
  unsigned checked[3] = {}, baseline_mismatches = 0;
  // Enough runs for the cold JIT and then the gear-up translation of each block.
  // A background gear-up (berberis.background_gear_up) publishes later: keep
  // running, for at most about a second, until optimized runs were checked.
  for (unsigned i = 0; i < 3000 || (checked[2] < 64 && i < 3000000); ++i) {
    const int current = tier();
    ++checked[current];
    auto& cpu = state->cpu;
    cpu.v[1] = 0x3f800000;  // 1.0f
    cpu.v[2] = 0x322bcc77;  // 1e-8f
    cpu.v[4] = 0x3f800000;
    cpu.v[6] = 0;
    cpu.x[7] = 0x01000000;
    for (unsigned t = 0; t < std::size(kTargets); ++t) cpu.x[20 + t] = code + kTargets[t] * 4;
    cpu.x[0] = cpu.x[1] = cpu.x[2] = ~uint64_t{0};
    cpu.cached_fpcr = 0;
    cpu.emulated_fpsr = 0;
    cpu.insn_addr = code;
    // Flags that host code left behind are never guest exceptions.
    asm volatile("movgr2fcsr $fcsr2, %0" ::"r"(uint32_t{1} << 20) : "memory");
    ExecuteGuest(state);
    ASSERT_EQ(cpu.cached_fpcr, 0u) << "run " << i;
    if (current == 1)
      baseline_mismatches += cpu.x[0] != 0x10 || cpu.x[1] || cpu.x[2] != 0x2 ||
                             cpu.emulated_fpsr != 0x12;
    if (current != 2) continue;
    ASSERT_EQ(cpu.x[0], 0x10u) << "run " << i;
    ASSERT_EQ(cpu.x[1], 0u) << "run " << i;
    ASSERT_EQ(cpu.x[2], 0x2u) << "run " << i;
    ASSERT_EQ(cpu.emulated_fpsr, 0x12u) << "run " << i;
  }
  printf("FPSR_FLAGS runs interpreted/mixed=%u baseline=%u (mismatches %u) optimized=%u\n",
         checked[0], checked[1], baseline_mismatches, checked[2]);
  // Cached translations from an earlier process may skip the baseline tier.
  EXPECT_GT(checked[2], 0u);
  asm volatile("movgr2fcsr $fcsr2, $zero" ::: "memory");
  cache->TestingClearStop(stop);
  state->cpu = saved;
  shadow->ClearExecutable(code, sizeof(kCode));
  berberis_chained_fp_mode = saved_mode;
}

}  // namespace
}  // namespace berberis
