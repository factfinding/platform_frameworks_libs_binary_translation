// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <unistd.h>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <vector>

#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
class SystemBoundaryTest : public testing::Test {
 protected:
  void SetUp() override {
    InitHostEntries();
    thread_ = GuestThread::CreateForTest(CreateThreadState());
    ASSERT_NE(thread_, nullptr);
    state_ = thread_->state();
    state_->thread = thread_;
    SetResidence(*state_, kOutsideGeneratedCode);
  }
  void TearDown() override { GuestThread::Destroy(thread_); }
  void Run(const uint32_t* words, unsigned count, bool dispatch = false, bool mapping = true) {
    MachineCode code;
    LiteTranslateParams params;
    const auto pc = ToGuestAddr(words);
    params.end_pc = pc + count * 4;
    params.allow_dispatch = dispatch;
    params.enable_reg_mapping = mapping;
    auto [ok, end] = TryLiteTranslateRegion(pc, &code, params);
    ASSERT_TRUE(ok);
    ASSERT_GT(end, pc);
    ScopedExecRegion exec(&code);
    state_->cpu.insn_addr = pc;
    berberis_RunGeneratedCode(state_, AsHostCode(exec.GetHostCodeAddr()));
    EXPECT_EQ(GetResidence(*state_), kOutsideGeneratedCode);
  }
  GuestThread* thread_ = nullptr;
  ThreadState* state_ = nullptr;
};

TEST_F(SystemBoundaryTest, BarriersPreserveArchitecturalState) {
  for (bool mapping : {false, true})
    for (unsigned option = 0; option < 16; ++option) {
      uint32_t words[] = {0xd50330dfu | (option << 8), 0xd50b7b2au, 0xd50b7e29u};
      memset(&state_->cpu, 0x5a, sizeof(state_->cpu));
      const auto initial = state_->cpu;
      Run(words, std::size(words), false, mapping);
      EXPECT_EQ(memcmp(state_->cpu.x, initial.x, sizeof(initial.x)), 0);
      EXPECT_EQ(memcmp(state_->cpu.v, initial.v, sizeof(initial.v)), 0);
      EXPECT_EQ(state_->cpu.flags, initial.flags);
      EXPECT_EQ(state_->cpu.cached_fpcr, initial.cached_fpcr);
      EXPECT_EQ(state_->cpu.emulated_fpsr, initial.emulated_fpsr);
      EXPECT_EQ(state_->cpu.insn_addr, ToGuestAddr(words) + sizeof(words));
    }
}

TEST_F(SystemBoundaryTest, FpControlWritesAffectRoundingAndPreserveHostFcsr) {
  for (bool mapping : {false, true})
    for (unsigned rounding = 0; rounding < 4; ++rounding) {
      // MSR FPCR,x0; MSR FPSR,x1; FRINTX s0,s1; MRS x2,FPSR;
      // MRS x3,FPCR; MSR FPSR,xzr; MRS x4,FPSR.
      uint32_t words[] = {
          0xd51b4400, 0xd51b4421, 0x1e274020, 0xd53b4422, 0xd53b4403, 0xd51b443f, 0xd53b4424};
      state_->cpu = {};
      state_->cpu.x[0] = uint64_t{rounding} << 22;
      state_->cpu.x[1] = 0x08000080;
      state_->cpu.v[1] = 0x3fc00000;  // 1.5, inexact in all four rounding modes
      state_->cpu.flags = 0xb;
      // Compile before modifying host FP state: test framework/library code
      // need not preserve FCSR exception flags.
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = ToGuestAddr(words) + sizeof(words);
      params.allow_dispatch = false;
      params.enable_reg_mapping = mapping;
      ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words), &code, params)));
      ScopedExecRegion exec(&code);
      state_->cpu.insn_addr = ToGuestAddr(words);
      uint32_t saved, after, sentinel = 0x00100200;
      // Early clobber: the output must not share the input's register, or the
      // swap writes back the value it just read (leaving the sentinel behind).
      asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1" : "=&r"(saved) : "r"(sentinel));
      berberis_RunGeneratedCode(state_, AsHostCode(exec.GetHostCodeAddr()));
      asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1" : "=&r"(after) : "r"(saved));
      // Host rounding mode and trap enables are restored exactly. Sticky flags
      // are shared with guest arithmetic (as ARM shares FPSR with native code
      // on one thread): existing host flags survive, guest ops may add flags.
      EXPECT_EQ(after & 0x31fu, sentinel & 0x31fu);
      EXPECT_EQ(after & sentinel, sentinel);
      EXPECT_EQ(state_->cpu.v[0], rounding < 2 ? 0x40000000u : 0x3f800000u);
      EXPECT_EQ(state_->cpu.x[2], 0x08000090u);
      EXPECT_EQ(state_->cpu.x[3], uint64_t{rounding} << 22);
      EXPECT_EQ(state_->cpu.x[4], 0u);
      EXPECT_EQ(state_->cpu.flags, 0xbu);
    }
}

TEST_F(SystemBoundaryTest, FpControlAllRegistersAndZeroRegister) {
  for (uint32_t op : {0xd51b4400u, 0xd51b4420u})
    for (unsigned rt = 0; rt < 32; ++rt) {
      uint32_t word = op | rt;
      state_->cpu = {};
      for (unsigned r = 0; r < 31; ++r) state_->cpu.x[r] = 0xfedcba9876543210ULL + r;
      const auto before = state_->cpu;
      Run(&word, 1);
      const auto actual = (op & 32) ? state_->cpu.emulated_fpsr : state_->cpu.cached_fpcr;
      // FPCR RES0 bits 31 and 30 hold an ignored FZ/DN (EffectiveFpcr), so a
      // guest write never stores them, as RES0 bits read as zero on hardware.
      const uint32_t written = rt == 31 ? 0 : uint32_t(before.x[rt]);
      EXPECT_EQ(actual, (op & 32) ? written : written & ~(kFpcrIgnoredFz | kFpcrIgnoredDn));
      EXPECT_EQ(memcmp(state_->cpu.x, before.x, sizeof(before.x)), 0);
    }
}

uint64_t CounterNow() {
  const uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now().time_since_epoch())
                          .count();
  return (static_cast<__uint128_t>(ns) * 19200000) / 1000000000;
}
TEST_F(SystemBoundaryTest, CountersMatchGuestFrequencyAndEndRegion) {
  for (uint32_t op : {0xd53be020u, 0xd53be040u})
    for (unsigned rt = 0; rt < 32; ++rt) {
      uint32_t words[] = {op | rt, 0xd28007e0};  // Followed by MOV x0,#63.
      state_->cpu = {};
      for (unsigned r = 0; r < 31; ++r) state_->cpu.x[r] = 0x1234567890ULL + r;
      const auto before = state_->cpu;
      const auto lower = CounterNow();
      Run(words, 2);
      const auto upper = CounterNow();
      for (unsigned r = 0; r < 31; ++r) {
        if (r == rt) {
          EXPECT_GE(state_->cpu.x[r], lower);
          EXPECT_LE(state_->cpu.x[r], upper);
        } else
          EXPECT_EQ(state_->cpu.x[r], before.x[r]);
      }
      EXPECT_EQ(state_->cpu.insn_addr, ToGuestAddr(words) + 4);
    }
  uint32_t frequency = 0xd53be003;
  Run(&frequency, 1);
  EXPECT_EQ(state_->cpu.x[3], 19200000u);
}

TEST_F(SystemBoundaryTest, SyscallUsesCompatibilityLayerAndPreservesState) {
  for (bool dispatch : {false, true})
    for (unsigned immediate : {0u, 1u, 65535u})
      for (unsigned nr : {172u, 64u, 0xffffu}) {
        uint32_t words[] = {0xd4000001u | (immediate << 5), 0xd503201f};
        const auto next = ToGuestAddr(words) + 4;
        auto* cache = TranslationCache::GetInstance();
        cache->InvalidateGuestRange(next, next + 4);
        auto* entry = cache->AddAndLockForTranslation(next, 0);
        ASSERT_NE(entry, nullptr);
        cache->SetTranslatedAndUnlock(
            next, entry, 4, GuestCodeEntry::Kind::kLiteTranslated, {kEntryStop, 0});
        state_->cpu = {};
        state_->cpu.x[8] = nr;
        state_->cpu.x[0] = -1;  // write(-1,nullptr,0) -> -EBADF
        state_->cpu.flags = 0xb;
        state_->cpu.cached_fpcr = 0x01c00000;
        state_->cpu.emulated_fpsr = 0x08000090;
        state_->cpu.v[9] = ~__uint128_t{0};
        auto initial = state_->cpu;
        errno = EDOM;
        Run(words, 2, dispatch);
        EXPECT_EQ(errno, EDOM);
        EXPECT_EQ(state_->cpu.x[0],
                  nr == 172 ? uint64_t(getpid()) : uint64_t(nr == 64 ? -EBADF : -ENOSYS));
        for (unsigned r = 1; r < 31; ++r) EXPECT_EQ(state_->cpu.x[r], initial.x[r]);
        EXPECT_EQ(memcmp(state_->cpu.v, initial.v, sizeof(initial.v)), 0);
        EXPECT_EQ(state_->cpu.flags, initial.flags);
        EXPECT_EQ(state_->cpu.cached_fpcr, initial.cached_fpcr);
        EXPECT_EQ(state_->cpu.emulated_fpsr, initial.emulated_fpsr);
        EXPECT_EQ(state_->cpu.insn_addr, next);
        cache->InvalidateGuestRange(next, next + 4);
      }
}

TEST_F(SystemBoundaryTest, CacheMaintenanceInvalidatesCurrentRegionAndRetainsOtherLines) {
  alignas(64) uint32_t words[32] = {};
  words[0] = 0xd50b7529;  // IC IVAU,x9
  words[16] = 0xd503201f;
  auto* cache = TranslationCache::GetInstance();
  const auto pc = ToGuestAddr(words), other = pc + 64;
  for (unsigned offset = 0; offset < 64; offset += 4) {
    for (auto address : {pc, other}) {
      cache->InvalidateGuestRange(address, address + 4);
      auto* entry = cache->AddAndLockForTranslation(address, 0);
      ASSERT_NE(entry, nullptr);
      cache->SetTranslatedAndUnlock(
          address, entry, 4, GuestCodeEntry::Kind::kLiteTranslated, {kEntryStop, 0});
    }
    state_->cpu.x[9] = pc + offset;
    Run(words, 1);
    EXPECT_EQ(cache->GetHostCodePtr(pc)->load(), kEntryNotTranslated);
    EXPECT_EQ(cache->GetHostCodePtr(other)->load(), kEntryStop);
    EXPECT_EQ(state_->cpu.insn_addr, pc + 4);
  }
  words[0] = 0xd50b753f;  // IC IVAU,xzr is ignored by the existing guest ABI.
  Run(words, 1);
  EXPECT_EQ(cache->GetHostCodePtr(other)->load(), kEntryStop);
  cache->InvalidateGuestRange(pc, pc + sizeof(words));
}

TEST_F(SystemBoundaryTest, RuntimeReturnPollsSignalsBeforeEnteringAnotherRegion) {
  uint32_t words[] = {0xd53be049, 0x9100054a};  // CNTVCT x9; ADD x10,x10,#1.
  const auto pc = ToGuestAddr(words), next = pc + 4;
  MachineCode code;
  LiteTranslateParams params;
  params.end_pc = next + 4;
  params.allow_dispatch = false;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(next, &code, params)));
  ScopedExecRegion exec(&code);
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(next, next + 4);
  auto* entry = cache->AddAndLockForTranslation(next, 0);
  ASSERT_NE(entry, nullptr);
  cache->SetTranslatedAndUnlock(next,
                                entry,
                                4,
                                GuestCodeEntry::Kind::kLiteTranslated,
                                {exec.GetHostCodeAddr(), code.install_size()});
  for (bool pending : {false, true}) {
    state_->cpu.x[10] = 10;
    state_->pending_signals_status.store(pending ? kPendingSignalsPresent : kPendingSignalsEnabled);
    Run(words, 2, true);
    EXPECT_EQ(state_->cpu.x[10], pending ? 10u : 11u);
    EXPECT_EQ(state_->cpu.insn_addr, pending ? next : next + 4);
  }
  state_->pending_signals_status.store(kPendingSignalsDisabled);
  cache->InvalidateGuestRange(next, next + 4);
}
}  // namespace
}  // namespace berberis
