// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <thread>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

class RegionBundleTest : public ::testing::TestWithParam<unsigned> {
 protected:
  void SetUp() override { InitHostEntries(); }
  LiteTranslateParams Params(GuestAddr pc, size_t size, bool dispatch = false) {
    LiteTranslateParams p;
    p.end_pc = pc + size;
    p.enable_region_bundles = true;
    p.enable_reg_mapping = GetParam() & 1;
    p.enable_integer_ir = GetParam() & 2;
    p.enable_forward_links = true;
    p.enable_guest_memory = true;
    p.allow_dispatch = dispatch;
    return p;
  }
  void Run(const ScopedExecRegion& exec, uint32_t offset, GuestAddr pc, ThreadState& state) {
    state.cpu.insn_addr = pc;
    SetResidence(state, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr() + offset));
  }
  size_t Publish(GuestAddr pc, const MachineCode& code, const ScopedExecRegion& exec) {
    auto* cache = TranslationCache::GetInstance();
    auto* entry = cache->AddAndLockForTranslation(pc, 0);
    if (!entry || code.entry_points().empty()) return 0;
    std::vector<TranslationCache::AdditionalRegion> extra;
    for (size_t i = 1; i < code.entry_points().size(); ++i) {
      const auto& e = code.entry_points()[i];
      extra.push_back({pc + e.guest_offset,
                       e.guest_size,
                       {exec.GetHostCodeAddr() + e.host_offset, e.host_size}});
    }
    const auto& root = code.entry_points().front();
    return cache->SetTranslatedRegionsAndUnlock(pc,
                                                entry,
                                                root.guest_size,
                                                GuestCodeEntry::Kind::kLiteTranslated,
                                                {exec.GetHostCodeAddr(), root.host_size},
                                                extra);
  }
};

TEST_P(RegionBundleTest, CompactIndirectLookupRetainsTaggedAndDistantTargets) {
  const std::array<uint32_t, 2> words{0xd61f00a0, 0xd503201f};
  const GuestAddr pc = ToGuestAddr(words.data());
  auto* cache = TranslationCache::GetInstance();
  size_t old_bytes = 0;
  for (bool compact : {false, true}) {
    auto params = Params(pc, 4, true);
    params.enable_compact_dispatch = compact;
    MachineCode code;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
    if (compact)
      EXPECT_LT(code.install_size(), old_bytes);
    else
      old_bytes = code.install_size();
    ScopedExecRegion exec(&code);
    for (GuestAddr target : {pc + 4, (pc + 4) ^ (GuestAddr{1} << 24)}) {
      ASSERT_TRUE(cache->SetStop(target));
      for (uint64_t tag : {UINT64_C(0), UINT64_C(0xabcd000000000000)}) {
        ThreadState state{};
        state.cpu.x[0] = 123;
        state.cpu.x[5] = target | tag;
        Run(exec, 0, pc, state);
        EXPECT_EQ(state.cpu.x[0], 123u);
        EXPECT_EQ(state.cpu.insn_addr, target | tag);
      }
      cache->TestingClearStop(target);
    }
  }
}

TEST_P(RegionBundleTest, BranchSkipsDataAndPublishesIndependentEntry) {
  // b +8; undefined data; add x0,x0,#7; ret.
  const std::array<uint32_t, 4> words{0x14000002, 0, 0x91001c00, 0xd65f03c0};
  GuestAddr pc = ToGuestAddr(words.data()), end = pc + sizeof(words);
  MachineCode code;
  auto [ok, stop] = TryLiteTranslateRegionBundle(pc, &code, Params(pc, sizeof(words), true));
  ASSERT_TRUE(ok);
  EXPECT_EQ(stop, end);
  ASSERT_EQ(code.entry_points().size(), 2u);
  EXPECT_EQ(code.entry_points()[0].guest_size, 4u);
  EXPECT_EQ(code.entry_points()[1].guest_offset, 8u);
  ScopedExecRegion exec(&code);
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(pc, end);
  ASSERT_TRUE(cache->SetStop(end));
  EXPECT_EQ(Publish(pc, code, exec), 2u);
  ThreadState state{};
  state.cpu.x[0] = 10;
  state.cpu.x[30] = end;
  Run(exec, 0, pc, state);
  EXPECT_EQ(state.cpu.x[0], 17u);
  EXPECT_EQ(state.cpu.insn_addr, end);
  // Enter the secondary prologue directly with different register contents.
  state.cpu.x[0] = 100;
  Run(exec, code.entry_points()[1].host_offset, pc + 8, state);
  EXPECT_EQ(state.cpu.x[0], 107u);
  state.pending_signals_status.store(kPendingSignalsPresent);
  state.cpu.x[0] = 200;
  Run(exec, 0, pc, state);
  EXPECT_EQ(state.cpu.x[0], 200u);
  EXPECT_EQ(state.cpu.insn_addr, pc + 8);
  cache->InvalidateGuestRange(pc + 8, end);
  EXPECT_EQ(cache->GetHostCodePtr(pc + 8)->load(), kEntryNotTranslated);
  EXPECT_EQ(cache->GetHostCodePtr(pc)->load(), exec.GetHostCodeAddr());
  cache->InvalidateGuestRange(pc, end);
  cache->TestingClearStop(end);
}

TEST_P(RegionBundleTest, DirectAndIndirectCallsResumeWithCalleeRegisterUpdates) {
  for (bool indirect : {false, true}) {
    // Call separate callee; continuation increments x0 and returns through x20.
    // Callee overwrites x0 and returns through the link set by BL/BLR.
    std::array<uint32_t, 6> words{
        indirect ? 0xd63f0140u : 0x94000004u, 0x91001c00, 0xd65f0280, 0, 0xd2800500, 0xd65f03c0};
    GuestAddr pc = ToGuestAddr(words.data()), end = pc + sizeof(words);
    MachineCode code, callee;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegionBundle(pc, &code, Params(pc, 12, true))));
    ASSERT_EQ(code.entry_points().size(), 2u);
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc + 16, &callee, Params(pc + 16, 8, true))));
    ScopedExecRegion exec(&code), callee_exec(&callee);
    auto* cache = TranslationCache::GetInstance();
    cache->InvalidateGuestRange(pc, end);
    ASSERT_TRUE(cache->SetStop(end));
    auto* entry = cache->AddAndLockForTranslation(pc + 16, 0);
    ASSERT_NE(entry, nullptr);
    cache->SetTranslatedAndUnlock(pc + 16,
                                  entry,
                                  8,
                                  GuestCodeEntry::Kind::kLiteTranslated,
                                  {callee_exec.GetHostCodeAddr(), callee.install_size()});
    EXPECT_EQ(Publish(pc, code, exec), 2u);
    ThreadState state{};
    state.cpu.x[0] = 999;
    state.cpu.x[10] = pc + 16;
    state.cpu.x[20] = end;
    Run(exec, 0, pc, state);
    EXPECT_EQ(state.cpu.x[0], 47u);
    EXPECT_EQ(state.cpu.x[30], pc + 4);
    EXPECT_EQ(state.cpu.insn_addr, end);
    cache->InvalidateGuestRange(pc, end);
    cache->TestingClearStop(end);
  }
}

TEST_P(RegionBundleTest, BackwardDiscoveredHoleDoesNotOverlapAnExistingEntry) {
  // 0 -> 4 -> 2 -> 3 (ret), with an unreachable data word at 1.
  const std::array<uint32_t, 5> words{0x14000004, 0, 0x91000400, 0xd65f03c0, 0x17fffffe};
  GuestAddr pc = ToGuestAddr(words.data());
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegionBundle(pc, &code, Params(pc, sizeof(words)))));
  ASSERT_EQ(code.entry_points().size(), 3u);
  EXPECT_EQ(code.entry_points()[1].guest_offset, 16u);
  EXPECT_EQ(code.entry_points()[2].guest_offset, 8u);
  EXPECT_EQ(code.entry_points()[2].guest_size, 8u);
}

TEST_P(RegionBundleTest, SecondaryRejectionKeepsTheRootAndSupportedPrefix) {
  const std::array<uint32_t, 4> words{0x94000020, 0x91000400, 0, 0xd65f03c0};
  GuestAddr pc = ToGuestAddr(words.data());
  MachineCode code;
  auto [ok, stop] = TryLiteTranslateRegionBundle(pc, &code, Params(pc, sizeof(words)));
  ASSERT_TRUE(ok);
  EXPECT_EQ(stop, pc + 8);
  ASSERT_EQ(code.entry_points().size(), 2u);
  EXPECT_EQ(code.entry_points()[1].guest_size, 4u);
  MachineCode bad;
  auto [bad_ok, bad_stop] = TryLiteTranslateRegionBundle(pc + 8, &bad, Params(pc + 8, 8));
  EXPECT_FALSE(bad_ok);
  EXPECT_EQ(bad_stop, pc + 8);
  EXPECT_EQ(bad.install_size(), 0u);
}

TEST_P(RegionBundleTest, EntryBudgetAndWindowBoundSpeculation) {
  std::array<uint32_t, 64> calls;
  calls.fill(0x94000400);  // Each call has an outside-window callee.
  GuestAddr pc = ToGuestAddr(calls.data());
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegionBundle(pc, &code, Params(pc, sizeof(calls)))));
  EXPECT_EQ(code.entry_points().size(), 16u);
  MachineCode short_code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegionBundle(pc, &short_code, Params(pc, 12))));
  EXPECT_EQ(short_code.entry_points().size(), 3u);
  MachineCode baseline;
  auto p = Params(pc, sizeof(calls));
  p.enable_region_bundles = false;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegionBundle(pc, &baseline, p)));
  EXPECT_TRUE(baseline.entry_points().empty());
}

INSTANTIATE_TEST_SUITE_P(RegisterAndIrModes, RegionBundleTest, ::testing::Range(0u, 4u));

TEST_P(RegionBundleTest, ConditionalSideTargetsAreIncludedAfterAnEarlyBranch) {
  for (uint32_t branch : {0x54000080u, 0xb4000080u, 0x36000080u}) {
    // Conditional branch to word 4, otherwise B to word 6. Data in between
    // must not be decoded. Cover B.cond, CBZ and TBZ target extraction.
    const std::array<uint32_t, 8> words{
        branch, 0x14000005, 0, 0, 0x91000400, 0xd65f03c0, 0x91000800, 0xd65f03c0};
    GuestAddr pc = ToGuestAddr(words.data());
    MachineCode code;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegionBundle(pc, &code, Params(pc, sizeof(words)))));
    ASSERT_EQ(code.entry_points().size(), 3u);
    EXPECT_EQ(code.entry_points()[1].guest_offset, 16u);
    EXPECT_EQ(code.entry_points()[2].guest_offset, 24u);
  }
}

TEST(RegionBundlePublication, InvalidationDiscardsAllEntriesAndPreservesOccupiedSlots) {
  InitHostEntries();
  TranslationCache cache;
  constexpr GuestAddr pc = 0x120000;
  auto* root = cache.AddAndLockForTranslation(pc, 0);
  ASSERT_NE(root, nullptr);
  std::array<TranslationCache::AdditionalRegion, 4> extra;
  for (unsigned i = 0; i < extra.size(); ++i) extra[i] = {pc + 4 + i * 4, 4, {kEntryInterpret, 4}};
  cache.NotifyGuestMappingChange();
  EXPECT_EQ(cache.SetTranslatedRegionsAndUnlock(
                pc, root, 4, GuestCodeEntry::Kind::kLiteTranslated, {kEntryInterpret, 4}, extra),
            0u);
  for (unsigned i = 0; i < 5; ++i)
    EXPECT_EQ(cache.GetHostCodePtr(pc + i * 4)->load(), kEntryNotTranslated);

  root = cache.AddAndLockForTranslation(pc, 0);
  ASSERT_NE(root, nullptr);
  ASSERT_TRUE(cache.SetStop(pc + 4));
  auto* producing = cache.AddAndLockForTranslation(pc + 8, 0);
  auto* wrapped = cache.AddAndLockForWrapping(pc + 12);
  ASSERT_NE(producing, nullptr);
  ASSERT_NE(wrapped, nullptr);
  cache.SetWrappedAndUnlock(pc + 12, wrapped, true, {kEntryExitGeneratedCode, 4});
  EXPECT_EQ(cache.SetTranslatedRegionsAndUnlock(
                pc, root, 4, GuestCodeEntry::Kind::kLiteTranslated, {kEntryInterpret, 4}, extra),
            2u);
  EXPECT_EQ(cache.GetHostCodePtr(pc + 4)->load(), kEntryStop);
  EXPECT_EQ(cache.GetHostCodePtr(pc + 8)->load(), kEntryTranslating);
  EXPECT_EQ(cache.GetHostCodePtr(pc + 12)->load(), kEntryExitGeneratedCode);
  EXPECT_EQ(cache.GetHostCodePtr(pc + 16)->load(), kEntryInterpret);
  cache.SetTranslatedAndUnlock(
      pc + 8, producing, 4, GuestCodeEntry::Kind::kLiteTranslated, {kEntryExitGeneratedCode, 4});
  cache.InvalidateGuestRange(pc + 16, pc + 20);
  EXPECT_EQ(cache.GetHostCodePtr(pc)->load(), kEntryInterpret);
  EXPECT_EQ(cache.GetHostCodePtr(pc + 16)->load(), kEntryNotTranslated);
}

TEST(RegionBundlePublication, ConcurrentInvalidationCannotLeaveStaleSecondaryEntry) {
  InitHostEntries();
  TranslationCache cache;
  constexpr GuestAddr pc = 0x230000;
  for (unsigned i = 0; i < 128; ++i) {
    auto* root = cache.AddAndLockForTranslation(pc, 0);
    ASSERT_NE(root, nullptr);
    std::array<TranslationCache::AdditionalRegion, 1> extra{{{pc + 4, 4, {kEntryInterpret, 4}}}};
    std::thread invalidate([&] { cache.InvalidateGuestRange(pc, pc + 8); });
    cache.SetTranslatedRegionsAndUnlock(
        pc, root, 4, GuestCodeEntry::Kind::kLiteTranslated, {kEntryInterpret, 4}, extra);
    invalidate.join();
    EXPECT_EQ(cache.GetHostCodePtr(pc)->load(), kEntryNotTranslated);
    EXPECT_EQ(cache.GetHostCodePtr(pc + 4)->load(), kEntryNotTranslated);
  }
}

TEST(RegionBundlePublication, UpgradesBaselineWithoutReplacingAlreadyOptimizedEntries) {
  InitHostEntries();
  TranslationCache cache;
  constexpr GuestAddr pc = 0x340000;
  auto* baseline = cache.AddAndLockForTranslation(pc + 4, 0);
  auto* hot = cache.AddAndLockForTranslation(pc + 8, 0);
  ASSERT_NE(baseline, nullptr);
  ASSERT_NE(hot, nullptr);
  cache.SetTranslatedAndUnlock(
      pc + 4, baseline, 12, GuestCodeEntry::Kind::kLiteTranslated, {kEntryInterpret, 4});
  cache.SetTranslatedAndUnlock(
      pc + 8, hot, 4, GuestCodeEntry::Kind::kLiteOptimized, {kEntryInterpret, 4});
  auto* root = cache.AddAndLockForTranslation(pc, 0);
  ASSERT_NE(root, nullptr);
  std::array<TranslationCache::AdditionalRegion, 2> extra{
      {{pc + 4, 4, {kEntryExitGeneratedCode, 4}}, {pc + 8, 4, {kEntryExitGeneratedCode, 4}}}};
  EXPECT_EQ(
      cache.SetTranslatedRegionsAndUnlock(
          pc, root, 4, GuestCodeEntry::Kind::kLiteOptimized, {kEntryExitGeneratedCode, 4}, extra),
      2u);
  EXPECT_EQ(cache.GetHostCodePtr(pc + 4)->load(), kEntryExitGeneratedCode);
  EXPECT_EQ(cache.GetHostCodePtr(pc + 8)->load(), kEntryInterpret);
  EXPECT_EQ(cache.LockForGearUpTranslation(pc), nullptr);
  EXPECT_EQ(cache.LockForGearUpTranslation(pc + 4), nullptr);
  // An in-flight old baseline can still use the tail past the new boundary.
  EXPECT_TRUE(cache.InvalidateGuestRange(pc + 12, pc + 16));
  EXPECT_EQ(cache.GetHostCodePtr(pc + 4)->load(), kEntryNotTranslated);
  EXPECT_EQ(cache.GetHostCodePtr(pc)->load(), kEntryExitGeneratedCode);
}

TEST(RegionBundlePublication, CachedInstallRejectsStaleEpochAndPreservesProtectedEntries) {
  InitHostEntries();
  const std::array<uint32_t, 16> source{};
  GuestAddr pc = ToGuestAddr(source.data());
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(pc, pc + sizeof(source));
  auto epoch = cache->invalidation_epoch();
  const HostCodeAddr a = HostCodeAddr{0x100000};
  const HostCodeAddr b = HostCodeAddr{0x200000};
  std::vector<TranslationCache::AdditionalRegion> entries{{pc, 4, {a, 4}}, {pc + 4, 4, {a + 4, 4}}};
  cache->NotifyGuestMappingChange();
  EXPECT_EQ(cache->PublishCachedRegions(epoch, entries), 0u);
  EXPECT_EQ(cache->GetHostCodePtr(pc)->load(), kEntryNotTranslated);
  epoch = cache->invalidation_epoch();
  ASSERT_TRUE(cache->SetStop(pc + 4));
  EXPECT_EQ(cache->PublishCachedRegions(epoch, entries), 1u);
  EXPECT_EQ(cache->GetHostCodePtr(pc)->load(), a);
  EXPECT_EQ(cache->GetHostCodePtr(pc + 4)->load(), kEntryStop);
  entries[0].code.code = b;
  EXPECT_EQ(cache->PublishCachedRegions(epoch, entries), 0u);
  EXPECT_EQ(cache->GetHostCodePtr(pc)->load(), a);
  cache->TestingClearStop(pc + 4);
  cache->InvalidateGuestRange(pc, pc + sizeof(source));
}

TEST(RegionBundlePublication, CachedInstallSkipsActiveProducerAndKeepsBaselineTailCoverage) {
  InitHostEntries();
  const std::array<uint32_t, 16> source{};
  GuestAddr pc = ToGuestAddr(source.data());
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(pc, pc + sizeof(source));
  const HostCodeAddr a = HostCodeAddr{0x100000};
  const HostCodeAddr b = HostCodeAddr{0x200000};
  auto* baseline = cache->AddAndLockForTranslation(pc, 0);
  ASSERT_NE(baseline, nullptr);
  cache->SetTranslatedAndUnlock(pc, baseline, 16, GuestCodeEntry::Kind::kLiteTranslated, {a, 16});
  auto* producer = cache->AddAndLockForTranslation(pc + 32, 0);
  ASSERT_NE(producer, nullptr);
  std::vector<TranslationCache::AdditionalRegion> entries{{pc, 4, {b, 4}},
                                                          {pc + 32, 4, {b + 4, 4}}};
  EXPECT_EQ(cache->PublishCachedRegions(cache->invalidation_epoch(), entries), 1u);
  EXPECT_EQ(cache->GetHostCodePtr(pc)->load(), b);
  EXPECT_EQ(cache->GetHostCodePtr(pc + 32)->load(), kEntryTranslating);
  cache->SetTranslatedAndUnlock(
      pc + 32, producer, 4, GuestCodeEntry::Kind::kLiteTranslated, {a, 4});
  // A thread can still be executing the old baseline's longer tail.
  cache->InvalidateGuestRange(pc + 12, pc + 16);
  EXPECT_EQ(cache->GetHostCodePtr(pc)->load(), kEntryNotTranslated);
  cache->InvalidateGuestRange(pc, pc + sizeof(source));
}

}  // namespace
}  // namespace berberis
