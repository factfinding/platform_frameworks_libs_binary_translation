// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// Register allocation quality on real hot regions: counts the CFG edge copies
// that the unified backend's ParallelCopy has to emit, by kind, for different
// register banks. A memory-to-memory copy is a load plus a store on every
// traversal of its edge.
#include <algorithm>
#include <array>
#include <cstdio>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "gtest/gtest.h"

#include "berberis/lite_translator/lite_codegen_options.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/optimizing_translator/live_range_split.h"
#include "berberis/optimizing_translator/native_allocation.h"
#include "berberis/optimizing_translator/region_ir.h"

namespace berberis {
namespace {

using opt::LocationKind;
using opt::ValueLocation;

// scimark LU_factor, 0x6504..0x66e4 of the FMA-contracted aarch64 build
// (benchmark-workspace/build-contract): the hottest unified region of the lu
// kernel (80% of samples on 2026-11-13). Loop nest: pivot search, row scaling,
// the ii loop and its vectorized and scalar jj loops.
constexpr uint32_t kLuFactor[] = {
    0x1e682000, 0x1e68cc08, 0x1a9cc2bc, 0x910006b5, 0xeb15033f, 0x54ffff01, 0xf87cda88, 0xf9401fe9,
    0xfc787900, 0xb838793c, 0x1e602008, 0x54000121, 0x14000062, 0x2a1803fc, 0xf87cda88, 0xf9401fe9,
    0xfc787900, 0xb838793c, 0x1e602008, 0x54000b60, 0x93407f89, 0xeb29431f, 0x54000060, 0xf8387a88,
    0xf8297a9b, 0xa94223e5, 0xaa1603e4, 0xa97e1fb5, 0xaa1a03f6, 0xf9400fe6, 0xf85d83ba, 0xeb08031f,
    0x540001ca, 0xeb0402df, 0x54fff86a, 0xf8787a88, 0xaa0703e9, 0xfc787900, 0xaa1a03e8, 0x1e601920,
    0xf840852a, 0xf1000508, 0xfc787941, 0x1e610801, 0xfc387941, 0x54ffff61, 0xf9400be8, 0xeb08031f,
    0x54fff6a2, 0xeb0402df, 0x54fff66a, 0xf94007e8, 0xeb0802df, 0x54fff60a, 0xaa3803ea, 0xf85d03ab,
    0xf8787a88, 0x8b05014a, 0x927ef6a9, 0xaa1303f1, 0x9100216b, 0x927ef54e, 0x8b06010d, 0x8b0b010c,
    0x8b0e026f, 0x8b170110, 0x14000004, 0x91000631, 0xeb19023f, 0x54fff400, 0xf8717a80, 0xf100115f,
    0xaa1303e2, 0xfc787800, 0x540002e3, 0x8b0b0001, 0xeb0d003f, 0x540000a2, 0x8b060001, 0xaa1303e2,
    0xeb01019f, 0x54000203, 0x8b170001, 0xaa1003e2, 0xaa0903e3, 0xad7f9021, 0xf1001063, 0xad7f8c42,
    0x91008042, 0x4fc05041, 0x4fc05064, 0xad3f9021, 0x91008021, 0x54ffff01, 0xeb0e015f, 0xaa0f03e2,
    0x54fffc60, 0xd37df043, 0xcb0200a2, 0x8b030101, 0x8b030000, 0xfc408421, 0xfd400002, 0xf1000442,
    0x1f418801, 0xfc008401, 0x54ffff61, 0x17ffffd8, 0x2a1f03e0, 0x14000002, 0x52800020, 0xa94c4ff4,
    0xa94b57f6, 0xa94a5ff8, 0xa94967fa, 0xa9486ffc, 0xa9477bfd, 0x6d4623e9, 0x910343ff, 0xd65f03c0,
};

// Other hottest regions of the same build (2026-11-13 dumps): FFT butterfly
// loop with sin/cos calls (35% of fft samples), the bit-reversal/accumulate
// region (19%), SOR_execute (85% of sor) and MonteCarlo's integrate (53%).
constexpr uint32_t kFft[] = {
    0xeb2ac11f, 0x5400014a, 0x531f794b, 0x8b08126c, 0x8b2bce6b, 0x3dc00181, 0xfd400160, 0xfd000180,
    0xfd400560, 0xfd000580, 0x3d800161, 0x2a1403eb, 0x53017d6b, 0x2a0a03ec, 0x6b0b014a, 0x54ffffaa,
    0x91000508, 0x0b0b018a, 0xeb09011f, 0x54fffda1, 0x710006bf, 0x54000c8b, 0x1e620040, 0xd0ffffc8,
    0x7100041f, 0xfd45d501, 0x1e602800, 0x1e610809, 0x54000a4d, 0x1e6c100a, 0x2a1f03f6, 0x52800038,
    0x91006277, 0x14000004, 0x110006d6, 0x6b1502df, 0x54000aa0, 0x2a1803f9, 0x531f7b18, 0x1e630300,
    0x1e601928, 0x1e604100, 0x9400033f, 0x1e6a0901, 0x1e604008, 0x1e604020, 0x9400033b, 0x1e602801,
    0x93407f08, 0x937c7f2b, 0x937c7f09, 0xaa1f03ea, 0xaa1303ec, 0x1e610800, 0x8b0b018d, 0x6d400d82,
    0x6d4011a1, 0x8b08014a, 0xeb14015f, 0x1e613845, 0x1e622821, 0x1e632882, 0x1e643866, 0x6d000981,
    0x8b09018c, 0x6d0019a5, 0x54fffe8b, 0x71000b3f, 0x54fffbc3, 0x2f00e401, 0x1e6e1002, 0x531e772b,
    0x2a1903ea, 0x11000d0c, 0xaa1703ed, 0x5280002e, 0x1f418903, 0x1f420504, 0xaa1f03ef, 0xaa0d03f0,
    0x2a0c03f1, 0x1f428c02, 0x1f419001, 0xfc71da63, 0x51000620, 0xfc5f8206, 0xfc60da65, 0x8b0801ef,
    0x1e630824, 0x1e630843, 0xeb1401ff, 0x1f659044, 0x1f450c23, 0x1e6438c7, 0x1e6428c4, 0xfc20da67,
    0xfd400205, 0x1e6338a6, 0x1e652863, 0xfc31da66, 0x0b0b0231, 0x6d3f8e04, 0x8b090210, 0x54fffd8b,
    0x910005ce, 0x1100098c, 0x910041ad, 0xeb0a01df, 0x54fffc01, 0x17ffffb5, 0x1e6c100a, 0x52800033,
    0x531f7a73, 0x1e630260, 0x1e601928, 0x1e604100, 0x940002f5, 0x1e6a0900, 0x940002f3, 0x710006b5,
    0x54ffff01, 0xa9454ff4, 0xf94017f9, 0xa94457f6, 0xa9435ff8, 0xa941fbfd, 0x6d40a3e9, 0xfc4607ea,
};
constexpr uint32_t kFftAccumulate[] = {
    0x1e604001, 0x1e604120, 0x94000656, 0x1e604009, 0x9100235a, 0x1100977b, 0xf140135f, 0x54fffde1,
    0x2f00e400, 0x2a1f03e8, 0xaa1f03e9, 0x5280002a, 0x9bb97d0b, 0xfc696b02, 0x91002129, 0xf140113f,
    0xd360fd6b, 0x4b0b010c, 0x11000508, 0x0b4c056b, 0x53027d6b, 0x4b0b0d6b, 0x0b0b014b, 0x1100054a,
    0x1e630161, 0x1f410040, 0x54fffe41, 0x1e602908, 0x110006b5, 0x3dc00fe4, 0x6b1402bf, 0x54fff721,
    0xf0ffffc8, 0xfd45c500, 0x1e602120, 0x54003d2d, 0x140001ef,
};
constexpr uint32_t kSor[] = {
    0x7100047f, 0x5400056b, 0x71000c1f, 0x5400052b, 0x71000c3f, 0x540004eb, 0x1e6a1001, 0x1e6e1002,
    0x5100042c, 0xf9400449, 0x2a1f03e8, 0x5100040a, 0xd100204b, 0xd100058c, 0x1e610801, 0x1e603840,
    0xaa0903ee, 0x5280002d, 0xf86d7970, 0x910005ad, 0xaa0e03ef, 0xf86d784e, 0xaa0c03e0, 0x6cc10de2,
    0x91002210, 0x910021d1, 0xfc408604, 0x1e630803, 0xfc408625, 0xf1000400, 0x1e652884, 0x1e622882,
    0xfd4001e4, 0x1e642842, 0x1f420c22, 0x1e604083, 0xfc1f81e2, 0x910021ef, 0x54fffe81, 0xeb0a01bf,
    0x54fffd41, 0x11000508, 0x6b03011f, 0x54fffca1, 0xd65f03c0,
};
constexpr uint32_t kMonteCarlo[] = {
    0x6f07e7e0, 0xfd402401, 0x0f000602, 0x0e0c3c29, 0x1e260028, 0x0ea08420, 0x0ea09821, 0xb868d808,
    0xb869d80a, 0x2ea11c40, 0x6b0a0108, 0x12b0000a, 0x0b0a010a, 0x1a88b148, 0xb829d808, 0xfd002400,
    0x1e620100, 0xb9405009, 0xb0000048, 0x340000e9, 0xfd407101, 0xfd403402, 0x1e600820, 0xfd402c01,
    0x1f420400, 0xd65f03c0, 0xfd407101, 0x1e600820, 0xd65f03c0,
};

// SparseCompRow_matmult (94% of sparse samples): ~5 nonzeros per row, so the
// row loop's edges around the short inner loop are hot.
constexpr uint32_t kSparse[] = {
    0x710004df, 0x5400044b, 0x7100041f, 0x5400040b, 0xb9400069, 0x2a1f03e8, 0x2a0003ea, 0x14000004,
    0x11000508, 0x6b06011f, 0x54000320, 0xaa1f03eb, 0x2a0903f0, 0x14000006, 0xeb0a019f, 0xfc2b7820,
    0x2a0d03f0, 0xaa0c03eb, 0x54fffec0, 0x9100056c, 0x2f00e400, 0xb86c786d, 0x6b0d021f, 0x54fffeea,
    0x93407db1, 0x8b30c88e, 0x8b30cc4f, 0xcb30c230, 0xb88045d1, 0xf1000610, 0xfc4085e2, 0xfc7178a1,
    0x1f420020, 0x54ffff61, 0x17ffffec, 0xd65f03c0,
};

// lzma Bt4_MatchFinder_Skip, 0x122e0..0x124d0 of the contract build: the
// encoder's hottest function (half its samples on 2026-11-28). The skip loop
// calls MatchFinder_CheckLimits at 0x124b8 (its return point 0x124bc is a
// unit entry); the inlined SkipMatchesSpec walks the binary tree, and its
// byte loop is 0x12418 (header: the length limit) and 0x12420 (body).
constexpr uint32_t kLzmaSkip[] = {
    0xa9bd7bfd, 0xa90157f6, 0xa9024ff4, 0x910003fd, 0x52808015, 0x2a0103f3, 0xaa0003f4, 0x72a00035,
    0x91023016, 0x14000003, 0x71000673, 0x54000da0, 0xb9401681, 0x71000c3f, 0x540001a8, 0xb9401a88,
    0xf9400289, 0x29412e8a, 0x11000508, 0x91000529, 0xb9001a88, 0x1100054a, 0xf9000289, 0x6b0b015f,
    0xb9000a8a, 0x54fffe21, 0x1400005b, 0xf9400289, 0xb9400a90, 0x3940012a, 0xaa0903e8, 0x3940092c,
    0x38401d0b, 0x39400d2d, 0xb86a7aca, 0x4a0b014a, 0xb86d7acb, 0xb9403a8d, 0x4a0c214c, 0x1200254a,
    0x4a0b158e, 0xa942ae8f, 0x12003d8c, 0x0a0d01cd, 0x8b2c49ec, 0x0b1501ae, 0xb86e59f1, 0xb82a59f0,
    0xb9100190, 0xb9400a8d, 0xb82e59ed, 0x29433e8e, 0xb9403e90, 0x4b1101a3, 0x531f79ca, 0x6b0f007f,
    0x7a403a04, 0x8b2a496c, 0x9100118a, 0x54000081, 0x2a1f03e9, 0xb900019f, 0x1400002d, 0x2a1f03e2,
    0x2a1f03e0, 0x51000421, 0x6b0301c4, 0xcb234126, 0x1a9f31e5, 0x6b02001f, 0x0b050083, 0x1a823004,
    0x531f7863, 0x386448c5, 0x38644927, 0x8b234963, 0x6b0700bf, 0x54000101, 0x6b04003f, 0x54000320,
    0x11000484, 0x386448c5, 0x38644927, 0x6b0700bf, 0x54ffff40, 0x6b0700bf, 0x54000102, 0xb9000191,
    0x9100106c, 0x2a0403e2, 0xaa0c03e3, 0x51000610, 0x350000f0, 0x17ffffdf, 0xb9000151, 0x2a0403e0,
    0xaa0303ea, 0x51000610, 0x34fffb50, 0xb9400071, 0x4b1101a3, 0x6b0f007f, 0x54fffb83, 0x17ffffd5,
    0xb9400069, 0xb9000189, 0xb9400469, 0xb9000149, 0x29412e8a, 0xb9401a89, 0xf9000288, 0x11000529,
    0x1100054a, 0xb9001a89, 0x6b0b015f, 0xb9000a8a, 0x54fff2c1, 0xaa1403e0, 0x97fff941, 0x17ffff93,
    0xa9424ff4, 0xa94157f6, 0xa8c37bfd, 0xd65f03c0,
};

// The unified backend's banks: a0-a7, t2-t8 and vr9-vr23.
constexpr std::array<unsigned, 15> kGprs = {4, 5, 6, 7, 8, 9, 10, 11, 14, 15, 16, 17, 18, 19, 20};
// Plus the callee-saved $s0-$s5 ($s6 is the FPCR flag, $s7/$s8 are reserved).
constexpr std::array<unsigned, 21> kGprsWithS = {4,  5,  6,  7,  8,  9,  10, 11, 14, 15, 16,
                                                 17, 18, 19, 20, 23, 24, 25, 26, 27, 28};
constexpr std::array<unsigned, 15> kVectors = {9,  10, 11, 12, 13, 14, 15, 16,
                                               17, 18, 19, 20, 21, 22, 23};

struct EdgeCopies {
  // [entry, forward, back][memory<->memory, register<->memory, register<->register]
  unsigned copies[3][3] = {};
  unsigned spilled = 0, spill_bytes = 0;
  // Copies weighted by the static edge frequency estimate (8^loop depth of
  // the colder end); a memory-to-memory copy counts twice (load and store).
  uint64_t weighted = 0;
};

bool InMemory(const ValueLocation& loc) {
  return loc.kind == LocationKind::kSpill || loc.kind == LocationKind::kHome;
}

EdgeCopies CountEdgeCopies(const opt::Region& r, const opt::NativeAllocation& plan) {
  const auto frequency = opt::EstimateBlockFrequencies(r);
  EdgeCopies out;
  out.spilled = plan.spilled_values;
  out.spill_bytes = plan.spill_bytes;
  for (unsigned bi = 0; bi < r.blocks.size(); ++bi)
    for (const auto& e : r.blocks[bi].successors) {
      if (e.target == opt::kInvalid) continue;
      const unsigned kind = bi == 0 ? 0 : e.target <= bi ? 2 : 1;
      for (unsigned s = 0; s < opt::kStateSlots; ++s) {
        const auto a = e.arguments[s], z = r.blocks[e.target].parameters[s];
        if (a == z || !plan.locations[a] || !plan.locations[z]) continue;
        const auto& from = *plan.locations[a];
        const auto& to = *plan.locations[z];
        if (from.kind == to.kind && from.index == to.index &&
            (from.kind != LocationKind::kConstant || from.constant == to.constant))
          continue;
        const bool src = InMemory(from), dst = InMemory(to);
        ++out.copies[kind][src && dst ? 0 : src || dst ? 1 : 2];
        out.weighted +=
            uint64_t(std::min(frequency[bi], frequency[e.target])) * (src && dst ? 2 : 1);
      }
    }
  return out;
}

const char* KindName(LocationKind kind) {
  switch (kind) {
    case LocationKind::kGpr:
      return "r";
    case LocationKind::kVector:
      return "v";
    case LocationKind::kSpill:
      return "sp";
    case LocationKind::kHome:
      return "home";
    case LocationKind::kConstant:
      return "const";
    default:
      return "?";
  }
}

void PrintHotEdges(const char* name, const opt::Region& r, const opt::NativeAllocation& plan) {
  const auto frequency = opt::EstimateBlockFrequencies(r);
  unsigned hottest = 0;
  for (auto f : frequency) hottest = std::max(hottest, f);
  for (unsigned bi = 1; bi < r.blocks.size(); ++bi)
    for (const auto& e : r.blocks[bi].successors) {
      if (e.target == opt::kInvalid) continue;
      const unsigned f = std::min(frequency[bi], frequency[e.target]);
      if (f * 8 < hottest) continue;
      printf("REGEDGE %s %u->%u f=%u:", name, bi, e.target, f);
      for (unsigned s = 0; s < opt::kStateSlots; ++s) {
        const auto a = e.arguments[s], z = r.blocks[e.target].parameters[s];
        if (a == z || !plan.locations[a] || !plan.locations[z]) continue;
        const auto& from = *plan.locations[a];
        const auto& to = *plan.locations[z];
        if (from.kind == to.kind && from.index == to.index &&
            (from.kind != LocationKind::kConstant || from.constant == to.constant))
          continue;
        printf(" s%u:%s%u->%s%u", s, KindName(from.kind), from.index, KindName(to.kind), to.index);
      }
      printf("\n");
    }
}

void Print(const char* name, const EdgeCopies& c) {
  static const char* kEdge[] = {"entry", "forward", "back"};
  printf("REGALLOC %-32s weighted=%llu spilled=%u spill_bytes=%u",
         name,
         static_cast<unsigned long long>(c.weighted),
         c.spilled,
         c.spill_bytes);
  for (unsigned k = 0; k < 3; ++k)
    printf("  %s mem-mem=%u reg-mem=%u reg-reg=%u", kEdge[k], c.copies[k][0], c.copies[k][1],
           c.copies[k][2]);
  printf("\n");
}

unsigned MemoryCopies(const EdgeCopies& c) {
  return c.copies[1][0] + c.copies[2][0];
}

// Allocation configurations. The plain counts weigh every edge equally:
// sparse has fewer copies with 21 GPRs in every category, yet its hottest back
// edge gains two moves and the kernel runs ~10% slower (2026-11-14), so
// compare the frequency-weighted cost and the hottest edges.
struct Config {
  const char* name;
  bool gprs21 = false, coalesce = false, loop_frequency = false, george = false, sink = false;
  bool trivial = false;
};
constexpr Config kConfigs[] = {
    {"gprs15"},
    {"gprs15 coalesce", false, true},  // Deployed 2026-11-14.
    {"gprs21 coalesce", true, true},
    {"gprs15 coalesce loopfreq", false, true, true},
    {"gprs15 coalesce george", false, true, false, true},
    {"gprs15 coalesce sink", false, true, false, false, true},
    {"gprs15 coalesce all", false, true, true, true, true},
    {"gprs21 coalesce all", true, true, true, true, true},
    {"gprs15 coalesce trivial", false, true, false, false, false, true},
    {"gprs21 coalesce all trivial", true, true, true, true, true, true},
};
constexpr unsigned kConfigCount = std::size(kConfigs);
constexpr unsigned kProduction = 1, kAll15 = 6, kAll21 = 7;

// Copies on the hottest back edge (highest frequency, ties to the first).
unsigned HottestBackEdgeCopies(const opt::Region& r, const opt::NativeAllocation& plan) {
  const auto frequency = opt::EstimateBlockFrequencies(r);
  unsigned best_frequency = 0, copies = 0;
  for (unsigned bi = 1; bi < r.blocks.size(); ++bi)
    for (const auto& e : r.blocks[bi].successors) {
      if (e.target == opt::kInvalid || e.target > bi) continue;
      const unsigned f = std::min(frequency[bi], frequency[e.target]);
      if (f <= best_frequency) continue;
      best_frequency = f;
      copies = 0;
      for (unsigned s = 0; s < opt::kStateSlots; ++s) {
        const auto a = e.arguments[s], z = r.blocks[e.target].parameters[s];
        if (a == z || !plan.locations[a] || !plan.locations[z]) continue;
        const auto& from = *plan.locations[a];
        const auto& to = *plan.locations[z];
        if (!(from.kind == to.kind && from.index == to.index &&
              (from.kind != LocationKind::kConstant || from.constant == to.constant)))
          ++copies;
      }
    }
  return copies;
}

struct Result {
  EdgeCopies copies;
  unsigned hottest_back_edge = 0;
};

// Allocates `words` in every configuration, checks recovery lowering and
// returns the edge-copy counts.
std::array<Result, kConfigCount> Measure(const char* name,
                                         std::span<const uint32_t> words,
                                         uint64_t pc) {
  std::array<Result, kConfigCount> results{};
  auto built = opt::BuildArm64Region(words, pc);
  EXPECT_TRUE(built.region) << name;
  if (!built.region) return results;
  printf("REGALLOC %s blocks=%zu values=%zu frequencies",
         name,
         built.region->blocks.size(),
         built.region->values.size());
  for (auto f : opt::EstimateBlockFrequencies(*built.region)) printf(" %u", f);
  printf("\n");
  for (unsigned i = 0; i < kConfigCount; ++i) {
    const auto& config = kConfigs[i];
    opt::Region region = *built.region;
    if (config.sink) {
      std::string error;
      auto moved = opt::SinkPureNodes(region, &error);
      EXPECT_TRUE(moved) << name << " " << error;
      printf("REGALLOC %s sink moved=%u\n", name, moved ? *moved : 0);
    }
    const std::span<const unsigned> gprs =
        config.gprs21 ? std::span<const unsigned>(kGprsWithS) : std::span<const unsigned>(kGprs);
    opt::NativeAllocationOptions options{.coalesce_spill_slots = config.coalesce,
                                         .loop_frequency = config.loop_frequency,
                                         .george_coalescing = config.george,
                                         .trivial_parameters = config.trivial};
    auto plan = opt::AllocateNative(region, gprs, kVectors, options);
    EXPECT_TRUE(plan) << name << " " << config.name;
    if (!plan) continue;
    // Every snapshot must still lower to a valid recovery record.
    for (unsigned snap = 0; snap < region.snapshots.size(); ++snap)
      EXPECT_TRUE(
          opt::LowerRecovery(region, snap, plan->locations, 1, 0, 4, {32, 32, plan->spill_bytes}))
          << name << " " << config.name << " snapshot " << snap;
    results[i].copies = CountEdgeCopies(region, *plan);
    results[i].hottest_back_edge = HottestBackEdgeCopies(region, *plan);
    char label[64];
    snprintf(label, sizeof(label), "%s %s", name, config.name);
    Print(label, results[i].copies);
    printf("REGALLOC %s hottest_back_edge_copies=%u\n", label, results[i].hottest_back_edge);
    if (config.coalesce) {
      PrintHotEdges(label, region, *plan);
      // Spill slot coalescing only renames spill slots: it never adds spills
      // or edge copies.
      options.coalesce_spill_slots = false;
      auto uncoalesced = opt::AllocateNative(region, gprs, kVectors, options);
      EXPECT_TRUE(uncoalesced) << label;
      if (!uncoalesced) continue;
      const auto plain = CountEdgeCopies(region, *uncoalesced);
      EXPECT_EQ(results[i].copies.spilled, plain.spilled) << label;
      EXPECT_LE(MemoryCopies(results[i].copies), MemoryCopies(plain)) << label;
    }
  }
  return results;
}

TEST(RegisterAllocationQuality, LuFactorEdgeCopies) {
  auto lu = Measure("lu", kLuFactor, 0x6504);
  // The loop nest needs ~28 guest registers: 15 GPRs spill hundreds of block
  // parameters, and coalescing removes almost all memory-to-memory copies.
  EXPECT_LT(MemoryCopies(lu[kProduction].copies) * 10, MemoryCopies(lu[0].copies));
  EXPECT_LT(lu[2].copies.spilled, lu[0].copies.spilled);
}

TEST(RegisterAllocationQuality, OtherHotRegionsDoNotRegress) {
  Measure("fft", kFft, 0x608c);
  Measure("fft-accumulate", kFftAccumulate, 0x5470);
  Measure("sor", kSor, 0x6710);
  Measure("montecarlo", kMonteCarlo, 0x6ae4);
}

TEST(RegisterAllocationQuality, SparseHotBackEdge) {
  auto sparse = Measure("sparse", kSparse, 0x67e0);
  // The inner loop's self edge carries x14/x15 (post-index), x16 (SUBS),
  // x17 and NZCV. Report the new configurations against the deployed one.
  printf("REGALLOC sparse hottest back edge: production=%u all15=%u all21=%u\n",
         sparse[kProduction].hottest_back_edge,
         sparse[kAll15].hottest_back_edge,
         sparse[kAll21].hottest_back_edge);
  EXPECT_LE(sparse[kAll15].hottest_back_edge, sparse[kProduction].hottest_back_edge);
}

// The scalable allocator must compute exactly the original allocation.
void ExpectSameAllocation(const opt::Region& region,
                          std::span<const unsigned> gprs,
                          std::span<const unsigned> vectors,
                          opt::NativeAllocationOptions options,
                          const std::string& label) {
  options.scalable = false;
  auto original = opt::AllocateNative(region, gprs, vectors, options);
  for (uint32_t matrix_limit : {4096u, 0u}) {  // Bit matrix, then adjacency vectors.
    options.scalable = true;
    options.matrix_limit = matrix_limit;
    auto scalable = opt::AllocateNative(region, gprs, vectors, options);
    const std::string what = label + (matrix_limit ? " matrix" : " vectors");
    ASSERT_EQ(bool(original), bool(scalable)) << what;
    if (!original) return;
    EXPECT_EQ(original->spill_bytes, scalable->spill_bytes) << what;
    EXPECT_EQ(original->spilled_values, scalable->spilled_values) << what;
    EXPECT_EQ(original->last_use, scalable->last_use) << what;
    ASSERT_EQ(original->locations.size(), scalable->locations.size()) << what;
    for (size_t v = 0; v < original->locations.size(); ++v) {
      const auto& a = original->locations[v];
      const auto& b = scalable->locations[v];
      ASSERT_EQ(bool(a), bool(b)) << what << " value " << v;
      if (!a) continue;
      EXPECT_TRUE(a->kind == b->kind && a->type == b->type && a->index == b->index &&
                  a->constant == b->constant)
          << what << " value " << v;
    }
  }
}

// A random ARM64 sequence: integer, FP and vector arithmetic, loads and
// stores (fault snapshots), and branches forward and back (joins, loops).
std::vector<uint32_t> RandomProgram(std::mt19937& rng, unsigned size) {
  auto pick = [&](unsigned n) { return unsigned(rng() % n); };
  std::vector<uint32_t> words;
  for (unsigned i = 0; i < size; ++i) {
    const unsigned d = pick(29), n = pick(29), m = pick(29), a = pick(29);
    switch (pick(16)) {
      case 0:  // add
        words.push_back(0x8b000000 | m << 16 | n << 5 | d);
        break;
      case 1:  // sub
        words.push_back(0xcb000000 | m << 16 | n << 5 | d);
        break;
      case 2:  // subs
        words.push_back(0xeb000000 | m << 16 | n << 5 | d);
        break;
      case 3:  // madd
        words.push_back(0x9b000000 | m << 16 | a << 10 | n << 5 | d);
        break;
      case 4:  // orr
        words.push_back(0xaa000000 | m << 16 | n << 5 | d);
        break;
      case 5:  // add #imm
        words.push_back(0x91000000 | pick(4096) << 10 | n << 5 | d);
        break;
      case 6:  // ldr x
        words.push_back(0xf9400000 | pick(64) << 10 | n << 5 | d);
        break;
      case 7:  // str x
        words.push_back(0xf9000000 | pick(64) << 10 | n << 5 | d);
        break;
      case 8:  // fadd d
        words.push_back(0x1e602800 | m << 16 | n << 5 | d);
        break;
      case 9:  // fmadd d
        words.push_back(0x1f400000 | m << 16 | a << 10 | n << 5 | d);
        break;
      case 10:  // ldr d
        words.push_back(0xfd400000 | pick(64) << 10 | n << 5 | d);
        break;
      case 11:  // add v.4s
        words.push_back(0x4ea08400 | m << 16 | n << 5 | d);
        break;
      case 12:  // fmla v.4s
        words.push_back(0x4e20cc00 | m << 16 | n << 5 | d);
        break;
      case 13:  // csel
        words.push_back(0x9a800000 | m << 16 | pick(14) << 12 | n << 5 | d);
        break;
      default: {  // b.cond or cbnz to a random instruction of the sequence
        const uint32_t imm19 = uint32_t(int(pick(size)) - int(i)) & 0x7ffff;
        words.push_back(pick(2) ? 0x54000000 | imm19 << 5 | pick(14) : 0xb5000000 | imm19 << 5 | n);
        break;
      }
    }
  }
  words.push_back(0xd65f03c0);  // ret
  return words;
}

TEST(RegisterAllocationQuality, ScalableAllocationIsIdentical) {
  const std::pair<std::span<const uint32_t>, uint64_t> hot[] = {{kLuFactor, 0x6504},
                                                                {kFft, 0x608c},
                                                                {kFftAccumulate, 0x5470},
                                                                {kSor, 0x6710},
                                                                {kMonteCarlo, 0x6ae4},
                                                                {kSparse, 0x67e0}};
  for (const auto& [words, pc] : hot) {
    auto built = opt::BuildArm64Region(words, pc);
    ASSERT_TRUE(built.region);
    for (const auto& config : kConfigs) {
      opt::Region region = *built.region;
      std::string error;
      if (config.sink) ASSERT_TRUE(opt::SinkPureNodes(region, &error)) << error;
      const std::span<const unsigned> gprs =
          config.gprs21 ? std::span<const unsigned>(kGprsWithS) : std::span<const unsigned>(kGprs);
      ExpectSameAllocation(region,
                           gprs,
                           kVectors,
                           {.coalesce_spill_slots = config.coalesce,
                            .loop_frequency = config.loop_frequency,
                            .george_coalescing = config.george,
                            .trivial_parameters = config.trivial},
                           "hot " + std::to_string(pc) + " " + config.name);
    }
  }
  // Random regions with random bank sizes: small banks force many spills,
  // hard simplification picks and spill slot sharing.
  std::mt19937 rng(20261120);
  unsigned regions = 0;
  for (unsigned i = 0; i < 400; ++i) {
    auto words = RandomProgram(rng, 8 + rng() % 120);
    auto built = opt::BuildArm64Region(words, 0x10000);
    if (!built.region) continue;
    ++regions;
    const auto& config = kConfigs[i % kConfigCount];
    opt::Region region = *built.region;
    std::string error;
    if (config.sink && !opt::SinkPureNodes(region, &error)) region = *built.region;
    const auto gprs = std::span<const unsigned>(kGprsWithS).first(4 + i % 18);
    const auto vectors = std::span<const unsigned>(kVectors).first(i % 5 ? 2 + i % 14 : 0);
    ExpectSameAllocation(region,
                         gprs,
                         vectors,
                         {.coalesce_spill_slots = config.coalesce,
                          .loop_frequency = config.loop_frequency,
                          .george_coalescing = config.george,
                          .trivial_parameters = config.trivial},
                         "random " + std::to_string(i) + " " + config.name);
    if (testing::Test::HasFatalFailure()) return;
  }
  EXPECT_GT(regions, 200u);
  // The allocation is identical, so the switch is on by default and does not
  // separate cache records or AOT artifacts.
  EXPECT_TRUE(LiteTranslateParams{}.enable_scalable_allocation);
  for (auto option : kLiteCodegenOptions)
    EXPECT_NE(option, &LiteTranslateParams::enable_scalable_allocation);
  for (auto option : kLiteCodegenOptions2)
    EXPECT_NE(option, &LiteTranslateParams::enable_scalable_allocation);
}

// home_residency: a value set before a loop that calls out of a
// function-level unit and used after it stays in its home through the loop,
// so the call's exit and the return point's entry move nothing for it.
TEST(RegisterAllocationQuality, HomeResidencyKeepsAValueAcrossCallsInItsHome) {
  const uint32_t words[]{
      0x1e612808,  // 0x1000 fadd d8, d0, d1
      0xd2800213,  //        mov x19, #16
      0x940003fe,  // 0x1008 bl 0x2000 (exits; 0x100c is an entry)
      0xf1000673,  // 0x100c subs x19, x19, #1
      0x54ffffc1,  //        b.ne 0x1008
      0x1e682900,  // 0x1014 fadd d0, d8, d8
      0xd65f03c0,  //        ret
  };
  const uint64_t entries[]{0x100c};
  auto built = opt::BuildArm64Region(words, 0x1000, 256, {}, entries);
  ASSERT_TRUE(built.region);
  const auto& region = *built.region;
  constexpr unsigned kD8 = 32 + 8;
  for (bool residency : {false, true}) {
    SCOPED_TRACE(residency);
    opt::NativeAllocationOptions options{.loop_frequency = true, .home_residency = residency};
    auto plan = opt::AllocateNative(region, kGprs, kVectors, options);
    ASSERT_TRUE(plan);
    unsigned loop_blocks = 0;
    for (unsigned b = region.entry_count; b < region.blocks.size(); ++b) {
      const auto& block = region.blocks[b];
      if (block.pc != 0x1008 && block.pc != 0x100c) continue;
      ++loop_blocks;
      const auto& loc = plan->locations[block.parameters[kD8]];
      ASSERT_TRUE(loc);
      EXPECT_EQ(loc->kind == opt::LocationKind::kHome && loc->index == kD8, residency)
          << "block 0x" << std::hex << block.pc;
    }
    EXPECT_EQ(loop_blocks, 2u);
    for (unsigned snap = 0; snap < region.snapshots.size(); ++snap)
      EXPECT_TRUE(
          opt::LowerRecovery(region, snap, plan->locations, 1, 0, 4, {32, 32, plan->spill_bytes}));
  }
}

// call_return_frequency: an outer loop that calls out of a function-level
// unit and comes back at the return entry is a loop, so the inner loop in it
// is hotter than the outer blocks. Without it they looked equally hot, and
// home_residency kept x11, reloaded at the top of the inner loop, in its home
// across the outer loop: every inner iteration stored it (TSVC vas).
TEST(RegisterAllocationQuality, CallReturnFrequencyNestsLoopsAroundCalls) {
  const uint32_t words[]{
      0x2a1f03f6,  // 0x1000 mov w22, wzr
      0x52800088,  // 0x1004 mov w8, #4
      0xb880454b,  // 0x1008 ldrsw x11, [x10], #4
      0xf1000508,  //        subs x8, x8, #1
      0xbc404520,  //        ldr s0, [x9], #4
      0xbc2b7a80,  //        str s0, [x20, x11, lsl #2]
      0x54ffff81,  //        b.ne 0x1008
      0x940003f9,  // 0x101c bl 0x2000 (exits; 0x1020 is an entry)
      0x110006d6,  // 0x1020 add w22, w22, #1
      0x710042df,  //        cmp w22, #16
      0x54fffeeb,  //        b.lt 0x1004
      0xd65f03c0,  // 0x102c ret
  };
  const uint64_t entries[]{0x1020};
  auto built = opt::BuildArm64Region(words, 0x1000, 256, {}, entries);
  ASSERT_TRUE(built.region);
  const auto& region = *built.region;
  auto block_at = [&](uint64_t pc) {
    for (unsigned b = region.entry_count; b < region.blocks.size(); ++b)
      if (region.blocks[b].pc == pc) return b;
    ADD_FAILURE() << std::hex << pc;
    return 0u;
  };
  const unsigned inner = block_at(0x1008), call = block_at(0x101c), back = block_at(0x1020);
  for (bool call_returns : {false, true}) {
    SCOPED_TRACE(call_returns);
    const auto frequency = opt::EstimateBlockFrequencies(region, call_returns);
    EXPECT_EQ(frequency[inner], call_returns ? 64u : 8u);
    // The calling block keeps its own depth: a call in a loop may be rare.
    EXPECT_EQ(frequency[call], 1u);
    EXPECT_EQ(frequency[back], 8u);
    opt::NativeAllocationOptions options{
        .loop_frequency = true, .home_residency = true, .call_return_frequency = call_returns};
    auto plan = opt::AllocateNative(region, kGprs, kVectors, options);
    ASSERT_TRUE(plan);
    const auto& x11 = plan->locations[region.blocks[inner].parameters[11]];
    ASSERT_TRUE(x11);
    EXPECT_EQ(x11->kind == opt::LocationKind::kHome, !call_returns);
    for (unsigned snap = 0; snap < region.snapshots.size(); ++snap)
      EXPECT_TRUE(
          opt::LowerRecovery(region, snap, plan->locations, 1, 0, 4, {32, 32, plan->spill_bytes}));
  }
  // A region without return entries is unchanged.
  auto plain = opt::BuildArm64Region(words, 0x1000);
  ASSERT_TRUE(plain.region);
  EXPECT_EQ(opt::EstimateBlockFrequencies(*plain.region, true),
            opt::EstimateBlockFrequencies(*plain.region, false));
}

bool Allocated(const ValueLocation& loc) {
  return loc.kind == LocationKind::kGpr || loc.kind == LocationKind::kVector ||
         loc.kind == LocationKind::kSpill;
}

// Copies between registers or spill slots on the edges from `from` to `to`.
// With `unshared`, only of arguments that the edge passes to one slot alone:
// parameters of several slots that receive the same value cannot all share
// its location.
unsigned AllocatedCopies(const opt::Region& r,
                         const opt::NativeAllocation& plan,
                         unsigned from,
                         unsigned to,
                         bool unshared = false) {
  unsigned copies = 0;
  for (const auto& e : r.blocks[from].successors) {
    if (e.target != to) continue;
    for (unsigned s = 0; s < opt::kStateSlots; ++s) {
      const auto a = e.arguments[s], z = r.blocks[to].parameters[s];
      if (a == z || !plan.locations[a] || !plan.locations[z]) continue;
      if (unshared &&
          std::count(e.arguments.begin(), e.arguments.begin() + opt::kStateSlots, a) > 1)
        continue;
      const auto& x = *plan.locations[a];
      const auto& y = *plan.locations[z];
      if (Allocated(x) && Allocated(y) && !(x.kind == y.kind && x.index == y.index)) ++copies;
    }
  }
  return copies;
}

// trivial_parameters, with the production switches, on the lzma match
// finder's skip function as a function-level unit and without its epilogue
// at 0x124c0 (a unit an experimental tail split left, 2026-11-28). Without it
// that unit's byte loop swapped two values on both edges between header and
// body (encoding 28% slower than with the whole function). With it no edge
// into a block entered by that edge alone copies between registers or slots,
// except for values it passes to two slots (0x12444 mov w2, w4 and mov x3, x12).
TEST(RegisterAllocationQuality, TrivialParametersKeepTheirArgumentsLocations) {
  const uint64_t entries[]{0x124bc};
  for (size_t size : {std::size(kLzmaSkip), std::size(kLzmaSkip) - 4}) {
    SCOPED_TRACE(size);
    auto built = opt::BuildArm64Region(std::span(kLzmaSkip).first(size), 0x122e0, 256, {}, entries);
    ASSERT_TRUE(built.region);
    opt::Region region = *built.region;
    std::string error;
    ASSERT_TRUE(opt::SinkPureNodes(region, &error)) << error;
    std::vector<unsigned> incoming(region.blocks.size());
    unsigned header = 0, body = 0;
    for (unsigned b = 0; b < region.blocks.size(); ++b) {
      for (const auto& e : region.blocks[b].successors)
        if (e.target != opt::kInvalid) ++incoming[e.target];
      if (b < region.entry_count) continue;
      if (region.blocks[b].pc == 0x12418) header = b;
      if (region.blocks[b].pc == 0x12420) body = b;
    }
    ASSERT_TRUE(header && body);
    EXPECT_EQ(incoming[body], 1u);
    uint64_t weighted[2] = {};
    for (bool trivial : {false, true}) {
      SCOPED_TRACE(trivial);
      const opt::NativeAllocationOptions options{.coalesce_spill_slots = true,
                                                 .loop_frequency = true,
                                                 .george_coalescing = true,
                                                 .home_values = true,
                                                 .home_residency = true,
                                                 .call_return_frequency = true,
                                                 .trivial_parameters = trivial};
      auto plan = opt::AllocateNative(region, kGprsWithS, kVectors, options);
      ASSERT_TRUE(plan);
      for (unsigned snap = 0; snap < region.snapshots.size(); ++snap)
        EXPECT_TRUE(
            opt::LowerRecovery(region, snap, plan->locations, 1, 0, 4, {32, 32, plan->spill_bytes}))
            << "snapshot " << snap;
      const auto copies = CountEdgeCopies(region, *plan);
      weighted[trivial] = copies.weighted;
      char label[64];
      snprintf(label, sizeof(label), "lzma-skip %zu%s", size, trivial ? " trivial" : "");
      Print(label, copies);
      PrintHotEdges(label, region, *plan);
      const unsigned loop = AllocatedCopies(region, *plan, header, body) +
                            AllocatedCopies(region, *plan, body, header);
      printf("REGALLOC %s byte_loop_copies=%u\n", label, loop);
      if (!trivial) continue;
      EXPECT_EQ(loop, 0u);
      for (unsigned b = 0; b < region.blocks.size(); ++b)
        for (const auto& e : region.blocks[b].successors)
          if (e.target != opt::kInvalid && incoming[e.target] == 1)
            EXPECT_EQ(AllocatedCopies(region, *plan, b, e.target, true), 0u)
                << std::hex << region.blocks[b].pc << "->" << region.blocks[e.target].pc;
    }
    EXPECT_LT(weighted[1], weighted[0]);
  }
}

constexpr opt::NativeAllocationOptions kProductionOptions{.coalesce_spill_slots = true,
                                                          .loop_frequency = true,
                                                          .george_coalescing = true,
                                                          .home_values = true,
                                                          .home_residency = true,
                                                          .call_return_frequency = true,
                                                          .trivial_parameters = true};

// lazy_flags: a counted loop computes no flags. The SUBS in the loop is lazy
// in result form (the counter and #1); the loop's NZCV parameter is tagged,
// since the SUBS before the loop computes other flags; recovery records give
// NZCV as kFlags locations.
TEST(RegisterAllocationQuality, LazyFlagsTagTheCountedLoop) {
  // 0x1000 subs x1, x1, #0; 0x1004 ldr x2, [x0], #8; subs x1, x1, #1;
  // b.ne 0x1004; 0x1010 adds x3, x2, x1.
  const uint32_t words[]{0xf1000021, 0xf8408402, 0xf1000421, 0x54ffffc1, 0xab010043};
  auto built = opt::BuildArm64Region(words, 0x1000);
  ASSERT_TRUE(built.region);
  const auto& region = *built.region;
  auto options = kProductionOptions;
  options.lazy_flags = true;
  auto plan = opt::AllocateNative(region, kGprsWithS, kVectors, options);
  ASSERT_TRUE(plan);
  ASSERT_EQ(plan->lazy_flags.size(), region.values.size());
  unsigned loop = 0;
  for (unsigned b = region.entry_count; b < region.blocks.size(); ++b)
    if (region.blocks[b].pc == 0x1004) loop = b;
  ASSERT_TRUE(loop);
  const auto& block = region.blocks[loop];
  const auto& header = plan->lazy_flags[block.parameters[opt::kNzcvSlot]];
  ASSERT_TRUE(header);
  EXPECT_TRUE(header->tagged);
  EXPECT_TRUE(header->recipe.result_form);
  EXPECT_EQ(header->a.value, block.parameters[1]);
  EXPECT_EQ(header->b.value, opt::kInvalid);
  EXPECT_EQ(header->b.constant, 1u);
  unsigned producers = 0;
  for (const auto& n : block.nodes)
    if (n.op == opt::Op::kSubFlags) {
      ++producers;
      const auto& flags = plan->lazy_flags[n.output];
      ASSERT_TRUE(flags);
      EXPECT_FALSE(flags->tagged);
      EXPECT_TRUE(flags->recipe.result_form);
      EXPECT_EQ(plan->locations[n.output]->kind, LocationKind::kFlags);
    }
  EXPECT_EQ(producers, 1u);
  unsigned flags_records = 0;
  for (unsigned snap = 0; snap < region.snapshots.size(); ++snap) {
    auto record =
        opt::LowerRecovery(region, snap, plan->locations, 1, 0, 4, {32, 32, plan->spill_bytes});
    ASSERT_TRUE(record) << snap;
    flags_records += record->slots[opt::kNzcvSlot].kind == LocationKind::kFlags;
  }
  EXPECT_GT(flags_records, 0u);
}

// lazy_flags on the kernels' hot regions, with the production switches: every
// allocation and recovery record stays valid. Reports how many flag-setting
// nodes and NZCV parameters in loops (estimated frequency 8 or more) still
// keep NZCV as a number.
TEST(RegisterAllocationQuality, LazyFlagsOnKernels) {
  static const uint64_t kLzmaEntries[]{0x124bc};
  const struct {
    const char* name;
    std::span<const uint32_t> words;
    uint64_t pc;
    std::span<const uint64_t> entries;
  } kernels[] = {
      {"lu", kLuFactor, 0x6504, {}},
      {"fft", kFft, 0x608c, {}},
      {"fft-accumulate", kFftAccumulate, 0x5470, {}},
      {"sor", kSor, 0x6710, {}},
      {"montecarlo", kMonteCarlo, 0x6ae4, {}},
      {"sparse", kSparse, 0x67e0, {}},
      {"lzma-skip", kLzmaSkip, 0x122e0, kLzmaEntries},
  };
  for (const auto& kernel : kernels) {
    SCOPED_TRACE(kernel.name);
    auto built = opt::BuildArm64Region(kernel.words, kernel.pc, 256, {}, kernel.entries);
    ASSERT_TRUE(built.region);
    opt::Region region = *built.region;
    std::string error;
    ASSERT_TRUE(opt::SinkPureNodes(region, &error)) << error;
    auto options = kProductionOptions;
    options.lazy_flags = true;
    auto plan = opt::AllocateNative(region, kGprsWithS, kVectors, options);
    ASSERT_TRUE(plan);
    for (unsigned snap = 0; snap < region.snapshots.size(); ++snap)
      EXPECT_TRUE(
          opt::LowerRecovery(region, snap, plan->locations, 1, 0, 4, {32, 32, plan->spill_bytes}))
          << "snapshot " << snap;
    const auto frequency = opt::EstimateBlockFrequencies(region, true);
    unsigned flags = 0, lazy = 0, parameters = 0, tagged = 0, kept = 0;
    for (unsigned b = region.entry_count; b < region.blocks.size(); ++b) {
      if (frequency[b] < 8) continue;
      for (const auto& n : region.blocks[b].nodes)
        if (n.op == opt::Op::kSubFlags || n.op == opt::Op::kAddFlags ||
            n.op == opt::Op::kLogicalFlags) {
          ++flags;
          lazy += bool(plan->lazy_flags[n.output]);
        }
      const auto& p = plan->lazy_flags[region.blocks[b].parameters[opt::kNzcvSlot]];
      ++parameters;
      tagged += p && p->tagged;
      kept += !p;
    }
    printf("REGFLAGS %-16s loop flag nodes %u lazy %u; loop NZCV parameters %u tagged %u kept %u\n",
           kernel.name,
           flags,
           lazy,
           parameters,
           tagged,
           kept);
  }
}

TEST(RegisterAllocationQuality, SwitchesDisabledByDefaultAndKeyedSeparately) {
  LiteTranslateParams p;
  EXPECT_FALSE(p.enable_spill_slot_coalescing);
  EXPECT_FALSE(p.enable_callee_saved_gprs);
  EXPECT_FALSE(p.enable_loop_frequency_allocation);
  EXPECT_FALSE(p.enable_george_coalescing);
  EXPECT_FALSE(p.enable_sink_pure_nodes);
  EXPECT_FALSE(p.enable_trivial_parameters);
  EXPECT_FALSE(opt::NativeAllocationOptions{}.trivial_parameters);
  EXPECT_FALSE(p.enable_compact_branches);
  EXPECT_FALSE(p.enable_narrow_results);
  EXPECT_FALSE(p.enable_fp_memory_direct);
  EXPECT_FALSE(p.enable_lazy_flags);
  EXPECT_FALSE(p.enable_loop_alignment);
  EXPECT_FALSE(p.enable_dead_parameters);
  EXPECT_FALSE(p.enable_lazy_fp_upper);
  EXPECT_FALSE(p.enable_known_zero_upper);
  EXPECT_FALSE(p.enable_unread_destination);
  EXPECT_FALSE(p.enable_pc_relative_addresses);
  EXPECT_FALSE(opt::NativeAllocationOptions{}.pc_relative_addresses);
  EXPECT_FALSE(opt::NativeAllocationOptions{}.lazy_flags);
  for (auto member : {&LiteTranslateParams::enable_lazy_flags,
                      &LiteTranslateParams::enable_lazy_fp_upper,
                      &LiteTranslateParams::enable_known_zero_upper,
                      &LiteTranslateParams::enable_unread_destination,
                      &LiteTranslateParams::enable_pc_relative_addresses,
                      &LiteTranslateParams::enable_loop_alignment,
                      &LiteTranslateParams::enable_dead_parameters,
                      &LiteTranslateParams::enable_trivial_parameters,
                      &LiteTranslateParams::enable_compact_branches,
                      &LiteTranslateParams::enable_narrow_results,
                      &LiteTranslateParams::enable_fp_memory_direct}) {
    bool keyed = false;
    for (auto option : kLiteCodegenOptions2) keyed |= option == member;
    EXPECT_TRUE(keyed);
  }
  const std::array<bool LiteTranslateParams::*, 5> switches = {
      &LiteTranslateParams::enable_spill_slot_coalescing,
      &LiteTranslateParams::enable_callee_saved_gprs,
      &LiteTranslateParams::enable_loop_frequency_allocation,
      &LiteTranslateParams::enable_george_coalescing,
      &LiteTranslateParams::enable_sink_pure_nodes};
  for (auto member : switches) {
    bool keyed = false;
    for (auto option : kLiteCodegenOptions) keyed |= option == member;
    EXPECT_TRUE(keyed);
  }
}

}  // namespace
}  // namespace berberis
