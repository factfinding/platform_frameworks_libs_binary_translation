// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// Register allocation quality on real hot regions: counts the CFG edge copies
// that the unified backend's ParallelCopy has to emit, by kind, for different
// register banks. A memory-to-memory copy is a load plus a store on every
// traversal of its edge.
#include <array>
#include <cstdio>
#include <span>
#include <vector>

#include "gtest/gtest.h"

#include "berberis/lite_translator/lite_codegen_options.h"
#include "berberis/lite_translator/lite_translate_region.h"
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
};

bool InMemory(const ValueLocation& loc) {
  return loc.kind == LocationKind::kSpill || loc.kind == LocationKind::kHome;
}

EdgeCopies CountEdgeCopies(const opt::Region& r, const opt::NativeAllocation& plan) {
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
      }
    }
  return out;
}

void Print(const char* name, const EdgeCopies& c) {
  static const char* kEdge[] = {"entry", "forward", "back"};
  printf("REGALLOC %-24s spilled=%u spill_bytes=%u", name, c.spilled, c.spill_bytes);
  for (unsigned k = 0; k < 3; ++k)
    printf("  %s mem-mem=%u reg-mem=%u reg-reg=%u", kEdge[k], c.copies[k][0], c.copies[k][1],
           c.copies[k][2]);
  printf("\n");
}

unsigned MemoryCopies(const EdgeCopies& c) {
  return c.copies[1][0] + c.copies[2][0];
}

// Allocates `words` with 15/21 GPRs, each without and with spill slot
// coalescing, checks recovery lowering and returns the four edge-copy counts.
// Configurations: 15/21 GPRs, each without and with spill slot coalescing.
// The counts weigh every edge equally: sparse has fewer copies with 21 GPRs
// in every category, yet its hottest back edge gains two moves and the
// kernel runs ~10% slower (2026-11-14), so read them with edge frequency.
constexpr unsigned kConfigs = 4;
std::array<EdgeCopies, kConfigs> Measure(const char* name,
                                         std::span<const uint32_t> words,
                                         uint64_t pc) {
  std::array<EdgeCopies, kConfigs> results{};
  auto built = opt::BuildArm64Region(words, pc);
  EXPECT_TRUE(built.region) << name;
  if (!built.region) return results;
  printf("REGALLOC %s blocks=%zu values=%zu\n", name, built.region->blocks.size(),
         built.region->values.size());
  static const char* kConfig[kConfigs] = {"gprs15", "gprs15 coalesce", "gprs21",
                                          "gprs21 coalesce"};
  for (unsigned i = 0; i < kConfigs; ++i) {
    const std::span<const unsigned> gprs =
        i >= 2 ? std::span<const unsigned>(kGprsWithS) : std::span<const unsigned>(kGprs);
    const opt::NativeAllocationOptions options{.coalesce_spill_slots = (i & 1) != 0};
    auto plan = opt::AllocateNative(*built.region, gprs, kVectors, options);
    EXPECT_TRUE(plan) << name;
    if (!plan) continue;
    // Every snapshot must still lower to a valid recovery record.
    for (unsigned snap = 0; snap < built.region->snapshots.size(); ++snap)
      EXPECT_TRUE(opt::LowerRecovery(
          *built.region, snap, plan->locations, 1, 0, 4, {32, 32, plan->spill_bytes}))
          << name << " snapshot " << snap;
    results[i] = CountEdgeCopies(*built.region, *plan);
    char label[64];
    snprintf(label, sizeof(label), "%s %s", name, kConfig[i]);
    Print(label, results[i]);
  }
  // Coalescing only renames spill slots: it never adds spills or edge copies.
  EXPECT_EQ(results[1].spilled, results[0].spilled) << name;
  EXPECT_EQ(results[3].spilled, results[2].spilled) << name;
  EXPECT_LE(MemoryCopies(results[1]), MemoryCopies(results[0])) << name;
  EXPECT_LE(MemoryCopies(results[3]), MemoryCopies(results[2])) << name;
  return results;
}

TEST(RegisterAllocationQuality, LuFactorEdgeCopies) {
  auto lu = Measure("lu", kLuFactor, 0x6504);
  // The loop nest needs ~28 guest registers: 15 GPRs spill hundreds of block
  // parameters, and coalescing removes almost all memory-to-memory copies.
  EXPECT_LT(MemoryCopies(lu[1]) * 10, MemoryCopies(lu[0]));
  EXPECT_LT(lu[2].spilled, lu[0].spilled);
}

TEST(RegisterAllocationQuality, OtherHotRegionsDoNotRegress) {
  Measure("fft", kFft, 0x608c);
  Measure("fft-accumulate", kFftAccumulate, 0x5470);
  Measure("sor", kSor, 0x6710);
  Measure("montecarlo", kMonteCarlo, 0x6ae4);
  Measure("sparse", kSparse, 0x67e0);
}

TEST(RegisterAllocationQuality, SwitchesDisabledByDefaultAndKeyedSeparately) {
  LiteTranslateParams p;
  EXPECT_FALSE(p.enable_spill_slot_coalescing);
  EXPECT_FALSE(p.enable_callee_saved_gprs);
  bool coalescing_keyed = false, callee_saved_keyed = false;
  for (auto member : kLiteCodegenOptions) {
    coalescing_keyed |= member == &LiteTranslateParams::enable_spill_slot_coalescing;
    callee_saved_keyed |= member == &LiteTranslateParams::enable_callee_saved_gprs;
  }
  EXPECT_TRUE(coalescing_keyed);
  EXPECT_TRUE(callee_saved_keyed);
}

}  // namespace
}  // namespace berberis
