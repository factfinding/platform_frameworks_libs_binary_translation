// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// enable_native_fp must match the exact unified path (itself validated against
// independent QEMU oracles) bit for bit, except FPSR.UFC under default FZ/DN/AH
// where host tininess-after-rounding detection is the documented deviation.
// FZ, DN and AH must fall back to the exact path with no difference at all.
#include <cstdint>
#include <cstring>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_codegen_options.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

struct Form {
  const char* name;
  uint32_t word;
};
constexpr Form kForms[] = {
    {"fadd s0, s1, s2", 0x1e222820},
    {"fadd d0, d1, d2", 0x1e622820},
    {"fsub s0, s1, s2", 0x1e223820},
    {"fsub d0, d1, d2", 0x1e623820},
    {"fmul s0, s1, s2", 0x1e220820},
    {"fmul d0, d1, d2", 0x1e620820},
    {"fdiv s0, s1, s2", 0x1e221820},
    {"fdiv d0, d1, d2", 0x1e621820},
    {"fsqrt s0, s1", 0x1e21c020},
    {"fsqrt d0, d1", 0x1e61c020},
    {"fmaxnm s0, s1, s2", 0x1e226820},
    {"fmaxnm d0, d1, d2", 0x1e626820},
    {"fminnm s0, s1, s2", 0x1e227820},
    {"fminnm d0, d1, d2", 0x1e627820},
    {"fmax s0, s1, s2", 0x1e224820},
    {"fmax d0, d1, d2", 0x1e624820},
    {"fmin s0, s1, s2", 0x1e225820},
    {"fmin d0, d1, d2", 0x1e625820},
    {"fabs s0, s1", 0x1e20c020},
    {"fneg d0, d1", 0x1e614020},
    {"fmadd s0, s1, s2, s3", 0x1f020c20},
    {"fmadd d0, d1, d2, d3", 0x1f420c20},
    {"fmsub s0, s1, s2, s3", 0x1f028c20},
    {"fmsub d0, d1, d2, d3", 0x1f428c20},
    {"fnmadd s0, s1, s2, s3", 0x1f220c20},
    {"fnmadd d0, d1, d2, d3", 0x1f620c20},
    {"fnmsub s0, s1, s2, s3", 0x1f228c20},
    {"fnmsub d0, d1, d2, d3", 0x1f628c20},
    {"fmls v0.4s, v1.4s, v2.4s", 0x4ea2cc20},
    {"fmls v0.2d, v1.2d, v2.2d", 0x4ee2cc20},
    {"fmls v0.2s, v1.2s, v2.2s", 0x0ea2cc20},
    {"fmls v0.4s, v1.4s, v2.s[1]", 0x4fa25020},
    {"fmul s0, s1, v2.s[1]", 0x5fa29020},
    {"fadd v0.4s, v1.4s, v2.4s", 0x4e22d420},
    {"fadd v0.2d, v1.2d, v2.2d", 0x4e62d420},
    {"fadd v0.2s, v1.2s, v2.2s", 0x0e22d420},
    {"fsub v0.4s, v1.4s, v2.4s", 0x4ea2d420},
    {"fmul v0.4s, v1.4s, v2.4s", 0x6e22dc20},
    {"fmul v0.2d, v1.2d, v2.2d", 0x6e62dc20},
    {"fdiv v0.4s, v1.4s, v2.4s", 0x6e22fc20},
    {"fdiv v0.2d, v1.2d, v2.2d", 0x6e62fc20},
    {"fsqrt v0.4s, v1.4s", 0x6ea1f820},
    {"fsqrt v0.2d, v1.2d", 0x6ee1f820},
    {"fmaxnm v0.4s, v1.4s, v2.4s", 0x4e22c420},
    {"fmaxnm v0.2d, v1.2d, v2.2d", 0x4e62c420},
    {"fminnm v0.4s, v1.4s, v2.4s", 0x4ea2c420},
    {"fmax v0.4s, v1.4s, v2.4s", 0x4e22f420},
    {"fmin v0.2d, v1.2d, v2.2d", 0x4ee2f420},
    {"fmla v0.4s, v1.4s, v2.4s", 0x4e22cc20},
    {"fmla v0.2d, v1.2d, v2.2d", 0x4e62cc20},
    {"fmla v0.2s, v1.2s, v2.2s", 0x0e22cc20},
    {"fmla v0.4s, v1.4s, v2.s[3]", 0x4fa21820},
    {"fmul v0.2d, v1.2d, v2.d[1]", 0x4fc29820},
    {"fabs v0.4s, v1.4s", 0x4ea0f820},
    {"fneg v0.2d, v1.2d", 0x6ee0f820},
    {"fcmp s1, s2", 0x1e222020},
    {"fcmp d1, d2", 0x1e622020},
    {"fcmpe s1, s2", 0x1e222030},
    {"fcmpe d1, d2", 0x1e622030},
    {"fcmp s1, #0.0", 0x1e202028},
    {"fcmpe d1, #0.0", 0x1e602038},
    {"fcvtzs w0, s1", 0x1e380020},
    {"fcvtzs x0, d1", 0x9e780020},
    {"fcvtzs x0, s1", 0x9e380020},
    {"fcvtzs w0, d1", 0x1e780020},
    {"fcvtns w0, s1", 0x1e200020},
    {"fcvtps x0, d1", 0x9e680020},
    {"fcvtms w0, d1", 0x1e700020},
    {"fcvtns x0, d1", 0x9e600020},
    {"scvtf s0, w1", 0x1e220020},
    {"scvtf d0, x1", 0x9e620020},
    {"scvtf s0, x1", 0x9e220020},
    {"scvtf d0, w1", 0x1e620020},
    {"ucvtf s0, w1", 0x1e230020},
    {"ucvtf d0, w1", 0x1e630020},
    {"fcvt d0, s1", 0x1e22c020},
    {"fcvt s0, d1", 0x1e624020},
    {"fcvtzu w0, s1", 0x1e390020},
    {"fcvtzu x0, d1", 0x9e790020},
    {"fcvtzs v0.4s, v1.4s", 0x4ea1b820},
    {"fcvtzs v0.2d, v1.2d", 0x4ee1b820},
    {"fcvtzs v0.2s, v1.2s", 0x0ea1b820},
    {"fcvtns v0.4s, v1.4s", 0x4e21a820},
    {"fcvtms v0.2d, v1.2d", 0x4e61b820},
    {"fcvtzu v0.4s, v1.4s", 0x6ea1b820},
    {"fcvtzu v0.2d, v1.2d", 0x6ee1b820},
    {"scvtf v0.4s, v1.4s", 0x4e21d820},
    {"scvtf v0.2d, v1.2d", 0x4e61d820},
    {"scvtf v0.2s, v1.2s", 0x0e21d820},
    {"ucvtf v0.4s, v1.4s", 0x6e21d820},
    {"ucvtf v0.2d, v1.2d", 0x6e61d820},
    {"fcvtzs s0, s1", 0x5ea1b820},
    {"scvtf d0, d1", 0x5e61d820},
    {"faddp v0.4s, v1.4s, v2.4s", 0x6e22d420},
    {"faddp v0.2d, v1.2d, v2.2d", 0x6e62d420},
    {"faddp v0.2s, v1.2s, v2.2s", 0x2e22d420},
    {"faddp s0, v1.2s", 0x7e30d820},
    {"faddp d0, v1.2d", 0x7e70d820},
    {"fmaxnmp v0.4s, v1.4s, v2.4s", 0x6e22c420},
    {"fminp v0.2d, v1.2d, v2.2d", 0x6ee2f420},
    {"fmaxp s0, v1.2s", 0x7e30f820},
    {"fmaxnmv s0, v1.4s", 0x6e30c820},
    {"fminv s0, v1.4s", 0x6eb0f820},
    {"fmaxv s0, v1.4s", 0x6e30f820},
};

uint64_t g_rng;
uint64_t Next() {
  g_rng ^= g_rng >> 12;
  g_rng ^= g_rng << 25;
  g_rng ^= g_rng >> 27;
  return g_rng * 0x2545F4914F6CDD1DULL;
}
constexpr uint32_t kSpecialS[] = {0x00000000, 0x80000000, 0x00000001, 0x807fffff, 0x00800000,
                                  0x00800001, 0x7f7fffff, 0x7f800000, 0xff800000, 0x7fc00000,
                                  0x7fc00001, 0xffffffff, 0x7f800001, 0x7fbfffff, 0x3f800000,
                                  0xbf800000, 0x00400000, 0x01000000, 0x33800000, 0x4f000000};
constexpr uint64_t kSpecialD[] = {
    0x0ULL, 0x8000000000000000ULL, 0x1ULL, 0x000fffffffffffffULL, 0x0010000000000000ULL,
    0x0010000000000001ULL, 0x7fefffffffffffffULL, 0x7ff0000000000000ULL,
    0xfff0000000000000ULL, 0x7ff8000000000000ULL, 0x7ff8000000000001ULL,
    0x7ff0000000000001ULL, 0x7ff7ffffffffffffULL, 0x3ff0000000000000ULL,
    0xbff0000000000000ULL, 0x0008000000000000ULL, 0x3ca0000000000000ULL};
uint64_t Value(bool single) {
  const uint64_t r = Next();
  const uint64_t b = Next();
  switch (r & 7) {
    case 0:
    case 1:
    case 2:
      return single ? kSpecialS[(r >> 8) % std::size(kSpecialS)]
                    : kSpecialD[(r >> 8) % std::size(kSpecialD)];
    case 3:
    case 4: {  // Exponents near the subnormal and overflow edges.
      const unsigned edge = (r >> 3) & 1;
      if (single)
        return ((b >> 40) & 0x80000000u) | ((edge ? 252 + (r >> 5) % 4 : (r >> 5) % 4) << 23) |
               (b & 0x7fffff);
      return (b & 0x8000000000000000ULL) |
             (uint64_t(edge ? 2044 + (r >> 5) % 4 : (r >> 5) % 4) << 52) |
             (b & 0xfffffffffffffULL);
    }
    case 5:  // NaN with random payload.
      return single ? (((b >> 40) & 0x80000000u) | 0x7f800000u | ((b & 0x7fffff) | 1))
                    : ((b & 0x8000000000000000ULL) | 0x7ff0000000000000ULL |
                       ((b & 0xfffffffffffffULL) | 1));
    default:
      return single ? (b & 0xffffffffu) : b;
  }
}
__uint128_t Vector(bool single) {
  __uint128_t v = 0;
  for (unsigned lane = 0; lane < (single ? 4u : 2u); ++lane)
    v |= __uint128_t{Value(single)} << (lane * (single ? 32 : 64));
  return v;
}
bool IsDouble(const char* name) {
  if (strstr(name, ".2d") || strstr(name, ".d[")) return true;
  if (strstr(name, "fcvt ") || strstr(name, "cvtf")) return strstr(name, ", d1") != nullptr;
  return strstr(name, " d0") || strstr(name, " d1");
}
// Integer operands for SCVTF/UCVTF: edge values and mixed magnitudes.
uint64_t IntegerValue() {
  constexpr uint64_t kEdges[] = {0,          1,          ~0ULL,      0x7fffffffULL,
                                 0x80000000, 0xffffffff, 1ULL << 63, (1ULL << 63) - 1,
                                 0x1000001,  0x20000000000001ULL};
  const uint64_t r = Next();
  if ((r & 3) == 0) return kEdges[(r >> 2) % std::size(kEdges)];
  return Next() >> ((r >> 8) & 63);
}
size_t CompileWords(const std::vector<uint32_t>& body,
                    bool native_fp,
                    bool lazy_fpsr,
                    MachineCode& code,
                    std::vector<uint32_t>& words) {
  InitHostEntries();
  words = body;
  for (unsigned i = 0; i < 3; ++i) words.push_back(0xd503201f);
  LiteTranslateParams p;
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  p.enable_unified_native = true;
  p.enable_forward_links = true;
  p.enable_native_fp = native_fp;
  p.enable_lazy_fpsr = lazy_fpsr;
  // Shared-helper sharing depends on process history (first sighting stays
  // local), which would bias the size comparison by compile order.
  p.enable_shared_fp_helpers = false;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  TranslationMetrics m;
  p.metrics = &m;
  auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p);
  EXPECT_TRUE(ok);
  EXPECT_EQ(end, p.end_pc);
  EXPECT_EQ(m.unified_native_regions, 1u);
  return code.install_size();
}
size_t Compile(uint32_t word, bool native_fp, MachineCode& code, std::vector<uint32_t>& words,
               bool lazy_fpsr = false) {
  return CompileWords({word}, native_fp, lazy_fpsr, code, words);
}
void Execute(HostCodeAddr code, const std::vector<uint32_t>& words, ThreadState& state) {
  // ExecuteGuest/GetDispatchAddress reconcile host Flags with guest FPSR before
  // generated code runs; test-framework FP code may leave arbitrary Flags.
  asm volatile("movgr2fcsr $fcsr2, $zero" ::: "memory");
  state.cpu.insn_addr = ToGuestAddr(words.data());
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(code));
}

void MatchesExactPath(bool lazy_fpsr) {
  // RN, RP, RM, RZ use the native path; FZ, DN, AH and FZ|DN must fall back.
  constexpr uint32_t kFpcr[] = {0,         0x00400000, 0x00800000, 0x00c00000,
                                0x01000000, 0x02000000, 0x00000002, 0x03000000};
  size_t native_bytes = 0, exact_bytes = 0;
  uint64_t ufc_only = 0, executions = 0;
  for (const auto& form : kForms) {
    SCOPED_TRACE(form.name);
    MachineCode native_code, exact_code;
    std::vector<uint32_t> native_words, exact_words;
    const size_t native_size = Compile(form.word, true, native_code, native_words, lazy_fpsr);
    const size_t exact_size = Compile(form.word, false, exact_code, exact_words);
    native_bytes += native_size;
    exact_bytes += exact_size;
    printf("NATIVE_FP_SIZE %-32s native=%zu exact=%zu\n", form.name, native_size, exact_size);
    ScopedExecRegion native(&native_code), exact(&exact_code);
    const bool single = !IsDouble(form.name);
    g_rng = 0x9E3779B97F4A7C15ULL ^ form.word;
    for (uint32_t fpcr : kFpcr) {
      const bool fallback = (fpcr & 0x03000003) != 0;
      for (unsigned i = 0; i < 2048; ++i) {
        ThreadState expected{}, actual{};
        for (unsigned reg = 0; reg < 4; ++reg) expected.cpu.v[reg] = Vector(single);
        for (unsigned reg = 0; reg < 4; ++reg) expected.cpu.x[reg] = IntegerValue();
        expected.cpu.x[5] = 0x1234;
        expected.cpu.flags = 0xb;
        expected.cpu.cached_fpcr = fpcr;
        expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
        actual.cpu = expected.cpu;
        Execute(exact.GetHostCodeAddr(), exact_words, expected);
        Execute(native.GetHostCodeAddr(), native_words, actual);
        ++executions;
        for (unsigned reg = 0; reg < 4; ++reg)
          ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg])
              << "reg v" << reg << " fpcr=" << std::hex << fpcr << " in v1="
              << uint64_t(expected.cpu.v[1]);
        for (unsigned reg = 0; reg < 8; ++reg)
          ASSERT_EQ(actual.cpu.x[reg], expected.cpu.x[reg]) << "x" << reg << " fpcr=" << std::hex
                                                            << fpcr << " v1=" << uint64_t(expected.cpu.v[1]);
        ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
        ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
        // Separate translations live at different guest addresses.
        ASSERT_EQ(actual.cpu.insn_addr - ToGuestAddr(native_words.data()),
                  expected.cpu.insn_addr - ToGuestAddr(exact_words.data()));
        const uint32_t diff = actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr;
        if (fallback) {
          ASSERT_EQ(diff, 0u) << "fallback FPSR fpcr=" << std::hex << fpcr;
        } else {
          ASSERT_EQ(diff & ~0x8u, 0u) << "FPSR beyond UFC fpcr=" << std::hex << fpcr
                                      << " exact=" << expected.cpu.emulated_fpsr
                                      << " native=" << actual.cpu.emulated_fpsr;
          ufc_only += diff != 0;
        }
      }
    }
  }
  ::testing::Test::RecordProperty("native_bytes", native_bytes);
  ::testing::Test::RecordProperty("exact_bytes", exact_bytes);
  ::testing::Test::RecordProperty("ufc_only_differences", ufc_only);
  ::testing::Test::RecordProperty("executions", executions);
  printf("NATIVE_FP forms=%zu executions=%llu ufc_only=%llu bytes native=%zu exact=%zu\n",
         std::size(kForms), (unsigned long long)executions, (unsigned long long)ufc_only,
         native_bytes, exact_bytes);
}

TEST(NativeFpTest, MatchesExactPathExceptDocumentedUfc) { MatchesExactPath(false); }
TEST(NativeFpTest, LazyFpsrMatchesExactPathExceptDocumentedUfc) { MatchesExactPath(true); }

// Multi-instruction regions: lazy FPSR must accumulate exceptions across
// operations, honor MSR FPSR clearing and MSR FPCR mode changes inside the
// region, and keep exact per-operation FPSR where MRS FPSR observes it.
TEST(NativeFpTest, LazyFpsrSequencesMatchExactPath) {
  const std::vector<std::vector<uint32_t>> sequences = {
      {0x1e222820, 0x1e220803, 0x1e251824, 0x1e21c0e6},  // fadd, fmul, fdiv, fsqrt
      {0x1e222820, 0xd51b443f, 0x1e220803},              // fadd, msr fpsr xzr, fmul
      {0x1e222820, 0xd53b4420, 0x1e220803},              // fadd, mrs x0 fpsr, fmul
      {0x1e222820, 0xd51b4401, 0x1e220803, 0x1e251824},  // fadd, msr fpcr x1, fmul, fdiv
      {0x4e22cc28, 0x1e222030, 0x1e6b2949},              // fmla 4s, fcmpe, fadd d
  };
  uint64_t ufc_only = 0;
  for (unsigned index = 0; index < sequences.size(); ++index) {
    SCOPED_TRACE(testing::Message() << "sequence " << index);
    MachineCode lazy_code, exact_code;
    std::vector<uint32_t> lazy_words, exact_words;
    CompileWords(sequences[index], true, true, lazy_code, lazy_words);
    CompileWords(sequences[index], false, false, exact_code, exact_words);
    ScopedExecRegion lazy(&lazy_code), exact(&exact_code);
    g_rng = 0x51ED270B ^ index;
    for (unsigned i = 0; i < 20000; ++i) {
      ThreadState expected{}, actual{};
      for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(reg != 9 && reg < 10);
      expected.cpu.v[10] = Vector(false);
      expected.cpu.v[11] = Vector(false);
      // MSR FPCR source: RN/RP/RM/RZ, occasionally FZ to force the exact path.
      constexpr uint32_t kModes[] = {0, 0x00400000, 0x00800000, 0x00c00000, 0x01000000};
      expected.cpu.x[1] = kModes[Next() % std::size(kModes)];
      expected.cpu.flags = 0xb;
      expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
      actual.cpu = expected.cpu;
      Execute(exact.GetHostCodeAddr(), exact_words, expected);
      Execute(lazy.GetHostCodeAddr(), lazy_words, actual);
      for (unsigned reg = 0; reg < 12; ++reg)
        ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]) << "v" << reg << " sample " << i;
      ASSERT_EQ(actual.cpu.x[0], expected.cpu.x[0]) << "MRS FPSR value, sample " << i;
      ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
      ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
      const uint32_t diff = actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr;
      ASSERT_EQ(diff & ~0x8u, 0u) << std::hex << "exact=" << expected.cpu.emulated_fpsr
                                  << " lazy=" << actual.cpu.emulated_fpsr << " sample " << std::dec
                                  << i;
      ufc_only += diff != 0;
    }
  }
  RecordProperty("ufc_only_differences", ufc_only);
  printf("LAZY_FPSR_SEQUENCES ufc_only=%llu\n", (unsigned long long)ufc_only);
}

TEST(NativeFpTest, DisabledByDefaultAndKeyedSeparately) {
  LiteTranslateParams p;
  EXPECT_FALSE(p.enable_native_fp);
  EXPECT_FALSE(p.enable_lazy_fpsr);
  // Persistent JIT records and AOT artifacts must not mix native/exact code.
  bool keyed = false;
  bool lazy_keyed = false;
  for (auto member : kLiteCodegenOptions) {
    keyed |= member == &LiteTranslateParams::enable_native_fp;
    lazy_keyed |= member == &LiteTranslateParams::enable_lazy_fpsr;
  }
  EXPECT_TRUE(keyed);
  EXPECT_TRUE(lazy_keyed);
}

}  // namespace
}  // namespace berberis
