// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// enable_native_fp must match the exact unified path (itself validated against
// independent QEMU oracles) bit for bit, except FPSR.UFC under default FZ/DN/AH
// where host tininess-after-rounding detection is the documented deviation.
// FZ, DN and AH must fall back to the exact path with no difference at all.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_codegen_options.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/translation_diagnostics.h"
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
// Extra switches for CompileWords (kLiteCodegenOptions2 and later), set
// for the scope of one test.
LiteTranslateParams* g_extra_switches = nullptr;
struct ScopedSwitches {
  explicit ScopedSwitches(LiteTranslateParams* p) { g_extra_switches = p; }
  ~ScopedSwitches() { g_extra_switches = nullptr; }
};
// Code-size diagnostics for CompileWords, set for the scope of one compile.
TranslationDiagnostics* g_diagnostics = nullptr;
size_t CompileWords(const std::vector<uint32_t>& body,
                    bool native_fp,
                    bool lazy_fpsr,
                    MachineCode& code,
                    std::vector<uint32_t>& words,
                    bool result_insert = false,
                    bool lbt_across_fp = false,
                    bool fpcr_flag = false,
                    bool special_fallback = false,
                    bool eager_fp_environment = false,
                    bool bitwise_skip_fcsr = false,
                    bool chained_fp_mode = false,
                    bool deferred_fpsr_flags = false,
                    bool native_fz = false,
                    bool fz_guard_sharing = false,
                    bool fz_ignore = false,
                    bool unified = true,
                    bool fast_nan = false,
                    bool native_fp_step = false,
                    bool fast_estimate = false) {
  InitHostEntries();
  words = body;
  for (unsigned i = 0; i < 3; ++i) words.push_back(0xd503201f);
  LiteTranslateParams p;
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  p.enable_unified_native = unified;
  p.enable_forward_links = true;
  p.enable_native_fp = native_fp;
  p.enable_lazy_fpsr = lazy_fpsr;
  p.enable_fp_result_insert = result_insert;
  p.enable_lbt_across_fp = lbt_across_fp;
  p.enable_fpcr_flag = fpcr_flag;
  p.enable_fp_special_fallback = special_fallback;
  p.enable_eager_fp_environment = eager_fp_environment;
  p.enable_bitwise_fp_skip_fcsr = bitwise_skip_fcsr;
  p.enable_chained_fp_mode = chained_fp_mode;
  p.enable_deferred_fpsr_flags = deferred_fpsr_flags;
  p.enable_native_fz = native_fz;
  p.enable_fz_guard_sharing = fz_guard_sharing;
  p.enable_fz_ignore = fz_ignore;
  p.enable_fast_nan = fast_nan;
  p.enable_native_fp_step = native_fp_step;
  p.enable_fast_estimate = fast_estimate;
  if (g_extra_switches) {
    for (auto member : kLiteCodegenOptions2) p.*member = g_extra_switches->*member;
  }
  p.diagnostics = g_diagnostics;
  // Shared-helper sharing depends on process history (first sighting stays
  // local), which would bias the size comparison by compile order.
  p.enable_shared_fp_helpers = false;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  TranslationMetrics m;
  p.metrics = &m;
  auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p);
  EXPECT_TRUE(ok);
  EXPECT_EQ(end, p.end_pc);
  EXPECT_EQ(m.unified_native_regions, unified ? 1u : 0u);
  return code.install_size();
}
size_t Compile(uint32_t word, bool native_fp, MachineCode& code, std::vector<uint32_t>& words,
               bool lazy_fpsr = false, bool result_insert = false, bool fpcr_flag = false,
               bool special_fallback = false) {
  return CompileWords({word}, native_fp, lazy_fpsr, code, words, result_insert, false, fpcr_flag,
                      special_fallback);
}
// Like Execute(), but leaves the caller's FCSR (mode and Flags) in place.
void ExecuteKeepingFcsr(ThreadState& state, HostCodeAddr code, const std::vector<uint32_t>& words) {
  asm volatile("movgr2fcsr $fcsr2, $zero" ::: "memory");
  state.cpu.insn_addr = ToGuestAddr(words.data());
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(code));
}
void Execute(HostCodeAddr code, const std::vector<uint32_t>& words, ThreadState& state) {
  // ExecuteGuest/GetDispatchAddress reconcile host Flags with guest FPSR before
  // generated code runs; test-framework FP code may leave arbitrary Flags.
  asm volatile("movgr2fcsr $fcsr2, $zero" ::: "memory");
  state.cpu.insn_addr = ToGuestAddr(words.data());
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(code));
}

void MatchesExactPath(bool lazy_fpsr,
                      bool result_insert = false,
                      bool fpcr_flag = false,
                      bool special_fallback = false) {
  // RN, RP, RM, RZ use the native path; FZ, DN, AH and FZ|DN must fall back.
  constexpr uint32_t kFpcr[] = {0,         0x00400000, 0x00800000, 0x00c00000,
                                0x01000000, 0x02000000, 0x00000002, 0x03000000};
  size_t native_bytes = 0, exact_bytes = 0;
  uint64_t ufc_only = 0, executions = 0;
  for (const auto& form : kForms) {
    SCOPED_TRACE(form.name);
    MachineCode native_code, exact_code;
    std::vector<uint32_t> native_words, exact_words;
    const size_t native_size = Compile(form.word, true, native_code, native_words, lazy_fpsr,
                                       result_insert, fpcr_flag, special_fallback);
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
TEST(NativeFpTest, ResultInsertMatchesExactPathExceptDocumentedUfc) {
  MatchesExactPath(false, true);
}
TEST(NativeFpTest, LazyResultInsertMatchesExactPathExceptDocumentedUfc) {
  MatchesExactPath(true, true);
}
// The FZ/DN/AH entries of kFpcr check that the prologue flag routes every
// operation to the exact path.
TEST(NativeFpTest, FpcrFlagMatchesExactPathExceptDocumentedUfc) {
  MatchesExactPath(true, true, true);
}
// enable_fp_special_fallback: under FZ, DN and FZ|DN the guarded lowering runs
// (AH still takes the exact leaf). kFpcr's fallback entries require FPSR to be
// bit-identical, so a lazy region must drop the host Flags of guarded attempts
// that subnormal or NaN inputs/results send to the exact leaf. Both ways of
// testing FPCR at exits are covered: the $s6 flag and a reload from home.
TEST(NativeFpTest, SpecialFallbackMatchesExactPath) { MatchesExactPath(false, true, true, true); }
TEST(NativeFpTest, LazySpecialFallbackMatchesExactPath) {
  MatchesExactPath(true, true, true, true);
}
TEST(NativeFpTest, LazySpecialFallbackWithoutFlagMatchesExactPath) {
  MatchesExactPath(true, true, false, true);
}

// Multi-instruction regions: lazy FPSR must accumulate exceptions across
// operations, honor MSR FPSR clearing and MSR FPCR mode changes inside the
// region, and keep exact per-operation FPSR where MRS FPSR observes it.
// The later sequences keep results in allocated registers and then read the
// whole register with a 4S/2D operation, so any upper bits left set by the
// scalar, 64-bit vector, conversion or pairwise result write would show.
void SequencesMatchExactPath(bool result_insert,
                             bool fpcr_flag = false,
                             bool special_fallback = false) {
  const std::vector<std::vector<uint32_t>> sequences = {
      {0x1e222820, 0x1e220803, 0x1e251824, 0x1e21c0e6},  // fadd, fmul, fdiv, fsqrt
      {0x1e222820, 0xd51b443f, 0x1e220803},              // fadd, msr fpsr xzr, fmul
      {0x1e222820, 0xd53b4420, 0x1e220803},              // fadd, mrs x0 fpsr, fmul
      {0x1e222820, 0xd51b4401, 0x1e220803, 0x1e251824},  // fadd, msr fpcr x1, fmul, fdiv
      {0x4e22cc28, 0x1e222030, 0x1e6b2949},              // fmla 4s, fcmpe, fadd d
      // fadd s0,s1,s2; fmul s0,s0,s3; fadd s0,s0,s1; fadd v4.4s,v0.4s,v5.4s
      {0x1e222820, 0x1e230800, 0x1e212800, 0x4e25d404},
      // fadd d9,d10,d11; fmul d9,d9,d10; fadd v6.2d,v9.2d,v7.2d
      {0x1e6b2949, 0x1e6a0929, 0x4e67d526},
      // fmul v4.4s,v1.4s,v2.4s; fadd v4.4s,v4.4s,v3.4s; fadd v5.4s,v4.4s,v4.4s
      {0x6e22dc24, 0x4e23d484, 0x4e24d485},
      // fadd v4.2s,v1.2s,v2.2s; fadd v5.4s,v4.4s,v3.4s
      {0x0e22d424, 0x4e23d485},
      // scvtf s0,w1; faddp s6,v1.2s; fadd v4.4s,v0.4s,v6.4s
      {0x1e220020, 0x7e30d826, 0x4e26d404},
      // fsqrt s7,s7; fabs s7,s7; fneg s8,s7; fadd v4.4s,v7.4s,v8.4s
      {0x1e21c0e7, 0x1e20c0e7, 0x1e2140e8, 0x4e28d4e4},
  };
  uint64_t ufc_only = 0;
  for (unsigned index = 0; index < sequences.size(); ++index) {
    SCOPED_TRACE(testing::Message() << "sequence " << index);
    MachineCode lazy_code, exact_code;
    std::vector<uint32_t> lazy_words, exact_words;
    CompileWords(sequences[index], true, true, lazy_code, lazy_words, result_insert, false,
                 fpcr_flag, special_fallback);
    CompileWords(sequences[index], false, false, exact_code, exact_words);
    ScopedExecRegion lazy(&lazy_code), exact(&exact_code);
    g_rng = 0x51ED270B ^ index;
    // With the fallback, also enter with FZ, DN, FZ|DN and AH in FPCR.
    constexpr uint32_t kEntryFpcr[] = {0, 0x01000000, 0x02000000, 0x03000000, 0x00000002};
    const unsigned entries = special_fallback ? std::size(kEntryFpcr) : 1;
    for (unsigned i = 0; i < 20000 * entries; ++i) {
      ThreadState expected{}, actual{};
      expected.cpu.cached_fpcr = kEntryFpcr[i % entries];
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
  ::testing::Test::RecordProperty("ufc_only_differences", ufc_only);
  printf("LAZY_FPSR_SEQUENCES insert=%d ufc_only=%llu\n", result_insert,
         (unsigned long long)ufc_only);
}

TEST(NativeFpTest, LazyFpsrSequencesMatchExactPath) { SequencesMatchExactPath(false); }
TEST(NativeFpTest, ResultInsertSequencesMatchExactPath) { SequencesMatchExactPath(true); }
// Sequence 3 writes FPCR (sometimes FZ) mid-region: the flag must follow it.
TEST(NativeFpTest, FpcrFlagSequencesMatchExactPath) { SequencesMatchExactPath(true, true); }
// Sequences under a special entry FPCR take the guarded lowering; sequence 3
// also switches FPCR mid-region, which keeps that region out of lazy mode.
TEST(NativeFpTest, SpecialFallbackSequencesMatchExactPath) {
  SequencesMatchExactPath(true, true, true);
}

// berberis.lazy_fp_upper: every form as a region of its own, whose result the
// exit must write with its upper part clear.
TEST(NativeFpTest, LazyFpUpperMatchesExactPath) {
  LiteTranslateParams extra;
  extra.enable_lazy_fp_upper = true;
  ScopedSwitches scoped(&extra);
  MatchesExactPath(true, true, true, true);
}

// berberis.lazy_fp_upper: scalar results and S/D loads that may keep a stale
// upper part in their registers, then every kind of reader: scalar chains, a
// 2D operation, a 128-bit store, FMOV to a GPR, a D read of an S result, an
// indexed operand, a loop that carries the value, a side exit, and the exit.
// Compared with the exact path, memory included; the body must also shrink.
TEST(NativeFpTest, LazyFpUpperSequencesMatchExactPath) {
  const std::vector<std::vector<uint32_t>> sequences = {
      // fmul d2,d0,d0; fmul d3,d2,d1; fadd d3,d3,d4; fmadd d0,d3,d2,d0; fsub d5,d0,d3
      {0x1e600802, 0x1e610843, 0x1e642863, 0x1f420060, 0x1e633805},
      // fadd d0,d1,d2; fadd v3.2d,v0.2d,v4.2d
      {0x1e622820, 0x4e64d403},
      // fmul d0,d1,d2; str q0,[x6]; fadd d1,d0,d0
      {0x1e620820, 0x3d8000c0, 0x1e602801},
      // fadd d0,d1,d2; fmov x9,d0; fadd d3,d0,d0
      {0x1e622820, 0x9e660009, 0x1e602803},
      // fadd s0,s1,s2; fadd d3,d0,d4
      {0x1e222820, 0x1e642803},
      // fadd d2,d3,d4; fmul d0,d1,v2.d[1]
      {0x1e642862, 0x5fc29820},
      // ldr d0,[x6]; ldr s1,[x6,#8]; fadd d2,d0,d0; fadd s3,s1,s1;
      // str d2,[x6,#16]; str s3,[x6,#24]; str q1,[x6,#32]
      {0xfd4000c0, 0xbd4008c1, 0x1e602802, 0x1e212823, 0xfd0008c2, 0xbd0018c3, 0x3d8008c1},
      // mov w9,#3; loop: fadd d0,d0,d1; subs w9,w9,#1; b.ne loop; fmul d2,d0,d0
      {0x52800069, 0x1e612800, 0x71000529, 0x54ffffc1, 0x1e600802},
      // The same with an S sum, read whole after the loop:
      // mov w9,#3; loop: fadd s0,s0,s1; subs; b.ne loop; fadd v2.4s,v0.4s,v1.4s
      {0x52800069, 0x1e212800, 0x71000529, 0x54ffffc1, 0x4e21d402},
      // A sum that starts as a scalar result keeps its stale part around the
      // loop: fmul d0,d1,d2; mov w9,#3; loop: fadd d0,d0,d1; subs; b.ne loop;
      // fmul d2,d0,d0
      {0x1e620820, 0x52800069, 0x1e612800, 0x71000529, 0x54ffffc1, 0x1e600802},
      // A join of two scalar results: fadd d3,d1,d2; cbz x7,+8; fmul d3,d0,d0;
      // fadd d4,d0,d3
      {0x1e622823, 0xb4000047, 0x1e600803, 0x1e632804},
      // A 2D read inside the loop, so the loop parameter must be whole:
      // mov w9,#3; loop: fadd d0,d0,d1; fadd v3.2d,v0.2d,v3.2d; subs; b.ne loop
      {0x52800069, 0x1e612800, 0x4e63d403, 0x71000529, 0x54ffffa1},
      // fmul s0,s1,s2; fadd s0,s0,s3; fsqrt s4,s0; fneg s5,s4; fabs d6,d1
      {0x1e220820, 0x1e232800, 0x1e21c004, 0x1e214085, 0x1e60c026},
      // fadd d0,d1,d2; cbz x7,+8; fmul d3,d0,d0; fadd d4,d0,d3
      {0x1e622820, 0xb4000047, 0x1e600803, 0x1e632804},
  };
  size_t lazy_bytes = 0, plain_bytes = 0;
  // Bytes per CodeArea: the body shrinks; exits, edges and the cold paths
  // (FloatSlow, the special-FPCR copies, recovery stubs) clear the registers
  // instead, so the whole code need not.
  std::array<uint64_t, static_cast<size_t>(CodeArea::kCount)> lazy_areas{}, plain_areas{};
  uint64_t ufc_only = 0;
  for (unsigned index = 0; index < sequences.size(); ++index) {
    SCOPED_TRACE(testing::Message() << "sequence " << index);
    MachineCode lazy_code, plain_code, exact_code;
    std::vector<uint32_t> lazy_words, plain_words, exact_words;
    LiteTranslateParams extra;
    extra.enable_fp_memory_direct = true;
    for (bool lazy : {true, false}) {
      extra.enable_lazy_fp_upper = lazy;
      ScopedSwitches scoped(&extra);
      TranslationDiagnostics diagnostics;
      g_diagnostics = &diagnostics;
      (lazy ? lazy_bytes : plain_bytes) += CompileWords(sequences[index],
                                                        true,
                                                        true,
                                                        lazy ? lazy_code : plain_code,
                                                        lazy ? lazy_words : plain_words,
                                                        true,
                                                        false,
                                                        true,
                                                        true);
      g_diagnostics = nullptr;
      auto& areas = lazy ? lazy_areas : plain_areas;
      for (unsigned area = 0; area < areas.size(); ++area)
        for (uint64_t bytes : diagnostics.bytes[area]) areas[area] += bytes;
    }
    CompileWords(sequences[index], false, false, exact_code, exact_words);
    ScopedExecRegion lazy(&lazy_code), exact(&exact_code);
    g_rng = 0x1A27F00D ^ index;
    for (unsigned i = 0; i < 20000; ++i) {
      alignas(16) uint8_t memory[2][64];
      for (unsigned b = 0; b < 64; b += 8) {
        const uint64_t bits = Next();
        memcpy(&memory[0][b], &bits, 8);
      }
      memcpy(memory[1], memory[0], 64);
      ThreadState expected{}, actual{};
      for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(reg % 3 == 1);
      expected.cpu.x[7] = Next() & 1;
      expected.cpu.flags = 0xb;
      expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
      actual.cpu = expected.cpu;
      expected.cpu.x[6] = ToGuestAddr(memory[0]);
      actual.cpu.x[6] = ToGuestAddr(memory[1]);
      Execute(exact.GetHostCodeAddr(), exact_words, expected);
      Execute(lazy.GetHostCodeAddr(), lazy_words, actual);
      for (unsigned reg = 0; reg < 12; ++reg)
        ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]) << "v" << reg << " sample " << i;
      for (unsigned reg = 0; reg < 10; ++reg)
        if (reg != 6) ASSERT_EQ(actual.cpu.x[reg], expected.cpu.x[reg]) << "x" << reg;
      ASSERT_EQ(memcmp(memory[0], memory[1], 64), 0) << "memory, sample " << i;
      ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
      const uint32_t diff = actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr;
      ASSERT_EQ(diff & ~0x8u, 0u) << std::hex << "exact=" << expected.cpu.emulated_fpsr
                                  << " lazy=" << actual.cpu.emulated_fpsr;
      ufc_only += diff != 0;
    }
  }
  printf("LAZY_FP_UPPER_SEQUENCES lazy=%zu plain=%zu ufc_only=%llu\n",
         lazy_bytes,
         plain_bytes,
         (unsigned long long)ufc_only);
  for (unsigned area = 0; area < lazy_areas.size(); ++area)
    printf("LAZY_FP_UPPER_AREA %-12s lazy=%llu plain=%llu\n",
           kCodeAreaNames[area],
           (unsigned long long)lazy_areas[area],
           (unsigned long long)plain_areas[area]);
  const auto body = static_cast<size_t>(CodeArea::kBody);
  EXPECT_LT(lazy_areas[body], plain_areas[body]);
}

// berberis.unread_destination and berberis.known_zero_upper. A chain of FP
// operations that overwrite one register, and a loop-carried sum that starts
// as a scalar result, keep their stale upper parts once the old destination
// input no longer counts as a reader. Sums that start at MOVI, FMOV #imm or
// FMOV from WZR keep them too with known_zero_upper, also when the start
// reaches the exit directly. A start with bits 32..63 set cannot enter a
// 32-bit parameter, a 2D read keeps the parameter whole, and a join of a D
// and an S result read as S keeps it whole too (the D result's bits 32..63
// reach the exit). lazy_fp_upper alone, with unread_destination, and with
// both, against the exact path, memory included; the bodies shrink.
TEST(NativeFpTest, KnownZeroUpperSequencesMatchExactPath) {
  struct Sequence {
    std::vector<uint32_t> words;
    bool unread;  // unread_destination removes clears.
    bool known;   // known_zero_upper then removes more.
  };
  const std::vector<Sequence> sequences = {
      // fadd d0,d1,d2; fmul d0,d0,d3; fsub d0,d0,d4
      {{0x1e622820, 0x1e630800, 0x1e643800}, true, false},
      // fmul d0,d1,d2; mov w9,#3; loop: fadd d0,d0,d1; subs w9,w9,#1; b.ne loop;
      // fmul d2,d0,d0
      {{0x1e620820, 0x52800069, 0x1e612800, 0x71000529, 0x54ffffc1, 0x1e600802}, true, false},
      // movi d0,#0; mov w9,#3; loop: fadd d0,d0,d1; subs; b.ne loop; fmul d2,d0,d0
      {{0x2f00e400, 0x52800069, 0x1e612800, 0x71000529, 0x54ffffc1, 0x1e600802}, false, true},
      // fmov s0,wzr; mov w9,#3; loop: fadd s0,s0,s1; subs; b.ne loop; fadd s2,s0,s0
      {{0x1e2703e0, 0x52800069, 0x1e212800, 0x71000529, 0x54ffffc1, 0x1e202802}, false, true},
      // fmov d0,#1.0; mov w9,#3; loop: fmul d0,d0,d1; subs; b.ne loop; str d0,[x6]
      {{0x1e6e1000, 0x52800069, 0x1e610800, 0x71000529, 0x54ffffc1, 0xfd0000c0}, false, true},
      // movi v0.2d,#0; mov w9,#3; loop: ldr d1,[x6],#8; fadd d0,d0,d1; subs;
      // b.ne loop; fadd d2,d0,d0
      {{0x6f00e400, 0x52800069, 0xfc4084c1, 0x1e612800, 0x71000529, 0x54ffffa1, 0x1e602802},
       false,
       true},
      // movi d0,#0; cbz x7,end; mov w9,#3; loop: fadd s0,s0,s1; subs; b.ne loop;
      // end: fadd s2,s0,s0 (the start reaches the exit)
      {{0x2f00e400, 0xb40000a7, 0x52800069, 0x1e212800, 0x71000529, 0x54ffffc1, 0x1e202802},
       false,
       true},
      // The same from movi d0,#0xff00000000000000.
      {{0x2f04e400, 0xb40000a7, 0x52800069, 0x1e212800, 0x71000529, 0x54ffffc1, 0x1e202802},
       false,
       false},
      // movi d0,#0; mov w9,#3; loop: fadd d0,d0,d1; fadd v3.2d,v0.2d,v3.2d; subs;
      // b.ne loop
      {{0x2f00e400, 0x52800069, 0x1e612800, 0x4e63d403, 0x71000529, 0x54ffffa1}, false, false},
      // fadd d3,d1,d2; cbz x7,+8; fadd s3,s1,s2; fadd s4,s3,s5
      {{0x1e622823, 0xb4000047, 0x1e222823, 0x1e252864}, false, false},
  };
  for (unsigned index = 0; index < sequences.size(); ++index) {
    SCOPED_TRACE(testing::Message() << "sequence " << index);
    const auto& sequence = sequences[index];
    MachineCode codes[3], exact_code;
    std::vector<uint32_t> words[3], exact_words;
    uint64_t body[3] = {0, 0, 0};
    for (unsigned k = 0; k < 3; ++k) {
      LiteTranslateParams extra;
      extra.enable_fp_memory_direct = extra.enable_lazy_fp_upper = true;
      extra.enable_unread_destination = k >= 1;
      extra.enable_known_zero_upper = k >= 2;
      ScopedSwitches scoped(&extra);
      TranslationDiagnostics diagnostics;
      g_diagnostics = &diagnostics;
      CompileWords(sequence.words, true, true, codes[k], words[k], true, false, true, true);
      g_diagnostics = nullptr;
      for (uint64_t bytes : diagnostics.bytes[static_cast<size_t>(CodeArea::kBody)])
        body[k] += bytes;
    }
    CompileWords(sequence.words, false, false, exact_code, exact_words);
    ScopedExecRegion exact(&exact_code), lazy(&codes[0]), unread(&codes[1]), known(&codes[2]);
    const HostCodeAddr code[3] = {
        lazy.GetHostCodeAddr(), unread.GetHostCodeAddr(), known.GetHostCodeAddr()};
    g_rng = 0x2E80F00D ^ index;
    for (unsigned i = 0; i < 8000; ++i) {
      alignas(16) uint8_t memory[4][64];
      for (unsigned b = 0; b < 64; b += 8) {
        const uint64_t bits = Next();
        memcpy(&memory[0][b], &bits, 8);
      }
      for (unsigned k = 1; k < 4; ++k) memcpy(memory[k], memory[0], 64);
      ThreadState expected{};
      for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(reg % 3 == 1);
      expected.cpu.x[7] = Next() & 1;
      expected.cpu.flags = 0xb;
      expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
      const CPUState initial = expected.cpu;
      expected.cpu.x[6] = ToGuestAddr(memory[0]);
      Execute(exact.GetHostCodeAddr(), exact_words, expected);
      for (unsigned k = 0; k < 3; ++k) {
        SCOPED_TRACE(testing::Message() << "configuration " << k);
        ThreadState actual{};
        actual.cpu = initial;
        actual.cpu.x[6] = ToGuestAddr(memory[k + 1]);
        Execute(code[k], words[k], actual);
        for (unsigned reg = 0; reg < 12; ++reg)
          ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]) << "v" << reg << " sample " << i;
        for (unsigned reg = 0; reg < 10; ++reg)
          if (reg != 6) ASSERT_EQ(actual.cpu.x[reg], expected.cpu.x[reg]) << "x" << reg;
        ASSERT_EQ(memcmp(memory[0], memory[k + 1], 64), 0) << "memory, sample " << i;
        ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
        const uint32_t diff = actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr;
        ASSERT_EQ(diff & ~0x8u, 0u) << std::hex << "exact=" << expected.cpu.emulated_fpsr
                                    << " native=" << actual.cpu.emulated_fpsr;
      }
    }
    printf("KNOWN_ZERO_UPPER sequence %u body lazy=%llu unread=%llu known=%llu\n",
           index,
           (unsigned long long)body[0],
           (unsigned long long)body[1],
           (unsigned long long)body[2]);
    if (sequence.unread)
      EXPECT_LT(body[1], body[0]);
    else
      EXPECT_LE(body[1], body[0]);
    if (sequence.known)
      EXPECT_LT(body[2], body[1]);
    else
      EXPECT_EQ(body[2], body[1]);
  }
}

// enable_eager_fp_environment: FPCR written in one block and used by FP
// operations in later blocks, at a join reached with and without the write,
// before a loop and inside a loop (so the loop header's FPCR parameter merges
// the entry value and the written one). Compared against the exact path and
// against native code that compares FPCR at every block.
TEST(NativeFpTest, EagerFpEnvironmentMatchesExactPath) {
  struct Sequence {
    std::vector<uint32_t> words;
    bool loop;  // x2 is the trip count and must be nonzero.
  };
  const std::vector<Sequence> sequences = {
      // msr fpcr,x1; cbz x2,+8; fadd s0,s1,s2; fmul s3,s0,s2; fdiv s4,s1,s5
      {{0xd51b4401, 0xb4000042, 0x1e222820, 0x1e220803, 0x1e251824}, false},
      // cbz x2,+8; msr fpcr,x1; fadd s0,s1,s2; fmul s3,s0,s2
      {{0xb4000042, 0xd51b4401, 0x1e222820, 0x1e220803}, false},
      // msr fpcr,x1; L: fadd s0,s0,s1; subs x2,x2,#1; b.ne L; fmul s3,s0,s2
      {{0xd51b4401, 0x1e212800, 0xf1000442, 0x54ffffc1, 0x1e220803}, true},
      // L: fadd s0,s0,s1; msr fpcr,x1; fmul s3,s0,s2; subs x2,x2,#1; b.ne L
      {{0x1e212800, 0xd51b4401, 0x1e220803, 0xf1000442, 0x54ffff81}, true},
  };
  size_t eager_bytes = 0, compare_bytes = 0;
  for (unsigned index = 0; index < sequences.size(); ++index) {
    SCOPED_TRACE(testing::Message() << "sequence " << index);
    const auto& sequence = sequences[index];
    MachineCode eager_code, compare_code, exact_code;
    std::vector<uint32_t> eager_words, compare_words, exact_words;
    eager_bytes += CompileWords(
        sequence.words, true, true, eager_code, eager_words, true, true, true, true, true);
    compare_bytes += CompileWords(
        sequence.words, true, true, compare_code, compare_words, true, true, true, true, false);
    CompileWords(sequence.words, false, false, exact_code, exact_words);
    ScopedExecRegion eager(&eager_code), compare(&compare_code), exact(&exact_code);
    g_rng = 0xEA6E5 ^ index;
    // Entry and written FPCR: RN/RP/RM/RZ, plus FZ and DN for the fallback.
    constexpr uint32_t kModes[] = {0, 0x00400000, 0x00800000, 0x00c00000, 0x01000000, 0x02000000};
    for (unsigned i = 0; i < 20000; ++i) {
      ThreadState expected{};
      expected.cpu.cached_fpcr = kModes[Next() % std::size(kModes)];
      for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(reg != 9 && reg < 10);
      expected.cpu.x[1] = kModes[Next() % std::size(kModes)];
      expected.cpu.x[2] = sequence.loop ? 1 + Next() % 4 : Next() % 2;
      expected.cpu.flags = 0xb;
      expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
      ThreadState actual{}, other{};
      actual.cpu = expected.cpu;
      other.cpu = expected.cpu;
      Execute(exact.GetHostCodeAddr(), exact_words, expected);
      Execute(eager.GetHostCodeAddr(), eager_words, actual);
      Execute(compare.GetHostCodeAddr(), compare_words, other);
      for (unsigned reg = 0; reg < 12; ++reg) {
        ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]) << "v" << reg << " sample " << i;
        ASSERT_TRUE(actual.cpu.v[reg] == other.cpu.v[reg]) << "v" << reg << " sample " << i;
      }
      ASSERT_EQ(actual.cpu.x[2], expected.cpu.x[2]);
      ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
      ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
      ASSERT_EQ(actual.cpu.emulated_fpsr, other.cpu.emulated_fpsr) << "sample " << i;
      ASSERT_EQ((actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr) & ~0x8u, 0u)
          << std::hex << "exact=" << expected.cpu.emulated_fpsr
          << " eager=" << actual.cpu.emulated_fpsr << std::dec << " sample " << i;
    }
  }
  printf("EAGER_FP_ENVIRONMENT bytes eager=%zu compare=%zu\n", eager_bytes, compare_bytes);
}

// enable_bitwise_fp_skip_fcsr: a region with only FABS/FNEG (scalar and
// vector) runs without owning host FCSR. Results, FPSR and FPCR must match
// the exact path under ordinary and special (AH, FZ, DN) FPCR values, and
// the region must be smaller than the one that saves and restores FCSR.
TEST(NativeFpTest, BitwiseOnlyRegionsSkipFcsr) {
  // fabs s0,s1; fneg d2,d3; fabs v4.4s,v5.4s; fneg v6.2d,v7.2d
  const std::vector<uint32_t> body{0x1e20c020, 0x1e614062, 0x4ea0f8a4, 0x6ee0f8e6};
  MachineCode skip_code, keep_code, exact_code;
  std::vector<uint32_t> skip_words, keep_words, exact_words;
  const size_t skip_bytes =
      CompileWords(body, true, true, skip_code, skip_words, true, true, true, true, true, true);
  const size_t keep_bytes =
      CompileWords(body, true, true, keep_code, keep_words, true, true, true, true, true, false);
  CompileWords(body, false, false, exact_code, exact_words);
  EXPECT_LT(skip_bytes, keep_bytes);
  ScopedExecRegion skip(&skip_code), exact(&exact_code);
  g_rng = 0xB17;
  constexpr uint32_t kFpcr[] = {0, 0x00400000, 0x00000002, 0x01000000, 0x02000000, 0x03000002};
  for (unsigned i = 0; i < 20000; ++i) {
    ThreadState expected{}, actual{};
    expected.cpu.cached_fpcr = kFpcr[i % std::size(kFpcr)];
    for (unsigned reg = 0; reg < 8; ++reg)
      expected.cpu.v[reg] = Vector(reg < 2 || reg == 4 || reg == 5);
    expected.cpu.flags = 0xb;
    expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
    actual.cpu = expected.cpu;
    Execute(exact.GetHostCodeAddr(), exact_words, expected);
    Execute(skip.GetHostCodeAddr(), skip_words, actual);
    for (unsigned reg = 0; reg < 8; ++reg)
      ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]) << "v" << reg << " sample " << i;
    ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr) << "sample " << i;
    ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
    ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
  }
  printf("BITWISE_FP_SKIP_FCSR bytes skip=%zu keep=%zu\n", skip_bytes, keep_bytes);
}

// enable_chained_fp_mode: regions keep host FCSR in the guest rounding mode
// and the trampolines switch between host and guest modes. With a
// non-default host mode in place, results, FPSR and FPCR must match the exact
// path under every guest rounding mode (also after MSR FPCR inside the
// region), and the host mode must be back when generated code returns.
TEST(NativeFpTest, ChainedFpModeKeepsGuestRoundingAndRestoresHost) {
  struct TrampolineMode {
    explicit TrampolineMode(uint8_t on) : saved(berberis_chained_fp_mode) {
      berberis_chained_fp_mode = on;
    }
    ~TrampolineMode() { berberis_chained_fp_mode = saved; }
    uint8_t saved;
  };
  const std::vector<std::vector<uint32_t>> sequences = {
      {0x1e222820, 0x1e220803, 0x1e251824, 0x1e21c0e6},  // fadd, fmul, fdiv, fsqrt
      {0x1e222820, 0xd51b4401, 0x1e220803, 0x1e251824},  // fadd, msr fpcr x1, fmul, fdiv
      {0x6e22dc24, 0x4e23d484, 0x4e24d485},              // fmul/fadd 4s
  };
  constexpr uint32_t kModes[] = {0, 0x00400000, 0x00800000, 0x00c00000, 0x01000000};
  size_t chained_bytes = 0, owned_bytes = 0;
  for (unsigned index = 0; index < sequences.size(); ++index) {
    SCOPED_TRACE(testing::Message() << "sequence " << index);
    MachineCode chained_code, owned_code, exact_code;
    std::vector<uint32_t> chained_words, owned_words, exact_words;
    chained_bytes += CompileWords(sequences[index],
                                  true,
                                  true,
                                  chained_code,
                                  chained_words,
                                  true,
                                  true,
                                  true,
                                  true,
                                  true,
                                  true,
                                  true);
    owned_bytes += CompileWords(sequences[index],
                                true,
                                true,
                                owned_code,
                                owned_words,
                                true,
                                true,
                                true,
                                true,
                                true,
                                true,
                                false);
    CompileWords(sequences[index], false, false, exact_code, exact_words);
    ScopedExecRegion chained(&chained_code), exact(&exact_code);
    g_rng = 0xC4A1 ^ index;
    for (unsigned i = 0; i < 20000; ++i) {
      ThreadState expected{}, actual{};
      expected.cpu.cached_fpcr = kModes[Next() % std::size(kModes)];
      for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(reg != 9 && reg < 10);
      expected.cpu.x[1] = kModes[Next() % std::size(kModes)];
      expected.cpu.flags = 0xb;
      expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
      actual.cpu = expected.cpu;
      Execute(exact.GetHostCodeAddr(), exact_words, expected);
      // Host mode: round toward zero, no enables. It must survive the call.
      constexpr uint32_t kHost = 0x00000100;
      uint32_t saved, observed;
      asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                   : "=&r"(saved)
                   : "r"(kHost)
                   : "memory");
      {
        TrampolineMode on(1);
        ExecuteKeepingFcsr(actual, chained.GetHostCodeAddr(), chained_words);
      }
      asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                   : "=&r"(observed)
                   : "r"(saved)
                   : "memory");
      ASSERT_EQ(observed & 0x31fu, kHost) << "host mode lost, sample " << i;
      for (unsigned reg = 0; reg < 12; ++reg)
        ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]) << "v" << reg << " sample " << i;
      ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
      ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
      ASSERT_EQ((actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr) & ~0x8u, 0u)
          << std::hex << "exact=" << expected.cpu.emulated_fpsr
          << " chained=" << actual.cpu.emulated_fpsr << std::dec << " sample " << i;
    }
  }
  EXPECT_LT(chained_bytes, owned_bytes);
  printf("CHAINED_FP_MODE bytes chained=%zu owned=%zu\n", chained_bytes, owned_bytes);
}

struct ScopedTrampolineMode {
  explicit ScopedTrampolineMode(uint8_t mode) : saved(berberis_chained_fp_mode) {
    berberis_chained_fp_mode = mode;
  }
  ~ScopedTrampolineMode() { berberis_chained_fp_mode = saved; }
  uint8_t saved;
};
size_t CompileDeferred(const std::vector<uint32_t>& body,
                       MachineCode& code,
                       std::vector<uint32_t>& words,
                       bool deferred = true) {
  return CompileWords(
      body, true, true, code, words, true, true, true, true, true, true, true, deferred);
}
uint32_t HostFlags() {
  uint32_t fcsr;
  asm volatile("movfcsr2gr %0, $fcsr0" : "=r"(fcsr));
  return (fcsr >> 16) & 0x1f;
}

// enable_deferred_fpsr_flags: lazy regions leave native exceptions in host
// Flags, and the trampolines fold them into guest FPSR on the way to C++ (or
// drop them under a special FPCR) and clear them. Regions that read FPSR,
// write FPSR or change FPCR settle pending Flags themselves. Each run here
// starts with clean Flags; fpsr_flags_loongarch64_test.cc covers Flags that
// cross direct region transitions.
TEST(NativeFpTest, DeferredFpsrFlagsMatchExactPath) {
  const std::vector<std::vector<uint32_t>> sequences = {
      {0x1e222820, 0x1e220803, 0x1e251824, 0x1e21c0e6},  // fadd, fmul, fdiv, fsqrt
      {0x1e222820, 0xd51b443f, 0x1e220803},              // fadd, msr fpsr xzr, fmul
      {0x1e222820, 0xd53b4420, 0x1e220803},              // fadd, mrs x0 fpsr, fmul
      {0x1e222820, 0xd51b4401, 0x1e220803, 0x1e251824},  // fadd, msr fpcr x1, fmul, fdiv
      {0x6e22dc24, 0x4e23d484, 0x4e24d485},              // fmul/fadd 4s
      {0x1e21c0e7, 0x1e20c0e7, 0x1e2140e8, 0x4e28d4e4},  // fsqrt, fabs, fneg, fadd 4s
  };
  constexpr uint32_t kEntryFpcr[] = {0,          0x00400000, 0x00c00000, 0x01000000,
                                     0x02000000, 0x03000000, 0x00000002};
  constexpr uint32_t kModes[] = {0, 0x00400000, 0x00800000, 0x00c00000, 0x01000000};
  size_t deferred_bytes = 0, folding_bytes = 0;
  uint64_t ufc_only = 0;
  for (unsigned index = 0; index < sequences.size(); ++index) {
    SCOPED_TRACE(testing::Message() << "sequence " << index);
    MachineCode deferred_code, folding_code, exact_code;
    std::vector<uint32_t> deferred_words, folding_words, exact_words;
    deferred_bytes += CompileDeferred(sequences[index], deferred_code, deferred_words);
    folding_bytes += CompileDeferred(sequences[index], folding_code, folding_words, false);
    CompileWords(sequences[index], false, false, exact_code, exact_words);
    ScopedExecRegion deferred(&deferred_code), exact(&exact_code);
    g_rng = 0xDEF0 ^ index;
    for (unsigned i = 0; i < 20000; ++i) {
      ThreadState expected{}, actual{};
      expected.cpu.cached_fpcr = kEntryFpcr[i % std::size(kEntryFpcr)];
      for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(reg != 9 && reg < 10);
      expected.cpu.x[1] = kModes[Next() % std::size(kModes)];
      expected.cpu.flags = 0xb;
      expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
      actual.cpu = expected.cpu;
      {
        // Trampolines must match the code they run, whatever the process uses.
        ScopedTrampolineMode off(0);
        Execute(exact.GetHostCodeAddr(), exact_words, expected);
      }
      {
        ScopedTrampolineMode on(kChainedFpModeOn | kDeferredFpsrFlagsOn);
        Execute(deferred.GetHostCodeAddr(), deferred_words, actual);
      }
      ASSERT_EQ(HostFlags(), 0u) << "pending Flags left for C++, sample " << i;
      for (unsigned reg = 0; reg < 12; ++reg)
        ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]) << "v" << reg << " sample " << i;
      ASSERT_EQ(actual.cpu.x[0], expected.cpu.x[0]) << "MRS FPSR value, sample " << i;
      ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
      ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
      const uint32_t diff = actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr;
      ASSERT_EQ(diff & ~0x8u, 0u) << std::hex << "exact=" << expected.cpu.emulated_fpsr
                                  << " deferred=" << actual.cpu.emulated_fpsr << std::dec
                                  << " sample " << i;
      ufc_only += diff != 0;
    }
  }
  // Lazy exits no longer fold; regions that observe FPSR or change FPCR grow
  // by a settle at entry and non-lazy exact-leaf calls by an FCSR save.
  ::testing::Test::RecordProperty("ufc_only_differences", ufc_only);
  printf("DEFERRED_FPSR_FLAGS bytes deferred=%zu folding=%zu ufc_only=%llu\n", deferred_bytes,
         folding_bytes, (unsigned long long)ufc_only);
}

// enable_native_fz: under FPCR.FZ alone (all rounding modes), covered native
// operations run behind FZ guards and the rest take the exact path. Results,
// FPSR (IDC, UFC and IXC included) and FPCR must match the exact path bit for
// bit, with lazy or eager FPSR and with deferred Flags.
void NativeFzMatchesExactPath(bool lazy, bool deferred, bool sharing = false) {
  constexpr uint32_t kFpcr[] = {0x01000000, 0x01400000, 0x01800000, 0x01c00000};
  size_t native_bytes = 0, exact_bytes = 0;
  uint64_t executions = 0;
  const uint8_t mode =
      deferred ? kChainedFpModeOn | kDeferredFpsrFlagsOn | kNativeFzOn : kChainedFpModeOn;
  for (const auto& form : kForms) {
    SCOPED_TRACE(form.name);
    MachineCode native_code, exact_code;
    std::vector<uint32_t> native_words, exact_words;
    native_bytes += CompileWords({form.word},
                                 true,
                                 lazy,
                                 native_code,
                                 native_words,
                                 true,
                                 true,
                                 true,
                                 true,
                                 true,
                                 true,
                                 true,
                                 deferred,
                                 true,
                                 sharing);
    exact_bytes += CompileWords({form.word}, false, false, exact_code, exact_words);
    ScopedExecRegion native(&native_code), exact(&exact_code);
    const bool single = !IsDouble(form.name);
    g_rng = 0xF2F2 ^ form.word;
    for (uint32_t fpcr : kFpcr) {
      for (unsigned i = 0; i < 2048; ++i) {
        ThreadState expected{}, actual{};
        for (unsigned reg = 0; reg < 4; ++reg) expected.cpu.v[reg] = Vector(single);
        for (unsigned reg = 0; reg < 4; ++reg) expected.cpu.x[reg] = IntegerValue();
        expected.cpu.x[5] = 0x1234;
        expected.cpu.flags = 0xb;
        expected.cpu.cached_fpcr = fpcr;
        expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
        actual.cpu = expected.cpu;
        {
          ScopedTrampolineMode off(0);
          Execute(exact.GetHostCodeAddr(), exact_words, expected);
        }
        {
          ScopedTrampolineMode on(mode);
          Execute(native.GetHostCodeAddr(), native_words, actual);
        }
        ++executions;
        for (unsigned reg = 0; reg < 4; ++reg)
          ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg])
              << "reg v" << reg << " fpcr=" << std::hex << fpcr
              << " in v1=" << uint64_t(expected.cpu.v[1]) << " v2=" << uint64_t(expected.cpu.v[2]);
        for (unsigned reg = 0; reg < 8; ++reg)
          ASSERT_EQ(actual.cpu.x[reg], expected.cpu.x[reg])
              << "x" << reg << std::hex << " fpcr=" << fpcr;
        ASSERT_EQ(actual.cpu.flags, expected.cpu.flags);
        ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
        ASSERT_EQ(actual.cpu.insn_addr - ToGuestAddr(native_words.data()),
                  expected.cpu.insn_addr - ToGuestAddr(exact_words.data()));
        ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr)
            << std::hex << "fpcr=" << fpcr << " v1=" << uint64_t(expected.cpu.v[1])
            << " v2=" << uint64_t(expected.cpu.v[2]) << " v3=" << uint64_t(expected.cpu.v[3]);
      }
    }
  }
  printf("NATIVE_FZ lazy=%d deferred=%d sharing=%d executions=%llu bytes native=%zu exact=%zu\n",
         lazy,
         deferred,
         sharing,
         (unsigned long long)executions,
         native_bytes,
         exact_bytes);
}
TEST(NativeFpTest, NativeFzMatchesExactPath) {
  NativeFzMatchesExactPath(true, false);
}
TEST(NativeFpTest, NativeFzEagerFpsrMatchesExactPath) {
  NativeFzMatchesExactPath(false, false);
}
TEST(NativeFpTest, NativeFzDeferredMatchesExactPath) {
  NativeFzMatchesExactPath(true, true);
}
TEST(NativeFpTest, FzGuardSharingMatchesExactPath) {
  NativeFzMatchesExactPath(true, false, true);
  NativeFzMatchesExactPath(true, true, true);
}

// berberis.fz_ignore: a guest FZ write is kept in RES0 bit 31 of
// cpu.cached_fpcr and reads back as FZ; RES0 bit 31 itself is never guest data.
TEST(NativeFpTest, FzIgnoreFpcrEncoding) {
  EXPECT_EQ(EffectiveFpcr(0x01000000, true), 0x80000000u);
  EXPECT_EQ(EffectiveFpcr(0x01c00000, true), 0x80c00000u);
  EXPECT_EQ(EffectiveFpcr(0x03000000, true), 0x82000000u);  // DN stays in effect.
  EXPECT_EQ(EffectiveFpcr(0x01000000, false), 0x01000000u);
  EXPECT_EQ(EffectiveFpcr(0x80000000, false), 0u);
  EXPECT_EQ(EffectiveFpcr(0x81000000, true), 0x80000000u);
  for (uint32_t fpcr : {0u, 0x01000000u, 0x03c00000u, 0x00400000u, 0x02000000u, 0x01000001u})
    for (bool ignore : {false, true})
      EXPECT_EQ(ArchitecturalFpcr(EffectiveFpcr(fpcr, ignore)), fpcr) << std::hex << fpcr;
  // berberis.fast_nan keeps DN in RES0 bit 30.
  EXPECT_EQ(EffectiveFpcr(0x02000000, false, true), 0x40000000u);
  EXPECT_EQ(EffectiveFpcr(0x03400000, true, true), 0xc0400000u);
  EXPECT_EQ(EffectiveFpcr(0x03000000, true, false), 0x82000000u);
  EXPECT_EQ(EffectiveFpcr(0xc0000000, false, false), 0u);
  for (uint32_t fpcr : {0u, 0x02000000u, 0x03000000u, 0x03c00000u, 0x02000002u})
    for (bool fz : {false, true})
      for (bool dn : {false, true})
        EXPECT_EQ(ArchitecturalFpcr(EffectiveFpcr(fpcr, fz, dn)), fpcr) << std::hex << fpcr;
}

// berberis.fast_nan with fz_ignore: MSR FPCR of DN and FZ|DN runs FP code
// exactly as with both clear (NaN results included, since the ordinary path
// propagates like Arm without DN), and MRS FPCR returns what was written.
TEST(NativeFpTest, FastNanRunsDnAsOrdinaryFpcr) {
  // msr fpcr,x1; fadd v4.4s,v1,v2; fmul d5,d1,d2; fdiv s6,s1,s2; mrs x3,fpcr
  const std::vector<uint32_t> words_in = {0xd51b4401, 0x4e22d424, 0x1e620825, 0x1e221826, 0xd53b4403};
  constexpr uint32_t kFpcr[] = {0x02000000, 0x03000000, 0x03400000, 0x02c00000, 0, 0x01000000};
  for (bool unified : {true, false}) {
    SCOPED_TRACE(testing::Message() << "unified " << unified);
    MachineCode fast_code, reference_code;
    std::vector<uint32_t> fast_words, reference_words;
    CompileWords(words_in, unified, true, fast_code, fast_words, true, true, true, true, true, true,
                 true, false, unified, false, true, unified, true);
    CompileWords(words_in, unified, true, reference_code, reference_words, true, true, true, true,
                 true, true, true, false, unified, false, false, unified, false);
    ScopedExecRegion fast(&fast_code), reference(&reference_code);
    g_rng = 0xFA57 ^ unified;
    for (unsigned i = 0; i < 20000; ++i) {
      const uint32_t fpcr = kFpcr[i % std::size(kFpcr)];
      ThreadState expected{}, actual{};
      for (unsigned reg = 0; reg < 8; ++reg) expected.cpu.v[reg] = Vector(reg != 5);
      expected.cpu.flags = 0xb;
      expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
      actual.cpu = expected.cpu;
      expected.cpu.x[1] = fpcr & ~(kFpcrFz | kFpcrDn);
      actual.cpu.x[1] = fpcr;
      {
        ScopedTrampolineMode on(kChainedFpModeOn);
        Execute(reference.GetHostCodeAddr(), reference_words, expected);
        Execute(fast.GetHostCodeAddr(), fast_words, actual);
      }
      for (unsigned reg = 0; reg < 8; ++reg)
        ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg])
            << "v" << reg << std::hex << " fpcr=" << fpcr << std::dec << " sample " << i;
      ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr) << std::hex << fpcr;
      ASSERT_EQ(actual.cpu.x[3], fpcr) << "MRS FPCR, sample " << i;
      ASSERT_EQ(actual.cpu.cached_fpcr, EffectiveFpcr(fpcr, true, true));
    }
  }
}

bool IsNanLane(__uint128_t v, unsigned width, unsigned lane) {
  const uint64_t bits = width == 32 ? uint64_t(v >> (32 * lane)) & 0xffffffffu : uint64_t(v >> (64 * lane));
  return width == 32 ? (bits & 0x7fffffffu) > 0x7f800000u : (bits & ~(1ull << 63)) > 0x7ff0000000000000ull;
}

// berberis.fast_nan drops the FMA NaN-addend guard: every non-NaN result
// stays bit-identical to the exact path, NaN results stay NaN (payload may
// differ), and FPSR may differ only in IOC (and the documented UFC).
TEST(NativeFpTest, FastNanFmaDiffersOnlyInNan) {
  struct Form {
    const char* name;
    uint32_t word;
    unsigned width, lanes;
  };
  constexpr Form kFma[] = {
      {"fmadd s", 0x1f020c20, 32, 1},  {"fmadd d", 0x1f420c20, 64, 1},
      {"fmsub s", 0x1f028c20, 32, 1},  {"fnmadd d", 0x1f620c20, 64, 1},
      {"fmla 4s", 0x4e22cc20, 32, 4},  {"fmla 2d", 0x4e62cc20, 64, 2},
      {"fmla 2s", 0x0e22cc20, 32, 2},  {"fmla 4s[1]", 0x4fa21020, 32, 4},
      {"fmls 4s", 0x4ea2cc20, 32, 4},
  };
  constexpr uint32_t kFpcr[] = {0, 0x00400000, 0x00800000, 0x00c00000};
  size_t fast_bytes = 0, guarded_bytes = 0;
  uint64_t nan_lanes = 0;
  for (const auto& form : kFma) {
    SCOPED_TRACE(form.name);
    MachineCode fast_code, guarded_code, exact_code;
    std::vector<uint32_t> fast_words, guarded_words, exact_words;
    fast_bytes += CompileWords({form.word}, true, true, fast_code, fast_words, true, true, true,
                               true, true, true, true, false, true, false, true, true, true);
    guarded_bytes += CompileWords({form.word}, true, true, guarded_code, guarded_words, true, true,
                                  true, true, true, true, true, false, true, false, true, true, false);
    CompileWords({form.word}, false, false, exact_code, exact_words);
    ScopedExecRegion fast(&fast_code), exact(&exact_code);
    g_rng = 0xFA5E ^ form.word;
    for (uint32_t fpcr : kFpcr) {
      for (unsigned i = 0; i < 4096; ++i) {
        ThreadState expected{}, actual{};
        for (unsigned reg = 0; reg < 4; ++reg) expected.cpu.v[reg] = Vector(form.width == 32);
        expected.cpu.flags = 0xb;
        expected.cpu.cached_fpcr = fpcr;
        expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
        actual.cpu = expected.cpu;
        {
          ScopedTrampolineMode off(0);
          Execute(exact.GetHostCodeAddr(), exact_words, expected);
        }
        {
          ScopedTrampolineMode on(kChainedFpModeOn);
          Execute(fast.GetHostCodeAddr(), fast_words, actual);
        }
        for (unsigned lane = 0; lane < 128 / form.width; ++lane) {
          const __uint128_t mask = form.width == 32 ? __uint128_t(0xffffffffu) << (32 * lane)
                                                    : __uint128_t(~0ull) << (64 * lane);
          if (lane < form.lanes && IsNanLane(expected.cpu.v[0], form.width, lane)) {
            ++nan_lanes;
            ASSERT_TRUE(IsNanLane(actual.cpu.v[0], form.width, lane))
                << "lane " << lane << " fpcr=" << std::hex << fpcr << " sample " << std::dec << i;
          } else {
            ASSERT_TRUE((actual.cpu.v[0] & mask) == (expected.cpu.v[0] & mask))
                << "lane " << lane << " fpcr=" << std::hex << fpcr << " sample " << std::dec << i;
          }
        }
        for (unsigned reg = 1; reg < 4; ++reg) ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]);
        ASSERT_EQ((actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr) & ~0x9u, 0u)
            << std::hex << "exact=" << expected.cpu.emulated_fpsr << " fast=" << actual.cpu.emulated_fpsr;
      }
    }
  }
  EXPECT_GT(nan_lanes, 1000u);
  EXPECT_LT(fast_bytes, guarded_bytes);
  printf("FAST_NAN fma bytes fast=%zu guarded=%zu nan_lanes=%llu\n", fast_bytes, guarded_bytes,
         (unsigned long long)nan_lanes);
}

struct RecipForm {
  const char* name;
  uint32_t word;
  unsigned width, lanes;
};
float BitsToFloat(uint32_t bits) {
  float f;
  memcpy(&f, &bits, 4);
  return f;
}
uint32_t FloatToBits(float f) {
  uint32_t bits;
  memcpy(&bits, &f, 4);
  return bits;
}
double BitsToDouble(uint64_t bits) {
  double d;
  memcpy(&d, &bits, 8);
  return d;
}
uint64_t DoubleToBits(double d) {
  uint64_t bits;
  memcpy(&bits, &d, 8);
  return bits;
}
uint64_t Lane(__uint128_t v, unsigned width, unsigned lane) {
  return width == 32 ? uint64_t(v >> (32 * lane)) & 0xffffffffu : uint64_t(v >> (64 * lane));
}
// Operands of a Newton step: random and special pairs, and pairs whose
// product is near 2 or 3 (tiny, cancelled step results).
void StepOperands(const RecipForm& form, bool rsqrt, ThreadState& state) {
  const bool single = form.width == 32;
  for (unsigned reg = 0; reg < 4; ++reg) state.cpu.v[reg] = Vector(single);
  if (Next() & 1) return;
  __uint128_t m = 0;
  const double target = rsqrt ? 3.0 : 2.0;
  for (unsigned lane = 0; lane < 128 / form.width; ++lane) {
    const uint64_t a = Lane(state.cpu.v[1], form.width, lane);
    const uint64_t nudge = Next() % 5;
    uint64_t b;
    if (single) {
      b = FloatToBits(float(target / double(BitsToFloat(uint32_t(a))))) + nudge - 2;
      b &= 0xffffffffu;
    } else {
      b = DoubleToBits(target / BitsToDouble(a)) + nudge - 2;
    }
    m |= __uint128_t{b} << (lane * form.width);
  }
  state.cpu.v[2] = m;
}

// berberis.native_fp_step: FRECPS/FRSQRTS match the exact path bit for bit
// (FPSR beyond the documented UFC included), with plain native FP and with
// the production switch set; with fast_nan, NaN lanes may differ in payload
// and FPSR in IOC as well.
void NativeFpStepMatchesExactPath(bool production, bool fast_nan) {
  constexpr RecipForm kStep[] = {
      {"frecps s", 0x5e22fc20, 32, 1},     {"frecps d", 0x5e62fc20, 64, 1},
      {"frecps 4s", 0x4e22fc20, 32, 4},    {"frecps 2d", 0x4e62fc20, 64, 2},
      {"frecps 2s", 0x0e22fc20, 32, 2},    {"frsqrts s", 0x5ea2fc20, 32, 1},
      {"frsqrts d", 0x5ee2fc20, 64, 1},    {"frsqrts 4s", 0x4ea2fc20, 32, 4},
      {"frsqrts 2d", 0x4ee2fc20, 64, 2},   {"frsqrts 2s", 0x0ea2fc20, 32, 2},
  };
  // RN, RP, RM, RZ run natively; FZ, DN, AH and FZ|DN take the exact path.
  constexpr uint32_t kFpcr[] = {0,          0x00400000, 0x00800000, 0x00c00000,
                                0x01000000, 0x02000000, 0x00000002, 0x03000000};
  size_t step_bytes = 0, exact_bytes = 0;
  uint64_t nan_lanes = 0, ufc_only = 0;
  for (const auto& form : kStep) {
    SCOPED_TRACE(form.name);
    const bool rsqrt = strstr(form.name, "frsqrts") != nullptr;
    MachineCode step_code, exact_code;
    std::vector<uint32_t> step_words, exact_words;
    if (production)
      step_bytes += CompileWords({form.word}, true, true, step_code, step_words, true, true, true,
                                 true, true, true, true, false, true, false, true, true, fast_nan,
                                 true);
    else
      step_bytes += CompileWords({form.word}, true, false, step_code, step_words, false, false,
                                 false, false, false, false, false, false, false, false, false,
                                 true, fast_nan, true);
    exact_bytes += CompileWords({form.word}, false, false, exact_code, exact_words);
    ScopedExecRegion step(&step_code), exact(&exact_code);
    g_rng = 0x57E9 ^ form.word ^ (production ? 0x100 : 0) ^ (fast_nan ? 0x200 : 0);
    for (uint32_t fpcr : kFpcr) {
      const bool fallback = (fpcr & 0x03000003) != 0;
      for (unsigned i = 0; i < 4096; ++i) {
        ThreadState expected{}, actual{};
        StepOperands(form, rsqrt, expected);
        expected.cpu.flags = 0xb;
        expected.cpu.cached_fpcr = fpcr;
        expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
        actual.cpu = expected.cpu;
        {
          ScopedTrampolineMode off(0);
          Execute(exact.GetHostCodeAddr(), exact_words, expected);
        }
        {
          ScopedTrampolineMode mode(production ? kChainedFpModeOn : 0);
          Execute(step.GetHostCodeAddr(), step_words, actual);
        }
        for (unsigned lane = 0; lane < 128 / form.width; ++lane) {
          const uint64_t e = Lane(expected.cpu.v[0], form.width, lane);
          const uint64_t a = Lane(actual.cpu.v[0], form.width, lane);
          if (fast_nan && !fallback && lane < form.lanes &&
              IsNanLane(expected.cpu.v[0], form.width, lane)) {
            ++nan_lanes;
            ASSERT_TRUE(IsNanLane(actual.cpu.v[0], form.width, lane))
                << "lane " << lane << " fpcr=" << std::hex << fpcr;
          } else {
            ASSERT_EQ(a, e) << "lane " << lane << " fpcr=" << std::hex << fpcr << " v1="
                            << Lane(expected.cpu.v[1], form.width, lane)
                            << " v2=" << Lane(expected.cpu.v[2], form.width, lane);
          }
        }
        for (unsigned reg = 1; reg < 4; ++reg) ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]);
        ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
        const uint32_t diff = actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr;
        const uint32_t allowed = fallback ? 0u : fast_nan ? 0x9u : 0x8u;
        ASSERT_EQ(diff & ~allowed, 0u) << std::hex << "fpcr=" << fpcr
                                       << " exact=" << expected.cpu.emulated_fpsr
                                       << " native=" << actual.cpu.emulated_fpsr << " v1="
                                       << Lane(expected.cpu.v[1], form.width, 0)
                                       << " v2=" << Lane(expected.cpu.v[2], form.width, 0);
        ufc_only += diff != 0;
      }
    }
  }
  // Inline guards and a cold exact call outgrow the plain leaf call (as for FDIV).
  if (fast_nan) EXPECT_GT(nan_lanes, 1000u);
  printf("NATIVE_FP_STEP production=%d fast_nan=%d bytes step=%zu exact=%zu nan_lanes=%llu "
         "fpsr_diffs=%llu\n",
         production, fast_nan, step_bytes, exact_bytes, (unsigned long long)nan_lanes,
         (unsigned long long)ufc_only);
}
TEST(NativeFpTest, NativeFpStepMatchesExactPath) { NativeFpStepMatchesExactPath(false, false); }
TEST(NativeFpTest, NativeFpStepProductionMatchesExactPath) {
  NativeFpStepMatchesExactPath(true, false);
}
TEST(NativeFpTest, NativeFpStepFastNanDiffersOnlyInNan) { NativeFpStepMatchesExactPath(true, true); }

// berberis.fast_estimate: FRECPE/FRSQRTE give the host's 1/x and 1/sqrt(x).
// Special inputs match ARM's results; other results stay within ARM's 8-bit
// estimate error of the exact path; FPSR differs at most in IXC, UFC, OFC.
TEST(NativeFpTest, FastEstimateWithinArmEstimateError) {
  constexpr RecipForm kEstimate[] = {
      {"frecpe s", 0x5ea1d820, 32, 1},   {"frecpe d", 0x5ee1d820, 64, 1},
      {"frecpe 4s", 0x4ea1d820, 32, 4},  {"frecpe 2d", 0x4ee1d820, 64, 2},
      {"frecpe 2s", 0x0ea1d820, 32, 2},  {"frsqrte s", 0x7ea1d820, 32, 1},
      {"frsqrte d", 0x7ee1d820, 64, 1},  {"frsqrte 4s", 0x6ea1d820, 32, 4},
      {"frsqrte 2d", 0x6ee1d820, 64, 2}, {"frsqrte 2s", 0x2ea1d820, 32, 2},
  };
  constexpr uint32_t kFpcr[] = {0, 0x00400000, 0x00800000, 0x00c00000, 0x01000000, 0x02000000};
  size_t fast_bytes = 0, exact_bytes = 0;
  double max_error = 0;
  uint64_t special = 0, ordinary = 0, overflow = 0;
  for (const auto& form : kEstimate) {
    SCOPED_TRACE(form.name);
    MachineCode fast_code, exact_code;
    std::vector<uint32_t> fast_words, exact_words;
    fast_bytes += CompileWords({form.word}, true, true, fast_code, fast_words, true, true, true,
                               true, true, true, true, false, true, false, true, true, true, true,
                               true);
    exact_bytes += CompileWords({form.word}, false, false, exact_code, exact_words);
    ScopedExecRegion fast(&fast_code), exact(&exact_code);
    g_rng = 0xE57 ^ form.word;
    for (uint32_t fpcr : kFpcr) {
      const bool fallback = (fpcr & 0x03000003) != 0;
      for (unsigned i = 0; i < 4096; ++i) {
        ThreadState expected{}, actual{};
        for (unsigned reg = 0; reg < 4; ++reg) expected.cpu.v[reg] = Vector(form.width == 32);
        expected.cpu.flags = 0xb;
        expected.cpu.cached_fpcr = fpcr;
        expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
        actual.cpu = expected.cpu;
        {
          ScopedTrampolineMode off(0);
          Execute(exact.GetHostCodeAddr(), exact_words, expected);
        }
        {
          ScopedTrampolineMode on(kChainedFpModeOn);
          Execute(fast.GetHostCodeAddr(), fast_words, actual);
        }
        if (fallback) {
          ASSERT_TRUE(actual.cpu.v[0] == expected.cpu.v[0]);
          ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
          continue;
        }
        for (unsigned lane = 0; lane < 128 / form.width; ++lane) {
          const uint64_t e = Lane(expected.cpu.v[0], form.width, lane);
          const uint64_t a = Lane(actual.cpu.v[0], form.width, lane);
          if (lane >= form.lanes) {
            ASSERT_EQ(a, e) << "lane " << lane;
            continue;
          }
          const bool single = form.width == 32;
          const double ev = single ? BitsToFloat(uint32_t(e)) : BitsToDouble(e);
          const double av = single ? BitsToFloat(uint32_t(a)) : BitsToDouble(a);
          if (ev != ev || ev == 0 || __builtin_isinf(ev)) {
            ++special;
            // NaN stays NaN; zero and infinity are bit-identical.
            if (ev != ev)
              ASSERT_TRUE(av != av) << std::hex << "in=" << Lane(expected.cpu.v[1], form.width, lane);
            else
              ASSERT_EQ(a, e) << std::hex << "in=" << Lane(expected.cpu.v[1], form.width, lane);
            continue;
          }
          // ARM rounds a reciprocal estimate of the smallest inputs to a
          // finite value just below the overflow threshold; the host's
          // correctly rounded 1/x may overflow there.
          if (__builtin_isinf(av) && std::abs(ev) > (single ? 0x1p127 : 0x1p1023)) {
            ++overflow;
            continue;
          }
          ++ordinary;
          const double tiny = single ? 0x1p-148 : 0x1p-1073;
          const double error = std::abs(av - ev) / std::abs(ev);
          if (std::abs(av - ev) > tiny) max_error = std::max(max_error, error);
          ASSERT_TRUE(std::abs(av - ev) <= 0x1p-7 * std::abs(ev) + tiny)
              << std::hex << "in=" << Lane(expected.cpu.v[1], form.width, lane) << " exact=" << e
              << " fast=" << a << " fpcr=" << fpcr;
        }
        for (unsigned reg = 1; reg < 4; ++reg) ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]);
        const uint32_t diff = actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr;
        ASSERT_EQ(diff & ~0x1cu, 0u) << std::hex << "exact=" << expected.cpu.emulated_fpsr
                                     << " fast=" << actual.cpu.emulated_fpsr
                                     << " in=" << Lane(expected.cpu.v[1], form.width, 0);
      }
    }
  }
  // Code size is reported only: the exact leaf call is small too.
  EXPECT_GT(special, 1000u);
  EXPECT_GT(ordinary, 10000u);
  printf("FAST_ESTIMATE bytes fast=%zu exact=%zu special=%llu ordinary=%llu overflow=%llu "
         "max_rel_error=%g\n",
         fast_bytes, exact_bytes, (unsigned long long)special, (unsigned long long)ordinary,
         (unsigned long long)overflow, max_error);
}

// FRINT, fixed-point conversions, UCVTF from 64-bit integers and ties-away
// rounding (enable_native_fp_round/fixed, enable_native_ucvtf64,
// enable_native_ties_away) match the exact path bit for bit, FPSR included,
// with plain native FP and with the production switch set. FPSR starts with
// IXC set on odd samples, clear on even ones: FRINT other than FRINTX, and
// FRINTA/FCVTAS/FCVTAU, run natively only in the first case (the latter also
// only under RN).
struct ConvertForm {
  const char* name;
  uint32_t word;
  bool single;
};
constexpr ConvertForm kConvertForms[] = {
    {"frintn s0, s1", 0x1e244020, true},
    {"frintp s0, s1", 0x1e24c020, true},
    {"frintm s0, s1", 0x1e254020, true},
    {"frintz s0, s1", 0x1e25c020, true},
    {"frinti s0, s1", 0x1e27c020, true},
    {"frintx s0, s1", 0x1e274020, true},
    {"frinta s0, s1", 0x1e264020, true},
    {"frintn d0, d1", 0x1e644020, false},
    {"frintp d0, d1", 0x1e64c020, false},
    {"frintm d0, d1", 0x1e654020, false},
    {"frintz d0, d1", 0x1e65c020, false},
    {"frinti d0, d1", 0x1e67c020, false},
    {"frintx d0, d1", 0x1e674020, false},
    {"frintn v0.4s, v1.4s", 0x4e218820, true},
    {"frintp v0.4s, v1.4s", 0x4ea18820, true},
    {"frintm v0.4s, v1.4s", 0x4e219820, true},
    {"frintz v0.4s, v1.4s", 0x4ea19820, true},
    {"frinti v0.4s, v1.4s", 0x6ea19820, true},
    {"frintx v0.4s, v1.4s", 0x6e219820, true},
    {"frinta v0.4s, v1.4s", 0x6e218820, true},
    {"frinta d0, d1", 0x1e664020, false},
    {"frinta v0.2d, v1.2d", 0x6e618820, false},
    {"frinta v0.2s, v1.2s", 0x2e218820, true},
    {"fcvtas w0, s1", 0x1e240020, true},
    {"fcvtas x0, d1", 0x9e640020, false},
    {"fcvtas w0, d1", 0x1e640020, false},
    {"fcvtas x0, s1", 0x9e240020, true},
    {"fcvtau w0, s1", 0x1e250020, true},
    {"fcvtau x0, d1", 0x9e650020, false},
    {"fcvtas v0.4s, v1.4s", 0x4e21c820, true},
    {"fcvtas v0.2d, v1.2d", 0x4e61c820, false},
    {"fcvtas v0.2s, v1.2s", 0x0e21c820, true},
    {"fcvtau v0.4s, v1.4s", 0x6e21c820, true},
    {"fcvtau v0.2d, v1.2d", 0x6e61c820, false},
    {"fcvtas s0, s1", 0x5e21c820, true},
    {"fcvtas d0, d1", 0x5e61c820, false},
    {"fcvtau s0, s1", 0x7e21c820, true},
    {"fcvtau d0, d1", 0x7e61c820, false},
    {"frintm v0.2d, v1.2d", 0x4e619820, false},
    {"frintp v0.2d, v1.2d", 0x4ee18820, false},
    {"frintn v0.2d, v1.2d", 0x4e618820, false},
    {"frintz v0.2s, v1.2s", 0x0ea19820, true},
    {"frintm v0.2s, v1.2s", 0x0e219820, true},
    {"frintx v0.2d, v1.2d", 0x6e619820, false},
    {"scvtf s0, w1, #3", 0x1e02f420, true},
    {"scvtf d0, x1, #20", 0x9e42b020, false},
    {"ucvtf s0, w1, #16", 0x1e03c020, true},
    {"ucvtf d0, x1, #64", 0x9e430020, false},
    {"scvtf s0, x1, #32", 0x9e028020, true},
    {"ucvtf d0, w1, #1", 0x1e43fc20, false},
    {"fcvtzs w0, s1, #3", 0x1e18f420, true},
    {"fcvtzs x0, d1, #20", 0x9e58b020, false},
    {"fcvtzu w0, s1, #16", 0x1e19c020, true},
    {"fcvtzu x0, d1, #64", 0x9e590020, false},
    {"fcvtzs w0, d1, #31", 0x1e588420, false},
    {"fcvtzs x0, s1, #40", 0x9e186020, true},
    {"scvtf v0.4s, v1.4s, #8", 0x4f38e420, true},
    {"ucvtf v0.2d, v1.2d, #33", 0x6f5fe420, false},
    {"scvtf v0.2s, v1.2s, #1", 0x0f3fe420, true},
    {"ucvtf s0, s1, #12", 0x7f34e420, true},
    {"scvtf d0, d1, #63", 0x5f41e420, false},
    {"fcvtzs v0.4s, v1.4s, #8", 0x4f38fc20, true},
    {"fcvtzu v0.2d, v1.2d, #33", 0x6f5ffc20, false},
    {"fcvtzs v0.2s, v1.2s, #31", 0x0f21fc20, true},
    {"fcvtzu s0, s1, #12", 0x7f34fc20, true},
    {"fcvtzs d0, d1, #52", 0x5f4cfc20, false},
    {"ucvtf s0, x1", 0x9e230020, true},
    {"ucvtf d0, x1", 0x9e630020, false},
    {"ucvtf s0, x1, #7", 0x9e03e420, true},
    {"ucvtf d0, x1, #50", 0x9e433820, false},
    {"fcvtn v0.2s, v1.2d", 0x0e616820, false},
    {"fcvtn2 v0.4s, v1.2d", 0x4e616820, false},
    {"fcvtl v0.2d, v1.2s", 0x0e617820, true},
    {"fcvtl2 v0.2d, v1.4s", 0x4e617820, true},
};
// Integers near the float/double rounding boundaries and >= 2^63.
uint64_t ConvertInteger() {
  const uint64_t r = Next();
  switch (r & 3) {
    case 0:
      return (1ull << 63) | (Next() >> ((r >> 8) & 63));
    case 1:
      return (Next() | 1) >> ((r >> 8) & 63);
    default:
      return IntegerValue();
  }
}
// Floats near integers and halfway points, and the generic edge values.
__uint128_t RoundVector(bool single) {
  __uint128_t v = 0;
  for (unsigned lane = 0; lane < (single ? 4u : 2u); ++lane) {
    const uint64_t r = Next();
    uint64_t bits;
    if ((r & 3) == 0) {
      const double base = double(int64_t(Next() % 4001) - 2000) / 4.0;
      bits = single ? FloatToBits(float(base)) + (r >> 8) % 3 - 1
                    : DoubleToBits(base) + (r >> 8) % 3 - 1;
      if (single) bits &= 0xffffffffu;
    } else {
      bits = Value(single);
    }
    v |= __uint128_t{bits} << (lane * (single ? 32 : 64));
  }
  return v;
}
void ConvertRoundMatchesExactPath(bool production) {
  LiteTranslateParams switches;
  switches.enable_native_fp_round = switches.enable_native_fp_fixed =
      switches.enable_native_ucvtf64 = switches.enable_native_fp_vconvert =
          switches.enable_native_ties_away = true;
  constexpr uint32_t kFpcr[] = {0,          0x00400000, 0x00800000, 0x00c00000,
                                0x01000000, 0x02000000, 0x03000000};
  size_t native_bytes = 0, exact_bytes = 0;
  for (const auto& form : kConvertForms) {
    SCOPED_TRACE(form.name);
    MachineCode native_code, exact_code;
    std::vector<uint32_t> native_words, exact_words;
    {
      ScopedSwitches scoped(&switches);
      if (production)
        native_bytes += CompileWords({form.word}, true, true, native_code, native_words, true,
                                     true, true, true, true, true, true, false, true, false, true,
                                     true, true, true, true);
      else
        native_bytes += CompileWords({form.word}, true, false, native_code, native_words);
    }
    exact_bytes += CompileWords({form.word}, false, false, exact_code, exact_words);
    // The ties-away forms run natively: the body holds more than the branch
    // to the exact path that it holds without the switch.
    if (!production && (!strncmp(form.name, "frinta", 6) || !strncmp(form.name, "fcvta", 5))) {
      auto off = switches;
      off.enable_native_ties_away = false;
      uint64_t body[2] = {0, 0};
      for (bool ties : {false, true}) {
        TranslationDiagnostics diagnostics;
        MachineCode code;
        std::vector<uint32_t> words;
        ScopedSwitches scoped(ties ? &switches : &off);
        g_diagnostics = &diagnostics;
        CompileWords({form.word}, true, false, code, words);
        g_diagnostics = nullptr;
        for (uint64_t bytes : diagnostics.bytes[static_cast<size_t>(CodeArea::kBody)])
          body[ties] += bytes;
      }
      EXPECT_GT(body[1], body[0] + 16);
      printf("NATIVE_TIES_AWAY %s body native=%llu exact=%llu\n",
             form.name,
             (unsigned long long)body[1],
             (unsigned long long)body[0]);
    }
    ScopedExecRegion native(&native_code), exact(&exact_code);
    g_rng = 0xC0417 ^ form.word ^ (production ? 0x1000 : 0);
    for (uint32_t fpcr : kFpcr) {
      for (unsigned i = 0; i < 2048; ++i) {
        ThreadState expected{}, actual{};
        for (unsigned reg = 0; reg < 4; ++reg) expected.cpu.v[reg] = RoundVector(form.single);
        for (unsigned reg = 0; reg < 4; ++reg) expected.cpu.x[reg] = ConvertInteger();
        expected.cpu.flags = 0xb;
        expected.cpu.cached_fpcr = fpcr;
        expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
        actual.cpu = expected.cpu;
        {
          ScopedTrampolineMode off(0);
          Execute(exact.GetHostCodeAddr(), exact_words, expected);
        }
        {
          ScopedTrampolineMode mode(production ? kChainedFpModeOn : 0);
          Execute(native.GetHostCodeAddr(), native_words, actual);
        }
        for (unsigned reg = 0; reg < 4; ++reg)
          ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg])
              << "v" << reg << std::hex << " fpcr=" << fpcr << " v1=" << uint64_t(expected.cpu.v[1] >> 64)
              << ":" << uint64_t(expected.cpu.v[1]) << " v0in=" << uint64_t(expected.cpu.v[0] >> 64)
              << " x1=" << expected.cpu.x[1] << " got=" << uint64_t(actual.cpu.v[reg] >> 64) << ":"
              << uint64_t(actual.cpu.v[reg]) << " want=" << uint64_t(expected.cpu.v[reg] >> 64) << ":"
              << uint64_t(expected.cpu.v[reg]);
        for (unsigned reg = 0; reg < 4; ++reg)
          ASSERT_EQ(actual.cpu.x[reg], expected.cpu.x[reg])
              << "x" << reg << std::hex << " fpcr=" << fpcr << " v1=" << uint64_t(expected.cpu.v[1]);
        // Narrowing may round to a subnormal: the documented UFC deviation
        // of native FP (tininess after rounding), never under FZ/DN/AH.
        const bool fallback = (fpcr & 0x03000003) != 0;
        const uint32_t allowed = !fallback && !strncmp(form.name, "fcvtn", 5) ? 0x8u : 0u;
        ASSERT_EQ((actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr) & ~allowed, 0u)
            << std::hex << "fpcr=" << fpcr << " v1=" << uint64_t(expected.cpu.v[1])
            << " x1=" << expected.cpu.x[1] << " exact=" << expected.cpu.emulated_fpsr
            << " native=" << actual.cpu.emulated_fpsr;
      }
    }
  }
  printf("NATIVE_FP_CONVERT production=%d bytes native=%zu exact=%zu forms=%zu\n", production,
         native_bytes, exact_bytes, std::size(kConvertForms));
}
TEST(NativeFpTest, ConvertRoundMatchesExactPath) { ConvertRoundMatchesExactPath(false); }
TEST(NativeFpTest, ConvertRoundProductionMatchesExactPath) { ConvertRoundMatchesExactPath(true); }

// With enable_fz_ignore, MSR FPCR of an FZ value runs later FP code exactly as
// with FZ clear (subnormal inputs and results kept, same FPSR), while MRS
// FPCR and the stored bit return the written FZ. Unified and Lite code, and
// an entry that already holds an ignored FZ.
TEST(NativeFpTest, FzIgnoreRunsAsOrdinaryFpcr) {
  // msr fpcr,x1; fmul s0,s1,s2; fadd s5,s1,s2; fmla v8,v1,v2[0]; fmul v9,v1,v2; mrs x3,fpcr
  const std::vector<uint32_t> with_write = {0xd51b4401, 0x1e220820, 0x1e222825,
                                            0x4f821028, 0x6e22dc29, 0xd53b4403};
  // fmul s0,s1,s2; fmla v8,v1,v2[0]; mrs x3,fpcr
  const std::vector<uint32_t> without_write = {0x1e220820, 0x4f821028, 0xd53b4403};
  constexpr uint32_t kFpcr[] = {0x01000000, 0x01400000, 0x01c00000, 0x03000000, 0, 0x00800000};
  for (bool unified : {true, false}) {
    for (bool write : {true, false}) {
      SCOPED_TRACE(testing::Message() << "unified " << unified << " write " << write);
      const auto& words_in = write ? with_write : without_write;
      MachineCode ignore_code, reference_code;
      std::vector<uint32_t> ignore_words, reference_words;
      CompileWords(words_in, unified, true, ignore_code, ignore_words, true, true, true, true,
                   true, true, true, false, unified, false, true, unified);
      CompileWords(words_in, unified, true, reference_code, reference_words, true, true, true,
                   true, true, true, true, false, unified, false, false, unified);
      ScopedExecRegion ignore(&ignore_code), reference(&reference_code);
      g_rng = 0xF161 ^ (unified * 2 + write);
      for (unsigned i = 0; i < 20000; ++i) {
        const uint32_t fpcr = kFpcr[i % std::size(kFpcr)];
        ThreadState expected{}, actual{};
        for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(true);
        expected.cpu.flags = 0xb;
        expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
        actual.cpu = expected.cpu;
        // Reference: the same code under the FPCR without FZ.
        expected.cpu.x[1] = fpcr & ~kFpcrFz;
        actual.cpu.x[1] = fpcr;
        expected.cpu.cached_fpcr = write ? 0 : fpcr & ~kFpcrFz;
        actual.cpu.cached_fpcr = write ? 0 : EffectiveFpcr(fpcr, true);
        {
          ScopedTrampolineMode on(kChainedFpModeOn);
          Execute(reference.GetHostCodeAddr(), reference_words, expected);
          Execute(ignore.GetHostCodeAddr(), ignore_words, actual);
        }
        for (unsigned reg = 0; reg < 12; ++reg)
          ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg])
              << "v" << reg << std::hex << " fpcr=" << fpcr << std::dec << " sample " << i;
        ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr)
            << std::hex << "fpcr=" << fpcr << std::dec << " sample " << i;
        ASSERT_EQ(actual.cpu.x[3], fpcr) << "MRS FPCR, sample " << i;
        ASSERT_EQ(actual.cpu.cached_fpcr, EffectiveFpcr(fpcr, true));
        ASSERT_EQ(actual.cpu.insn_addr - ToGuestAddr(ignore_words.data()),
                  expected.cpu.insn_addr - ToGuestAddr(reference_words.data()));
      }
    }
  }
  // Without the switch, MSR FPCR still drops a guest RES0 bit 31.
  MachineCode code;
  std::vector<uint32_t> words;
  CompileWords({0xd51b4401, 0xd53b4403}, true, true, code, words, true, true, true, true, true,
               true, true);
  ScopedExecRegion region(&code);
  ThreadState state{};
  state.cpu.x[1] = 0x81000000;
  {
    ScopedTrampolineMode on(kChainedFpModeOn);
    Execute(region.GetHostCodeAddr(), words, state);
  }
  EXPECT_EQ(state.cpu.cached_fpcr, 0x01000000u);
  EXPECT_EQ(state.cpu.x[3], 0x01000000u);
}

// enable_fz_guard_sharing: several FP operations of one block share inputs
// (FMLA by element over the same B and indexed registers, a 16-byte guard
// covering a later 4-byte use, an addend produced by the region's own FMLA),
// and a loop whose accumulators reach the header through block parameters.
// Inputs include subnormal and tiny values, so stored guards also fail;
// entries with ordinary FPCRs must never see stored bits.
TEST(NativeFpTest, FzGuardSharingSequencesMatchExactPath) {
  const std::vector<std::vector<uint32_t>> sequences = {
      // fmla v8,v1,v2[0]; fmla v9,v1,v2[1]; fmla v8,v3,v2[2]; fadd v10,v8,v9;
      // fmul v11,v1,v1; fmla v9,v3,v1[3]; fmul s4,s1,s3
      {0x4f821028, 0x4fa21029, 0x4f821868, 0x4e29d50a, 0x6e21dc2b, 0x4fa11869, 0x1e230824},
      // loop: fmla v8,v1,v2[0]; fmla v9,v1,v2[1]; fadd v10,v8,v9; subs x1,#1; b.ne
      {0x4f821028, 0x4fa21029, 0x4e29d50a, 0xf1000421, 0x54ffff81},
      // fmla v8,v1,v3 (4s) twice: the second addend is the first result
      {0x4e23cc28, 0x4e23cc28, 0x4e29d50a},
  };
  constexpr uint32_t kEntry[] = {0x01000000, 0x01c00000, 0, 0x01000000, 0x01400000, 0x00400000};
  for (bool deferred : {false, true}) {
    const uint8_t mode =
        deferred ? kChainedFpModeOn | kDeferredFpsrFlagsOn | kNativeFzOn : kChainedFpModeOn;
    for (unsigned index = 0; index < sequences.size(); ++index) {
      SCOPED_TRACE(testing::Message() << "sequence " << index << " deferred " << deferred);
      MachineCode shared_code, plain_code, exact_code;
      std::vector<uint32_t> shared_words, plain_words, exact_words;
      const size_t shared_bytes = CompileWords(sequences[index], true, true, shared_code,
                                               shared_words, true, true, true, true, true, true,
                                               true, deferred, true, true);
      const size_t plain_bytes = CompileWords(sequences[index], true, true, plain_code,
                                              plain_words, true, true, true, true, true, true,
                                              true, deferred, true, false);
      CompileWords(sequences[index], false, false, exact_code, exact_words);
      EXPECT_LT(shared_bytes, plain_bytes);
      printf("FZ_GUARD_SHARING sequence=%u deferred=%d bytes shared=%zu plain=%zu\n", index,
             deferred, shared_bytes, plain_bytes);
      ScopedExecRegion shared(&shared_code), exact(&exact_code);
      g_rng = 0xF5A2 ^ index;
      for (unsigned i = 0; i < 40000; ++i) {
        ThreadState expected{}, actual{};
        expected.cpu.cached_fpcr = kEntry[i % std::size(kEntry)];
        for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(true);
        // Mostly ordinary values, so that stored guards pass as well as fail.
        if (i % 4) {
          for (unsigned reg : {1u, 2u, 3u})
            expected.cpu.v[reg] = (Next() & 1) ? 0x3f8000003f400000ULL : 0xbf0000003e800000ULL;
        }
        expected.cpu.x[1] = 1 + Next() % 3;
        expected.cpu.flags = 0xb;
        expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
        actual.cpu = expected.cpu;
        {
          ScopedTrampolineMode off(0);
          Execute(exact.GetHostCodeAddr(), exact_words, expected);
        }
        {
          ScopedTrampolineMode on(mode);
          Execute(shared.GetHostCodeAddr(), shared_words, actual);
        }
        if (deferred) ASSERT_EQ(HostFlags(), 0u) << "pending Flags left for C++, sample " << i;
        for (unsigned reg = 0; reg < 12; ++reg)
          ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg])
              << "v" << reg << std::hex << " fpcr=" << expected.cpu.cached_fpcr << std::dec
              << " sample " << i;
        ASSERT_EQ(actual.cpu.x[1], expected.cpu.x[1]);
        ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
        ASSERT_EQ(actual.cpu.insn_addr - ToGuestAddr(shared_words.data()),
                  expected.cpu.insn_addr - ToGuestAddr(exact_words.data()));
        // Ordinary FPCRs keep the documented UFC deviation of native code.
        const uint32_t fz = expected.cpu.cached_fpcr & 0x01000000;
        const uint32_t diff = actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr;
        ASSERT_EQ(diff & (fz ? ~0u : ~0x8u), 0u)
            << std::hex << "exact=" << expected.cpu.emulated_fpsr
            << " native=" << actual.cpu.emulated_fpsr << " fpcr=" << expected.cpu.cached_fpcr
            << std::dec << " sample " << i;
      }
    }
  }
}

// Sequences that enter under FZ or switch between FZ and ordinary FPCRs
// mid-region: Flags raised under one mode must be kept or dropped by it.
TEST(NativeFpTest, NativeFzSequencesMatchExactPath) {
  const std::vector<std::vector<uint32_t>> sequences = {
      {0x1e222820, 0x1e220803, 0x1e251824, 0x1e21c0e6},  // fadd, fmul, fdiv, fsqrt
      {0x1e222820, 0xd51b4401, 0x1e220803, 0x1e251824},  // fadd, msr fpcr x1, fmul, fdiv
      {0x6e22dc24, 0x4e23d484, 0x4e24d485},              // fmul/fadd 4s
      {0x4e22cc28, 0x1e222030, 0x1e6b2949},              // fmla 4s, fcmpe, fadd d
      {0x1e222820, 0xd53b4420, 0x1e220803},              // fadd, mrs x0 fpsr, fmul
  };
  constexpr uint32_t kEntry[] = {0x01000000, 0x01c00000, 0, 0x01000000};
  constexpr uint32_t kModes[] = {0, 0x01000000, 0x01400000, 0x00c00000};
  for (bool deferred : {false, true}) {
    const uint8_t mode =
        deferred ? kChainedFpModeOn | kDeferredFpsrFlagsOn | kNativeFzOn : kChainedFpModeOn;
    for (unsigned index = 0; index < sequences.size(); ++index) {
      SCOPED_TRACE(testing::Message() << "sequence " << index << " deferred " << deferred);
      MachineCode native_code, exact_code;
      std::vector<uint32_t> native_words, exact_words;
      CompileWords(sequences[index],
                   true,
                   true,
                   native_code,
                   native_words,
                   true,
                   true,
                   true,
                   true,
                   true,
                   true,
                   true,
                   deferred,
                   true);
      CompileWords(sequences[index], false, false, exact_code, exact_words);
      ScopedExecRegion native(&native_code), exact(&exact_code);
      g_rng = 0xF25E ^ index;
      for (unsigned i = 0; i < 20000; ++i) {
        ThreadState expected{}, actual{};
        expected.cpu.cached_fpcr = kEntry[i % std::size(kEntry)];
        for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(reg != 9 && reg < 10);
        expected.cpu.x[1] = kModes[Next() % std::size(kModes)];
        expected.cpu.flags = 0xb;
        expected.cpu.emulated_fpsr = (i & 1) ? 0x08000010u : 0;
        actual.cpu = expected.cpu;
        {
          ScopedTrampolineMode off(0);
          Execute(exact.GetHostCodeAddr(), exact_words, expected);
        }
        {
          ScopedTrampolineMode on(mode);
          Execute(native.GetHostCodeAddr(), native_words, actual);
        }
        if (deferred) ASSERT_EQ(HostFlags(), 0u) << "pending Flags left for C++, sample " << i;
        for (unsigned reg = 0; reg < 12; ++reg)
          ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]) << "v" << reg << " sample " << i;
        ASSERT_EQ(actual.cpu.x[0], expected.cpu.x[0]) << "MRS FPSR value, sample " << i;
        ASSERT_EQ(actual.cpu.cached_fpcr, expected.cpu.cached_fpcr);
        // Ordinary FPCRs keep the documented UFC deviation of native code.
        const uint32_t diff = actual.cpu.emulated_fpsr ^ expected.cpu.emulated_fpsr;
        ASSERT_EQ(diff & ~0x8u, 0u)
            << std::hex << "exact=" << expected.cpu.emulated_fpsr
            << " native=" << actual.cpu.emulated_fpsr << std::dec << " sample " << i;
      }
    }
  }
}

// With deferred Flags every host Flag in generated code is a guest exception,
// so Flags that C++ left behind must not reach guest FPSR: the entry
// trampoline clears them, also when no FCSR mode change is needed.
TEST(NativeFpTest, DeferredFpsrFlagsIgnoreFlagsLeftByCpp) {
  const std::vector<std::vector<uint32_t>> sequences = {
      {0x1e242883},  // fadd s3, s4, s4: exact, lazy region
      {0xd53b4420},  // mrs x0, fpsr: settles at entry
  };
  ScopedTrampolineMode on(kChainedFpModeOn | kDeferredFpsrFlagsOn);
  for (unsigned index = 0; index < sequences.size(); ++index) {
    SCOPED_TRACE(testing::Message() << "sequence " << index);
    MachineCode code;
    std::vector<uint32_t> words;
    CompileDeferred(sequences[index], code, words);
    ScopedExecRegion region(&code);
    for (uint32_t fpcr : {0u, 0x00400000u, 0x01000000u}) {
      ThreadState state{};
      state.cpu.cached_fpcr = fpcr;
      state.cpu.v[4] = 0x3f800000;  // 1.0f
      state.cpu.x[0] = ~0ULL;
      const uint32_t all = 0x1f << 16;
      asm volatile("movgr2fcsr $fcsr2, %0" ::"r"(all) : "memory");
      state.cpu.insn_addr = ToGuestAddr(words.data());
      SetResidence(state, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&state, AsHostCode(region.GetHostCodeAddr()));
      EXPECT_EQ(state.cpu.emulated_fpsr, 0u) << std::hex << "fpcr=" << fpcr;
      if (index == 1) EXPECT_EQ(state.cpu.x[0], 0u) << std::hex << "fpcr=" << fpcr;
      asm volatile("movgr2fcsr $fcsr2, $zero" ::: "memory");
    }
  }
}

// enable_lbt_across_fp: a B.cond after FP work reads the LBT flags of an
// earlier SUBS. Compare against the same code with the flag owner dropped at
// every FP node. FZ forces the exact-path leaf call between the two, and the
// FCMP case checks that an FP compare's NZCV is never mistaken for LBT state.
TEST(NativeFpTest, LbtFlagsSurviveFpNodes) {
  // subs x1,x1,#1; <fp>; b.<cond> +8; movz x3,#1; (nop padding)
  constexpr uint32_t kFp[] = {0x1e222800,   // fadd s0,s0,s2
                              0x1e6b2949,   // fadd d9,d10,d11
                              0x4e22cc28,   // fmla v8.4s,v1.4s,v2.4s
                              0x1e222000};  // fcmp s0,s2 (overwrites NZCV)
  constexpr uint32_t kConditions[] = {0x0, 0x1, 0x2, 0x3, 0x8, 0x9, 0xa, 0xb, 0xc, 0xd};
  constexpr uint64_t kX1[] = {0, 1, 2, 0x8000000000000000ULL, 0x8000000000000001ULL,
                              0xffffffffffffffffULL, 0x7fffffffffffffffULL};
  constexpr uint32_t kFpcr[] = {0, 0x01000000};
  size_t across_bytes = 0, baseline_bytes = 0;
  for (uint32_t fp : kFp) {
    for (uint32_t cond : kConditions) {
      SCOPED_TRACE(testing::Message() << std::hex << "fp=" << fp << " cond=" << cond);
      const std::vector<uint32_t> body = {0xf1000421, fp, 0x54000040 | cond, 0xd2800023};
      MachineCode across_code, baseline_code;
      std::vector<uint32_t> across_words, baseline_words;
      across_bytes += CompileWords(body, true, true, across_code, across_words, true, true);
      baseline_bytes +=
          CompileWords(body, true, true, baseline_code, baseline_words, true, false);
      ScopedExecRegion across(&across_code), baseline(&baseline_code);
      g_rng = 0xA5A5 ^ fp ^ cond;
      for (uint64_t x1 : kX1) {
        for (uint32_t fpcr : kFpcr) {
          ThreadState expected{}, actual{};
          for (unsigned reg = 0; reg < 12; ++reg) expected.cpu.v[reg] = Vector(reg != 9 && reg < 10);
          expected.cpu.v[10] = Vector(false);
          expected.cpu.v[11] = Vector(false);
          expected.cpu.x[1] = x1;
          expected.cpu.x[3] = 0;
          expected.cpu.flags = Next() & 0xf;
          expected.cpu.cached_fpcr = fpcr;
          actual.cpu = expected.cpu;
          Execute(baseline.GetHostCodeAddr(), baseline_words, expected);
          Execute(across.GetHostCodeAddr(), across_words, actual);
          ASSERT_EQ(actual.cpu.x[1], expected.cpu.x[1]);
          ASSERT_EQ(actual.cpu.x[3], expected.cpu.x[3]) << "branch taken differently, x1=" << x1;
          ASSERT_EQ(actual.cpu.flags, expected.cpu.flags) << "x1=" << x1;
          for (unsigned reg = 0; reg < 12; ++reg)
            ASSERT_TRUE(actual.cpu.v[reg] == expected.cpu.v[reg]) << "v" << reg;
          ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr);
          ASSERT_EQ(actual.cpu.insn_addr - ToGuestAddr(across_words.data()),
                    expected.cpu.insn_addr - ToGuestAddr(baseline_words.data()));
        }
      }
    }
  }
  // Reading LBT flags is shorter than decoding the materialized NZCV.
  EXPECT_LT(across_bytes, baseline_bytes);
  printf("LBT_ACROSS_FP bytes across=%zu baseline=%zu\n", across_bytes, baseline_bytes);
}

// Every test must leave the host rounding mode and exception enables
// (FCSR 0x31f) at the process default. A test that does not (e.g. code that
// left generated code without the trampolines' host-mode restore) would make
// later tests compute host FP results, such as interpreter references, in a
// different mode. Report the first offender by name and reset the mode.
class HostFcsrModeListener : public ::testing::EmptyTestEventListener {
  // Code built with explicit parameters assumes default trampolines, but
  // initializing the runtime applies the process configuration (device
  // properties included) to them. Tests of configured code opt back in.
  void OnTestStart(const ::testing::TestInfo&) override {
    saved_mode_ = berberis_chained_fp_mode;
    berberis_chained_fp_mode = 0;
    // Likewise berberis.fz_ignore and fast_nan, which C++ FPCR writers (the
    // interpreter, signal return) follow: tests expect architectural FZ/DN.
    saved_fz_ignore_ = g_fz_ignore;
    g_fz_ignore = false;
    saved_fast_nan_ = g_fast_nan;
    g_fast_nan = false;
  }
  uint8_t saved_mode_ = 0;
  bool saved_fz_ignore_ = false;
  bool saved_fast_nan_ = false;
  void OnTestEnd(const ::testing::TestInfo& info) override {
    berberis_chained_fp_mode = saved_mode_;
    g_fz_ignore = saved_fz_ignore_;
    g_fast_nan = saved_fast_nan_;
    uint32_t fcsr;
    asm volatile("movfcsr2gr %0, $fcsr0" : "=r"(fcsr));
    if ((fcsr & 0x31f) == 0) return;
    printf("HOST_FCSR_MODE_LEAK after %s.%s: 0x%x\n", info.test_suite_name(), info.name(), fcsr);
    ADD_FAILURE() << "host FCSR mode left at 0x" << std::hex << fcsr;
    asm volatile("movgr2fcsr $fcsr0, %0" ::"r"(fcsr & ~0x31fu) : "memory");
  }
};
[[maybe_unused]] const bool kHostFcsrModeListener = [] {
  ::testing::UnitTest::GetInstance()->listeners().Append(new HostFcsrModeListener);
  return true;
}();

TEST(NativeFpTest, DisabledByDefaultAndKeyedSeparately) {
  LiteTranslateParams p;
  EXPECT_FALSE(p.enable_native_fp);
  EXPECT_FALSE(p.enable_lazy_fpsr);
  EXPECT_FALSE(p.enable_fp_result_insert);
  EXPECT_FALSE(p.enable_lbt_across_fp);
  EXPECT_FALSE(p.enable_fpcr_flag);
  EXPECT_FALSE(p.enable_fp_special_fallback);
  EXPECT_FALSE(p.enable_eager_fp_environment);
  EXPECT_FALSE(p.enable_bitwise_fp_skip_fcsr);
  EXPECT_FALSE(p.enable_chained_fp_mode);
  EXPECT_FALSE(p.enable_deferred_fpsr_flags);
  EXPECT_FALSE(p.enable_native_fz);
  EXPECT_FALSE(p.enable_fz_guard_sharing);
  EXPECT_FALSE(p.enable_fz_ignore);
  EXPECT_FALSE(p.enable_fast_nan);
  EXPECT_FALSE(p.enable_native_fp_step);
  EXPECT_FALSE(p.enable_fast_estimate);
  EXPECT_FALSE(p.enable_native_fp_round);
  EXPECT_FALSE(p.enable_native_ties_away);
  EXPECT_FALSE(p.enable_native_fp_fixed);
  EXPECT_FALSE(p.enable_native_ucvtf64);
  EXPECT_FALSE(p.enable_native_fp_vconvert);
  EXPECT_FALSE(p.enable_wide_hot_regions);
  // The second schema word keys the new exact conversion lowerings.
  bool round_keyed = false, fixed_keyed = false, ucvtf_keyed = false, vconvert_keyed = false,
       wide_keyed = false, ties_keyed = false;
  for (auto member : kLiteCodegenOptions2) {
    ties_keyed |= member == &LiteTranslateParams::enable_native_ties_away;
    vconvert_keyed |= member == &LiteTranslateParams::enable_native_fp_vconvert;
    wide_keyed |= member == &LiteTranslateParams::enable_wide_hot_regions;
    round_keyed |= member == &LiteTranslateParams::enable_native_fp_round;
    fixed_keyed |= member == &LiteTranslateParams::enable_native_fp_fixed;
    ucvtf_keyed |= member == &LiteTranslateParams::enable_native_ucvtf64;
  }
  EXPECT_TRUE(round_keyed);
  EXPECT_TRUE(fixed_keyed);
  EXPECT_TRUE(ucvtf_keyed);
  EXPECT_TRUE(vconvert_keyed);
  EXPECT_TRUE(wide_keyed);
  EXPECT_TRUE(ties_keyed);
  // The trampoline flag itself follows the process configuration (device
  // properties included) once any test initializes the runtime.
  EXPECT_FALSE(kChainedFpModeDefault);
  // Deferred Flags need every condition; any one off disables them.
  LiteTranslateParams all;
  all.enable_native_fp = all.enable_lazy_fpsr = all.enable_fp_special_fallback = true;
  all.enable_chained_fp_mode = all.enable_deferred_fpsr_flags = true;
  EXPECT_TRUE(DeferredFpsrFlags(all));
  for (auto member : {&LiteTranslateParams::enable_native_fp,
                      &LiteTranslateParams::enable_lazy_fpsr,
                      &LiteTranslateParams::enable_fp_special_fallback,
                      &LiteTranslateParams::enable_chained_fp_mode,
                      &LiteTranslateParams::enable_deferred_fpsr_flags}) {
    LiteTranslateParams q = all;
    q.*member = false;
    EXPECT_FALSE(DeferredFpsrFlags(q));
  }
  bool deferred_keyed = false, fz_keyed = false, sharing_keyed = false, ignore_keyed = false,
       nan_keyed = false, step_keyed = false, estimate_keyed = false;
  for (auto member : kLiteCodegenOptions) {
    step_keyed |= member == &LiteTranslateParams::enable_native_fp_step;
    estimate_keyed |= member == &LiteTranslateParams::enable_fast_estimate;
    deferred_keyed |= member == &LiteTranslateParams::enable_deferred_fpsr_flags;
    fz_keyed |= member == &LiteTranslateParams::enable_native_fz;
    sharing_keyed |= member == &LiteTranslateParams::enable_fz_guard_sharing;
    ignore_keyed |= member == &LiteTranslateParams::enable_fz_ignore;
    nan_keyed |= member == &LiteTranslateParams::enable_fast_nan;
  }
  EXPECT_TRUE(ignore_keyed);
  EXPECT_TRUE(nan_keyed);
  EXPECT_TRUE(step_keyed);
  EXPECT_TRUE(estimate_keyed);
  EXPECT_TRUE(deferred_keyed);
  EXPECT_TRUE(fz_keyed);
  EXPECT_TRUE(sharing_keyed);
  // FZ guard sharing needs native FZ and the FPCR flag register.
  LiteTranslateParams sharing;
  sharing.enable_fz_guard_sharing = sharing.enable_native_fz = true;
  sharing.enable_native_fp = sharing.enable_fp_special_fallback = true;
  EXPECT_FALSE(FzGuardSharing(sharing));
  sharing.enable_fpcr_flag = true;
  EXPECT_TRUE(FzGuardSharing(sharing));
  // Native FZ needs native FP and the special-FPCR fallback.
  LiteTranslateParams fz;
  fz.enable_native_fz = true;
  EXPECT_FALSE(NativeFz(fz));
  fz.enable_native_fp = fz.enable_fp_special_fallback = true;
  EXPECT_TRUE(NativeFz(fz));
  EXPECT_EQ(FpFlagsDropMask(false), 0x703u);
  EXPECT_EQ(FpFlagsDropMask(true), 0x702u);
  // Persistent JIT records and AOT artifacts must not mix native/exact code.
  bool keyed = false;
  bool lazy_keyed = false;
  bool insert_keyed = false;
  bool across_keyed = false;
  bool flag_keyed = false;
  bool special_keyed = false;
  bool eager_keyed = false;
  bool bitwise_keyed = false;
  bool chained_keyed = false;
  for (auto member : kLiteCodegenOptions) {
    keyed |= member == &LiteTranslateParams::enable_native_fp;
    lazy_keyed |= member == &LiteTranslateParams::enable_lazy_fpsr;
    insert_keyed |= member == &LiteTranslateParams::enable_fp_result_insert;
    across_keyed |= member == &LiteTranslateParams::enable_lbt_across_fp;
    flag_keyed |= member == &LiteTranslateParams::enable_fpcr_flag;
    special_keyed |= member == &LiteTranslateParams::enable_fp_special_fallback;
    eager_keyed |= member == &LiteTranslateParams::enable_eager_fp_environment;
    bitwise_keyed |= member == &LiteTranslateParams::enable_bitwise_fp_skip_fcsr;
    chained_keyed |= member == &LiteTranslateParams::enable_chained_fp_mode;
  }
  EXPECT_TRUE(keyed);
  EXPECT_TRUE(lazy_keyed);
  EXPECT_TRUE(insert_keyed);
  EXPECT_TRUE(across_keyed);
  EXPECT_TRUE(flag_keyed);
  EXPECT_TRUE(special_keyed);
  EXPECT_TRUE(eager_keyed);
  EXPECT_TRUE(bitwise_keyed);
  EXPECT_TRUE(chained_keyed);
}

}  // namespace
}  // namespace berberis
