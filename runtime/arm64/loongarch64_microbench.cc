/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <time.h>

#include <array>
#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <string_view>
#include <vector>

#include "berberis/assembler/machine_code.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"

namespace berberis {
namespace {

bool g_value_ir = true;
bool g_extended_value_ir = true;
bool g_general_optimizations = true;
bool g_expanded_optimizations = true;
bool g_simd_ir = true;
bool g_fp_ir = true;
bool g_fp_spans = true;
bool g_fp_guards = true;
bool g_deferred_writeback = true;
bool g_recovery_snapshots = true;

constexpr uint64_t kDefaultIterations = 200'000;
constexpr uint64_t kWarmupIterations = 2'000;

uint64_t MonotonicNanos() {
  timespec ts{};
  if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts) != 0) {
    std::abort();
  }
  return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ULL + ts.tv_nsec;
}

std::vector<uint32_t> MakeRepeated(uint32_t insn) {
  return std::vector<uint32_t>(64, insn);
}

std::vector<uint32_t> MakeConditionalFallthrough() {
  std::vector<uint32_t> code;
  code.reserve(64);
  for (uint32_t index = 0; index < 64; index += 2) {
    // CBZ X20 targets the end of the region.  X20 is non-zero in the
    // benchmark, so execution measures the sequential fallthrough path while
    // still exercising conditional-side-exit code layout.
    uint32_t displacement_in_insns = 64 - index;
    code.push_back(0xb400'0000u | (displacement_in_insns << 5) | 20u);
    code.push_back(0x8b02'0020u);  // add x0,x1,x2
  }
  return code;
}

std::vector<uint32_t> MakeMixed() {
  constexpr uint32_t kPattern[] = {
      0x8b02'0020u,  // add x0,x1,x2
      0x6e22'1c20u,  // eor v0.16b,v1.16b,v2.16b
      0x4e22'cc20u,  // fmla v0.4s,v1.4s,v2.4s
      0x9100'0400u,  // add x0,x0,#1
  };
  std::vector<uint32_t> code;
  code.reserve(64);
  for (size_t i = 0; i < 64; ++i) {
    code.push_back(kPattern[i % std::size(kPattern)]);
  }
  return code;
}

std::vector<uint32_t> MakeBenchmark(std::string_view name) {
  std::vector<uint32_t> hot_pattern;
  if (name == "ir_expanded_mul_bitfield") {
    std::vector<uint32_t> code;
    for (unsigned round = 0; round < 2; ++round)
      for (unsigned r = 0; r < 16; ++r) {
        code.push_back(0x9b147800u | (((r + 15) % 16) << 5) | r);  // madd xN,xPrev,x20,x30
        code.push_back(0xd348dc00u | (r << 5) | r);                // ubfx xN,xN,#8,#48
      }
    return code;
  }
  if (name == "ir_expanded_simd") hot_pattern = {0x4f215400, 0x6e218c00, 0x4e813800, 0x6e011800};
  if (name == "ir_expanded_fp_pressure") {
    std::vector<uint32_t> code;
    for (unsigned round = 0; round < 4; ++round) {
      for (unsigned r = 0; r < 5; ++r) code.push_back(0x91000400u | (20u << 5) | r);
      code.insert(code.end(), {0x4fa29020, 0x4fa29000});
      for (unsigned r = 1; r < 5; ++r) code.push_back(0x8b000000u | (r << 16));
    }
    return code;
  }
  if (name == "ir_general_cse") {
    std::vector<uint32_t> code;
    for (unsigned round = 0; round < 4; ++round) {
      for (unsigned r = 0; r < 8; ++r) code.push_back(0x8b140e60u | r);  // add xN,x19,x20,lsl #3
      for (unsigned r = 0; r < 8; ++r) code.push_back(0xca000108u | (r << 16));  // eor x8,x8,xN
    }
    return code;
  }
  if (name == "ir_general_pressure") {
    std::vector<uint32_t> code;
    for (unsigned i = 0; i < 16; ++i) {
      code.push_back(0x91000400u | (20u << 5) | i);
      code.push_back(0x91000800u | (20u << 5) | i);
    }
    for (unsigned i = 0; i < 16; ++i) code.push_back(0x8b000000u | (i << 16) | (18u << 5) | 18);
    return code;
  }
  if (name == "ir_general_join_loop") {
    std::vector<uint32_t> code{0xd2800109};  // eight iterations
    constexpr unsigned regs[] = {0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19};
    code.push_back(0x8b160eb7);  // invariant x23 = x21 + x22<<3
    unsigned previous = 19;
    for (unsigned i = 0; i < 16; ++i) {
      if (i == 5) code.push_back(0x36000089);  // alternating if, skip three additions
      code.push_back(0x91000400u | (previous << 5) | regs[i]);
      previous = regs[i];
    }
    code.push_back(0xd1000529);
    code.push_back(0xb5000009u | (((1u - code.size()) & 0x7ffff) << 5));
    return code;
  }
  if (name == "ir_general_fp_memory")
    hot_pattern = {0x4e22cc20, 0x910006b5, 0xf9401155, 0x4ea2cc20};
  if (name == "ir_value_dead") hot_pattern = {0x8b020020, 0xca040060, 0x8b010040, 0x8b040060};
  if (name == "ir_cross_branch" || name == "ir_cross_loop") {
    constexpr unsigned regs[] = {0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19};
    std::vector<uint32_t> code;
    if (name == "ir_cross_loop") code.push_back(0xd2800109);  // mov x9,#8
    for (unsigned round = 0; round < (name == "ir_cross_loop" ? 1u : 4u); ++round) {
      unsigned previous = 19;
      for (unsigned r = 0; r < 16; ++r) {
        code.push_back(0x91000400u | (previous << 5) | regs[r]);
        previous = regs[r];
        if (r == 7 && name == "ir_cross_branch") code.push_back(0xb40000b4);  // cbz x20,+20
      }
    }
    if (name == "ir_cross_loop") {
      code.push_back(0xd1000529);  // sub x9,x9,#1
      code.push_back(0xb5fffde9);  // cbnz x9,-68 (after the mov)
    }
    return code;
  }
  if (name == "ir_cross_memory" || name == "ir_cross_fp") {
    std::vector<uint32_t> code;
    constexpr unsigned regs[] = {0, 1, 2, 3, 4, 5, 6, 7, 12, 13, 14, 15, 16, 17, 18, 19};
    for (unsigned round = 0; round < 2; ++round) {
      for (unsigned reg = 0; reg < 16; ++reg) {
        code.push_back(0x8b140000u | (regs[(reg + 15) % 16] << 5) | regs[reg]);
        code.push_back(name == "ir_cross_memory" ? 0xf9401155u
                       : reg & 1                 ? 0x4ea2cc20u
                                                 : 0x4e22cc20u);
      }
    }
    return code;
  }
  if (name == "ir_value_live") {
    std::vector<uint32_t> code;
    for (unsigned round = 0; round < 4; ++round) {
      for (unsigned reg = 0; reg < 16; ++reg)
        code.push_back(0x8b140000u | (((reg + 15) % 16) << 5) | reg);
      code.push_back(0xd503201f);  // Effect boundary between independent spans.
    }
    return code;
  }
  if (name == "ir_value_chain") {
    std::vector<uint32_t> code;
    for (unsigned round = 0; round < 4; ++round) {
      for (unsigned reg = 0; reg < 16; ++reg)
        code.push_back(0x8b140000u | (((reg + 15) % 16) << 5) | reg);
    }
    return code;
  }
  if (name == "ir_value_alias") hot_pattern = {0xaa0103e0, 0x8b030041, 0xcb040002, 0xca020020};

  if (name == "ir_writeback_gpr") hot_pattern = {0x91000400, 0x91000800, 0x91000421, 0x91000821};
  if (name == "ir_writeback_simd") hot_pattern = {0x4e228400, 0x6e228400, 0x4e228421, 0x6e228421};
  if (name == "ir_fp_facts") hot_pattern = {0x528000e0, 0x6ea0f863, 0x11000801, 0x11000422};
  if (name == "fp_span_fma_s") hot_pattern = {0x4e22cc20, 0x4e22cc23, 0x4ea2cc20, 0x4ea2cc23};
  if (name == "fp_span_fma_d") hot_pattern = {0x4e62cc20, 0x4e62cc23, 0x4ee2cc20, 0x4ee2cc23};
  if (name == "fp_span_add_s") hot_pattern = {0x4e22d420, 0x4ea2d400, 0x6e22dc03, 0x4e21d460};
  if (name == "fp_span_add_d") hot_pattern = {0x4e62d420, 0x4ee2d400, 0x6e62dc03, 0x4e61d460};
  if (name == "ir_fp_live") hot_pattern = {0x4f00e407, 0x4e22cc20, 0x6e22dc23, 0x6ea1f864};
  if (name == "ir_writeback_memory") hot_pattern = {0x91000400, 0x91000800, 0xf9400142, 0x91000400};
  if (name == "ir_simd_constants") hot_pattern = {0x4f00e421, 0x4f00e442, 0x4e228420, 0x6e201c03};
  if (name == "ir_simd_identities") hot_pattern = {0x6e211c20, 0x4e201c42, 0x4ea31c63, 0x6ea584a4};
  if (name == "ir_simd_mixed")
    hot_pattern = {0x528000e0,
                   0x4f00e421,
                   0x11000801,
                   0x4e218421,
                   0x11000422,
                   0x6e211c20,
                   0x11000443,
                   0xd503201f};
  if (name == "ir_simd_live") hot_pattern = {0x4e221c20, 0x4ea21c20, 0x4ea28420, 0x6ea28420};

  if (name == "general_lsx_tbl1") hot_pattern = {0x4e050020};   // tbl v0.16b,{v1.16b},v5.16b
  if (name == "general_lsx_tbx4") hot_pattern = {0x4e057020};   // tbx v0.16b,{v1.16b-v4.16b},v5.16b
  if (name == "general_lsx_sshl") hot_pattern = {0x4ea24420};   // sshl v0.4s,v1.4s,v2.4s
  if (name == "general_lsx_ushl") hot_pattern = {0x6e224420};   // ushl v0.16b,v1.16b,v2.16b
  if (name == "general_lsx_sqshl") hot_pattern = {0x4ea24c20};  // sqshl v0.4s,v1.4s,v2.4s
  if (name == "general_lsx_uqshl") hot_pattern = {0x6ea24c20};  // uqshl v0.4s,v1.4s,v2.4s
  if (name == "general_lsx_scvtf") hot_pattern = {0x4e21d820};  // scvtf v0.4s,v1.4s
  if (name == "general_lsx_ucvtf2d") hot_pattern = {0x6e61d820};  // ucvtf v0.2d,v1.2d
  if (name == "general_lsx_fcvtzs") hot_pattern = {0x4ea1b820};   // fcvtzs v0.4s,v1.4s
  if (name == "general_lsx_fcvtau") hot_pattern = {0x6e21c820};   // fcvtau v0.4s,v1.4s
  if (name == "general_lsx_faddp") hot_pattern = {0x6e22d420};    // faddp v0.4s,v1.4s,v2.4s
  if (name == "general_lsx_fminp") hot_pattern = {0x6ee2f420};    // fminp v0.2d,v1.2d,v2.2d
  if (name == "general_lsx_fmaxv") hot_pattern = {0x6e30f820};    // fmaxv s0,v1.4s
  if (name == "general_lsx_sqrt") hot_pattern = {0x6ea1f820};     // fsqrt v0.4s,v1.4s
  if (name == "general_lsx_frinta") hot_pattern = {0x6e218820};   // frinta v0.4s,v1.4s
  if (name == "general_lsx_frintx") hot_pattern = {0x6e219820};   // frintx v0.4s,v1.4s
  if (name == "general_lsx_fabd") hot_pattern = {0x6ea2d420};     // fabd v0.4s,v1.4s,v2.4s
  if (name == "general_lsx_fmla2d") hot_pattern = {0x4e62cc20};   // fmla v0.2d,v1.2d,v2.2d
  if (name == "general_lsx_fcmeq2d") hot_pattern = {0x4e62e420};  // fcmeq v0.2d,v1.2d,v2.2d
  if (name == "general_lsx_fcvtl") hot_pattern = {0x0e217820};    // fcvtl v0.4s,v1.4h
  if (name == "general_lsx_fcvtn") hot_pattern = {0x0e216820};    // fcvtn v0.4h,v1.4s
  if (name == "general_lsx_ld3") hot_pattern = {0x4c404140};      // ld3 {v0.16b-v2.16b},[x10]
  if (name == "general_lsx_st3") hot_pattern = {0x4c004140};      // st3 {v0.16b-v2.16b},[x10]
  if (name == "general_lsx_ld4") hot_pattern = {0x4c400540};      // ld4 {v0.8h-v3.8h},[x10]
  if (name == "general_lsx_st4") hot_pattern = {0x4c000540};      // st4 {v0.8h-v3.8h},[x10]

  if (name == "general_antutu_sqshrn") hot_pattern = {0x0f1c9420};
  if (name == "general_antutu_sqxtn") hot_pattern = {0x0e614820};
  if (name == "general_antutu_umull") hot_pattern = {0x2f42a020};
  if (name == "general_antutu_tbx") hot_pattern = {0x4e023020};
  if (name == "general_antutu_frecpe") hot_pattern = {0x0ea1d820};
  if (name == "general_antutu_fcvtl") hot_pattern = {0x0e217820};
  if (name == "general_antutu_fcvtn") hot_pattern = {0x0e216820};
  if (name == "general_antutu_fmaxv") hot_pattern = {0x6e30f820};

  if (name == "crypto_aes") hot_pattern = {0x4e284820, 0x4e286800};  // AESE / AESMC
  if (name == "crypto_aes_inverse") hot_pattern = {0x4e285820, 0x4e287800};
  if (name == "crypto_sha1") hot_pattern = {0x5e020020, 0x5e023020, 0x5e281820};
  if (name == "crypto_sha256") hot_pattern = {0x5e024020, 0x5e025020, 0x5e282820, 0x5e026020};
  if (name == "bit_unary") hot_pattern = {0xdac00020, 0xdac01400, 0xdac00400, 0xdac00800};
  if (name == "simd_integer") hot_pattern = {0x4e228420, 0x6e228400, 0x4e629c00, 0x6f7f0420};
  if (name == "simd_xtn") hot_pattern = {0x0ea12820, 0x4ea12820};
  if (name == "simd_fixed") hot_pattern = {0x1e03c020, 0x9e420020};
  if (name == "simd_ld2") hot_pattern = {0x0c408940, 0x4c408940};
  if (name == "general_constants") hot_pattern = {0x1e6f1000, 0x6f05e541};
  if (name == "general_umov") hot_pattern = {0x4e183c20};
  if (name == "general_compare_reduce") hot_pattern = {0x6ee23c20, 0x4eb1b820};
  if (name == "general_structures") hot_pattern = {0x4c40ad40, 0x4c00ad40};
  if (name == "general_fp_compare") hot_pattern = {0x1e622020, 0x1e62a420};
  if (name == "general_fcvt_s") hot_pattern = {0x4ea1b820};
  if (name == "general_fcvt_d") hot_pattern = {0x6ee1b820};
  if (name == "general_carry") hot_pattern = {0xba020020, 0xfa020020, 0x5a020020, 0xda1f0020};
  if (name == "general_literal") hot_pattern = {0x58000001, 0x18000002, 0x9c000000};
  if (name == "general_scalar_fcvt") hot_pattern = {0x9e790028, 0x1e780029, 0x9e390028};
  if (name == "general_cmeq") hot_pattern = {0x2e628c20, 0x4e209820, 0x6ee28c20};
  if (name == "general_rev32") hot_pattern = {0x6e200820, 0x2e600820};
  if (name == "general_umaxp") hot_pattern = {0x6e22a420, 0x2e62a420, 0x6ea2a420};
  if (name == "general_ld1r") hot_pattern = {0x0d40c140, 0x4d40c540, 0x0d40c940, 0x4d40cd40};
  if (name == "general_lane_copy") hot_pattern = {0x5e180420, 0x4e020420};
  if (name == "general_zip_bytes") hot_pattern = {0x4e023820, 0x4e427820};
  if (name == "general_unsigned_wide")
    hot_pattern = {0x2f08a420, 0x6f10a420, 0x2e221020, 0x2e228020};
  if (name == "general_pair_add") hot_pattern = {0x4e22bc20};
  if (name == "general_st2") hot_pattern = {0x0c008540, 0x4c008540};
  if (name == "general_bitwise_atomic") hot_pattern = {0xb8e03140};
  if (name == "general_fp_narrow") hot_pattern = {0x1e624020, 0x0e616820};
  if (name == "general_fp_widen") hot_pattern = {0x1e22c020, 0x0e617820};
  if (name == "general_fp_sqrt") hot_pattern = {0x1e21c020};
  if (name == "general_fp_fixed_to_int") hot_pattern = {0x1e18c429};
  if (name == "general_pmull") hot_pattern = {0x0ee2e020, 0x4ee2e020};
  if (name == "general_ushl") hot_pattern = {0x6e224420};
  if (name == "general_vp9_ins") hot_pattern = {0x4e081c20, 0x4e181c20};
  if (name == "general_vp9_rshrn") hot_pattern = {0x0f0d8c20, 0x0f128c20};
  if (name == "general_vp9_saturate") hot_pattern = {0x4e620c20, 0x6e622c20};
  if (name == "general_vp9_narrow") hot_pattern = {0x2e212820, 0x2f0d8c20};
  if (name == "general_vp9_multiply") hot_pattern = {0x0f42a020, 0x0f422020, 0x0e62a020};
  if (name == "general_vp9_sqrdmulh") hot_pattern = {0x6e62b420, 0x4f42d020};
  if (name == "general_vp9_shift") hot_pattern = {0x4f1d2420, 0x4f1d3420};
  if (name == "general_vp9_filter") hot_pattern = {0x6e227420, 0x6e221420, 0x6e623420};
  if (name == "general_vp9_store") hot_pattern = {0x0d002d40, 0x0d202d40};
  if (name == "general_math_compare") hot_pattern = {0x4ea0e820, 0x2ea2e420};
  if (name == "general_math_steps") hot_pattern = {0x4e22fc20, 0x4ea2fc20};
  if (name == "general_math_estimate") hot_pattern = {0x6ea1d820};
  if (name == "general_math_fma") hot_pattern = {0x0f821020, 0x4e22cc20};
  // All four indexed components, with fixed normal inputs and no accumulating
  // dependency that could turn the timed workload into underflow handling.
  if (name == "general_math_indexed_mul2s")
    hot_pattern = {0x0f829020, 0x0fa29020, 0x0f829820, 0x0fa29820};
  if (name == "general_math_indexed_mul4s")
    hot_pattern = {0x4f829020, 0x4fa29020, 0x4f829820, 0x4fa29820};
  if (name == "general_math_fnmul") hot_pattern = {0x1e228820};
  if (name == "general_math_shift") hot_pattern = {0x4ea24c20};
  if (name == "general_math_narrow") hot_pattern = {0x0e224020, 0x4e224020};
  if (name == "general_math_structures") hot_pattern = {0x4c404940, 0x4c000940};
  if (name == "general_math_memory") hot_pattern = {0x69400d40, 0x3d400140};
  if (name == "general_math_convert") hot_pattern = {0x0ea1b820, 0x1e254020};
  if (name == "general_tail_ssra") hot_pattern = {0x0f281420};
  if (name == "general_tail_sli") hot_pattern = {0x6f2754c7, 0x6f2c54b4, 0x6f2754a6};
  if (name == "general_tail_sdot") hot_pattern = {0x4f90e227};
  if (name == "general_tail_rev16") hot_pattern = {0x0e201800};
  if (!hot_pattern.empty()) {
    std::vector<uint32_t> result;
    for (unsigned i = 0; i < 64; ++i) result.push_back(hot_pattern[i % hot_pattern.size()]);
    if (name == "general_literal") result.insert(result.end(), 4, 0xd503201f);
    return result;
  }

  if (name == "memory_ir_spans" || name == "memory_address_repeat" ||
      name == "memory_index_constant" || name == "memory_address_live" ||
      name == "memory_store_large" || name == "forward_regions") {
    std::vector<uint32_t> code;
    for (unsigned i = 0; i < 16; ++i) {
      if (name == "memory_store_large")
        code.insert(code.end(), {0xd29bde00, 0xf2b35780, 0xf2cacf00, 0xf9000140});
      else if (name == "memory_ir_spans")
        code.insert(code.end(), {0x528000e0, 0xb9000140, 0x11000c01, 0x11000420});
      else if (name == "memory_address_repeat")
        code.insert(code.end(), {0xf9401140, 0xf9401140, 0xf9401140, 0xf9401140});
      else if (name == "memory_index_constant")
        code.insert(code.end(), {0x5280008b, 0xf86b7940, 0x1100116b, 0xf86b7943});
      else if (name == "memory_address_live")
        code.insert(code.end(), {0xf9401140, 0xf9402143, 0xf9401140, 0xf9402143});
      else
        code.insert(code.end(), {0xb5000054, 0x11019000, 0x11000400, 0x14000001});
    }
    return code;
  }

  if (name == "select_predictable" || name == "select_unpredictable" ||
      name == "select_alias_predictable" || name == "select_alias_unpredictable" ||
      name == "select_alias_lbt_predictable" || name == "select_alias_lbt_unpredictable" ||
      name == "select_same_predictable" || name == "select_same_unpredictable") {
    // xorshift changes sign unpredictably; the fixed source is the branch-friendly control.
    // Both paths use the same CMP/CSEL sequence and independent ARM encodings.
    std::vector<uint32_t> code;
    for (unsigned i = 0; i < 8; ++i) {
      code.insert(code.end(), {0xca01'3421, 0xca41'1c21, 0xca01'4421});
      if (name.starts_with("select_alias_lbt")) {
        code.push_back(name.ends_with("unpredictable") ? 0xeb02'003f : 0xeb03'005f);
      } else {
        code.push_back(name.ends_with("unpredictable") ? 0xf100'003f : 0xf100'005f);
      }
      if (name.starts_with("select_same")) {
        code.insert(code.end(), {0x9a81'b020, 0x9a81'b420, 0xda81'b020, 0xda81'b420});
      } else if (name.starts_with("select_alias")) {
        code.insert(code.end(), {0x9a9f'b020, 0x9a82'b3e0, 0x9a9f'b7e0, 0xda9f'b3e0});
      } else {
        code.insert(code.end(), {0x9a82'b020, 0x9a82'b420, 0xda82'b020, 0xda82'b420});
      }
    }
    return code;
  }
  if (name == "lbt_flag_span") {
    constexpr uint32_t pattern[] = {0xeb02'003f,
                                    0xd280'00e8,
                                    0x9100'2508,
                                    0x8b08'0129,
                                    0xca08'0129,
                                    0x9b08'7d2b,
                                    0x9a82'8020,
                                    0x9a82'9420};
    std::vector<uint32_t> code;
    for (unsigned i = 0; i < 64; ++i) code.push_back(pattern[i % 8]);
    return code;
  }

  // FNV-style backedge: setup folding must not evict the live accumulator.
  if (name == "hash_loop")
    return {0x5293b8a0,
            0x5280326a,
            0xaa1f03e8,
            0x72b02380,
            0xd503201f,
            0xd503201f,
            0x72a0200a,
            0x3868692b,
            0x91000508,
            0xf100411f,
            0x4a0b000b,
            0x1b0a7d60,
            0x54ffff61,
            0xd503201f};
  // Fixtures assembled by NDK 28 Clang for aarch64-linux-android35.
  if (name == "ir_register_constants") {
    constexpr uint32_t pattern[] = {0x528000e1,
                                    0x0b010022,
                                    0x4a010043,
                                    0x2a020060,
                                    0x531d7004,
                                    0x4b010085,
                                    0x0a0400a6,
                                    0x13017cc7};
    std::vector<uint32_t> code;
    for (size_t i = 0; i < 64; ++i) code.push_back(pattern[i % std::size(pattern)]);
    return code;
  }
  if (name == "ir_register_live") {
    constexpr uint32_t pattern[] = {0x8b020020, 0xcac41c03, 0x53037c65, 0xcb8704a6};
    std::vector<uint32_t> code;
    for (size_t i = 0; i < 64; ++i) code.push_back(pattern[i % std::size(pattern)]);
    return code;
  }
  if (name == "ir_bitwise_identities") {
    constexpr uint32_t pattern[] = {0xca010020, 0xaa230062, 0x0a2500a4, 0x4b0700e6};
    std::vector<uint32_t> code;
    for (size_t i = 0; i < 64; ++i) code.push_back(pattern[i % std::size(pattern)]);
    return code;
  }
  if (name == "decoded_analysis_flags") {
    constexpr uint32_t pattern[] = {0xb1001c20, 0x6b040062, 0xea0700c5, 0x331c1c20};
    std::vector<uint32_t> code;
    for (size_t i = 0; i < 64; ++i) code.push_back(pattern[i % std::size(pattern)]);
    return code;
  }

  if (name == "ir_mixed_memory" || name == "ir_mixed_simd" || name == "ir_mixed_branch" ||
      name == "ir_mixed_scratch") {
    const std::array<uint32_t, 4> memory = {0xf9401140, 0x11000401, 0x51000822, 0xf9002142};
    const std::array<uint32_t, 4> simd = {0x528000e0, 0x11000801, 0x11000422, 0x6e221c20};
    const std::array<uint32_t, 4> scratch = {0x528000e0, 0x11000801, 0xf9402142, 0xca010043};
    const std::array<uint32_t, 4> branch = {0x528000e0, 0x11000801, 0x11000422, 0};
    const auto& pattern = name == "ir_mixed_memory"    ? memory
                          : name == "ir_mixed_simd"    ? simd
                          : name == "ir_mixed_scratch" ? scratch
                                                       : branch;
    std::vector<uint32_t> code;
    for (unsigned i = 0; i < 64; ++i) {
      code.push_back(name == "ir_mixed_branch" && i % 4 == 3
                         ? 0xb4000014u | ((64 - i) << 5)  // cbz x20,end (not taken)
                         : pattern[i % 4]);
    }
    return code;
  }
  if (name == "integer_ir_constants" || name == "integer_ir_live_inputs") {
    const std::array<uint32_t, 4> constants = {0xd2824680, 0x91001401, 0xf2b579a1, 0x51000422};
    const std::array<uint32_t, 4> live = {0x91000420, 0xd1000802, 0x11000c43, 0x51000464};
    const auto& pattern = name == "integer_ir_constants" ? constants : live;
    std::vector<uint32_t> code;
    for (size_t i = 0; i < 64; ++i) code.push_back(pattern[i % 4]);
    return code;
  }

  if (name == "indirect_regions") {
    // Sixteen independently published regions, including tagged-table lookup.
    const std::array<uint32_t, 4> pattern{0x910083e0, 0x10000065, 0xd503201f, 0xd61f00a0};
    std::vector<uint32_t> code;
    for (unsigned i = 0; i < 64; ++i) code.push_back(pattern[i % 4]);
    return code;
  }
  if (name == "sp_region_chain" || name == "sp_region_chain_unmapped") {
    constexpr std::array<uint32_t, 4> kPattern = {
        0x9100'83e0,  // add x0,sp,#32
        0x9100'43ff,  // add sp,sp,#16
        0xd100'43ff,  // sub sp,sp,#16
        0x1400'0001,  // b next_region (terminates this four-instruction region)
    };
    std::vector<uint32_t> code;
    for (size_t i = 0; i < 64; ++i) {
      code.push_back(kPattern[i % kPattern.size()]);
    }
    return code;
  }
  if (name == "simd_bic") return MakeRepeated(0x4e62'1c20u);
  if (name == "simd_bsl8") return MakeRepeated(0x2e62'1c20u);
  if (name == "simd_umovs") return MakeRepeated(0x0e0c'3c20u);
  if (name == "simd_shl32") return MakeRepeated(0x4f3f'5420u);    // shl v0.4s,v1.4s,#31
  if (name == "simd_ushr32") return MakeRepeated(0x6f29'0420u);   // ushr v0.4s,v1.4s,#23
  if (name == "simd_cmtst32") return MakeRepeated(0x4ea2'8c20u);  // cmtst v0.4s,v1.4s,v2.4s
  if (name == "simd_fmax4s") return MakeRepeated(0x4e22'f420u);   // fmax v0.4s,v1.4s,v2.4s
  if (name == "cache_write_first") {
    std::vector<uint32_t> code;
    for (uint32_t reg = 0; reg < 7; ++reg) {
      code.push_back(0xd280'0020u | reg);  // mov xN,#1
    }
    for (uint32_t i = 7; i < 64; ++i) {
      uint32_t reg = i % 7;
      code.push_back(0x9100'0400u | (reg << 5) | reg);  // add xN,xN,#1
    }
    return code;
  }
  if (name == "cache_early_exit") {
    auto code = MakeRepeated(0x8b02'0020u);  // add x0,x1,x2
    code[0] = 0xb500'0814u;                  // cbnz x20,end; remaining 63 instructions do not run
    return code;
  }
  if (name == "integer_w") {
    constexpr std::array<uint32_t, 4> kPattern = {
        0x0a02'0020,  // and w0,w1,w2
        0x2a02'0020,  // orr w0,w1,w2
        0x4a02'0020,  // eor w0,w1,w2
        0x0b02'0020,  // add w0,w1,w2
    };
    std::vector<uint32_t> code;
    for (size_t i = 0; i < 64; ++i) {
      code.push_back(kPattern[i % kPattern.size()]);
    }
    return code;
  }
  if (name == "stack_read" || name == "stack_writeback" || name == "logical_cached") {
    constexpr std::array<uint32_t, 4> kStackRead = {
        0xf940'13e0,  // ldr x0,[sp,#32]
        0xf940'23e3,  // ldr x3,[sp,#64]
        0x9100'0400,  // add x0,x0,#1
        0xa901'0fe0,  // stp x0,x3,[sp,#16]
    };
    constexpr std::array<uint32_t, 4> kStackWriteback = {
        0xa9bf'0be1,  // stp x1,x2,[sp,#-16]!
        0xf940'03e0,  // ldr x0,[sp]
        0xa8c1'13e3,  // ldp x3,x4,[sp],#16
        0xcb03'0000,  // sub x0,x0,x3
    };
    constexpr std::array<uint32_t, 4> kLogical = {
        0x8a02'0020,  // and x0,x1,x2
        0xaa02'0020,  // orr x0,x1,x2
        0xca02'0020,  // eor x0,x1,x2
        0xaa01'03e0,  // mov x0,x1 (orr x0,xzr,x1)
    };
    const auto& pattern = name == "stack_read"        ? kStackRead
                          : name == "stack_writeback" ? kStackWriteback
                                                      : kLogical;
    std::vector<uint32_t> code;
    for (size_t i = 0; i < 64; ++i) {
      code.push_back(pattern[i % pattern.size()]);
    }
    return code;
  }
  if (name == "condition_select") {
    std::vector<uint32_t> code;
    for (uint32_t i = 0; i < 64; ++i) {
      // CSEL X0,X1,X2,cond; cover all condition codes with fixed NZCV.
      code.push_back(0x9a82'0020u | ((i % 16) << 12));
    }
    return code;
  }
  if (name == "flag_conditionals") {
    std::vector<uint32_t> code;
    for (uint32_t i = 0; i < 64; i += 2) {
      code.push_back(0xeb02'003fu);  // cmp x1,x2
      // X1 < X2, so B.GE to the end is not taken. All 64 instructions execute.
      code.push_back(0x5400'000au | ((64 - i - 1) << 5));
    }
    return code;
  }
  // Small constants and fixed offsets occur throughout the sampled Unity
  // main-thread regions. Keep the memory footprint small to measure lowering
  // rather than storage or cache-capacity effects.
  if (name == "small_immediates" || name == "immediate_memory") {
    constexpr std::array<uint32_t, 4> kArithmetic = {
        0x9100'0400,  // add x0,x0,#1
        0xd100'2000,  // sub x0,x0,#8
        0xd280'0403,  // mov x3,#32
        0x8b03'0000,  // add x0,x0,x3
    };
    constexpr std::array<uint32_t, 4> kMemory = {
        0xf940'1140,  // ldr x0,[x10,#32]
        0xf940'2143,  // ldr x3,[x10,#64]
        0x9100'0400,  // add x0,x0,#1
        0xa901'0d40,  // stp x0,x3,[x10,#16]
    };
    const auto& pattern = name == "small_immediates" ? kArithmetic : kMemory;
    std::vector<uint32_t> code;
    for (size_t i = 0; i < 64; ++i) {
      code.push_back(pattern[i % pattern.size()]);
    }
    return code;
  }
  if (name == "gpr_cached") {
    return MakeRepeated(0x8b02'0020u);  // add x0,x1,x2
  }
  if (name == "simd_cached") {
    return MakeRepeated(0x6e22'1c20u);  // eor v0.16b,v1.16b,v2.16b
  }
  if (name == "conditional_fallthrough") {
    return MakeConditionalFallthrough();
  }
  if (name == "test_bit_fallthrough") {
    std::vector<uint32_t> code;
    for (unsigned i = 0; i < 64; i += 2) {
      // X20=1: TBZ bit 0 and TBNZ bit 63 both fall through. Targets are
      // outside the region, so every timed invocation executes all 64 words.
      uint32_t base = i & 2 ? 0xb7f80000u : 0x36000000u;
      code.push_back(base | ((64 - i) << 5) | 20u);
      code.push_back(0x8b020020u);  // add x0,x1,x2
    }
    return code;
  }
  if (name == "mixed") {
    return MakeMixed();
  }
  return {};
}

void InitializeState(ThreadState* state, GuestAddr start_pc) {
  state->cpu.x[1] = 0x0123'4567'89ab'cdefULL;
  state->cpu.x[2] = 0x1111'1111'1111'1111ULL;
  state->cpu.x[20] = 1;
  state->cpu.v[0] = static_cast<__uint128_t>(0x3f00'0000'3f80'0000ULL) |
                    (static_cast<__uint128_t>(0x4000'0000'4040'0000ULL) << 64);
  state->cpu.v[1] = static_cast<__uint128_t>(0x3f80'0000'4000'0000ULL) |
                    (static_cast<__uint128_t>(0x4040'0000'4080'0000ULL) << 64);
  state->cpu.v[2] = static_cast<__uint128_t>(0xbf00'0000'3e80'0000ULL) |
                    (static_cast<__uint128_t>(0x3f00'0000'bf80'0000ULL) << 64);
  SetInsnAddr(state->cpu, start_pc);
  SetResidence(*state, kOutsideGeneratedCode);
}

// Fix the native timing-loop placement across separately linked backend builds.
// Otherwise unrelated ELF layout changes can alter sub-nanosecond controls.
[[gnu::aligned(64)]] int RunBenchmark(std::string_view name,
                                      uint64_t iterations,
                                      bool interpreter,
                                      bool integer_ir = false,
                                      bool direct_analysis = true,
                                      uint32_t compile_iterations = 0,
                                      bool lbt = true,
                                      bool lbt_conditions = true,
                                      bool lbt_flag_spans = true,
                                      bool branchless_select = true,
                                      bool memory_ir = true,
                                      bool address_folding = true,
                                      bool forward_links = true) {
  if (interpreter && name != "simd_shl32" && name != "simd_ushr32" && name != "simd_cmtst32" &&
      name != "simd_fmax4s" && name != "simd_bic" && name != "simd_bsl8" && name != "simd_umovs" &&
      name.substr(0, 7) != "crypto_" && name != "bit_unary" && name != "simd_integer" &&
      name != "simd_xtn" && name != "simd_fixed" && name != "simd_ld2" &&
      name.substr(0, 8) != "general_") {
    std::fprintf(stderr, "--interpreter requires a straight-line SIMD fallback benchmark\n");
    return 2;
  }
  std::vector<uint32_t> guest_code = MakeBenchmark(name);
  if (guest_code.empty()) {
    std::fprintf(stderr, "unknown benchmark: %.*s\n", static_cast<int>(name.size()), name.data());
    return 2;
  }

  InitHostEntries();
  GuestAddr start_pc = ToGuestAddr(guest_code.data());
  const bool forward_chain = name == "forward_regions";
  const bool region_chain = forward_chain || name == "indirect_regions" ||
                            name == "sp_region_chain" || name == "sp_region_chain_unmapped";
  LiteTranslateParams params;
  params.end_pc = start_pc + guest_code.size() * sizeof(uint32_t);
  params.allow_dispatch = false;
  params.enable_reg_mapping = name != "sp_region_chain_unmapped";
  params.enable_guest_memory = true;
  params.enable_integer_ir = integer_ir;
  params.enable_simd_ir = g_simd_ir;
  params.enable_value_ir = g_value_ir;
  params.enable_extended_value_ir = g_extended_value_ir;
  params.enable_value_cse = g_general_optimizations;
  params.enable_value_splitting = g_general_optimizations;
  params.enable_loop_joins = g_general_optimizations;
  params.enable_fp_bridges = g_general_optimizations;
  params.enable_fast_value_analysis = g_general_optimizations;
  params.enable_expanded_value_ops = g_expanded_optimizations;
  params.enable_unified_fp_values = g_expanded_optimizations;
  params.enable_fp_value_preservation = g_expanded_optimizations;
  params.enable_value_edge_moves = g_expanded_optimizations;
  params.enable_compact_dispatch = g_expanded_optimizations;
  params.enable_fp_ir = g_fp_ir;
  params.enable_fp_spans = g_fp_spans;
  params.enable_fp_guard_reuse = g_fp_guards;
  params.enable_deferred_writeback = g_deferred_writeback;
  params.enable_recovery_snapshots = g_recovery_snapshots;
  params.enable_memory_ir = memory_ir;
  params.enable_address_folding = address_folding;
  params.enable_forward_links = forward_links;
  params.enable_lbt = lbt;
  params.enable_lbt_conditions = lbt_conditions;
  params.enable_lbt_flag_spans = lbt_flag_spans;
  params.enable_branchless_select = branchless_select;
  params.use_direct_integer_ir_analysis = direct_analysis;
  TranslationMetrics metrics;
  params.metrics = &metrics;

  MachineCode machine_code;
  std::vector<std::unique_ptr<ScopedExecRegion>> chain_regions;
  // Destroy cache entries before the executable mappings, including on an
  // incomplete translation. Single-region scenarios own no cache entries.
  struct ChainCacheCleanup {
    GuestAddr start_pc;
    GuestAddr end_pc;
    bool enabled;
    ~ChainCacheCleanup() {
      if (enabled) {
        TranslationCache::GetInstance()->InvalidateGuestRange(start_pc, end_pc);
      }
    }
  } chain_cleanup{start_pc, params.end_pc + (forward_chain ? 4 : 0), region_chain};
  uint32_t host_bytes = 0;
  uint64_t translate_start = MonotonicNanos();
  bool success = true;
  GuestAddr stop_pc = params.end_pc;
  if (region_chain) {
    // Install the same sixteen regions for both implementations. Only the
    // final region returns to C++; every earlier branch uses the real cache
    // dispatch path. SP is balanced and never dereferenced in this scenario.
    TranslationCache* cache = TranslationCache::GetInstance();
    if (forward_chain) {
      GuestCodeEntry* exit = cache->AddAndLockForTranslation(params.end_pc, 0);
      if (!exit) return 3;
      cache->SetTranslatedAndUnlock(params.end_pc,
                                    exit,
                                    4,
                                    GuestCodeEntry::Kind::kLiteTranslated,
                                    {kEntryExitGeneratedCode, 0});
    }
    for (size_t offset = 0; offset < guest_code.size(); offset += 4) {
      GuestAddr pc = start_pc + offset * sizeof(uint32_t);
      MachineCode region_code;
      auto region_params = params;
      region_params.end_pc = pc + 4 * sizeof(uint32_t);
      region_params.allow_dispatch = forward_chain || offset + 4 < guest_code.size();
      std::tie(success, stop_pc) = TryLiteTranslateRegion(pc, &region_code, region_params);
      if (!success || stop_pc != region_params.end_pc) {
        break;
      }
      host_bytes += region_code.install_size();
      chain_regions.push_back(std::make_unique<ScopedExecRegion>(&region_code));
      if (offset != 0) {
        GuestCodeEntry* entry = cache->AddAndLockForTranslation(pc, 0);
        if (entry == nullptr) {
          std::fprintf(stderr, "benchmark translation-cache entry already occupied\n");
          return 3;
        }
        cache->SetTranslatedAndUnlock(
            pc,
            entry,
            4 * sizeof(uint32_t),
            GuestCodeEntry::Kind::kLiteTranslated,
            {chain_regions.back()->GetHostCodeAddr(), region_code.install_size()});
      }
      if (forward_chain) {
        // With linking disabled, the taken conditional edge dispatches to
        // this tail. Install identical cache destinations in both modes.
        MachineCode tail;
        GuestAddr target = pc + 8;
        auto [tail_ok, tail_end] = TryLiteTranslateRegion(target, &tail, region_params);
        if (!tail_ok || tail_end != region_params.end_pc) return 3;
        host_bytes += tail.install_size();
        chain_regions.push_back(std::make_unique<ScopedExecRegion>(&tail));
        GuestCodeEntry* entry = cache->AddAndLockForTranslation(target, 0);
        if (!entry) return 3;
        cache->SetTranslatedAndUnlock(
            target,
            entry,
            8,
            GuestCodeEntry::Kind::kLiteTranslated,
            {chain_regions.back()->GetHostCodeAddr(), tail.install_size()});
      }
    }
  } else if (!interpreter) {
    std::tie(success, stop_pc) = TryLiteTranslateRegion(start_pc, &machine_code, params);
    host_bytes = machine_code.install_size();
  }
  uint64_t translate_ns = MonotonicNanos() - translate_start;
  if (!success || stop_pc != params.end_pc) {
    std::fprintf(stderr,
                 "translation failed: benchmark=%.*s stop_insn=%" PRIu64 "\n",
                 static_cast<int>(name.size()),
                 name.data(),
                 (stop_pc - start_pc) / sizeof(uint32_t));
    return 3;
  }

  TranslationMetrics repeated_metrics;
  uint64_t compile_batch_ns = 0;
  if (compile_iterations && !region_chain && !interpreter) {
    auto repeat_params = params;
    repeat_params.metrics = &repeated_metrics;
    uint64_t start = MonotonicNanos();
    for (uint32_t i = 0; i < compile_iterations; ++i) {
      MachineCode repeated_code;
      auto [ok, end] = TryLiteTranslateRegion(start_pc, &repeated_code, repeat_params);
      if (!ok || end != params.end_pc || repeated_code.install_size() != host_bytes) return 5;
    }
    compile_batch_ns = MonotonicNanos() - start;
  }

  std::unique_ptr<ScopedExecRegion> exec;
  if (!interpreter && !region_chain) exec = std::make_unique<ScopedExecRegion>(&machine_code);
  ThreadState state{};
  InitializeState(&state, start_pc);
  if (name.substr(0, 8) == "fp_span_") {
    auto repeat = [](uint64_t x) { return __uint128_t{x} | (__uint128_t{x} << 64); };
    const bool wide = name.back() == 'd';
    state.cpu.v[0] = state.cpu.v[3] = repeat(wide ? 0x3ff0000000000000ULL : 0x3f8000003f800000ULL);
    state.cpu.v[1] = repeat(wide ? 0x3ff4000000000000ULL : 0x3fa000003fa00000ULL);
    state.cpu.v[2] = repeat(wide ? 0x3fd0000000000000ULL : 0x3e8000003e800000ULL);
  }
  // Fixed ordinary sources keep backend comparisons on their intended paths.
  if (name.substr(0, 12) == "general_lsx_") {
    auto repeat64 = [](uint64_t x) { return __uint128_t{x} | (__uint128_t{x} << 64); };
    state.cpu.v[1] = repeat64(0x3fa0000040500000ULL);
    state.cpu.v[2] = repeat64(0x3f2000003f400000ULL);
    if (name.find("2d") != std::string_view::npos || name == "general_lsx_fminp") {
      state.cpu.v[1] = repeat64(0x3ff4000000000000ULL);
      state.cpu.v[2] = repeat64(0x3fc8000000000000ULL);
    }
    if (name == "general_lsx_scvtf" || name == "general_lsx_ucvtf2d")
      state.cpu.v[1] = repeat64(0x000010010000003fULL);
    if (name == "general_lsx_fcvtl") state.cpu.v[1] = repeat64(0x40003c003d004200ULL);
    if (name == "general_lsx_fcvtn") state.cpu.v[1] = repeat64(0x3fa0012340500432ULL);
    if (name == "general_lsx_sshl" || name == "general_lsx_ushl" || name == "general_lsx_sqshl" ||
        name == "general_lsx_uqshl")
      state.cpu.v[2] = repeat64(0xfffffffd00000003ULL);
    state.cpu.v[5] = repeat64(0x3f201f100f080100ULL);
  }
  std::array<uint64_t, 16> memory{};
  if (name == "hash_loop") state.cpu.x[9] = ToGuestAddr(memory.data());
  memory[4] = 0x0123'4567'89ab'cdefULL;
  memory[8] = 0x1111'1111'1111'1111ULL;
  state.cpu.x[10] = ToGuestAddr(memory.data());
  state.cpu.sp = ToGuestAddr(memory.data() + (name == "stack_writeback" ? 8 : 0));
  if (region_chain) {
    // A fixed, non-dereferenced value makes the SP-derived checksum identical
    // across separate processes with different ASLR layouts.
    state.cpu.sp = 0x20'0000;
  }
  auto run_once = [&]() {
    SetInsnAddr(state.cpu, start_pc);
    SetResidence(state, kOutsideGeneratedCode);
    if (interpreter) {
      // These fallback benchmarks contain no branches. Avoid dereferencing a null
      // cache by checking only non-sequential control flow.
      InterpretBatch(
          &state, guest_code.size(), nullptr, InterpreterCacheLookupMode::kNonSequentialOnly);
    } else {
      auto* entry = region_chain ? chain_regions.front().get() : exec.get();
      berberis_RunGeneratedCode(&state, AsHostCode(entry->GetHostCodeAddr()));
    }
  };
  for (uint64_t i = 0; i < kWarmupIterations; ++i) {
    run_once();
  }

  uint64_t start_ns = MonotonicNanos();
  for (uint64_t i = 0; i < iterations; ++i) {
    run_once();
  }
  uint64_t elapsed_ns = MonotonicNanos() - start_ns;
  if (region_chain && !forward_chain &&
      (GetInsnAddr(state.cpu) != params.end_pc || state.cpu.sp != 0x20'0000 ||
       state.cpu.x[0] != 0x20'0020)) {
    std::fprintf(stderr, "SP chain did not complete with the expected PC and register state\n");
    return 4;
  }
  if (forward_chain && (GetInsnAddr(state.cpu) != params.end_pc ||
                        state.cpu.x[0] != uint32_t((iterations + kWarmupIterations) * 16)))
    return 4;
  const size_t executed_insns = name == "ir_general_join_loop" ? 149
                                : name == "cache_early_exit"   ? 1
                                : name == "ir_cross_loop"      ? 145
                                : forward_chain                ? 48
                                                               : guest_code.size();
  uint64_t guest_insns = iterations * executed_insns;
  uint64_t checksum = state.cpu.x[0] ^ static_cast<uint64_t>(state.cpu.v[0]) ^
                      static_cast<uint64_t>(state.cpu.v[0] >> 64);
  if (name.substr(0, 3) == "ir_") {
    checksum = UINT64_C(0xcbf29ce484222325);
    for (auto v : state.cpu.v) {
      checksum = (checksum ^ static_cast<uint64_t>(v)) * UINT64_C(1099511628211);
      checksum = (checksum ^ static_cast<uint64_t>(v >> 64)) * UINT64_C(1099511628211);
    }
    for (unsigned r = 0; r < 6; ++r)
      checksum = (checksum ^ state.cpu.x[r]) * UINT64_C(1099511628211);
  }
  std::printf(
      "{\"backend\":\"%s\",\"benchmark\":\"%.*s\",\"iterations\":%" PRIu64
      ",\"guest_insns_per_iteration\":%zu,\"host_bytes\":%u,"
      "\"host_bytes_per_guest\":%.3f,\"translate_ns\":%" PRIu64 ",\"elapsed_ns\":%" PRIu64
      ",\"ns_per_guest\":%.4f,"
      "\"integer_ir\":%s,\"simd_ir\":%s,\"lbt\":%s,\"lbt_conditions\":%s,\"lbt_flag_spans\":%s,"
      "\"branchless_"
      "select\":%s,\"memory_ir\":%s,\"address_folding\":%s,\"forward_links\":%s,\"analysis_ns\":"
      "%" PRIu64 ",\"emit_ns\":%" PRIu64 ",\"decode_ns\":%" PRIu64 ",\"optimize_ns\":%" PRIu64
      ",\"ir_regions\":%" PRIu64 ",\"ir_folds\":%" PRIu64 ",\"ir_spans\":%" PRIu64
      ",\"fp_ir\":%s,\"deferred_writeback\":%s,\"recovery_snapshots\":%s"
      ",\"fp_ir_insns\":%" PRIu64 ",\"deferred_writes\":%" PRIu64 ",\"writeback_stores\":%" PRIu64
      ",\"fp_span_insns\":%" PRIu64 ",\"fp_environments\":%" PRIu64 ",\"fp_guard_sites\":%" PRIu64
      ",\"value_spans\":%" PRIu64 ",\"value_dead\":%" PRIu64 ",\"value_coalesced\":%" PRIu64
      ",\"value_avoided_stores\":%" PRIu64 ",\"value_pressure_fallbacks\":%" PRIu64
      ",\"value_analysis_ns\":%" PRIu64 ",\"fault_snapshots\":%" PRIu64
      ",\"extended_value_spans\":%" PRIu64 ",\"value_memory_crossings\":%" PRIu64
      ",\"value_fp_crossings\":%" PRIu64 ",\"value_branch_crossings\":%" PRIu64
      ",\"value_common_expressions\":%" PRIu64 ",\"value_loop_invariants\":%" PRIu64
      ",\"value_split_spans\":%" PRIu64 ",\"value_loop_joins\":%" PRIu64
      ",\"value_edge_moves\":%" PRIu64 ",\"value_fp_preserves\":%" PRIu64
      ",\"fp_bridge_instructions\":%" PRIu64 ",\"direct_analysis_insns\":%" PRIu64
      ",\"compile_iterations\":%u,\"compile_batch_ns\":%" PRIu64 ",\"analysis_batch_ns\":%" PRIu64
      ","
      "\"checksum\":\"0x%016" PRIx64 "\"}\n",
      interpreter ? "interpreter" : "jit",
      static_cast<int>(name.size()),
      name.data(),
      iterations,
      executed_insns,
      host_bytes,
      static_cast<double>(host_bytes) / guest_code.size(),
      translate_ns,
      elapsed_ns,
      static_cast<double>(elapsed_ns) / guest_insns,
      integer_ir ? "true" : "false",
      integer_ir && g_simd_ir ? "true" : "false",
      lbt ? "true" : "false",
      lbt_conditions ? "true" : "false",
      lbt_flag_spans ? "true" : "false",
      branchless_select ? "true" : "false",
      memory_ir ? "true" : "false",
      address_folding ? "true" : "false",
      forward_links ? "true" : "false",
      metrics.analysis_ns,
      metrics.emit_ns,
      metrics.decode_ns,
      metrics.optimize_ns,
      metrics.ir_regions,
      metrics.ir_folds,
      metrics.ir_spans,
      integer_ir && g_fp_ir ? "true" : "false",
      integer_ir && g_deferred_writeback ? "true" : "false",
      integer_ir && g_deferred_writeback && g_recovery_snapshots ? "true" : "false",
      metrics.fp_ir_instructions,
      metrics.deferred_writes,
      metrics.writeback_stores,
      metrics.fp_span_instructions,
      metrics.fp_environment_entries,
      metrics.fp_guard_reuse_sites,
      metrics.value_spans,
      metrics.value_dead_instructions,
      metrics.value_coalesced,
      metrics.value_avoided_stores,
      metrics.value_pressure_fallbacks,
      metrics.value_analysis_ns,
      metrics.recovery_snapshots,
      metrics.extended_value_spans,
      metrics.value_memory_crossings,
      metrics.value_fp_crossings,
      metrics.value_branch_crossings,
      metrics.value_common_expressions,
      metrics.value_loop_invariants,
      metrics.value_split_spans,
      metrics.value_loop_joins,
      metrics.value_edge_moves,
      metrics.value_fp_preserves,
      metrics.fp_bridge_instructions,
      metrics.direct_analysis_instructions,
      compile_iterations,
      compile_batch_ns,
      repeated_metrics.analysis_ns,
      checksum);
  return 0;
}

}  // namespace
}  // namespace berberis

int main(int argc, char** argv) {
  std::string_view benchmark = "all";
  bool interpreter = false;
  bool integer_ir = false;
  bool direct_analysis = true;
  bool lbt = true;
  bool lbt_conditions = true;
  bool lbt_flag_spans = true;
  bool branchless_select = true;
  bool memory_ir = true;
  bool address_folding = true;
  bool forward_links = true;
  uint32_t compile_iterations = 0;
  uint64_t iterations = berberis::kDefaultIterations;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--benchmark") == 0 && i + 1 < argc) {
      benchmark = argv[++i];
    } else if (std::strcmp(argv[i], "--iterations") == 0 && i + 1 < argc) {
      iterations = std::strtoull(argv[++i], nullptr, 10);
    } else if (std::strcmp(argv[i], "--compile-iterations") == 0 && i + 1 < argc) {
      compile_iterations = std::strtoul(argv[++i], nullptr, 10);
      if (!compile_iterations || compile_iterations > 100000) return 2;
    } else if (std::strcmp(argv[i], "--legacy-ir-analysis") == 0) {
      direct_analysis = false;
    } else if (std::strcmp(argv[i], "--no-lbt-flag-spans") == 0) {
      lbt_flag_spans = false;
    } else if (std::strcmp(argv[i], "--no-branchless-select") == 0) {
      branchless_select = false;
    } else if (std::strcmp(argv[i], "--no-lbt-conditions") == 0) {
      lbt_conditions = false;
    } else if (std::strcmp(argv[i], "--no-memory-ir") == 0) {
      memory_ir = false;
    } else if (std::strcmp(argv[i], "--no-address-folding") == 0) {
      address_folding = false;
    } else if (std::strcmp(argv[i], "--no-forward-links") == 0) {
      forward_links = false;
    } else if (std::strcmp(argv[i], "--no-lbt") == 0) {
      lbt = false;
    } else if (std::strcmp(argv[i], "--no-simd-ir") == 0) {
      berberis::g_simd_ir = false;
    } else if (std::strcmp(argv[i], "--no-expanded-optimizations") == 0) {
      berberis::g_expanded_optimizations = false;
    } else if (std::strcmp(argv[i], "--no-general-optimizations") == 0) {
      berberis::g_general_optimizations = false;
    } else if (std::strcmp(argv[i], "--no-extended-value-ir") == 0) {
      berberis::g_extended_value_ir = false;
    } else if (std::strcmp(argv[i], "--no-value-ir") == 0) {
      berberis::g_value_ir = false;
    } else if (std::strcmp(argv[i], "--no-fp-ir") == 0) {
      berberis::g_fp_ir = false;
    } else if (std::strcmp(argv[i], "--no-fp-spans") == 0) {
      berberis::g_fp_spans = false;
    } else if (std::strcmp(argv[i], "--no-fp-guards") == 0) {
      berberis::g_fp_guards = false;
    } else if (std::strcmp(argv[i], "--no-deferred-writeback") == 0) {
      berberis::g_deferred_writeback = false;
    } else if (std::strcmp(argv[i], "--no-recovery-snapshots") == 0) {
      berberis::g_recovery_snapshots = false;
    } else if (std::strcmp(argv[i], "--integer-ir") == 0) {
      integer_ir = true;
    } else if (std::strcmp(argv[i], "--interpreter") == 0) {
      interpreter = true;
    } else {
      std::fprintf(
          stderr,
          "usage: %s [--benchmark NAME|all] [--iterations N] [--interpreter] "
          "[--integer-ir] [--no-simd-ir] [--no-fp-ir] [--no-fp-spans] [--no-fp-guards] "
          "[--no-expanded-optimizations] [--no-general-optimizations] [--no-value-ir] "
          "[--no-extended-value-ir] "
          "[--no-deferred-writeback] "
          "[--no-recovery-snapshots] [--legacy-ir-analysis] [--no-lbt] [--no-lbt-conditions] "
          "[--no-lbt-flag-spans] [--no-branchless-select] [--no-memory-ir] "
          "[--no-address-folding] [--no-forward-links] [--compile-iterations N]\n",
          argv[0]);
      return 2;
    }
  }

  constexpr std::string_view kBenchmarks[] = {"gpr_cached",
                                              "simd_cached",
                                              "conditional_fallthrough",
                                              "mixed",
                                              "small_immediates",
                                              "immediate_memory",
                                              "condition_select",
                                              "flag_conditionals",
                                              "stack_read",
                                              "stack_writeback",
                                              "logical_cached",
                                              "cache_write_first",
                                              "cache_early_exit",
                                              "integer_w",
                                              "simd_shl32",
                                              "simd_ushr32",
                                              "simd_cmtst32",
                                              "simd_fmax4s",
                                              "simd_bic",
                                              "simd_bsl8",
                                              "simd_umovs",
                                              "sp_region_chain",
                                              "sp_region_chain_unmapped"};
  if (benchmark != "all") {
    return berberis::RunBenchmark(benchmark,
                                  iterations,
                                  interpreter,
                                  integer_ir,
                                  direct_analysis,
                                  compile_iterations,
                                  lbt,
                                  lbt_conditions,
                                  lbt_flag_spans,
                                  branchless_select,
                                  memory_ir,
                                  address_folding,
                                  forward_links);
  }
  for (std::string_view name : kBenchmarks) {
    int result = berberis::RunBenchmark(name,
                                        iterations,
                                        interpreter,
                                        integer_ir,
                                        direct_analysis,
                                        compile_iterations,
                                        lbt,
                                        lbt_conditions,
                                        lbt_flag_spans,
                                        branchless_select,
                                        memory_ir,
                                        address_folding,
                                        forward_links);
    if (result != 0) {
      return result;
    }
  }
  return 0;
}
