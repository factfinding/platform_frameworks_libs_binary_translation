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

#ifndef BERBERIS_ASSEMBLER_LOONGARCH64_H_
#define BERBERIS_ASSEMBLER_LOONGARCH64_H_

#include <cstdint>

#include "berberis/assembler/common.h"
#include "berberis/base/arena_vector.h"
#include "berberis/base/checks.h"
#include "berberis/base/macros.h"

namespace berberis::loongarch64 {

class Assembler;

class Register {
 public:
  constexpr bool operator==(const Register& other) const { return num_ == other.num_; }
  constexpr bool operator!=(const Register& other) const { return num_ != other.num_; }
  constexpr uint8_t GetPhysicalIndex() const { return num_; }

 private:
  friend class Assembler;
  explicit constexpr Register(uint8_t num) : num_(num) {}
  uint8_t num_;
};

class SimdRegister {
 public:
  constexpr bool operator==(const SimdRegister& other) const { return num_ == other.num_; }
  constexpr bool operator!=(const SimdRegister& other) const { return num_ != other.num_; }
  constexpr uint8_t GetPhysicalIndex() const { return num_; }

 private:
  friend class Assembler;
  explicit constexpr SimdRegister(uint8_t num) : num_(num) {}
  uint8_t num_;
};

// Minimal LA64 assembler used to bootstrap the ARM64-to-LoongArch64 lite JIT.
// Keep encoders explicit until the supported instruction set is large enough
// to justify extending the generated assembler tables.
class Assembler : public AssemblerBase {
 public:
#define BERBERIS_DEFINE_LOONGARCH_REGISTER(name, number) static constexpr Register name{number}
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r0, 0);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r1, 1);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r2, 2);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r3, 3);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r4, 4);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r5, 5);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r6, 6);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r7, 7);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r8, 8);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r9, 9);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r10, 10);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r11, 11);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r12, 12);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r13, 13);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r14, 14);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r15, 15);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r16, 16);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r17, 17);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r18, 18);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r19, 19);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r20, 20);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r21, 21);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r22, 22);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r23, 23);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r24, 24);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r25, 25);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r26, 26);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r27, 27);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r28, 28);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r29, 29);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r30, 30);
  BERBERIS_DEFINE_LOONGARCH_REGISTER(r31, 31);
#undef BERBERIS_DEFINE_LOONGARCH_REGISTER

#define BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(name, number) \
  static constexpr SimdRegister name{number}
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr0, 0);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr1, 1);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr2, 2);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr3, 3);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr4, 4);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr5, 5);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr6, 6);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr7, 7);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr8, 8);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr9, 9);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr10, 10);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr11, 11);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr12, 12);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr13, 13);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr14, 14);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr15, 15);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr16, 16);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr17, 17);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr18, 18);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr19, 19);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr20, 20);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr21, 21);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr22, 22);
  BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER(vr23, 23);
#undef BERBERIS_DEFINE_LOONGARCH_SIMD_REGISTER

  // LoongArch ELF psABI aliases.
  static constexpr Register zero = r0;
  static constexpr Register ra = r1;
  static constexpr Register tp = r2;
  static constexpr Register sp = r3;
  static constexpr Register a0 = r4;
  static constexpr Register a1 = r5;
  static constexpr Register a2 = r6;
  static constexpr Register a3 = r7;
  static constexpr Register a4 = r8;
  static constexpr Register a5 = r9;
  static constexpr Register a6 = r10;
  static constexpr Register a7 = r11;
  static constexpr Register t0 = r12;
  static constexpr Register t1 = r13;
  static constexpr Register t2 = r14;
  static constexpr Register t3 = r15;
  static constexpr Register t4 = r16;
  static constexpr Register t5 = r17;
  static constexpr Register t6 = r18;
  static constexpr Register t7 = r19;
  static constexpr Register t8 = r20;
  static constexpr Register fp = r22;
  static constexpr Register s0 = r23;
  static constexpr Register s1 = r24;
  static constexpr Register s2 = r25;
  static constexpr Register s3 = r26;
  static constexpr Register s4 = r27;
  static constexpr Register s5 = r28;
  static constexpr Register s6 = r29;
  static constexpr Register s7 = r30;
  static constexpr Register s8 = r31;

  explicit Assembler(MachineCode* code) : AssemblerBase(code), fixups_(code->arena()) {}

  void AddW(Register rd, Register rj, Register rk) { Emit3R(0x0010'0000, rd, rj, rk); }
  void AddD(Register rd, Register rj, Register rk) { Emit3R(0x0010'8000, rd, rj, rk); }
  void SubW(Register rd, Register rj, Register rk) { Emit3R(0x0011'0000, rd, rj, rk); }
  void SubD(Register rd, Register rj, Register rk) { Emit3R(0x0011'8000, rd, rj, rk); }
  void Slt(Register rd, Register rj, Register rk) { Emit3R(0x0012'0000, rd, rj, rk); }
  void Sltu(Register rd, Register rj, Register rk) { Emit3R(0x0012'8000, rd, rj, rk); }
  void And(Register rd, Register rj, Register rk) { Emit3R(0x0014'8000, rd, rj, rk); }
  void Or(Register rd, Register rj, Register rk) { Emit3R(0x0015'0000, rd, rj, rk); }
  void Maskeqz(Register rd, Register rj, Register rk) { Emit3R(0x0013'0000, rd, rj, rk); }
  void Masknez(Register rd, Register rj, Register rk) { Emit3R(0x0013'8000, rd, rj, rk); }
  void Xor(Register rd, Register rj, Register rk) { Emit3R(0x0015'8000, rd, rj, rk); }
  void Andn(Register rd, Register rj, Register rk) { Emit3R(0x0016'8000, rd, rj, rk); }
  void MulD(Register rd, Register rj, Register rk) { Emit3R(0x001d'8000, rd, rj, rk); }
  // CRC operands are message rj, accumulator rk (unlike ARM source order).
  void CrcWBW(Register rd, Register rj, Register rk) { Emit3R(0x00240000, rd, rj, rk); }
  void CrcWHW(Register rd, Register rj, Register rk) { Emit3R(0x00248000, rd, rj, rk); }
  void CrcWWW(Register rd, Register rj, Register rk) { Emit3R(0x00250000, rd, rj, rk); }
  void CrcWDW(Register rd, Register rj, Register rk) { Emit3R(0x00258000, rd, rj, rk); }
  void CrccWBW(Register rd, Register rj, Register rk) { Emit3R(0x00260000, rd, rj, rk); }
  void CrccWHW(Register rd, Register rj, Register rk) { Emit3R(0x00268000, rd, rj, rk); }
  void CrccWWW(Register rd, Register rj, Register rk) { Emit3R(0x00270000, rd, rj, rk); }
  void CrccWDW(Register rd, Register rj, Register rk) { Emit3R(0x00278000, rd, rj, rk); }
  void MulhD(Register rd, Register rj, Register rk) { Emit3R(0x001e'0000, rd, rj, rk); }
  void MulhDU(Register rd, Register rj, Register rk) { Emit3R(0x001e'8000, rd, rj, rk); }
  void ClzW(Register rd, Register rj) { Emit2R(0x0000'1400, rd, rj); }
  void ClzD(Register rd, Register rj) { Emit2R(0x0000'2400, rd, rj); }
  void Revb2W(Register rd, Register rj) { Emit2R(0x0000'3800, rd, rj); }
  void RevbD(Register rd, Register rj) { Emit2R(0x0000'3c00, rd, rj); }
  void Revb4H(Register rd, Register rj) { Emit2R(0x0000'3400, rd, rj); }
  void Revb2H(Register rd, Register rj) { Emit2R(0x0000'3000, rd, rj); }
  void BitrevW(Register rd, Register rj) { Emit2R(0x0000'5000, rd, rj); }
  void BitrevD(Register rd, Register rj) { Emit2R(0x0000'5400, rd, rj); }
  void Bitrev8B(Register rd, Register rj) { Emit2R(0x0000'4c00, rd, rj); }
  void RotriW(Register rd, Register rj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x004c'8000 | (shift << 10) | EncodeRj(rj) | EncodeRd(rd));
  }

  // ALSL.D adds (rj << shift) to rk; the encoded shift is one less than the
  // assembly operand, whose legal range is 1..4.
  void AlslD(Register rd, Register rj, Register rk, uint32_t shift) {
    CHECK_GE(shift, 1u);
    CHECK_LE(shift, 4u);
    Emit3R(0x002c'0000 | ((shift - 1) << 15), rd, rj, rk);
  }
  void Sltui(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x0240'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void AddiW(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x0280'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void BstrpickD(Register rd, Register rj, uint32_t msb, uint32_t lsb) {
    CHECK_LT(msb, 64u);
    CHECK_LE(lsb, msb);
    Emit32(0x00c0'0000 | (msb << 16) | (lsb << 10) | EncodeRj(rj) | EncodeRd(rd));
  }
  void BstrinsD(Register rd, Register rj, uint32_t msb, uint32_t lsb) {
    CHECK_LT(msb, 64u);
    CHECK_LE(lsb, msb);
    Emit32(0x0080'0000 | (msb << 16) | (lsb << 10) | EncodeRj(rj) | EncodeRd(rd));
  }
  void AddiD(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x02c0'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void Ori(Register rd, Register rj, uint32_t imm12) {
    CHECK_LT(imm12, 1u << 12);
    Emit2RI12(0x0380'0000, rd, rj, imm12);
  }
  void Andi(Register rd, Register rj, uint32_t imm12) {
    CHECK_LT(imm12, 1u << 12);
    Emit2RI12(0x0340'0000, rd, rj, imm12);
  }
  void Xori(Register rd, Register rj, uint32_t imm12) {
    CHECK_LT(imm12, 1u << 12);
    Emit2RI12(0x03c0'0000, rd, rj, imm12);
  }
  void Lu52iD(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x0300'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void Lu12iW(Register rd, int32_t imm20) { Emit1RI20(0x1400'0000, rd, imm20); }
  void Pcalau12i(Register rd, int32_t imm20) { Emit1RI20(0x1a00'0000, rd, imm20); }
  void Lu32iD(Register rd, int32_t imm20) { Emit1RI20(0x1600'0000, rd, imm20); }

  // Materialize an arbitrary 64-bit constant without a literal pool.  Keeping
  // this sequence fixed-size makes it safe to use for generated-code exits,
  // where both the guest PC and the runtime entry are full host pointers.
  void Li(Register rd, uint64_t value) {
    Lu12iW(rd, SignExtend(value >> 12, 20));
    Ori(rd, rd, value & 0xfff);
    Lu32iD(rd, SignExtend(value >> 32, 20));
    Lu52iD(rd, rd, SignExtend(value >> 52, 12));
  }

  // Short constant materialization for ordinary translated instructions.
  // Keep Li() available for callers that require its fixed four-word layout.
  void LiOptimized(Register rd, uint64_t value) {
    if (value <= 2047 || value >= UINT64_MAX - 2047) {
      AddiD(rd, zero, SignExtend(value, 12));
      return;
    }
    if (value <= 4095) {
      Ori(rd, zero, value);
      return;
    }
    Lu12iW(rd, SignExtend(value >> 12, 20));
    if ((value & 0xfff) != 0) {
      Ori(rd, rd, value & 0xfff);
    }
    const uint64_t signed_low32 = static_cast<int64_t>(static_cast<int32_t>(value));
    if (value == signed_low32) {
      return;
    }
    Lu32iD(rd, SignExtend(value >> 32, 20));
    // LU32I.D sign-extends bit 51 into bits 63:52.
    const uint64_t upper12 = (value >> 51) & 1 ? 0xfff : 0;
    if ((value >> 52) != upper12) {
      Lu52iD(rd, rd, SignExtend(value >> 52, 12));
    }
  }

  void LdD(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x28c0'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void LdW(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x2880'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void LdWU(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x2a80'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void LdBU(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x2a00'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void LdHU(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x2a40'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void StD(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x29c0'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void StW(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x2980'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void StH(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x2940'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void StB(Register rd, Register rj, int32_t imm12) {
    Emit2RI12(0x2900'0000, rd, rj, EncodeSigned(imm12, 12));
  }
  void Dbar(uint32_t hint) {
    CHECK_LT(hint, 1u << 15);
    Emit32(0x3872'0000 | hint);
  }
  void Ibar(uint32_t hint) {
    CHECK_LT(hint, 1u << 15);
    Emit32(0x3872'8000 | hint);
  }
  void LlW(Register rd, Register rj) { Emit32(0x2000'0000 | EncodeRj(rj) | EncodeRd(rd)); }
  void ScW(Register rd, Register rj) { Emit32(0x2100'0000 | EncodeRj(rj) | EncodeRd(rd)); }
  void LlD(Register rd, Register rj) { Emit32(0x2200'0000 | EncodeRj(rj) | EncodeRd(rd)); }
  void ScD(Register rd, Register rj) { Emit32(0x2300'0000 | EncodeRj(rj) | EncodeRd(rd)); }
  void ScQ(Register low_and_status, Register high, Register address) {
    Emit3R(0x3857'0000, low_and_status, address, high);
  }
  void AmswapDbW(Register rd, Register value, Register address) {
    Emit3R(0x3869'0000, rd, address, value);
  }
  void AmswapDbD(Register rd, Register value, Register address) {
    Emit3R(0x3869'8000, rd, address, value);
  }
  void AmaddDbW(Register rd, Register value, Register address) {
    Emit3R(0x386a'0000, rd, address, value);
  }
  void AmaddDbD(Register rd, Register value, Register address) {
    Emit3R(0x386a'8000, rd, address, value);
  }
  void AmcasB(Register expected, Register value, Register address) {
    Emit3R(0x3858'0000, expected, address, value);
  }
  void AmcasH(Register expected, Register value, Register address) {
    Emit3R(0x3858'8000, expected, address, value);
  }
  void AmcasDbB(Register expected, Register value, Register address) {
    Emit3R(0x385a'0000, expected, address, value);
  }
  void AmcasDbH(Register expected, Register value, Register address) {
    Emit3R(0x385a'8000, expected, address, value);
  }

  void Vld(SimdRegister vd, Register rj, int32_t imm12) {
    Emit32(0x2c00'0000 | (EncodeSigned(imm12, 12) << 10) | EncodeRj(rj) | EncodeVd(vd));
  }
  void Vst(SimdRegister vd, Register rj, int32_t imm12) {
    Emit32(0x2c40'0000 | (EncodeSigned(imm12, 12) << 10) | EncodeRj(rj) | EncodeVd(vd));
  }
  // Scalar FP accesses of the low 32 or 64 bits of a vector register (FLD.S
  // and FLD.D leave the bits above them unspecified).
  void FldS(SimdRegister fd, Register rj, int32_t imm12) {
    Emit32(0x2b00'0000 | (EncodeSigned(imm12, 12) << 10) | EncodeRj(rj) | EncodeVd(fd));
  }
  void FldD(SimdRegister fd, Register rj, int32_t imm12) {
    Emit32(0x2b80'0000 | (EncodeSigned(imm12, 12) << 10) | EncodeRj(rj) | EncodeVd(fd));
  }
  void FstD(SimdRegister fd, Register rj, int32_t imm12) {
    Emit32(0x2bc0'0000 | (EncodeSigned(imm12, 12) << 10) | EncodeRj(rj) | EncodeVd(fd));
  }
  void FstS(SimdRegister fd, Register rj, int32_t imm12) {
    Emit32(0x2b40'0000 | (EncodeSigned(imm12, 12) << 10) | EncodeRj(rj) | EncodeVd(fd));
  }
  // Stores doubleword `lane` of vd at rj + offset (a multiple of 8).
  void VstelmD(SimdRegister vd, Register rj, int32_t offset, uint32_t lane) {
    CHECK_EQ(offset % 8, 0);
    CHECK_LT(lane, 2u);
    Emit32(0x3110'0000 | (lane << 18) | (EncodeSigned(offset / 8, 8) << 10) | EncodeRj(rj) |
           EncodeVd(vd));
  }
  void VfclassS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729cd400 | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfclassD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729cd800 | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsetnezV(unsigned cc, SimdRegister vj) {
    CHECK_LT(cc, 8u);
    Emit32(0x729c9c00 | EncodeVj(vj) | cc);
  }
  void Movcf2gr(Register rd, unsigned cc) {
    CHECK_LT(cc, 8u);
    Emit32(0x0114dc00 | (cc << 5) | EncodeRd(rd));
  }
  void VfmulS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7138'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfmulD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7139'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfaddS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7130'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfaddD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7131'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfsubS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7132'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfsubD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7133'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfdivS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x713a'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfdivD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x713b'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VffintSWu(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729e'0400 | EncodeVj(vj) | EncodeVd(vd));
  }
  void VffintSW(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729e'0000 | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7004'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsltW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7007'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfcmpCeqS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x0c52'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfcmpSleS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x0c53'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfcmpCltS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x0c51'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  // Quiet ordered less-or-equal: invalid only for an sNaN operand.
  void VfcmpCleS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x0c53'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfcmpCleD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x0c63'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfcmpCunS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x0c54'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfcmpCunD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x0c64'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfmaxS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x713c'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VseqW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7001'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  // vslti.{w,d}u vd, vj, ui5; vseqi.{w,d} vd, vj, si5; vslei.{w,d}u vd, vj, ui5
  // (encodings checked against the LLVM assembler).
  void VsltiWu(SimdRegister vd, SimdRegister vj, uint32_t imm) {
    CHECK_LT(imm, 32u);
    Emit32(0x7289'0000 | (imm << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsltiDu(SimdRegister vd, SimdRegister vj, uint32_t imm) {
    CHECK_LT(imm, 32u);
    Emit32(0x7289'8000 | (imm << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VseqiW(SimdRegister vd, SimdRegister vj, int32_t imm) {
    CHECK(imm >= -16 && imm < 16);
    Emit32(0x7281'0000 | ((imm & 31) << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VseqiD(SimdRegister vd, SimdRegister vj, int32_t imm) {
    CHECK(imm >= -16 && imm < 16);
    Emit32(0x7281'8000 | ((imm & 31) << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleiWu(SimdRegister vd, SimdRegister vj, uint32_t imm) {
    CHECK_LT(imm, 32u);
    Emit32(0x7285'0000 | (imm << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleiDu(SimdRegister vd, SimdRegister vj, uint32_t imm) {
    CHECK_LT(imm, 32u);
    Emit32(0x7285'8000 | (imm << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  // vsubi.{w,d}u vd, vj, ui5 (encodings checked against the LLVM assembler).
  void VsubiWu(SimdRegister vd, SimdRegister vj, uint32_t imm) {
    CHECK_LT(imm, 32u);
    Emit32(0x728d'0000 | (imm << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsubiDu(SimdRegister vd, SimdRegister vj, uint32_t imm) {
    CHECK_LT(imm, 32u);
    Emit32(0x728d'8000 | (imm << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VslliW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x732c'8000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrliW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x7330'8000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrliB(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 8u);
    Emit32(0x7330'2000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrliH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x7330'4000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrliD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x7331'0000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfmaxD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x713d'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VbitclriW(SimdRegister vd, SimdRegister vj, uint32_t bit) {
    CHECK_LT(bit, 32u);
    Emit32(0x7310'8000 | (bit << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VbitclriD(SimdRegister vd, SimdRegister vj, uint32_t bit) {
    CHECK_LT(bit, 64u);
    Emit32(0x7311'0000 | (bit << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VbitreviW(SimdRegister vd, SimdRegister vj, uint32_t bit) {
    CHECK_LT(bit, 32u);
    Emit32(0x7318'8000 | (bit << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VbitreviD(SimdRegister vd, SimdRegister vj, uint32_t bit) {
    CHECK_LT(bit, 64u);
    Emit32(0x7319'0000 | (bit << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfminS(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x713e'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfminD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x713f'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VseqB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7000'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VseqH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7000'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VseqD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7001'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmaxBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7074'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmaxHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7074'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmaxWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7075'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void Vreplgr2vrH(SimdRegister vd, Register rj) {
    Emit32(0x729f'0400 | EncodeRj(rj) | EncodeVd(vd));
  }
  void FmulS(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0104'8000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FmulD(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0105'0000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FdivS(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0106'8000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FdivD(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0107'0000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FaddS(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0100'8000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FaddD(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0101'0000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FsubS(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0102'8000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FsubD(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0103'0000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FmaxS(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0108'8000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FmaxD(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x0109'0000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FminS(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x010a'8000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FminD(SimdRegister fd, SimdRegister fj, SimdRegister fk) {
    Emit32(0x010b'0000 | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FmaddS(SimdRegister fd, SimdRegister fj, SimdRegister fk, SimdRegister fa) {
    Emit32(0x0810'0000 | EncodeVa(fa) | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FmaddD(SimdRegister fd, SimdRegister fj, SimdRegister fk, SimdRegister fa) {
    Emit32(0x0820'0000 | EncodeVa(fa) | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FmsubS(SimdRegister fd, SimdRegister fj, SimdRegister fk, SimdRegister fa) {
    Emit32(0x0850'0000 | EncodeVa(fa) | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FmsubD(SimdRegister fd, SimdRegister fj, SimdRegister fk, SimdRegister fa) {
    Emit32(0x0860'0000 | EncodeVa(fa) | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FnmaddS(SimdRegister fd, SimdRegister fj, SimdRegister fk, SimdRegister fa) {
    Emit32(0x0890'0000 | EncodeVa(fa) | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FnmaddD(SimdRegister fd, SimdRegister fj, SimdRegister fk, SimdRegister fa) {
    Emit32(0x08a0'0000 | EncodeVa(fa) | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FnmsubS(SimdRegister fd, SimdRegister fj, SimdRegister fk, SimdRegister fa) {
    Emit32(0x08d0'0000 | EncodeVa(fa) | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FnmsubD(SimdRegister fd, SimdRegister fj, SimdRegister fk, SimdRegister fa) {
    Emit32(0x08e0'0000 | EncodeVa(fa) | EncodeVk(fk) | EncodeVj(fj) | EncodeVd(fd));
  }
  void FcvtSD(SimdRegister fd, SimdRegister fj) {
    Emit32(0x01191800 | EncodeVj(fj) | EncodeVd(fd));
  }
  void FsqrtS(SimdRegister fd, SimdRegister fj) {
    Emit32(0x01144400 | EncodeVj(fj) | EncodeVd(fd));
  }
  void FsqrtD(SimdRegister fd, SimdRegister fj) {
    Emit32(0x01144800 | EncodeVj(fj) | EncodeVd(fd));
  }
  void Movfcsr2gr(Register rd) { Emit32(0x0114c800 | EncodeRd(rd)); }
  void Movgr2fcsr(Register rj) { Emit32(0x0114c000 | EncodeRj(rj)); }
  // $fcsr2 aliases only Cause and Flags; rounding mode and enables are kept.
  void Movgr2fcsrStatus(Register rj) { Emit32(0x0114c002 | EncodeRj(rj)); }
  void FcvtDS(SimdRegister fd, SimdRegister fj) {
    Emit32(0x0119'2400 | EncodeVj(fj) | EncodeVd(fd));
  }
  void FtintrzLS(SimdRegister fd, SimdRegister fj) {
    Emit32(0x011a'a400 | EncodeVj(fj) | EncodeVd(fd));
  }
  void FtintrzWS(SimdRegister fd, SimdRegister fj) {
    Emit32(0x011a'8400 | EncodeVj(fj) | EncodeVd(fd));
  }
  void Movfr2grS(Register rd, SimdRegister fj) {
    Emit32(0x0114'b400 | EncodeVj(fj) | EncodeRd(rd));
  }
  void Movfr2grD(Register rd, SimdRegister fj) {
    Emit32(0x0114'b800 | EncodeVj(fj) | EncodeRd(rd));
  }
  void Movgr2frW(SimdRegister fd, Register rj) {
    Emit32(0x0114'a400 | EncodeRj(rj) | EncodeVd(fd));
  }
  void Movgr2frD(SimdRegister fd, Register rj) {
    Emit32(0x0114'a800 | EncodeRj(rj) | EncodeVd(fd));
  }
  void FfintSW(SimdRegister fd, SimdRegister fj) {
    Emit32(0x011d'1000 | EncodeVj(fj) | EncodeVd(fd));
  }
  void FfintSL(SimdRegister fd, SimdRegister fj) {
    Emit32(0x011d'1800 | EncodeVj(fj) | EncodeVd(fd));
  }
  void FfintDW(SimdRegister fd, SimdRegister fj) {
    Emit32(0x011d'2000 | EncodeVj(fj) | EncodeVd(fd));
  }
  void FfintDL(SimdRegister fd, SimdRegister fj) {
    Emit32(0x011d'2800 | EncodeVj(fj) | EncodeVd(fd));
  }
  void FcmpCunS(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c14'0000 | EncodeVk(fk) | EncodeVj(fj));
  }
  void FcmpCeqS(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c12'0000 | EncodeVk(fk) | EncodeVj(fj));
  }
  void FcmpCleS(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c13'0000 | EncodeVk(fk) | EncodeVj(fj));
  }
  void FcmpCleD(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c23'0000 | EncodeVk(fk) | EncodeVj(fj));
  }
  void FcmpCltS(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c11'0000 | EncodeVk(fk) | EncodeVj(fj));
  }
  // Signaling unordered compares raise invalid for any NaN operand.
  // ftint{rm,rp,rz,rne}.{w,l}.{s,d}: mode 0=rm, 1=rp, 2=rz, 3=rne.
  void FtintRounded(unsigned mode, bool long_result, bool double_source, SimdRegister fd,
                    SimdRegister fj) {
    CHECK_LT(mode, 4u);
    Emit32(0x011a'0000 | (mode << 14) | (long_result ? 0x2000 : 0) |
           (double_source ? 0x800 : 0x400) | EncodeVj(fj) | EncodeVd(fd));
  }
  // vftint{rm,rp,rz,rne}.{w.s,l.d}: mode 0=rm, 1=rp, 2=rz, 3=rne.
  void VftintRounded(unsigned mode, bool double_lanes, SimdRegister vd, SimdRegister vj) {
    CHECK_LT(mode, 4u);
    static constexpr uint32_t kMode[] = {0x3800, 0x4000, 0x4800, 0x5000};
    Emit32(0x729e'0000 | kMode[mode] | (double_lanes ? 0x400 : 0) | EncodeVj(vj) | EncodeVd(vd));
  }
  // vftintrz.{wu.s,lu.d}: unsigned truncation.
  void VftintrzUnsigned(bool double_lanes, SimdRegister vd, SimdRegister vj) {
    Emit32(0x729e'7000 | (double_lanes ? 0x400 : 0) | EncodeVj(vj) | EncodeVd(vd));
  }
  void FcmpSunS(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c14'8000 | EncodeVk(fk) | EncodeVj(fj));
  }
  void FcmpSunD(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c24'8000 | EncodeVk(fk) | EncodeVj(fj));
  }
  void FcmpCunD(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c24'0000 | EncodeVk(fk) | EncodeVj(fj));
  }
  void FcmpCeqD(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c22'0000 | EncodeVk(fk) | EncodeVj(fj));
  }
  void FcmpCltD(SimdRegister fj, SimdRegister fk) {
    Emit32(0x0c21'0000 | EncodeVk(fk) | EncodeVj(fj));
  }
  void Movcf2gr(Register rd) { Emit32(0x0114'dc00 | EncodeRd(rd)); }
  void VfmaddS(SimdRegister vd, SimdRegister vj, SimdRegister vk, SimdRegister va) {
    Emit32(0x0910'0000 | EncodeVa(va) | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VbitselV(SimdRegister vd, SimdRegister vj, SimdRegister vk, SimdRegister va) {
    Emit32(0x0d10'0000 | EncodeVa(va) | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VandV(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7126'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VxorV(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7127'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VnorV(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7127'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VorV(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7126'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VaddW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x700b'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VaddB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x700a'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VaddH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x700a'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VhaddwHB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70540000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VhaddwWH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70548000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VhaddwDW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70550000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VabsdB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70600000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VabsdH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70608000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VabsdW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70610000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70e80000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70e88000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70e90000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70e98000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrarB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70f20000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrarH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70f28000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrarW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70f30000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrarD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70f38000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }

  void VhaddwHuBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7058'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VhaddwWuHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7058'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VhaddwDuWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7059'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VaddD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x700b'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsubW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x700d'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7004'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7005'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleDu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7005'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmaxW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7071'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VminW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7073'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmulW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7085'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmaddW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70a9'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmsubW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70ab'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VbsrlV(SimdRegister vd, SimdRegister vj, uint32_t bytes) {
    CHECK_LT(bytes, 16u);
    Emit32(0x728e'8000 | (bytes << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VbsllV(SimdRegister vd, SimdRegister vj, uint32_t bytes) {
    CHECK_LT(bytes, 16u);
    Emit32(0x728e'0000 | (bytes << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllwilWH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x7308'4000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllwilHB(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 8u);
    Emit32(0x7308'2000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllwilWuHu(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x730c'4000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssrarniHW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x7368'8000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VpickevB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711e0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VpickevH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711e8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VpickodB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x71200000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VpickodH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x71208000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VpickodD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x71218000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VpickevD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711f'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VpickevW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711f'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VpickodW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7121'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VilvlB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711a0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VilvlH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711a8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VilvhB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711c0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VilvhH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711c8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllwilHuBu(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 8u);
    Emit32(0x730c2000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllwilDuWu(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x730c8000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void AmorDbW(Register rd, Register value, Register address) {
    Emit3R(0x386c0000, rd, address, value);
  }
  void AmorDbD(Register rd, Register value, Register address) {
    Emit3R(0x386c8000, rd, address, value);
  }
  void AmandDbW(Register rd, Register value, Register address) {
    Emit3R(0x386b0000, rd, address, value);
  }
  void AmandDbD(Register rd, Register value, Register address) {
    Emit3R(0x386b8000, rd, address, value);
  }
  void AmxorDbW(Register rd, Register value, Register address) {
    Emit3R(0x386d0000, rd, address, value);
  }
  void AmxorDbD(Register rd, Register value, Register address) {
    Emit3R(0x386d8000, rd, address, value);
  }
  void VilvlW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711b'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VilvlD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711b'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VilvhW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711d'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VilvhD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x711d'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void Vreplgr2vrW(SimdRegister vd, Register rj) {
    Emit32(0x729f'0800 | EncodeRj(rj) | EncodeVd(vd));
  }
  void Vreplgr2vrB(SimdRegister vd, Register rj) {
    Emit32(0x729f'0000 | EncodeRj(rj) | EncodeVd(vd));
  }
  void Vreplgr2vrD(SimdRegister vd, Register rj) {
    Emit32(0x729f'0c00 | EncodeRj(rj) | EncodeVd(vd));
  }
  void VreplveiB(SimdRegister vd, SimdRegister vj, uint32_t index) {
    CHECK_LT(index, 16u);
    Emit32(0x72f7'8000 | (index << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VreplveiH(SimdRegister vd, SimdRegister vj, uint32_t index) {
    CHECK_LT(index, 8u);
    Emit32(0x72f7'c000 | (index << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VreplveiD(SimdRegister vd, SimdRegister vj, uint32_t index) {
    CHECK_LT(index, 2u);
    Emit32(0x72f7'f000 | (index << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VreplveiW(SimdRegister vd, SimdRegister vj, uint32_t index) {
    CHECK_LT(index, 4u);
    Emit32(0x72f7'e000 | (index << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VpcntB(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729c'2000 | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsubB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x700c0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsubH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x700c8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsubD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x700d8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmulB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70840000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmuhH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7086'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmuhW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7087'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmulH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70848000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VslliB(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 8u);
    Emit32(0x732c2000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VslliH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x732c4000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VslliD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x732d0000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsraiB(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 8u);
    Emit32(0x73342000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsraiH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x73344000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsraiW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x73348000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsraiD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x73350000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlrniBH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x73444000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlrniHW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x73448000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlrniWD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x73450000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlniBH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x73404000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlniHW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x73408000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlniWD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x73410000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsaddB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70460000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsaddH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70468000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsaddW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70470000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsaddD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70478000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsaddBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x704a0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsaddHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x704a8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsaddWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x704b0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsaddDu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x704b8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssubB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70480000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssubH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70488000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssubW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70490000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssubD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70498000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssubBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x704c0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssubHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x704c8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssubWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x704d0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssubDu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x704d8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VabsdBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70620000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VabsdHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70628000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VabsdWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70630000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VavgrBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x706a0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VavgrHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x706a8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VavgrWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x706b0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VavgBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70660000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VavgHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70668000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VavgWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70670000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsltBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70080000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsltHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70088000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsltWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70090000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsltDu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70098000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsllwilDW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x73088000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmulD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70858000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrariB(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 8u);
    Emit32(0x72a82000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrariH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x72a84000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrariW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x72a88000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrariD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x72a90000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlriB(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 8u);
    Emit32(0x72a42000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlrB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70f0'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlrH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70f0'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlrW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70f1'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlrD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70f1'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlriH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x72a44000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlriW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x72a48000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsrlriD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x72a50000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }

  void VssraniBuH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x73644000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssraniHuW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x73648000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssraniWuD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x73650000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssrarniBuH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x736c4000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssrarniHuW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x736c8000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssrarniWuD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x736d0000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssrarniWD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 64u);
    Emit32(0x73690000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }

  void VsltB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70060000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsltH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70068000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsltD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70078000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70020000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70028000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70030000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VsleD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70038000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VminB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70720000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VminH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70728000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VminD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70738000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VminBu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70760000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VminHu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70768000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VminWu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70770000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VminDu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70778000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmaxB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70700000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmaxH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70708000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmaxD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70718000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VmaxDu(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70758000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssraniBH(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 8u);
    Emit32(0x73604000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssraniHW(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 16u);
    Emit32(0x73608000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VssraniWD(SimdRegister vd, SimdRegister vj, uint32_t shift) {
    CHECK_LT(shift, 32u);
    Emit32(0x73610000 | (shift << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void Vinsgr2vrB(SimdRegister vd, Register rj, uint32_t lane) {
    CHECK_LT(lane, 16u);
    Emit32(0x72eb8000 | (lane << 10) | EncodeRj(rj) | EncodeVd(vd));
  }
  void Vinsgr2vrH(SimdRegister vd, Register rj, uint32_t lane) {
    CHECK_LT(lane, 8u);
    Emit32(0x72ebc000 | (lane << 10) | EncodeRj(rj) | EncodeVd(vd));
  }
  void Vinsgr2vrD(SimdRegister vd, Register rj, uint32_t lane) {
    CHECK_LT(lane, 2u);
    Emit32(0x72ebf000 | (lane << 10) | EncodeRj(rj) | EncodeVd(vd));
  }
  // vd[to] = vj[from]; the other elements of vd are unchanged.
  void VextrinsW(SimdRegister vd, SimdRegister vj, uint32_t to, uint32_t from) {
    CHECK_LT(to, 4u);
    CHECK_LT(from, 4u);
    Emit32(0x7384'0000 | ((to << 4 | from) << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VextrinsD(SimdRegister vd, SimdRegister vj, uint32_t to, uint32_t from) {
    CHECK_LT(to, 2u);
    CHECK_LT(from, 2u);
    Emit32(0x7380'0000 | ((to << 4 | from) << 10) | EncodeVj(vj) | EncodeVd(vd));
  }

  void VsrlB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70ea0000 | EncodeVd(vd) | EncodeVj(vj) | EncodeVk(vk));
  }
  void VsrlH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70ea8000 | EncodeVd(vd) | EncodeVj(vj) | EncodeVk(vk));
  }
  void VsrlW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70eb0000 | EncodeVd(vd) | EncodeVj(vj) | EncodeVk(vk));
  }
  void VsrlD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70eb8000 | EncodeVd(vd) | EncodeVj(vj) | EncodeVk(vk));
  }
  void VsraB(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70ec0000 | EncodeVd(vd) | EncodeVj(vj) | EncodeVk(vk));
  }
  void VsraH(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70ec8000 | EncodeVd(vd) | EncodeVj(vj) | EncodeVk(vk));
  }
  void VsraW(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70ed0000 | EncodeVd(vd) | EncodeVj(vj) | EncodeVk(vk));
  }
  void VsraD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x70ed8000 | EncodeVd(vd) | EncodeVj(vj) | EncodeVk(vk));
  }
  void VfsqrtS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729ce400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfsqrtD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729ce800 | EncodeVd(vd) | EncodeVj(vj));
  }
  // Full-precision 1/x and 1/sqrt(x) (not the LA v1.1 estimates vfrecipe/vfrsqrte).
  void VfrecipS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729cf400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrecipD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729cf800 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrsqrtS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d0400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrsqrtD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d0800 | EncodeVd(vd) | EncodeVj(vj));
  }
  void FrecipS(SimdRegister fd, SimdRegister fj) {
    Emit32(0x01145400 | EncodeVd(fd) | EncodeVj(fj));
  }
  void FrecipD(SimdRegister fd, SimdRegister fj) {
    Emit32(0x01145800 | EncodeVd(fd) | EncodeVj(fj));
  }
  void FrsqrtS(SimdRegister fd, SimdRegister fj) {
    Emit32(0x01146400 | EncodeVd(fd) | EncodeVj(fj));
  }
  void FrsqrtD(SimdRegister fd, SimdRegister fj) {
    Emit32(0x01146800 | EncodeVd(fd) | EncodeVj(fj));
  }
  // vd = vk & ~vj.
  void VandnV(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7128'0000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VfrintS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d3400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrintD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d3800 | EncodeVd(vd) | EncodeVj(vj));
  }
  // vfcvt{l,h}.d.s: widen the low/high two S lanes. vfcvt.s.d: narrow vk into
  // the low and vj into the high two S lanes.
  void VfcvtlDS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d'f000 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfcvthDS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d'f400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfcvtSD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7146'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  // vd.d[0] = vk.d[0], vd.d[1] = vj.d[0].
  void VpackevD(SimdRegister vd, SimdRegister vj, SimdRegister vk) {
    Emit32(0x7117'8000 | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  // vfrintr{ne,p,m}.{s,d}: round to integral in a fixed mode (raise inexact).
  void VfrintrneS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d7400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrintrneD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d7800 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrintrpS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d5400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrintrpD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d5800 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrintrmS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d4400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrintrmD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d4800 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrintrzS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d6400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfrintrzD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729d6800 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VffintDL(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729e0800 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VffintDLu(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729e0c00 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VftintWS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729e3000 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VftintLD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729e3400 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VftintWuS(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729e5800 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VftintLuD(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729e5c00 | EncodeVd(vd) | EncodeVj(vj));
  }
  void VfmaddD(SimdRegister vd, SimdRegister vj, SimdRegister vk, SimdRegister va) {
    Emit32(0x09200000 | EncodeVd(vd) | EncodeVj(vj) | EncodeVk(vk) | EncodeVa(va));
  }

  void VshufB(SimdRegister vd, SimdRegister vj, SimdRegister vk, SimdRegister va) {
    Emit32(0x0d50'0000 | (va.num_ << 15) | EncodeVk(vk) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VandiB(SimdRegister vd, SimdRegister vj, uint32_t immediate) {
    CHECK_LT(immediate, 256u);
    Emit32(0x73d0'0000 | (immediate << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VseqiB(SimdRegister vd, SimdRegister vj, int32_t immediate) {
    Emit32(0x7280'0000 | (EncodeSigned(immediate, 5) << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void VclzB(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729c'1000 | EncodeVj(vj) | EncodeVd(vd));
  }
  void VclzH(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729c'1400 | EncodeVj(vj) | EncodeVd(vd));
  }
  void VclzW(SimdRegister vd, SimdRegister vj) {
    Emit32(0x729c'1800 | EncodeVj(vj) | EncodeVd(vd));
  }
  void Vpickve2grW(Register rd, SimdRegister vj, uint32_t index) {
    CHECK_LT(index, 4u);
    Emit32(0x72ef'e000 | (index << 10) | EncodeVj(vj) | EncodeRd(rd));
  }
  void Vinsgr2vrW(SimdRegister vd, Register rj, uint32_t index) {
    CHECK_LT(index, 4u);
    Emit32(0x72eb'e000 | (index << 10) | EncodeRj(rj) | EncodeVd(vd));
  }
  void Vshuf4iB(SimdRegister vd, SimdRegister vj, uint32_t immediate) {
    CHECK_LT(immediate, 256u);
    Emit32(0x7390'0000 | (immediate << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void Vshuf4iH(SimdRegister vd, SimdRegister vj, uint32_t immediate) {
    CHECK_LT(immediate, 256u);
    Emit32(0x7394'0000 | (immediate << 10) | EncodeVj(vj) | EncodeVd(vd));
  }
  void Vshuf4iW(SimdRegister vd, SimdRegister vj, uint32_t immediate) {
    CHECK_LT(immediate, 256u);
    Emit32(0x7398'0000 | (immediate << 10) | EncodeVj(vj) | EncodeVd(vd));
  }

  void SlliD(Register rd, Register rj, uint32_t shift) { Emit2RI6(0x0041'0000, rd, rj, shift); }
  void SrliD(Register rd, Register rj, uint32_t shift) { Emit2RI6(0x0045'0000, rd, rj, shift); }
  void SraiD(Register rd, Register rj, uint32_t shift) { Emit2RI6(0x0049'0000, rd, rj, shift); }
  void SllW(Register rd, Register rj, Register rk) { Emit3R(0x0017'0000, rd, rj, rk); }
  void SrlW(Register rd, Register rj, Register rk) { Emit3R(0x0017'8000, rd, rj, rk); }
  void SraW(Register rd, Register rj, Register rk) { Emit3R(0x0018'0000, rd, rj, rk); }
  void RotrW(Register rd, Register rj, Register rk) { Emit3R(0x001b'0000, rd, rj, rk); }
  void SllD(Register rd, Register rj, Register rk) { Emit3R(0x0018'8000, rd, rj, rk); }
  void SrlD(Register rd, Register rj, Register rk) { Emit3R(0x0019'0000, rd, rj, rk); }
  void SraD(Register rd, Register rj, Register rk) { Emit3R(0x0019'8000, rd, rj, rk); }
  void RotrD(Register rd, Register rj, Register rk) { Emit3R(0x001b'8000, rd, rj, rk); }
  void DivD(Register rd, Register rj, Register rk) { Emit3R(0x0022'0000, rd, rj, rk); }
  void DivDU(Register rd, Register rj, Register rk) { Emit3R(0x0023'0000, rd, rj, rk); }

  // LBT operations below produce flags only, leaving both GPR operands intact.
  // Subtraction produces borrow, not AArch64's no-borrow C.
  void ArmAddW(Register rj, Register rk, uint32_t condition) {
    CHECK_LT(condition, 16u);
    Emit32(0x0037'0010 | EncodeRj(rj) | EncodeRk(rk) | condition);
  }
  void ArmSubW(Register rj, Register rk, uint32_t condition) {
    CHECK_LT(condition, 16u);
    Emit32(0x0037'8010 | EncodeRj(rj) | EncodeRk(rk) | condition);
  }
  void X86AddD(Register rj, Register rk) { Emit32(0x003f'0007 | EncodeRj(rj) | EncodeRk(rk)); }
  void X86SubD(Register rj, Register rk) { Emit32(0x003f'000b | EncodeRj(rj) | EncodeRk(rk)); }
  void ArmMfFlag(Register rd, uint32_t mask) {
    CHECK_LT(mask, 256u);
    Emit32(0x005c'0040 | (mask << 10) | EncodeRd(rd));
  }
  void SetArmJ(Register rd, uint32_t condition) {
    CHECK_LT(condition, 16u);
    Emit32(0x0036'c000 | (condition << 10) | EncodeRd(rd));
  }

  void Beq(Register rj, Register rd, int32_t offset) {
    Emit32(0x5800'0000 | EncodeOffset16(offset) | EncodeRj(rj) | EncodeRd(rd));
  }
  void Bne(Register rj, Register rd, int32_t offset) {
    Emit32(0x5c00'0000 | EncodeOffset16(offset) | EncodeRj(rj) | EncodeRd(rd));
  }
  void Blt(Register rj, Register rd, int32_t offset) {
    Emit32(0x6000'0000 | EncodeOffset16(offset) | EncodeRj(rj) | EncodeRd(rd));
  }
  void Bge(Register rj, Register rd, int32_t offset) {
    Emit32(0x6400'0000 | EncodeOffset16(offset) | EncodeRj(rj) | EncodeRd(rd));
  }
  void Bltu(Register rj, Register rd, int32_t offset) {
    Emit32(0x6800'0000 | EncodeOffset16(offset) | EncodeRj(rj) | EncodeRd(rd));
  }
  void Bgeu(Register rj, Register rd, int32_t offset) {
    Emit32(0x6c00'0000 | EncodeOffset16(offset) | EncodeRj(rj) | EncodeRd(rd));
  }
  void Beqz(Register rj, int32_t offset) {
    Emit32(0x4000'0000 | EncodeOffset21(offset) | EncodeRj(rj));
  }
  void Bnez(Register rj, int32_t offset) {
    Emit32(0x4400'0000 | EncodeOffset21(offset) | EncodeRj(rj));
  }
  void B(int32_t offset) { Emit32(0x5000'0000 | EncodeOffset26(offset)); }
  void Bl(int32_t offset) { Emit32(0x5400'0000 | EncodeOffset26(offset)); }
  void Jirl(Register rd, Register rj, int32_t offset) {
    Emit32(0x4c00'0000 | EncodeOffset16(offset) | EncodeRj(rj) | EncodeRd(rd));
  }

  void Beq(Register rj, Register rd, const Label& label) {
    EmitConditionalLabel(0x5800'0000 | EncodeRj(rj) | EncodeRd(rd), label, FixupKind::kOffset16);
  }
  void Bne(Register rj, Register rd, const Label& label) {
    EmitConditionalLabel(0x5c00'0000 | EncodeRj(rj) | EncodeRd(rd), label, FixupKind::kOffset16);
  }
  void Blt(Register rj, Register rd, const Label& label) {
    EmitConditionalLabel(0x6000'0000 | EncodeRj(rj) | EncodeRd(rd), label, FixupKind::kOffset16);
  }
  void Bge(Register rj, Register rd, const Label& label) {
    EmitConditionalLabel(0x6400'0000 | EncodeRj(rj) | EncodeRd(rd), label, FixupKind::kOffset16);
  }
  void Bltu(Register rj, Register rd, const Label& label) {
    EmitConditionalLabel(0x6800'0000 | EncodeRj(rj) | EncodeRd(rd), label, FixupKind::kOffset16);
  }
  void Bgeu(Register rj, Register rd, const Label& label) {
    EmitConditionalLabel(0x6c00'0000 | EncodeRj(rj) | EncodeRd(rd), label, FixupKind::kOffset16);
  }
  void Beqz(Register rj, const Label& label) {
    EmitConditionalLabel(0x4000'0000 | EncodeRj(rj), label, FixupKind::kOffset21);
  }
  void Bnez(Register rj, const Label& label) {
    EmitConditionalLabel(0x4400'0000 | EncodeRj(rj), label, FixupKind::kOffset21);
  }
  void B(const Label& label) {
    AddFixup(label, FixupKind::kOffset26);
    B(0);
  }
  void Bl(const Label& label) {
    AddFixup(label, FixupKind::kOffset26);
    Bl(0);
  }

  void Move(Register rd, Register rj) { Or(rd, rj, zero); }
  void Ret() { Jirl(zero, ra, 0); }

  // Forward conditional branches reserve a second word for relaxation. With
  // this off, Finalize leaves a branch that does not reach its target
  // unpatched and out_of_range() returns true: the caller must discard the
  // code and emit it again with slots.
  void set_relaxation_slots(bool enable) { relaxation_slots_ = enable; }
  [[nodiscard]] bool out_of_range() const { return out_of_range_; }

  void Finalize() {
    for (const Fixup& fixup : fixups_) {
      CHECK(fixup.label->IsBound());
      int64_t offset64 = static_cast<int64_t>(fixup.label->position()) - fixup.pc;
      CHECK_GE(offset64, INT32_MIN);
      CHECK_LE(offset64, INT32_MAX);
      int32_t offset = static_cast<int32_t>(offset64);
      if (fixup.kind != FixupKind::kOffset26 &&
          !FitsBranchOffset(offset, fixup.kind == FixupKind::kOffset16 ? 16 : 21)) {
        if (!fixup.slot) {
          out_of_range_ = true;
          continue;
        }
        // The second word was reserved when the forward branch was emitted.
        // Relax in place: neither labels nor recovery/relocation PCs move.
        auto* branch = AddrAs<uint32_t>(fixup.pc);
        *branch = (*branch ^ 0x0400'0000) |
                  (fixup.kind == FixupKind::kOffset16 ? EncodeOffset16(8) : EncodeOffset21(8));
        CHECK_GE(offset, INT32_MIN + 4);
        *AddrAs<uint32_t>(fixup.pc + 4) = 0x5000'0000 | EncodeOffset26(offset - 4);
        continue;
      }
      uint32_t encoded = 0;
      switch (fixup.kind) {
        case FixupKind::kOffset16:
          encoded = EncodeOffset16(offset);
          break;
        case FixupKind::kOffset21:
          encoded = EncodeOffset21(offset);
          break;
        case FixupKind::kOffset26:
          encoded = EncodeOffset26(offset);
          break;
      }
      *AddrAs<uint32_t>(fixup.pc) |= encoded;
    }
    for (const Jump& jump : jumps_) {
      CHECK(jump.is_recovery);
      CHECK(jump.label->IsBound());
      AddRelocation(0, RelocationType::RelocRecoveryPoint, jump.pc, jump.label->position());
    }
  }

 private:
  enum class FixupKind { kOffset16, kOffset21, kOffset26 };
  struct Fixup {
    const Label* label;
    uint32_t pc;
    FixupKind kind;
    bool slot = false;  // Followed by a reserved word.
  };

  static uint32_t EncodeRd(Register rd) { return rd.num_; }
  static uint32_t EncodeRj(Register rj) { return static_cast<uint32_t>(rj.num_) << 5; }
  static uint32_t EncodeRk(Register rk) { return static_cast<uint32_t>(rk.num_) << 10; }
  static uint32_t EncodeVd(SimdRegister vd) { return vd.num_; }
  static uint32_t EncodeVj(SimdRegister vj) { return static_cast<uint32_t>(vj.num_) << 5; }
  static uint32_t EncodeVk(SimdRegister vk) { return static_cast<uint32_t>(vk.num_) << 10; }
  static uint32_t EncodeVa(SimdRegister va) { return static_cast<uint32_t>(va.num_) << 15; }

  static uint32_t EncodeSigned(int32_t value, uint32_t width) {
    int32_t min = -(1 << (width - 1));
    int32_t max = (1 << (width - 1)) - 1;
    CHECK_GE(value, min);
    CHECK_LE(value, max);
    return static_cast<uint32_t>(value) & ((1u << width) - 1);
  }

  static int32_t SignExtend(uint64_t value, uint32_t width) {
    uint64_t mask = (uint64_t{1} << width) - 1;
    value &= mask;
    uint64_t sign = uint64_t{1} << (width - 1);
    return static_cast<int32_t>((value ^ sign) - sign);
  }

  static uint32_t EncodeScaledOffset(int32_t offset, uint32_t width) {
    CHECK_EQ(offset & 3, 0);
    int64_t scaled = offset / 4;
    int64_t min = -(int64_t{1} << (width - 1));
    int64_t max = (int64_t{1} << (width - 1)) - 1;
    CHECK_GE(scaled, min);
    CHECK_LE(scaled, max);
    return static_cast<uint32_t>(scaled) & ((uint32_t{1} << width) - 1);
  }

  static uint32_t EncodeOffset16(int32_t offset) { return EncodeScaledOffset(offset, 16) << 10; }
  static uint32_t EncodeOffset21(int32_t offset) {
    uint32_t scaled = EncodeScaledOffset(offset, 21);
    return ((scaled & 0xffff) << 10) | (scaled >> 16);
  }
  static uint32_t EncodeOffset26(int32_t offset) {
    uint32_t scaled = EncodeScaledOffset(offset, 26);
    return ((scaled & 0xffff) << 10) | (scaled >> 16);
  }

  void Emit3R(uint32_t opcode, Register rd, Register rj, Register rk) {
    Emit32(opcode | EncodeRk(rk) | EncodeRj(rj) | EncodeRd(rd));
  }

  void Emit2R(uint32_t opcode, Register rd, Register rj) {
    Emit32(opcode | EncodeRj(rj) | EncodeRd(rd));
  }
  void Emit2RI12(uint32_t opcode, Register rd, Register rj, uint32_t imm12) {
    Emit32(opcode | (imm12 << 10) | EncodeRj(rj) | EncodeRd(rd));
  }
  void Emit2RI6(uint32_t opcode, Register rd, Register rj, uint32_t imm6) {
    CHECK_LT(imm6, 64u);
    Emit32(opcode | (imm6 << 10) | EncodeRj(rj) | EncodeRd(rd));
  }
  void Emit1RI20(uint32_t opcode, Register rd, int32_t imm20) {
    Emit32(opcode | (EncodeSigned(imm20, 20) << 5) | EncodeRd(rd));
  }
  static bool FitsBranchOffset(int32_t offset, unsigned width) {
    return offset >= -(int64_t{1} << (width + 1)) && offset < (int64_t{1} << (width + 1));
  }

  void EmitConditionalLabel(uint32_t opcode, const Label& label, FixupKind kind) {
    const unsigned width = kind == FixupKind::kOffset16 ? 16 : 21;
    if (label.IsBound()) {
      const int64_t distance = static_cast<int64_t>(label.position()) - pc();
      CHECK_GE(distance, INT32_MIN + 4);
      CHECK_LE(distance, INT32_MAX);
      const int32_t offset = static_cast<int32_t>(distance);
      if (FitsBranchOffset(offset, width)) {
        Emit32(opcode | (width == 16 ? EncodeOffset16(offset) : EncodeOffset21(offset)));
      } else {
        Emit32((opcode ^ 0x0400'0000) | (width == 16 ? EncodeOffset16(8) : EncodeOffset21(8)));
        B(offset - 4);
      }
      return;
    }
    AddFixup(label, kind);
    Emit32(opcode);
    if (!relaxation_slots_) return;
    // Forward targets have unknown distance. Keep a slot for a long B so
    // finalization cannot invalidate published offsets or recovery points.
    fixups_.back().slot = true;
    Ori(zero, zero, 0);
  }

  void AddFixup(const Label& label, FixupKind kind) { fixups_.push_back({&label, pc(), kind}); }

  ArenaVector<Fixup> fixups_;
  bool relaxation_slots_ = true;
  bool out_of_range_ = false;

  DISALLOW_COPY_AND_ASSIGN(Assembler);
};

}  // namespace berberis::loongarch64

#endif  // BERBERIS_ASSEMBLER_LOONGARCH64_H_
