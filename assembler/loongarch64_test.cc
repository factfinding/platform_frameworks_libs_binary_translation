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

#include "berberis/assembler/loongarch64.h"

#include <array>
#include <cstdint>
#include <vector>

#include "gtest/gtest.h"

#include "berberis/assembler/machine_code.h"

namespace berberis::loongarch64 {
namespace {

TEST(LoongArch64AssemblerTest, EncodesGeekbenchVectorPrimitives) {
  MachineCode code;
  Assembler as(&code);
  as.VhaddwHB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VhaddwWH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VhaddwDW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VabsdB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VabsdH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VabsdW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsllB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsllH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsllW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsllD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsrarB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsrarH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsrarW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsrarD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  constexpr uint32_t expected[] = {0x70540820,
                                   0x70548820,
                                   0x70550820,
                                   0x70600820,
                                   0x70608820,
                                   0x70610820,
                                   0x70e80820,
                                   0x70e88820,
                                   0x70e90820,
                                   0x70e98820,
                                   0x70f20820,
                                   0x70f28820,
                                   0x70f30820,
                                   0x70f38820};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  for (unsigned i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]);
}

TEST(LoongArch64AssemblerTest, EncodesSaturatingNarrow) {
  MachineCode code;
  Assembler as(&code);
  as.VssraniBuH(Assembler::vr0, Assembler::vr1, 0);
  as.VssraniHuW(Assembler::vr0, Assembler::vr1, 0);
  as.VssraniWuD(Assembler::vr0, Assembler::vr1, 0);
  as.VssrarniBuH(Assembler::vr0, Assembler::vr1, 3);
  as.VssrarniHuW(Assembler::vr0, Assembler::vr1, 3);
  as.VssrarniWuD(Assembler::vr0, Assembler::vr1, 3);
  as.VssrarniWD(Assembler::vr0, Assembler::vr1, 31);
  constexpr uint32_t expected[] = {
      0x73644020, 0x73648020, 0x73650020, 0x736c4c20, 0x736c8c20, 0x736d0c20, 0x73697c20};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  for (unsigned i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]);
}

TEST(LoongArch64AssemblerTest, EncodesVp9VectorPrimitives) {
  MachineCode code;
  Assembler as(&code);
  as.VsrlrniBH(Assembler::vr0, Assembler::vr1, 3);
  as.VsrlrniHW(Assembler::vr0, Assembler::vr1, 3);
  as.VsrlrniWD(Assembler::vr0, Assembler::vr1, 3);
  as.VsrlniBH(Assembler::vr0, Assembler::vr1, 3);
  as.VsrlniHW(Assembler::vr0, Assembler::vr1, 3);
  as.VsrlniWD(Assembler::vr0, Assembler::vr1, 3);
  as.VsaddB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsaddH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsaddW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsaddBu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsaddHu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsaddWu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsaddDu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VssubB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VssubH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VssubW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VssubD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VssubBu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VssubHu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VssubWu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VssubDu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VabsdBu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VabsdHu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VabsdWu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VavgrBu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VavgrHu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VavgrWu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VavgBu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VavgHu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VavgWu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsltBu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsltHu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsltWu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsltDu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsllwilDW(Assembler::vr0, Assembler::vr1, 0);
  as.VmulD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsrariB(Assembler::vr0, Assembler::vr1, 3);
  as.VsrariH(Assembler::vr0, Assembler::vr1, 3);
  as.VsrariW(Assembler::vr0, Assembler::vr1, 3);
  as.VsrariD(Assembler::vr0, Assembler::vr1, 3);
  as.VsrlriB(Assembler::vr0, Assembler::vr1, 3);
  as.VsrlriH(Assembler::vr0, Assembler::vr1, 3);
  as.VsrlriW(Assembler::vr0, Assembler::vr1, 3);
  as.VsrlriD(Assembler::vr0, Assembler::vr1, 3);
  // Independent LLVM 20 LoongArch assembler encodings.
  constexpr uint32_t expected[] = {
      0x73444c20, 0x73448c20, 0x73450c20, 0x73404c20, 0x73408c20, 0x73410c20, 0x70460820,
      0x70468820, 0x70470820, 0x70478820, 0x704a0820, 0x704a8820, 0x704b0820, 0x704b8820,
      0x70480820, 0x70488820, 0x70490820, 0x70498820, 0x704c0820, 0x704c8820, 0x704d0820,
      0x704d8820, 0x70620820, 0x70628820, 0x70630820, 0x706a0820, 0x706a8820, 0x706b0820,
      0x70660820, 0x70668820, 0x70670820, 0x70080820, 0x70088820, 0x70090820, 0x70098820,
      0x73088020, 0x70858820, 0x72a82c20, 0x72a84c20, 0x72a88c20, 0x72a90c20, 0x72a42c20,
      0x72a44c20, 0x72a48c20, 0x72a50c20};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  for (unsigned i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]);
}

TEST(LoongArch64AssemblerTest, EncodesCoverage3Primitives) {
  MachineCode code;
  Assembler as(&code);
  as.VilvlB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VilvlH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VilvhB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VilvhH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsllwilHuBu(Assembler::vr0, Assembler::vr1, 0);
  as.VsllwilDuWu(Assembler::vr0, Assembler::vr1, 0);
  as.AmorDbW(Assembler::t0, Assembler::t1, Assembler::t2);
  as.AmorDbD(Assembler::t0, Assembler::t1, Assembler::t2);
  as.AmandDbW(Assembler::t0, Assembler::t1, Assembler::t2);
  as.AmandDbD(Assembler::t0, Assembler::t1, Assembler::t2);
  as.AmxorDbW(Assembler::t0, Assembler::t1, Assembler::t2);
  as.AmxorDbD(Assembler::t0, Assembler::t1, Assembler::t2);
  as.FcvtSD(Assembler::vr0, Assembler::vr1);
  as.FsqrtS(Assembler::vr0, Assembler::vr1);
  as.FsqrtD(Assembler::vr0, Assembler::vr1);
  as.Movfcsr2gr(Assembler::t0);
  as.Movgr2fcsr(Assembler::t0);
  // Independently assembled by LLVM 20's LoongArch backend.
  constexpr uint32_t expected[] = {0x711a0820,
                                   0x711a8820,
                                   0x711c0820,
                                   0x711c8820,
                                   0x730c2020,
                                   0x730c8020,
                                   0x386c35cc,
                                   0x386cb5cc,
                                   0x386b35cc,
                                   0x386bb5cc,
                                   0x386d35cc,
                                   0x386db5cc,
                                   0x01191820,
                                   0x01144420,
                                   0x01144820,
                                   0x0114c80c,
                                   0x0114c180};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  for (unsigned i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]);
}

TEST(LoongArch64AssemblerTest, EncodesFallbackCoverageVectorOperations) {
  MachineCode code;
  Assembler as(&code);
  as.VseqH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VseqD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VmaxBu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VmaxHu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VmaxWu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.Vreplgr2vrH(Assembler::vr0, Assembler::t0);
  // Independently assembled using LLVM 20, --triple=loongarch64 --mattr=+lsx.
  constexpr uint32_t expected[] = {
      0x70008820, 0x70018820, 0x70740820, 0x70748820, 0x70750820, 0x729f0580};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  for (unsigned i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]);
}

TEST(LoongArch64AssemblerTest, EncodesDoublePrecisionComparisons) {
  MachineCode code;
  Assembler as(&code);
  as.FcmpCunD(Assembler::vr1, Assembler::vr2);
  as.FcmpCeqD(Assembler::vr1, Assembler::vr2);
  as.FcmpCltD(Assembler::vr1, Assembler::vr2);
  constexpr uint32_t expected[] = {0x0c240820, 0x0c220820, 0x0c210820};
  for (unsigned i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]);
}

TEST(LoongArch64AssemblerTest, EncodesUnsignedGreaterEqualBranchAndFixup) {
  MachineCode code;
  Assembler as(&code);
  auto* end = as.MakeLabel();
  as.Bgeu(Assembler::t0, Assembler::t1, *end);
  as.Bgeu(Assembler::t0, Assembler::t1, 8);
  as.Bind(end);
  as.Finalize();
  EXPECT_EQ(*code.AddrAs<const uint32_t>(0), 0x6c000d8du);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(4), 0x03800000u);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(8), 0x6c00098du);
}

TEST(LoongArch64AssemblerTest, EncodesUnsignedVectorComparisons) {
  MachineCode code;
  Assembler as(&code);
  as.VsleHu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsleWu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsleDu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  // Independently assembled with LLVM's LoongArch backend.
  constexpr uint32_t expected[] = {0x70048820, 0x70050820, 0x70058820};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  for (unsigned i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]);
}

TEST(LoongArch64AssemblerTest, EncodesInterleavedLanePicks) {
  MachineCode code;
  Assembler as(&code);
  as.VpickevB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VpickevH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VpickodB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VpickodH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VpickodD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  // Independently assembled by LLVM 20's LoongArch backend.
  constexpr uint32_t expected[] = {0x711e0820, 0x711e8820, 0x71200820, 0x71208820, 0x71218820};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  for (unsigned i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]);
}

TEST(LoongArch64AssemblerTest, EncodesCryptoAndIntegerSimdPrimitives) {
  MachineCode code;
  Assembler as(&code);
  as.BitrevW(Assembler::t0, Assembler::t1);
  as.BitrevD(Assembler::t0, Assembler::t1);
  as.Bitrev8B(Assembler::t0, Assembler::t1);
  as.Revb2H(Assembler::t0, Assembler::t1);
  as.RotriW(Assembler::t0, Assembler::t1, 7);
  as.VshufB(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
  as.VandiB(Assembler::vr0, Assembler::vr1, 15);
  as.VseqiB(Assembler::vr0, Assembler::vr1, 15);
  as.VclzB(Assembler::vr0, Assembler::vr1);
  as.VclzH(Assembler::vr0, Assembler::vr1);
  as.VclzW(Assembler::vr0, Assembler::vr1);
  as.VsraiB(Assembler::vr0, Assembler::vr1, 7);
  as.VsraiH(Assembler::vr0, Assembler::vr1, 15);
  as.VsraiW(Assembler::vr0, Assembler::vr1, 31);
  as.Vpickve2grW(Assembler::t0, Assembler::vr1, 3);
  as.Vinsgr2vrW(Assembler::vr0, Assembler::t1, 3);
  as.VsubB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsubH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VsubD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VmulB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VmulH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VslliB(Assembler::vr0, Assembler::vr1, 7);
  as.VslliH(Assembler::vr0, Assembler::vr1, 15);
  as.VslliD(Assembler::vr0, Assembler::vr1, 63);
  as.VsraiD(Assembler::vr0, Assembler::vr1, 63);
  as.Revb4H(Assembler::t0, Assembler::t1);
  // Independently emitted by LLVM 20, including lane and immediate boundaries.
  constexpr std::array<uint32_t, 26> kExpected = {
      0x51ac,     0x55ac,     0x4dac,     0x31ac,     0x4c9dac,   0xd518820,  0x73d03c20,
      0x72803c20, 0x729c1020, 0x729c1420, 0x729c1820, 0x73343c20, 0x73347c20, 0x7334fc20,
      0x72efec2c, 0x72ebeda0, 0x700c0820, 0x700c8820, 0x700d8820, 0x70840820, 0x70848820,
      0x732c3c20, 0x732c7c20, 0x732dfc20, 0x7335fc20, 0x35ac};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), kExpected[i]) << i;
}

TEST(LoongArch64AssemblerTest, EncodesConditionalMasks) {
  MachineCode code;
  Assembler as(&code);
  as.Maskeqz(Assembler::t0, Assembler::a0, Assembler::t2);
  as.Masknez(Assembler::t1, Assembler::a1, Assembler::t2);
  // Independently assembled with LLVM, not derived from the emitter's constants.
  ASSERT_EQ(code.install_size(), 8u);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(0), 0x0013'388cu);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(4), 0x0013'b8adu);
}

TEST(LoongArch64AssemblerTest, EncodesUnsignedVectorAccumulationAndReduction) {
  MachineCode code;
  Assembler as(&code);
  as.VsrliB(Assembler::vr0, Assembler::vr1, 7);
  as.VsrliH(Assembler::vr2, Assembler::vr3, 15);
  as.VsrliD(Assembler::vr3, Assembler::vr0, 63);
  as.VaddB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VaddH(Assembler::vr3, Assembler::vr2, Assembler::vr1);
  as.VhaddwHuBu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VhaddwWuHu(Assembler::vr3, Assembler::vr2, Assembler::vr1);
  as.VhaddwDuWu(Assembler::vr0, Assembler::vr0, Assembler::vr0);
  // Independently assembled with LLVM's LSX backend.
  constexpr std::array<uint32_t, 8> kExpected = {0x7330'3c20,
                                                 0x7330'7c62,
                                                 0x7331'fc03,
                                                 0x700a'0820,
                                                 0x700a'8443,
                                                 0x7058'0820,
                                                 0x7058'8443,
                                                 0x7059'0000};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), kExpected[i]) << i;
}

TEST(LoongArch64AssemblerTest, EncodesLbtConditionResult) {
  MachineCode code;
  Assembler as(&code);
  as.SetArmJ(Assembler::t2, 0);
  as.SetArmJ(Assembler::a0, 15);
  ASSERT_EQ(code.install_size(), 8u);
  // Independently assembled using LLVM's LoongArch LBT backend.
  EXPECT_EQ(*code.AddrAs<const uint32_t>(0), 0x0036'c00eu);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(4), 0x0036'fc04u);
}

TEST(LoongArch64AssemblerTest, EncodesLbtArithmeticAndFlagExport) {
  MachineCode code;
  Assembler as(&code);
  as.ArmAddW(Assembler::t4, Assembler::t1, 14);
  as.ArmSubW(Assembler::t4, Assembler::t1, 14);
  as.X86AddD(Assembler::t4, Assembler::t1);
  as.X86SubD(Assembler::t4, Assembler::t1);
  as.ArmMfFlag(Assembler::t3, 0x39);
  as.ArmAddW(Assembler::a0, Assembler::a1, 0);
  as.ArmSubW(Assembler::a1, Assembler::a0, 15);
  as.ArmMfFlag(Assembler::a0, 0);
  as.ArmMfFlag(Assembler::a1, 255);
  // Independently assembled using LLVM's LoongArch backend.
  constexpr std::array<uint32_t, 9> kExpected = {0x0037'361e,
                                                 0x0037'b61e,
                                                 0x003f'3607,
                                                 0x003f'360b,
                                                 0x005c'e44f,
                                                 0x0037'1490,
                                                 0x0037'90bf,
                                                 0x005c'0044,
                                                 0x005f'fc45};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesBranchlessFlagsAndScaledAddress) {
  MachineCode code;
  Assembler as(&code);
  as.Sltu(Assembler::t3, Assembler::t4, Assembler::t5);
  as.Sltui(Assembler::t5, Assembler::t0, 1);
  as.Andn(Assembler::t5, Assembler::t6, Assembler::t5);
  as.BstrinsD(Assembler::t3, Assembler::t5, 2, 2);
  for (uint32_t shift = 1; shift <= 4; ++shift) {
    as.AlslD(Assembler::t0, Assembler::t1, Assembler::s0, shift);
  }
  // Independently assembled with LLVM's LoongArch backend.
  constexpr std::array<uint32_t, 8> kExpected = {0x0012'c60f,
                                                 0x0240'0591,
                                                 0x0016'c651,
                                                 0x0082'0a2f,
                                                 0x002c'5dac,
                                                 0x002c'ddac,
                                                 0x002d'5dac,
                                                 0x002d'ddac};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesVectorShiftTestAndMax) {
  MachineCode code;
  Assembler as(&code);
  as.VfmaxS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VseqW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  as.VslliW(Assembler::vr0, Assembler::vr1, 0);
  as.VslliW(Assembler::vr2, Assembler::vr3, 31);
  as.VsrliW(Assembler::vr0, Assembler::vr1, 0);
  as.VsrliW(Assembler::vr2, Assembler::vr3, 31);
  as.VnorV(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  // Independently assembled using LLVM's LSX backend.
  constexpr std::array<uint32_t, 7> kExpected = {
      0x713c'8820, 0x7001'0820, 0x732c'8020, 0x732c'fc62, 0x7330'8020, 0x7330'fc62, 0x7127'8820};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesBitExtractionAndWordExtension) {
  MachineCode code;
  Assembler as(&code);
  as.BstrpickD(Assembler::t0, Assembler::t1, 0, 0);
  as.BstrpickD(Assembler::t0, Assembler::t1, 31, 0);
  as.BstrpickD(Assembler::t0, Assembler::t1, 55, 0);
  as.BstrpickD(Assembler::t0, Assembler::t1, 63, 0);
  as.BstrpickD(Assembler::t0, Assembler::t1, 63, 63);
  as.AddiW(Assembler::t0, Assembler::t1, 0);
  as.AddiW(Assembler::t2, Assembler::t3, -2048);
  as.AddiW(Assembler::t4, Assembler::t5, 2047);
  // Independently assembled using LLVM's LoongArch backend.
  constexpr std::array<uint32_t, 8> kExpected = {0x00c0'01ac,
                                                 0x00df'01ac,
                                                 0x00f7'01ac,
                                                 0x00ff'01ac,
                                                 0x00ff'fdac,
                                                 0x0280'01ac,
                                                 0x02a0'01ee,
                                                 0x029f'fe30};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesImmediateConditionMasks) {
  MachineCode code;
  Assembler assembler(&code);
  assembler.Andi(Assembler::t0, Assembler::t1, 1);
  assembler.Xori(Assembler::t2, Assembler::t3, 2);
  // Independently assembled with LLVM's LoongArch backend.
  ASSERT_EQ(code.install_size(), 8u);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(0), 0x0340'05acu);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(4), 0x03c0'09eeu);
}

TEST(LoongArch64AssemblerTest, EncodesShortConstantsWithoutChangingFixedLi) {
  MachineCode code;
  Assembler assembler(&code);
  for (uint64_t value : {UINT64_C(0),
                         UINT64_C(1),
                         UINT64_C(2048),
                         UINT64_MAX - 2047,
                         UINT64_C(4096),
                         UINT64_C(0x1'0000'0000),
                         UINT64_C(0x8000'0000)}) {
    assembler.LiOptimized(Assembler::a0, value);
  }
  // Independently assembled with LLVM's LoongArch backend.
  constexpr std::array<uint32_t, 9> kExpected = {0x02c0'0004,
                                                 0x02c0'0404,
                                                 0x03a0'0004,
                                                 0x02e0'0004,
                                                 0x1400'0024,
                                                 0x1400'0004,
                                                 0x1600'0024,
                                                 0x1500'0004,
                                                 0x1600'0004};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
  assembler.Li(Assembler::a0, 1);
  EXPECT_EQ(code.install_size(), sizeof(kExpected) + 4 * sizeof(uint32_t));
}

TEST(LoongArch64AssemblerTest, EncodesLiteSimdFallbackInstructions) {
  MachineCode code;
  Assembler assembler(&code);
  assembler.VsleBu(Assembler::vr0, Assembler::vr2, Assembler::vr1);
  assembler.VsltW(Assembler::vr0, Assembler::vr2, Assembler::vr1);
  assembler.Movgr2frD(Assembler::vr0, Assembler::a0);
  assembler.FfintSW(Assembler::vr0, Assembler::vr1);
  assembler.FfintSL(Assembler::vr0, Assembler::vr1);
  assembler.FfintDW(Assembler::vr0, Assembler::vr1);
  assembler.FfintDL(Assembler::vr0, Assembler::vr1);
  assembler.VsllwilWuHu(Assembler::vr0, Assembler::vr1, 0);
  assembler.VsllwilWuHu(Assembler::vr2, Assembler::vr3, 15);
  assembler.FmaxS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.FmaxD(Assembler::vr3, Assembler::vr4, Assembler::vr5);
  assembler.FminS(Assembler::vr6, Assembler::vr7, Assembler::vr8);
  assembler.FminD(Assembler::vr9, Assembler::vr10, Assembler::vr11);
  assembler.VmaxW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VminW(Assembler::vr3, Assembler::vr4, Assembler::vr5);

  // Generated independently with LLVM 21's LoongArch assembler and LSX.
  constexpr std::array<uint32_t, 15> kExpected = {
      0x7004'0440,
      0x7007'0440,
      0x0114'a880,
      0x011d'1020,
      0x011d'1820,
      0x011d'2020,
      0x011d'2820,
      0x730c'4020,
      0x730c'7c62,
      0x0108'8820,
      0x0109'1483,
      0x010a'a0e6,
      0x010b'2d49,
      0x7071'0820,
      0x7073'1483,
  };
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesBootstrapInstructions) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.AddD(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.SubD(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.And(Assembler::s0, Assembler::s1, Assembler::s2);
  assembler.Or(Assembler::a0, Assembler::a1, Assembler::zero);
  assembler.Xor(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.MulD(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.AddiD(Assembler::a0, Assembler::a1, -16);
  assembler.Lu12iW(Assembler::a0, 0x12345);
  assembler.Ori(Assembler::a0, Assembler::a0, 0x678);
  assembler.Lu32iD(Assembler::a0, 0x12345);
  assembler.Lu52iD(Assembler::a0, Assembler::a0, 0x123);
  assembler.LdD(Assembler::a0, Assembler::a1, 24);
  assembler.LdW(Assembler::a0, Assembler::a1, 20);
  assembler.LdWU(Assembler::a0, Assembler::a1, 20);
  assembler.LdBU(Assembler::a0, Assembler::a1, 16);
  assembler.LdHU(Assembler::a0, Assembler::a1, 12);
  assembler.StD(Assembler::a0, Assembler::a1, -8);
  assembler.StW(Assembler::a0, Assembler::a1, -4);
  assembler.StH(Assembler::a0, Assembler::a1, -2);
  assembler.StB(Assembler::a0, Assembler::a1, -1);
  assembler.Beq(Assembler::a0, Assembler::a1, 8);
  assembler.Bne(Assembler::a0, Assembler::a1, 8);
  assembler.Bltu(Assembler::a0, Assembler::a1, 8);
  assembler.Beqz(Assembler::a0, 8);
  assembler.Bnez(Assembler::a0, 8);
  assembler.B(8);
  assembler.Bl(8);
  assembler.Jirl(Assembler::ra, Assembler::a0, 0);
  assembler.SlliD(Assembler::a0, Assembler::a1, 7);
  assembler.SrliD(Assembler::a0, Assembler::a1, 7);
  assembler.SraiD(Assembler::a0, Assembler::a1, 7);
  assembler.Dbar(0x14);
  assembler.LlW(Assembler::a0, Assembler::a1);
  assembler.ScW(Assembler::a0, Assembler::a1);
  assembler.LlD(Assembler::a0, Assembler::a1);
  assembler.ScD(Assembler::a0, Assembler::a1);
  assembler.AmswapDbW(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.AmswapDbD(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.AmaddDbW(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.AmaddDbD(Assembler::t0, Assembler::t1, Assembler::t2);

  // Values are generated independently with LLVM 21 llvm-mc for the
  // loongarch64 target. MachineCode stores words in target little endian.
  constexpr std::array<uint32_t, 40> kExpected = {
      0x001098a4, 0x0011b9ac, 0x0014e717, 0x001500a4, 0x001598a4, 0x001db9ac, 0x02ffc0a4,
      0x142468a4, 0x0399e084, 0x162468a4, 0x03048c84, 0x28c060a4, 0x288050a4, 0x2a8050a4,
      0x2a0040a4, 0x2a4030a4, 0x29ffe0a4, 0x29bff0a4, 0x297ff8a4, 0x293ffca4, 0x58000885,
      0x5c000885, 0x68000885, 0x40000880, 0x44000880, 0x50000800, 0x54000800, 0x4c000081,
      0x00411ca4, 0x00451ca4, 0x00491ca4, 0x38720014, 0x200000a4, 0x210000a4, 0x220000a4,
      0x230000a4, 0x386935cc, 0x3869b5cc, 0x386a35cc, 0x386ab5cc,
  };

  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, ResolvesForwardAndBackwardLabels) {
  MachineCode code;
  Assembler assembler(&code);
  Assembler::Label start;
  Assembler::Label end;

  assembler.Bind(&start);
  assembler.B(end);
  assembler.AddD(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.Bind(&end);
  assembler.Beqz(Assembler::a0, start);
  assembler.Finalize();

  EXPECT_EQ(*code.AddrAs<const uint32_t>(0), 0x50000800u);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(8), 0x43fff89fu);
}

// Decode the generated displacements independently of the assembler helpers.
static int32_t BranchDistance(uint32_t word, unsigned width) {
  uint32_t immediate = (word >> 10) & 0xffff;
  if (width != 16) immediate |= (word & ((1u << (width - 16)) - 1)) << 16;
  return static_cast<int32_t>(immediate << (32 - width)) >> (30 - width);
}

TEST(LoongArch64AssemblerTest, RelaxesConditionalLabelsWithoutMovingCode) {
  for (unsigned form = 0; form < 6; ++form) {
    const unsigned width = form < 4 ? 16 : 21;
    const int limit = 1 << (width + 1);
    for (int distance : {limit - 4, limit, limit + 16, -limit, -limit - 4}) {
      SCOPED_TRACE(testing::Message() << "form=" << form << " distance=" << distance);
      MachineCode code;
      Assembler as(&code);
      auto* target = as.MakeLabel();
      if (distance < 0) {
        as.Bind(target);
        while (as.pc() < static_cast<unsigned>(-distance))
          as.Ori(Assembler::zero, Assembler::zero, 0);
      }
      const unsigned pc = as.pc();
      const bool check_recovery = form == 0 && distance == 131088;
      if (check_recovery) as.SetRecoveryPoint(target);
      switch (form) {
        case 0:
          as.Beq(Assembler::t0, Assembler::t1, *target);
          break;
        case 1:
          as.Bne(Assembler::t0, Assembler::t1, *target);
          break;
        case 2:
          as.Bltu(Assembler::t0, Assembler::t1, *target);
          break;
        case 3:
          as.Bgeu(Assembler::t0, Assembler::t1, *target);
          break;
        case 4:
          as.Beqz(Assembler::t0, *target);
          break;
        case 5:
          as.Bnez(Assembler::t0, *target);
          break;
      }
      if (distance > 0) {
        while (as.pc() < static_cast<unsigned>(distance))
          as.Ori(Assembler::zero, Assembler::zero, 0);
        as.Bind(target);
      }
      const auto size = code.install_size();
      as.Finalize();
      ASSERT_EQ(code.install_size(), size);
      if (check_recovery) {
        std::vector<uint8_t> installed(size);
        RecoveryMap recovery_map;
        code.InstallUnsafe(installed.data(), &recovery_map);
        const auto base = reinterpret_cast<uintptr_t>(installed.data());
        EXPECT_EQ(recovery_map[base + pc], base + target->position());
      }
      const uint32_t first = *code.AddrAs<const uint32_t>(pc);
      constexpr uint32_t opcodes[] = {
          0x58000000, 0x5c000000, 0x68000000, 0x6c000000, 0x40000000, 0x44000000};
      const bool far = distance >= limit || distance < -limit;
      EXPECT_EQ(first & 0xfc000000, opcodes[form] ^ (far ? 0x04000000 : 0));
      EXPECT_EQ(BranchDistance(first, width), far ? 8 : distance);
      if (far) {
        const uint32_t second = *code.AddrAs<const uint32_t>(pc + 4);
        EXPECT_EQ(second & 0xfc000000, 0x50000000u);
        EXPECT_EQ(BranchDistance(second, 26), distance - 4);
      }
    }
  }
}

// Without relaxation slots a forward branch is one word; one that does not
// reach its target is reported, and Rewind discards the code.
TEST(LoongArch64AssemblerTest, CompactConditionalLabelsReportOutOfRange) {
  for (unsigned form = 0; form < 2; ++form) {
    const unsigned width = form == 0 ? 16 : 21;
    const int limit = 1 << (width + 1);
    for (int distance : {8, limit - 4, limit}) {
      SCOPED_TRACE(testing::Message() << "form=" << form << " distance=" << distance);
      MachineCode code;
      code.Add(uint32_t{0x03400000});
      const auto mark = code.mark();
      Assembler as(&code);
      as.set_relaxation_slots(false);
      auto* target = as.MakeLabel();
      const unsigned pc = as.pc();
      if (form == 0)
        as.Bne(Assembler::t0, Assembler::t1, *target);
      else
        as.Bnez(Assembler::t0, *target);
      EXPECT_EQ(as.pc(), pc + 4);
      while (as.pc() < pc + static_cast<unsigned>(distance))
        as.Ori(Assembler::zero, Assembler::zero, 0);
      as.Bind(target);
      as.Finalize();
      const bool far = distance >= limit;
      EXPECT_EQ(as.out_of_range(), far);
      if (!far) EXPECT_EQ(BranchDistance(*code.AddrAs<const uint32_t>(pc), width), distance);
      code.Rewind(mark);
      EXPECT_EQ(code.install_size(), 4u);
    }
  }
}

TEST(LoongArch64AssemblerTest, EncodesVectorLogical) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.VandV(Assembler::vr4, Assembler::vr1, Assembler::vr2);
  assembler.VorV(Assembler::vr4, Assembler::vr1, Assembler::vr1);
  assembler.VorV(Assembler::vr8, Assembler::vr3, Assembler::vr3);
  assembler.Finalize();

  ASSERT_EQ(code.install_size(), 3 * sizeof(uint32_t));
  EXPECT_EQ(*code.AddrAs<const uint32_t>(0), 0x7126'0824u);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(4), 0x7126'8424u);
  EXPECT_EQ(*code.AddrAs<const uint32_t>(8), 0x7126'8c68u);
}

TEST(LoongArch64AssemblerTest, EncodesVariableShiftsAndDivision) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.SllW(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.SrlW(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.SraW(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.RotrW(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.SllD(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.SrlD(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.SraD(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.RotrD(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.DivD(Assembler::a0, Assembler::a1, Assembler::a2);
  assembler.DivDU(Assembler::a0, Assembler::a1, Assembler::a2);

  // Values are generated independently with GNU as 2.47 for LoongArch64.
  constexpr std::array<uint32_t, 10> kExpected = {
      0x0017'18a4,
      0x0017'98a4,
      0x0018'18a4,
      0x001b'18a4,
      0x0018'98a4,
      0x0019'18a4,
      0x0019'98a4,
      0x001b'98a4,
      0x0022'18a4,
      0x0023'18a4,
  };
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesMultiplyHighAndByteReverse) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.MulhDU(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.RevbD(Assembler::t0, Assembler::t1);

  // Generated independently with LLVM's LoongArch assembler.
  constexpr std::array<uint32_t, 2> kExpected = {0x001e'b9ac, 0x0000'3dac};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesCountLeadingZerosAndWordReverse) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.ClzW(Assembler::t0, Assembler::t1);
  assembler.ClzD(Assembler::t0, Assembler::t1);
  assembler.Revb2W(Assembler::t0, Assembler::t1);

  // Generated independently with LLVM's LoongArch assembler.
  constexpr std::array<uint32_t, 3> kExpected = {0x0000'15ac, 0x0000'25ac, 0x0000'39ac};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesScalarFmaAndLsxImmediateShuffles) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.FmaddS(Assembler::vr2, Assembler::vr3, Assembler::vr4, Assembler::vr5);
  assembler.FmaddD(Assembler::vr2, Assembler::vr3, Assembler::vr4, Assembler::vr5);
  assembler.Vshuf4iB(Assembler::vr2, Assembler::vr3, 0x1b);
  assembler.Vshuf4iH(Assembler::vr2, Assembler::vr3, 0x1b);
  assembler.Vshuf4iW(Assembler::vr2, Assembler::vr3, 0xb1);

  // Generated independently with LLVM 21 llvm-mc for LoongArch64 with LSX.
  constexpr std::array<uint32_t, 5> kExpected = {
      0x0812'9062, 0x0822'9062, 0x7390'6c62, 0x7394'6c62, 0x739a'c462};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesHotScalarConversions) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.FcvtDS(Assembler::vr2, Assembler::vr3);
  assembler.FtintrzLS(Assembler::vr2, Assembler::vr3);
  assembler.Movfr2grD(Assembler::t0, Assembler::vr2);
  assembler.VpcntB(Assembler::vr2, Assembler::vr3);

  // Generated independently with LLVM 21 llvm-mc for LoongArch64 and LSX.
  constexpr std::array<uint32_t, 4> kExpected = {
      0x0119'2462, 0x011a'a462, 0x0114'b84c, 0x729c'2062};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesHotLsxConversionsAndComparisons) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.VffintSW(Assembler::vr2, Assembler::vr3);
  assembler.VfcmpCeqS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VfcmpSleS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VseqB(Assembler::vr2, Assembler::vr3, Assembler::vr4);

  // Generated independently with LLVM 21 llvm-mc for LoongArch64 and LSX.
  constexpr std::array<uint32_t, 4> kExpected = {
      0x729e'0062, 0x0c52'1062, 0x0c53'9062, 0x7000'1062};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesHotSignedMultiplyAndVectorAdd) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.MulhD(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.VaddD(Assembler::vr2, Assembler::vr3, Assembler::vr4);

  // Generated independently with LLVM 21 llvm-mc for LoongArch64 and LSX.
  constexpr std::array<uint32_t, 2> kExpected = {0x001e'39ac, 0x700b'9062};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesLamSubwordCompareExchange) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.AmcasB(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.AmcasH(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.AmcasDbB(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.AmcasDbH(Assembler::t0, Assembler::t1, Assembler::t2);

  // Generated independently with LLVM 21 llvm-mc for LoongArch64 LAM_BH.
  constexpr std::array<uint32_t, 4> kExpected = {
      0x3858'35cc, 0x3858'b5cc, 0x385a'35cc, 0x385a'b5cc};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, EncodesStoreConditionalQuadword) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.ScQ(Assembler::t0, Assembler::t1, Assembler::t2);

  // Generated independently with LLVM 21 llvm-mc for LoongArch64 SCQ.
  constexpr uint32_t kExpected = 0x3857'35cc;
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  EXPECT_EQ(*code.AddrAs<const uint32_t>(0), kExpected);
}

TEST(LoongArch64AssemblerTest, EncodesWordArithmeticAndSignedCompare) {
  MachineCode code;
  Assembler assembler(&code);
  assembler.AddW(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.SubW(Assembler::t0, Assembler::t1, Assembler::t2);
  assembler.Slt(Assembler::t0, Assembler::t1, Assembler::t2);
  // GNU as 2.47 (AOSC OS, 2026-11-28).
  constexpr uint32_t kExpected[] = {0x001039ac, 0x001139ac, 0x001239ac};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < std::size(kExpected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(4 * i), kExpected[i]) << i;
}

TEST(LoongArch64AssemblerTest, EncodesSignedBranches) {
  MachineCode code;
  Assembler assembler(&code);
  assembler.Blt(Assembler::a0, Assembler::a1, 8);
  assembler.Bge(Assembler::a0, Assembler::a1, 8);
  assembler.Bltu(Assembler::a0, Assembler::a1, 8);
  assembler.Blt(Assembler::t0, Assembler::zero, -4);
  // GNU as 2.47 (AOSC OS, 2026-11-28).
  constexpr uint32_t kExpected[] = {0x60000885, 0x64000885, 0x68000885, 0x63fffd80};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < std::size(kExpected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(4 * i), kExpected[i]) << i;
}

TEST(LoongArch64AssemblerTest, EncodesScalarFpMemoryAccesses) {
  MachineCode code;
  Assembler assembler(&code);
  assembler.FldD(Assembler::vr1, Assembler::t0, 0);
  assembler.FstD(Assembler::vr1, Assembler::t0, 8);
  assembler.FstS(Assembler::vr1, Assembler::t0, -4);
  assembler.VstelmD(Assembler::vr1, Assembler::t0, 8, 1);
  assembler.VstelmD(Assembler::vr1, Assembler::t0, 0, 0);
  assembler.VstelmD(Assembler::vr2, Assembler::t1, -8, 1);
  assembler.FldS(Assembler::vr1, Assembler::t0, 4);
  assembler.FldS(Assembler::vr3, Assembler::a1, -8);
  // GNU as 2.47 (AOSC OS, 2026-11-28; FLD.S 2026-11-29).
  constexpr uint32_t kExpected[] = {0x2b800181,
                                    0x2bc02181,
                                    0x2b7ff181,
                                    0x31140581,
                                    0x31100181,
                                    0x3117fda2,
                                    0x2b001181,
                                    0x2b3fe0a3};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < std::size(kExpected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(4 * i), kExpected[i]) << i;
}

TEST(LoongArch64AssemblerTest, EncodesLsxFloatingPointInstructions) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.Vld(Assembler::vr0, Assembler::s8, 0);
  assembler.Vst(Assembler::vr1, Assembler::s8, 16);
  assembler.VfmulS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VfmulD(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VfaddS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VfaddD(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VfsubS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VfsubD(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VfdivS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VfdivD(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.VffintSWu(Assembler::vr2, Assembler::vr3);
  assembler.VfminS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VfminD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VfcmpCunS(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VfcmpCunD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.FmulS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.FmulD(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.FdivS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.FdivD(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.FaddS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.FaddD(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.FsubS(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.FsubD(Assembler::vr2, Assembler::vr3, Assembler::vr4);
  assembler.FmsubS(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
  assembler.FmsubD(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
  assembler.FnmaddS(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
  assembler.FnmaddD(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
  assembler.FnmsubS(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
  assembler.FnmsubD(Assembler::vr0, Assembler::vr1, Assembler::vr2, Assembler::vr3);
  assembler.FtintrzWS(Assembler::vr0, Assembler::vr1);
  assembler.Movfr2grS(Assembler::t0, Assembler::vr0);
  assembler.Movgr2frW(Assembler::vr1, Assembler::t1);
  assembler.FcmpCunS(Assembler::vr1, Assembler::vr2);
  assembler.FcmpCeqS(Assembler::vr3, Assembler::vr4);
  assembler.FcmpCltS(Assembler::vr5, Assembler::vr6);
  assembler.Movcf2gr(Assembler::t0);
  assembler.VfmaddS(Assembler::vr5, Assembler::vr6, Assembler::vr7, Assembler::vr8);
  assembler.VxorV(Assembler::vr5, Assembler::vr6, Assembler::vr7);
  assembler.VaddW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsubW(Assembler::vr3, Assembler::vr4, Assembler::vr5);
  assembler.VmulW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VmaddW(Assembler::vr3, Assembler::vr4, Assembler::vr5);
  assembler.VmsubW(Assembler::vr6, Assembler::vr7, Assembler::vr8);
  assembler.VbsrlV(Assembler::vr0, Assembler::vr1, 8);
  assembler.VbsllV(Assembler::vr2, Assembler::vr3, 9);
  assembler.VsllwilWH(Assembler::vr2, Assembler::vr3, 15);
  assembler.VsllwilHB(Assembler::vr2, Assembler::vr3, 7);
  assembler.VssrarniHW(Assembler::vr0, Assembler::vr1, 12);
  assembler.VpickevD(Assembler::vr3, Assembler::vr4, Assembler::vr5);
  assembler.VilvlW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VilvhW(Assembler::vr3, Assembler::vr4, Assembler::vr5);
  assembler.VpickevW(Assembler::vr6, Assembler::vr7, Assembler::vr8);
  assembler.VpickodW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.Vreplgr2vrW(Assembler::vr1, Assembler::t0);
  assembler.Vreplgr2vrB(Assembler::vr1, Assembler::t0);
  assembler.Vreplgr2vrD(Assembler::vr2, Assembler::t1);
  assembler.VreplveiW(Assembler::vr2, Assembler::vr3, 0);
  assembler.VreplveiW(Assembler::vr4, Assembler::vr5, 3);

  // Generated independently with LLVM's LoongArch assembler and -mlsx.
  constexpr std::array<uint32_t, 58> kExpected = {
      0x2c00'03e0, 0x2c40'43e1, 0x7138'9062, 0x7139'1062, 0x7130'9062, 0x7131'1062, 0x7132'9062,
      0x7133'1062, 0x713a'9062, 0x713b'1062, 0x729e'0462, 0x713e'8820, 0x713f'0820, 0x0c54'0820,
      0x0c64'0820, 0x0104'9062, 0x0105'1062, 0x0106'9062, 0x0107'1062, 0x0100'9062, 0x0101'1062,
      0x0102'9062, 0x0103'1062, 0x0851'8820, 0x0861'8820, 0x0891'8820, 0x08a1'8820, 0x08d1'8820,
      0x08e1'8820, 0x011a'8420, 0x0114'b40c, 0x0114'a5a1, 0x0c14'0820, 0x0c12'1060, 0x0c11'18a0,
      0x0114'dc0c, 0x0914'1cc5, 0x7127'1cc5, 0x700b'0820, 0x700d'1483, 0x7085'0820, 0x70a9'1483,
      0x70ab'20e6, 0x728e'a020, 0x728e'2462, 0x7308'7c62, 0x7308'3c62, 0x7368'b020, 0x711f'9483,
      0x711b'0820, 0x711d'1483, 0x711f'20e6, 0x7121'0820, 0x729f'0981, 0x729f'0181, 0x729f'0da2,
      0x72f7'e062, 0x72f7'eca4};
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, Materializes64BitImmediate) {
  MachineCode code;
  Assembler assembler(&code);

  assembler.Li(Assembler::a0, 0x1234'5678'9abc'def0);
  assembler.Li(Assembler::a1, 0xffff'ffff'ffff'ffff);

  // Generated independently with LLVM 21 llvm-mc.
  constexpr std::array<uint32_t, 8> kExpected = {
      0x1535'79a4,
      0x03bb'c084,
      0x168a'cf04,
      0x0304'8c84,
      0x15ff'ffe5,
      0x03bf'fca5,
      0x17ff'ffe5,
      0x033f'fca5,
  };
  ASSERT_EQ(code.install_size(), sizeof(kExpected));
  for (size_t i = 0; i < kExpected.size(); ++i) {
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * sizeof(uint32_t)), kExpected[i]) << i;
  }
}

TEST(LoongArch64AssemblerTest, RecordsMemoryRecoveryPoint) {
  MachineCode code;
  Assembler assembler(&code);
  Assembler::Label* recovery = assembler.MakeLabel();

  assembler.SetRecoveryPoint(recovery);
  assembler.LdD(Assembler::a0, Assembler::a1, 0);
  assembler.Bind(recovery);
  assembler.Ret();
  assembler.Finalize();

  std::array<uint8_t, 64> installed{};
  RecoveryMap recovery_map;
  code.InstallUnsafe(installed.data(), &recovery_map);
  uintptr_t fault_address = reinterpret_cast<uintptr_t>(installed.data());
  uintptr_t recovery_address = fault_address + sizeof(uint32_t);
  EXPECT_EQ(recovery_address, recovery_map[fault_address]);
}

}  // namespace
TEST(LoongArch64AssemblerTest, EncodesMathCoveragePrimitives) {
  MachineCode code;
  Assembler assembler(&code);
  assembler.VsltB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsltH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsltD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsleB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsleH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsleW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsleD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VminB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VminH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VminD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VminBu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VminHu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VminWu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VminDu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VmaxB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VmaxH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VmaxD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VmaxDu(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VssraniBH(Assembler::vr0, Assembler::vr1, 0);
  assembler.VssraniHW(Assembler::vr0, Assembler::vr1, 0);
  assembler.VssraniWD(Assembler::vr0, Assembler::vr1, 0);
  assembler.Vinsgr2vrB(Assembler::vr0, Assembler::a0, 0);
  assembler.Vinsgr2vrH(Assembler::vr0, Assembler::a0, 0);
  assembler.Vinsgr2vrD(Assembler::vr0, Assembler::a0, 0);
  // Independently assembled with LLVM 20 LSX.
  constexpr uint32_t expected[] = {0x70060820, 0x70068820, 0x70078820, 0x70020820, 0x70028820,
                                   0x70030820, 0x70038820, 0x70720820, 0x70728820, 0x70738820,
                                   0x70760820, 0x70768820, 0x70770820, 0x70778820, 0x70700820,
                                   0x70708820, 0x70718820, 0x70758820, 0x73604020, 0x73608020,
                                   0x73610020, 0x72eb8080, 0x72ebc080, 0x72ebf080};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  for (size_t i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]) << i;
}

TEST(LoongArch64Assembler, InstructionBarrierAndUnsignedRoundingShift) {
  MachineCode code;
  Assembler assembler(&code);
  assembler.Ibar(0);
  assembler.VsrlrB(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsrlrH(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsrlrW(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  assembler.VsrlrD(Assembler::vr0, Assembler::vr1, Assembler::vr2);
  // Independently assembled using LLVM llvm-mc, --triple=loongarch64 +lsx.
  constexpr uint32_t expected[] = {0x38728000, 0x70f00820, 0x70f08820, 0x70f10820, 0x70f18820};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  EXPECT_EQ(memcmp(code.AddrAs<const uint8_t>(0), expected, sizeof(expected)), 0);
}

TEST(LoongArch64AssemblerTest, EncodesVectorCompletionPrimitives) {
  MachineCode code;
  Assembler assembler(&code);
  assembler.VsrlB(Assembler::vr9, Assembler::vr10, Assembler::vr11);
  assembler.VsrlH(Assembler::vr9, Assembler::vr10, Assembler::vr11);
  assembler.VsrlW(Assembler::vr9, Assembler::vr10, Assembler::vr11);
  assembler.VsrlD(Assembler::vr9, Assembler::vr10, Assembler::vr11);
  assembler.VsraB(Assembler::vr9, Assembler::vr10, Assembler::vr11);
  assembler.VsraH(Assembler::vr9, Assembler::vr10, Assembler::vr11);
  assembler.VsraW(Assembler::vr9, Assembler::vr10, Assembler::vr11);
  assembler.VsraD(Assembler::vr9, Assembler::vr10, Assembler::vr11);
  assembler.VfsqrtS(Assembler::vr9, Assembler::vr10);
  assembler.VfsqrtD(Assembler::vr9, Assembler::vr10);
  assembler.VfrintS(Assembler::vr9, Assembler::vr10);
  assembler.VfrintD(Assembler::vr9, Assembler::vr10);
  assembler.VfrintrzS(Assembler::vr9, Assembler::vr10);
  assembler.VfrintrzD(Assembler::vr9, Assembler::vr10);
  assembler.VffintDL(Assembler::vr9, Assembler::vr10);
  assembler.VffintDLu(Assembler::vr9, Assembler::vr10);
  assembler.VftintWS(Assembler::vr9, Assembler::vr10);
  assembler.VftintLD(Assembler::vr9, Assembler::vr10);
  assembler.VftintWuS(Assembler::vr9, Assembler::vr10);
  assembler.VftintLuD(Assembler::vr9, Assembler::vr10);
  assembler.VfmaddD(Assembler::vr9, Assembler::vr10, Assembler::vr11, Assembler::vr12);
  // Independently assembled by LLVM 20 with nonzero vector registers.
  constexpr uint32_t expected[] = {
      0x70ea2d49, 0x70eaad49, 0x70eb2d49, 0x70ebad49, 0x70ec2d49, 0x70ecad49, 0x70ed2d49,
      0x70edad49, 0x729ce549, 0x729ce949, 0x729d3549, 0x729d3949, 0x729d6549, 0x729d6949,
      0x729e0949, 0x729e0d49, 0x729e3149, 0x729e3549, 0x729e5949, 0x729e5d49, 0x9262d49};
  ASSERT_EQ(code.install_size(), sizeof(expected));
  for (size_t i = 0; i < std::size(expected); ++i)
    EXPECT_EQ(*code.AddrAs<const uint32_t>(i * 4), expected[i]) << i;
}

}  // namespace berberis::loongarch64
