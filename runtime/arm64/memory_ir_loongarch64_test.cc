// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <signal.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>
#include <array>
#include <cstdint>
#include <cstring>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/arm64_integer_ir.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

void ExpectCpu(const CPUState& actual, const CPUState& expected) {
  for (unsigned r = 0; r < 31; ++r) EXPECT_EQ(actual.x[r], expected.x[r]) << r;
  EXPECT_EQ(actual.sp, expected.sp);
  EXPECT_EQ(actual.flags, expected.flags);
  EXPECT_EQ(actual.insn_addr, expected.insn_addr);
  for (unsigned r = 0; r < 32; ++r) EXPECT_EQ(actual.v[r], expected.v[r]) << r;
}

// Resume side exits when linking is off, so both modes execute the same guest
// path. Also compare direct effects with the independently emitting analyzer.
void RunMemoryCfg(const std::vector<uint32_t>& guest,
                  ThreadState* state,
                  unsigned switches,
                  bool mapping,
                  bool lbt = true) {
  InitHostEntries();
  GuestAddr start = ToGuestAddr(guest.data());
  GuestAddr end = ToGuestAddr(guest.data() + guest.size());
  state->cpu.insn_addr = start;
  for (unsigned dispatch = 0; state->cpu.insn_addr >= start && state->cpu.insn_addr < end;
       ++dispatch) {
    ASSERT_LT(dispatch, 64u);
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = end;
    params.enable_integer_ir = true;
    params.enable_memory_ir = switches & 1;
    params.enable_address_folding = switches & 2;
    params.enable_forward_links = switches & 4;
    params.enable_reg_mapping = mapping;
    params.enable_lbt = lbt;
    params.allow_dispatch = false;
    auto result = TryLiteTranslateRegion(state->cpu.insn_addr, &code, params);
    ASSERT_TRUE(std::get<0>(result));
    MachineCode reference;
    params.use_direct_integer_ir_analysis = false;
    ASSERT_EQ(TryLiteTranslateRegion(state->cpu.insn_addr, &reference, params), result);
    ASSERT_EQ(code.install_size(), reference.install_size());
    ASSERT_EQ(memcmp(code.AddrAs<uint8_t>(0), reference.AddrAs<uint8_t>(0), code.install_size()),
              0);
    ScopedExecRegion exec(&code);
    SetResidence(*state, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(state, AsHostCode(exec.GetHostCodeAddr()));
  }
}

TEST(MemoryIRTest, DecoderAccessKindsAndReservedForms) {
  for (unsigned size = 0; size < 4; ++size)
    for (unsigned opc = 0; opc < 4; ++opc)
      for (unsigned base : {0u, 10u, 31u})
        for (unsigned reg : {0u, 10u, 31u}) {
          bool valid = (opc < 2 || (opc == 2 && size < 3) || (opc == 3 && size < 2));
          uint32_t fields = (size << 30) | (opc << 22) | (base << 5) | reg;
          for (unsigned imm : {0u, 1u, 255u, 4095u}) {
            auto mem = arm64::DecodeMemoryAccess(0x39000000 | fields | (imm << 10));
            ASSERT_EQ(mem.has_value(), valid);
            if (!mem) continue;
            EXPECT_EQ(mem->base, base);
            EXPECT_EQ(mem->reg, reg);
            EXPECT_EQ(mem->size, size);
            EXPECT_EQ(mem->opc, opc);
            EXPECT_EQ(mem->offset, uint64_t{imm} << size);
          }
          for (int imm : {-256, -1, 0, 255}) {
            auto mem = arm64::DecodeMemoryAccess(0x38000000 | fields | ((imm & 511) << 12));
            ASSERT_EQ(mem.has_value(), valid);
            if (mem) EXPECT_EQ(mem->offset, static_cast<uint64_t>(imm));
          }
          for (unsigned extend = 0; extend < 8; ++extend) {
            auto mem = arm64::DecodeMemoryAccess(0x38201800 | fields | (extend << 13) | (31 << 16));
            ASSERT_EQ(mem.has_value(),
                      valid && (extend == 2 || extend == 3 || extend == 6 || extend == 7));
            if (!mem) continue;
            EXPECT_TRUE(mem->register_offset);
            EXPECT_EQ(mem->index, 31);
            EXPECT_EQ(mem->shift, size);
          }
        }
  for (uint32_t insn : {0xf8400400u,
                        0xf8400c00u,
                        0xf8400800u,
                        0xa9400000u,
                        0xc85f7c00u,
                        0xf8200000u,
                        0x3dc00000u,
                        0xd9200000u}) {
    EXPECT_FALSE(arm64::DecodeMemoryAccess(insn)) << std::hex << insn;
  }
}

TEST(MemoryIRTest, PreservesFactsButKillsLoadDestinationAndWrapsAddresses) {
  for (unsigned extend : {2u, 3u, 6u, 7u})
    for (uint64_t index : {UINT64_C(0), UINT64_C(0x80000000), UINT64_C(0xffffffff), UINT64_MAX}) {
      std::vector<arm64::IntegerIRInsn> ir;
      ir.push_back({.op = arm64::IntegerIROp::kConstant,
                    .immediate = UINT64_MAX - 7,
                    .dst = 10,
                    .is_64bit = true});
      ir.push_back(
          {.op = arm64::IntegerIROp::kConstant, .immediate = index, .dst = 11, .is_64bit = true});
      // ldr x0,[x10,x11,<extend> #3]
      ir.push_back(*arm64::DecodeIntegerIR(0xf86b1940 | (extend << 13), 8, true));
      ir.push_back(*arm64::DecodeIntegerIR(0x91000561, 12, true));  // add x1,x11,1
      ir.push_back(*arm64::DecodeIntegerIR(0xf940014b, 16, true));  // ldr x11,[x10]
      ir.push_back(*arm64::DecodeIntegerIR(0x91000562, 20, true));  // add x2,x11,1
      ir.push_back(*arm64::DecodeIntegerIR(0xf8617942, 24, true));  // ldr x2,[x10,x1,lsl #3]
      arm64::FoldIntegerIR(ir);
      uint64_t extended = index;
      if (extend == 2) extended = uint32_t(index);
      if (extend == 6) extended = int64_t(int32_t(index));
      EXPECT_TRUE(ir[2].memory.absolute);
      EXPECT_EQ(ir[2].memory.address, (UINT64_MAX - 7) + (extended << 3));
      EXPECT_EQ(ir[3].op, arm64::IntegerIROp::kAddImmediate);
      EXPECT_EQ(ir[5].op, arm64::IntegerIROp::kAddImmediate);
      EXPECT_TRUE(ir[6].memory.absolute);
      EXPECT_EQ(ir[6].memory.address, (UINT64_MAX - 7) + ((index + 1) << 3));
    }
}

TEST(MemoryIRTest, WidthsSignExtensionTaggedSpAndAliasingMatchIndependentMemoryModel) {
  alignas(16) std::array<uint8_t, 1024> memory;
  for (unsigned size = 0; size < 4; ++size)
    for (unsigned opc = 0; opc < 4; ++opc) {
      if ((opc == 2 && size == 3) || (opc == 3 && size >= 2)) continue;
      for (unsigned form = 0; form < 3; ++form)
        for (unsigned rt : {0u, 11u, 31u}) {
          uint32_t fields = (size << 30) | (opc << 22) | (31 << 5) | rt;
          uint32_t insn = form == 0   ? 0x39000000 | fields | (2 << 10)
                          : form == 1 ? 0x38000000 | fields | (16 << 12)
                                      : 0x38207800 | fields | (11 << 16);
          std::vector<uint32_t> guest = {0xd280004b, insn, 0x91000561, 0x91000562};
          const unsigned offset = form == 1 ? 16 : 2 << size;
          for (unsigned switches = 0; switches < 8; ++switches)
            for (bool mapping : {false, true}) {
              memory.fill(0xa5);
              ThreadState state{};
              state.cpu.x[0] = UINT64_C(0xfedcba9876543210);
              state.cpu.x[11] = 2;
              state.cpu.sp = ToGuestAddr(memory.data()) | UINT64_C(0xab00000000000000);
              CPUState expected = state.cpu;
              auto expected_memory = memory;
              if (opc == 0) {
                uint64_t value = rt == 31 ? 0 : expected.x[rt];
                memcpy(expected_memory.data() + offset, &value, 1u << size);
              } else if (rt != 31) {
                uint64_t value = 0;
                memcpy(&value, memory.data() + offset, 1u << size);
                if (opc >= 2) {
                  unsigned bits = 8u << size;
                  value = (value ^ (UINT64_C(1) << (bits - 1))) - (UINT64_C(1) << (bits - 1));
                  if (opc == 3) value = uint32_t(value);
                }
                expected.x[rt] = value;
              }
              expected.x[1] = expected.x[11] + 1;
              expected.x[2] = expected.x[11] + 1;
              expected.insn_addr = ToGuestAddr(guest.data() + guest.size());
              RunMemoryCfg(guest, &state, switches, mapping);
              ExpectCpu(state.cpu, expected);
              EXPECT_EQ(memory, expected_memory);
            }
        }
    }
}

TEST(MemoryIRTest, AddressReuseInvalidatesOnBaseIndexWritesAndKeepsEveryAccess) {
  std::array<uint64_t, 8> memory{};
  // Consecutive identical addresses, aliasing store/load, base and index
  // replacement, and a pure instruction that clobbers the address temporary.
  const std::vector<uint32_t> guest = {0xf9400140,
                                       0xf9400141,
                                       0xf9000142,
                                       0xf9400143,
                                       0xd280004b,
                                       0xf86b794b,
                                       0xf86b7944,
                                       0xd2800020,
                                       0xf9400145,
                                       0xf940054a,
                                       0xf9400146,
                                       0xf9400147};
  for (unsigned switches = 0; switches < 8; ++switches)
    for (bool mapping : {false, true}) {
      memory = {5, ToGuestAddr(memory.data() + 4), 3, 19, 23, 29, 31, 37};
      ThreadState expected{};
      expected.cpu.x[10] = ToGuestAddr(memory.data()) | UINT64_C(0x7a00000000000000);
      expected.cpu.x[2] = 17;
      ThreadState state{};
      state.cpu = expected.cpu;
      expected.cpu.insn_addr = ToGuestAddr(guest.data());
      for (size_t i = 0; i < guest.size(); ++i) InterpretInsn(&expected);
      auto expected_memory = memory;
      memory[0] = 5;
      RunMemoryCfg(guest, &state, switches, mapping);
      ExpectCpu(state.cpu, expected.cpu);
      EXPECT_EQ(memory, expected_memory);
    }
}

TEST(MemoryIRTest, ForwardJoinsDoNotUseSkippedDefinitionsOrFlagFacts) {
  for (uint32_t branch : {0xb4000089u,
                          0xb5000089u,
                          0x36000089u,
                          0x37000089u,
                          0x54000080u,
                          0x54000081u,
                          0x34000089u,
                          0x35000089u})
    for (uint64_t value : {UINT64_C(0), UINT64_C(1), UINT64_C(0x100000000)})
      for (unsigned flags = 0; flags < 16; ++flags) {
        const std::vector<uint32_t> guest = {0x528000a0,
                                             branch,
                                             0x528001a0,
                                             0x52800163,
                                             0xeb02001f,
                                             0x11000401,
                                             0x0b030062,
                                             0x9a838044,
                                             0xf9000141,
                                             0xf9400145,
                                             0x110004a6,
                                             0x110004c7};
        uint64_t memory = 0;
        ThreadState initial{};
        initial.cpu.x[3] = 19;
        initial.cpu.x[9] = value;
        initial.cpu.x[10] = ToGuestAddr(&memory);
        initial.cpu.flags = flags;
        ThreadState expected{};
        expected.cpu = initial.cpu;
        expected.cpu.insn_addr = ToGuestAddr(guest.data());
        for (unsigned steps = 0; expected.cpu.insn_addr < ToGuestAddr(guest.data() + guest.size());
             ++steps) {
          ASSERT_LT(steps, 32u);
          InterpretInsn(&expected);
        }
        uint64_t expected_memory = memory;
        for (unsigned switches : {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u}) {
          memory = 0;
          ThreadState state{};
          state.cpu = initial.cpu;
          RunMemoryCfg(guest, &state, switches, true, flags & 1);
          ExpectCpu(state.cpu, expected.cpu);
          EXPECT_EQ(memory, expected_memory);
        }
      }
}

TEST(MemoryIRTest, ForwardTargetBeyondTerminatorRemainsSideExit) {
  const std::vector<uint32_t> guest = {0xb4000069, 0xd65f03c0, 0xd503201f, 0x528000e0};
  InitHostEntries();
  LiteTranslateParams params;
  params.end_pc = ToGuestAddr(guest.data() + guest.size());
  params.allow_dispatch = false;
  params.enable_integer_ir = true;
  params.enable_forward_links = true;
  MachineCode code;
  auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params);
  ASSERT_TRUE(ok);
  EXPECT_EQ(end, ToGuestAddr(guest.data() + 2));
  ScopedExecRegion exec(&code);
  ThreadState state{};
  state.cpu.insn_addr = ToGuestAddr(guest.data());
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + 3));
  EXPECT_EQ(state.cpu.x[0], 0u);
}

std::array<std::pair<uintptr_t, uintptr_t>, 4> g_memory_recovery;
volatile sig_atomic_t g_memory_fault_seen;

void RecoverMemoryIRFault(int signal, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  for (const auto& [fault, recovery] : g_memory_recovery) {
    if (uc->uc_mcontext.sc_pc == fault) {
      g_memory_fault_seen = 1;
      uc->uc_mcontext.sc_pc = recovery;
      return;
    }
  }
  _exit(128 + signal);
}

TEST(SimdIRTest, FoldedVectorsCommitBeforeFaultWithoutCommittingFutureValues) {
  const std::vector<uint32_t> guest = {0x4f00e420,
                                       0x4f00e421,
                                       0x4e218400,  // v0=2, v1=1 in every byte
                                       0xf9400142,  // ldr x2,[x10] faults
                                       0x4e218400,
                                       0x4ea01c02};  // v0=3 and v2=v0 must not commit
  void* memory = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(memory, MAP_FAILED);
  InitHostEntries();
  for (bool mapping : {false, true})
    for (bool memory_ir : {false, true}) {
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = ToGuestAddr(guest.data() + guest.size());
      params.allow_dispatch = false;
      params.enable_integer_ir = true;
      params.enable_reg_mapping = mapping;
      params.enable_memory_ir = memory_ir;
      ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params)));
      ScopedExecRegion exec(&code);
      ASSERT_EQ(exec.recovery_map().size(), 1u);
      g_memory_recovery.fill({0, 0});
      g_memory_recovery[0] = *exec.recovery_map().begin();
      g_memory_fault_seen = 0;
      ThreadState state{};
      state.cpu.insn_addr = ToGuestAddr(guest.data());
      state.cpu.x[10] = ToGuestAddr(memory);
      state.cpu.x[2] = 99;
      state.cpu.v[2] = 123;
      SetResidence(state, kOutsideGeneratedCode);
      struct sigaction action{}, previous{};
      action.sa_sigaction = RecoverMemoryIRFault;
      action.sa_flags = SA_SIGINFO;
      sigemptyset(&action.sa_mask);
      ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
      berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      EXPECT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
      EXPECT_EQ(g_memory_fault_seen, 1);
      EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + 3));
      constexpr uint64_t pattern = UINT64_C(0x0202020202020202);
      EXPECT_EQ(state.cpu.v[0], __uint128_t{pattern} | (__uint128_t{pattern} << 64));
      EXPECT_EQ(state.cpu.v[2], __uint128_t{123});
      EXPECT_EQ(state.cpu.x[2], 99u);
      EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
    }
  EXPECT_EQ(munmap(memory, 4096), 0);
}

TEST(MemoryIRTest, ReusedAddressStoreFaultRecoversExactPcAfterForwardJoin) {
  // The first load at the join succeeds; the store to the same effective
  // address faults. Address reuse must not reuse the first load's recovery PC.
  const std::vector<uint32_t> guest = {0x528000e0,
                                       0xf9400141,
                                       0xb5000069,
                                       0x52800120,
                                       0x52800163,
                                       0xf9400144,
                                       0xf9000140,
                                       0xf9400142};
  void* memory = mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(memory, MAP_FAILED);
  InitHostEntries();
  for (unsigned modes = 0; modes < 4; ++modes)
    for (uint64_t taken : {0u, 1u}) {
      MachineCode code;
      LiteTranslateParams params;
      params.end_pc = ToGuestAddr(guest.data() + guest.size());
      params.allow_dispatch = false;
      params.enable_integer_ir = true;
      params.enable_memory_ir = modes & 1;
      params.enable_address_folding = modes & 2;
      params.enable_forward_links = true;
      ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params)));
      ScopedExecRegion exec(&code);
      ASSERT_EQ(exec.recovery_map().size(), g_memory_recovery.size());
      unsigned i = 0;
      for (auto entry : exec.recovery_map()) g_memory_recovery[i++] = entry;
      g_memory_fault_seen = 0;
      ThreadState state{};
      state.cpu.insn_addr = ToGuestAddr(guest.data());
      state.cpu.x[10] = ToGuestAddr(memory) | UINT64_C(0xcd00000000000000);
      state.cpu.x[9] = taken;
      state.cpu.x[2] = 123;
      state.cpu.x[3] = 456;
      SetResidence(state, kOutsideGeneratedCode);
      struct sigaction action{}, previous{};
      action.sa_sigaction = RecoverMemoryIRFault;
      action.sa_flags = SA_SIGINFO;
      sigemptyset(&action.sa_mask);
      ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
      berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      EXPECT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
      EXPECT_EQ(g_memory_fault_seen, 1);
      EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + 6));
      EXPECT_EQ(state.cpu.x[0], taken ? 7u : 9u);
      EXPECT_EQ(state.cpu.x[2], 123u);
      EXPECT_EQ(state.cpu.x[3], taken ? 456u : 11u);
      EXPECT_EQ(state.cpu.x[10], ToGuestAddr(memory) | UINT64_C(0xcd00000000000000));
      EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
    }
  EXPECT_EQ(munmap(memory, 4096), 0);
}

TEST(MemoryIRTest, ForwardAndBackwardEdgesKeepLoopFactsAndSignalPolls) {
  const std::vector<uint32_t> guest = {0x52800108,
                                       0x52800000,
                                       0xb5000069,
                                       0x528000e3,
                                       0xf9000143,
                                       0x11000400,
                                       0x71000508,
                                       0x54ffff61,
                                       0xf9400144};
  for (unsigned switches = 0; switches < 8; ++switches)
    for (uint64_t taken : {0u, 1u}) {
      uint64_t memory = 0;
      ThreadState expected{};
      expected.cpu.x[9] = taken;
      expected.cpu.x[10] = ToGuestAddr(&memory);
      ThreadState state{};
      state.cpu = expected.cpu;
      expected.cpu.insn_addr = ToGuestAddr(guest.data());
      for (unsigned steps = 0; expected.cpu.insn_addr < ToGuestAddr(guest.data() + guest.size());
           ++steps) {
        ASSERT_LT(steps, 100u);
        InterpretInsn(&expected);
      }
      uint64_t expected_memory = memory;
      memory = 0;
      RunMemoryCfg(guest, &state, switches, true);
      ExpectCpu(state.cpu, expected.cpu);
      EXPECT_EQ(memory, expected_memory);
    }
  // A pending signal must still leave at the first backedge, after one loop
  // iteration, even though the forward edge now bypasses dispatch.
  InitHostEntries();
  LiteTranslateParams params;
  params.end_pc = ToGuestAddr(guest.data() + guest.size());
  params.allow_dispatch = false;
  params.enable_integer_ir = true;
  params.enable_forward_links = true;
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params)));
  ScopedExecRegion exec(&code);
  ThreadState state{};
  state.cpu.x[9] = 1;
  state.cpu.insn_addr = ToGuestAddr(guest.data());
  state.pending_signals_status.store(kPendingSignalsPresent);
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
  EXPECT_EQ(state.cpu.x[0], 1u);
  EXPECT_EQ(state.cpu.x[8], 7u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + 2));
}

TEST(MemoryIRTest, AddressReuseActuallyShrinksCodeWithRecoveryForEveryAccess) {
  const std::vector<uint32_t> guest(16, 0xf9401140);  // ldr x0,[x10,32]
  size_t sizes[2]{};
  for (unsigned enabled = 0; enabled < 2; ++enabled) {
    MachineCode code;
    LiteTranslateParams params;
    params.end_pc = ToGuestAddr(guest.data() + guest.size());
    params.allow_dispatch = false;
    params.enable_integer_ir = true;
    params.enable_address_folding = enabled;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(guest.data()), &code, params)));
    sizes[enabled] = code.install_size();
    ScopedExecRegion exec(&code);
    EXPECT_EQ(exec.recovery_map().size(), guest.size());
  }
  EXPECT_LT(sizes[1], sizes[0]);
}

TEST(MemoryIRTest, AbsoluteTaggedAddressAndNegativeIndexSurviveBaseReplacement) {
  std::array<uint64_t, 8> memory{};
  uint64_t tagged = ToGuestAddr(memory.data() + 1) | UINT64_C(0xfe00000000000000);
  std::vector<uint32_t> guest;
  for (unsigned lane = 0; lane < 4; ++lane) {
    guest.push_back((lane ? 0xf2800000 : 0xd2800000) | (lane << 21) |
                    (uint32_t((tagged >> (lane * 16)) & 65535) << 5) | 10);
  }
  guest.insert(guest.end(), {0x9280000b, 0xf86bf940, 0xf940014a, 0xf9400141, 0xf9400142});
  for (unsigned switches = 0; switches < 8; ++switches)
    for (bool mapping : {false, true}) {
      memory = {73, ToGuestAddr(memory.data() + 4), 19, 23, 91};
      ThreadState state{}, expected{};
      expected.cpu.insn_addr = ToGuestAddr(guest.data());
      for (size_t i = 0; i < guest.size(); ++i) InterpretInsn(&expected);
      RunMemoryCfg(guest, &state, switches, mapping);
      ExpectCpu(state.cpu, expected.cpu);
      EXPECT_EQ(state.cpu.x[0], 73u);
      EXPECT_EQ(state.cpu.x[1], 91u);
      EXPECT_EQ(state.cpu.x[2], 91u);
    }
}

TEST(MemoryIRTest, UnsupportedInstructionRetryDoesNotBindUntranslatedForwardTarget) {
  const std::vector<uint32_t> guest = {0xb4000069, 0x528000e0, 0x00000000, 0x52800120};
  LiteTranslateParams params;
  params.end_pc = ToGuestAddr(guest.data() + guest.size());
  params.allow_dispatch = false;
  params.enable_integer_ir = true;
  params.enable_forward_links = true;
  MachineCode failed;
  auto [ok, stop] = TryLiteTranslateRegion(ToGuestAddr(guest.data()), &failed, params);
  EXPECT_FALSE(ok);
  ASSERT_EQ(stop, ToGuestAddr(guest.data() + 2));
  params.end_pc = stop;
  MachineCode prefix;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(guest.data()), &prefix, params)));
  InitHostEntries();
  ScopedExecRegion exec(&prefix);
  ThreadState state{};
  state.cpu.insn_addr = ToGuestAddr(guest.data());
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(guest.data() + 3));
  EXPECT_EQ(state.cpu.x[0], 0u);
}

TEST(MemoryIRTest, KnownStoreValuesKeepLowBitsForAllAccessWidths) {
  for (unsigned size = 0; size < 4; ++size)
    for (uint64_t value : {UINT64_C(0),
                           UINT64_MAX,
                           UINT64_C(4095),
                           UINT64_C(4096),
                           UINT64_C(0xffff8000),
                           UINT64_C(0xffffffff80000000),
                           UINT64_C(0x123456789abcdef0)}) {
      std::vector<uint32_t> guest;
      for (unsigned lane = 0; lane < 4; ++lane) {
        guest.push_back((lane ? 0xf2800000 : 0xd2800000) | (lane << 21) |
                        (uint32_t((value >> (lane * 16)) & 65535) << 5));
      }
      guest.push_back(0x390003e0 | (size << 30));  // str{b,h,w,x} r0,[sp]
      for (unsigned switches = 0; switches < 8; ++switches)
        for (bool mapping : {false, true}) {
          uint64_t memory = UINT64_C(0xa5a5a5a5a5a5a5a5);
          uint64_t expected = memory;
          memcpy(&expected, &value, 1u << size);
          ThreadState state{};
          state.cpu.sp = ToGuestAddr(&memory);
          RunMemoryCfg(guest, &state, switches, mapping);
          EXPECT_EQ(memory, expected);
          EXPECT_EQ(state.cpu.x[0], value);
        }
    }
}

}  // namespace
}  // namespace berberis
