// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <linux/perf_event.h>
#include <pthread.h>
#include <signal.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <ucontext.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/arm64_integer_ir.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"
#include "host_fcsr_contract.h"

namespace berberis {
namespace {

void Compare(const CPUState& a, const CPUState& b) {
  for (unsigned i = 0; i < 31; ++i) EXPECT_EQ(a.x[i], b.x[i]) << i;
  for (unsigned i = 0; i < 32; ++i) EXPECT_TRUE(a.v[i] == b.v[i]) << i;
  EXPECT_EQ(a.sp, b.sp);
  EXPECT_EQ(a.flags, b.flags);
  EXPECT_EQ(a.cached_fpcr, b.cached_fpcr);
  EXPECT_EQ(a.emulated_fpsr, b.emulated_fpsr);
  EXPECT_EQ(a.insn_addr, b.insn_addr);
}

void RunIR(const std::vector<uint32_t>& words,
           ThreadState& state,
           LiteTranslateParams params,
           unsigned* bytes = nullptr) {
  InitHostEntries();
  const auto pc = ToGuestAddr(words.data());
  params.end_pc = pc + words.size() * 4;
  params.allow_dispatch = false;
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, params)));
  if (bytes) *bytes = code.install_size();
  if (params.enable_reg_mapping) {
    MachineCode reference;
    auto reference_params = params;
    reference_params.metrics = nullptr;
    reference_params.use_direct_integer_ir_analysis = false;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &reference, reference_params)));
    ASSERT_EQ(reference.install_size(), code.install_size());
    ASSERT_EQ(memcmp(reference.AddrAs<uint8_t>(0), code.AddrAs<uint8_t>(0), code.install_size()),
              0);
  }
  ScopedExecRegion exec(&code);
  state.cpu.insn_addr = pc;
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
}

TEST(FpIRTest, EffectsDistinguishRegisterBanksAndControlState) {
  auto to_int = arm64::DecodeFpIR(0x9e780020);  // fcvtzs x0,d1
  ASSERT_TRUE(to_int);
  EXPECT_TRUE(to_int->writes_gpr);
  EXPECT_FALSE(to_int->writes_vector);
  EXPECT_EQ(to_int->input_bits, 64);
  EXPECT_EQ(to_int->output_bits, 64);
  auto from_int = arm64::DecodeFpIR(0x9e620020);  // scvtf d0,x1
  ASSERT_TRUE(from_int);
  EXPECT_TRUE(from_int->reads_gpr);
  EXPECT_FALSE(from_int->writes_gpr);
  EXPECT_TRUE(from_int->writes_vector);
  auto compare = arm64::DecodeFpIR(0x1e622020);  // fcmp d1,d2
  ASSERT_TRUE(compare);
  EXPECT_TRUE(compare->writes_nzcv);
  EXPECT_FALSE(compare->writes_vector);
  auto neg = arm64::DecodeFpIR(0x6ea0f820);  // fneg v0.4s,v1.4s
  ASSERT_TRUE(neg);
  EXPECT_FALSE(neg->reads_fpcr);
  EXPECT_FALSE(neg->writes_fpsr);
  for (uint32_t word :
       {0x1ea22820u, 0x1e22f820u, 0x0e62d420u, 0x1e212028u, 0xd51b4400u, 0xd4000001u, 0x4e218420u})
    EXPECT_FALSE(arm64::DecodeFpIR(word)) << std::hex << word;
}

TEST(FpIRTest, FactsCrossFpAndOnlyWrittenBankIsInvalidated) {
  const std::vector<uint32_t> words = {0x528000e0,   // w0=7
                                       0x4f00e420,   // v0=1 (does not change w0)
                                       0x4f00e421,   // v1=1
                                       0x6ea0f862,   // fneg v2.4s,v3.4s
                                       0x11000801,   // w1=w0+2
                                       0x4e218403,   // v3=v0+v1
                                       0x9e780020,   // fcvtzs x0,d1 (invalidates x0, not v0)
                                       0x11000404,   // w4=w0+1
                                       0x4e218405,   // v5=v0+v1
                                       0x4e22cc20,   // fmla v0.4s,v1.4s,v2.4s (invalidates v0)
                                       0x4e218406,   // v6=v0+v1 must not use old v0 constant
                                       0x11000427};  // w7=w1+1
  ThreadState expected{};
  expected.cpu.insn_addr = ToGuestAddr(words.data());
  for (size_t i = 0; i < words.size(); ++i) InterpretInsn(&expected);
  for (bool mapping : {false, true})
    for (bool defer : {false, true}) {
      ThreadState state{};
      LiteTranslateParams p;
      p.enable_integer_ir = true;
      p.enable_reg_mapping = mapping;
      p.enable_deferred_writeback = defer;
      TranslationMetrics metrics;
      p.metrics = &metrics;
      RunIR(words, state, p);
      Compare(state.cpu, expected.cpu);
      EXPECT_EQ(metrics.fp_ir_instructions, 3u);
      EXPECT_GE(metrics.ir_folds, 3u);
    }
}

#include "fp_ir_sticky_oracle.inc"

TEST(FpIRTest, ExistingFpLoweringAndStickyExceptionsSurviveOverwrittenResults) {
  // Every FP result is overwritten, but the independently computed ARM FPSR
  // must survive. The older interpreter is not a complete FP flags oracle.
  for (const auto& test : kFpStickyOracle) {
    SCOPED_TRACE(testing::Message()
                 << std::hex << test.code << " fpcr=" << test.fpcr << " bits=" << test.bits);
    const std::vector<uint32_t> words = {0x528000e9, test.code, 0x4f00e400, 0x1100052a};
    ThreadState initial{};
    initial.cpu.cached_fpcr = test.fpcr;
    initial.cpu.emulated_fpsr = 0x8000002;
    initial.cpu.flags = 11;
    const __uint128_t lanes =
        __uint128_t{0x0000000100000001ULL} | (__uint128_t{0x0000000100000001ULL} << 64);
    initial.cpu.v[0] = lanes * 0x3f800000u;
    initial.cpu.v[1] = lanes * test.bits;
    initial.cpu.v[2] = lanes * 0x3f000001u;
    ThreadState expected{};
    expected.cpu = initial.cpu;
    expected.cpu.insn_addr = ToGuestAddr(words.data());
    for (size_t i = 0; i < words.size(); ++i) InterpretInsn(&expected);
    expected.cpu.emulated_fpsr = test.fpsr;
    for (bool mapping : {false, true})
      for (bool ir : {false, true}) {
        SCOPED_TRACE(testing::Message() << "mapping=" << mapping << " ir=" << ir);
        ThreadState state{};
        state.cpu = initial.cpu;
        LiteTranslateParams p;
        p.enable_integer_ir = ir;
        p.enable_reg_mapping = mapping;
        TranslationMetrics metrics;
        p.metrics = &metrics;
        RunIR(words, state, p);
        Compare(state.cpu, expected.cpu);
        EXPECT_EQ(metrics.fp_ir_instructions, ir ? 1u : 0u);
      }
  }
}

#include "fp_span_oracle.inc"

TEST(FpSpanTest, IndependentArmPrefixesAndHostEnvironment) {
  InitHostEntries();
  for (unsigned seq = 0; seq < 6; ++seq)
    for (unsigned prefix = 1; prefix <= 6; ++prefix)
      for (bool guards : {false, true}) {
        SCOPED_TRACE(testing::Message()
                     << "seq=" << seq << " prefix=" << prefix << " guards=" << guards);
        std::vector<uint32_t> words(kFpSpanWords[seq], kFpSpanWords[seq] + prefix);
        const auto pc = ToGuestAddr(words.data());
        LiteTranslateParams p;
        p.end_pc = pc + words.size() * 4;
        p.allow_dispatch = false;
        p.enable_integer_ir = true;
        p.enable_fp_guard_reuse = guards;
        TranslationMetrics metrics;
        p.metrics = &metrics;
        MachineCode code, reference;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, p)));
        p.use_direct_integer_ir_analysis = false;
        p.metrics = nullptr;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &reference, p)));
        ASSERT_EQ(reference.install_size(), code.install_size());
        ASSERT_EQ(
            memcmp(reference.AddrAs<uint8_t>(0), code.AddrAs<uint8_t>(0), code.install_size()), 0);
        // S comparisons/minmax retain their cheaper existing path. Only the
        // sign/FMA suffix in that sequence qualifies for a shared environment.
        const unsigned count =
            seq == 2 ? (prefix < 5 ? 0 : prefix - 3) : (prefix == 1 ? 0 : prefix);
        EXPECT_EQ(metrics.fp_span_instructions, count);
        EXPECT_EQ(metrics.fp_environment_entries, count ? 1u : 0u);
        ScopedExecRegion exec(&code);
        for (unsigned c = 0; c < 8; ++c)
          for (unsigned v = 0; v < 16; ++v) {
            SCOPED_TRACE(testing::Message() << " control=" << c << " input=" << v);
            ThreadState state{};
            memcpy(&state.cpu.v[0], kFpSpanInitial[seq][v], 64);
            state.cpu.cached_fpcr = kFpSpanControls[c];
            state.cpu.emulated_fpsr = 0x8000002;
            state.cpu.flags = 11;
            state.cpu.insn_addr = pc;
            SetResidence(state, kOutsideGeneratedCode);
            uint64_t saved, after;
            const uint64_t sentinel = (uint64_t{c & 3} << 8) | 0x140000;
            asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                         : "=&r"(saved)
                         : "r"(sentinel)
                         : "memory");
            berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
            asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                         : "=&r"(after)
                         : "r"(saved)
                         : "memory");
            EXPECT_TRUE(HostFcsrPreserved(after, sentinel));
            const auto& expected = kFpSpanExpected[seq][prefix - 1][c][v];
            for (unsigned reg = 0; reg < 4; ++reg) {
              EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[reg]), expected[reg * 2]) << reg;
              EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[reg] >> 64), expected[reg * 2 + 1])
                  << reg;
            }
            EXPECT_EQ(state.cpu.emulated_fpsr, expected[8]);
            EXPECT_EQ(state.cpu.cached_fpcr, kFpSpanControls[c]);
            EXPECT_EQ(state.cpu.flags, 11u);
            EXPECT_EQ(state.cpu.insn_addr, p.end_pc);
            for (unsigned reg = 4; reg < 32; ++reg) EXPECT_TRUE(state.cpu.v[reg] == 0) << reg;
            for (auto x : state.cpu.x) EXPECT_EQ(x, 0u);
          }
      }
}

TEST(FpSpanTest, ControlBoundariesAndForwardEntriesCommitState) {
  const std::vector<std::vector<uint32_t>> programs = {
      // A later FP slow entry must synchronize earlier dirty GPR/SIMD values.
      {0x91000400, 0x91000800, 0x4e228463, 0x4e228463, 0x4e22cc20, 0x4e22cc23},
      // MRS FPSR / MSR FPCR close the environment, then resume new arithmetic.
      {0x4e22cc20, 0x4e22cc20, 0xd53b4425, 0xd51b4406, 0x4e22cc20, 0x4e22cc20},
      // Conditional forward edge enters between FP instructions.
      {0x4e22cc20, 0xb4000049, 0x4e22cc20, 0x4e22cc20, 0x4e22cc20},
      // Width changes must invalidate input guard facts.
      {0x4e22cc20, 0x4e22cc20, 0x4e62cc20, 0x4e62cc20, 0x4e22cc20, 0x4e22cc20},
      // Pending signal exits the backedge after committing FP state.
      {0x4e22cc20, 0x4e22cc20, 0xf1000529, 0x54ffffa1}};
  for (const auto& words : programs)
    for (unsigned input : {0u, 8u, 11u})
      for (uint64_t branch : {0u, 1u, 3u}) {
        if (&words == &programs.back() && branch == 0) continue;
        ThreadState expected{}, actual{};
        memcpy(&expected.cpu.v[0], kFpSpanInitial[0][input], 64);
        expected.cpu.cached_fpcr = 0x1400000;
        expected.cpu.emulated_fpsr = 0x8000002;
        expected.cpu.x[6] = 0x2c00000;
        expected.cpu.x[9] = branch;
        actual.cpu = expected.cpu;
        expected.pending_signals_status.store(kPendingSignalsPresent);
        actual.pending_signals_status.store(kPendingSignalsPresent);
        LiteTranslateParams p;
        p.enable_integer_ir = true;
        p.enable_forward_links = true;
        p.enable_fp_spans = false;
        RunIR(words, expected, p);
        p.enable_fp_spans = true;
        RunIR(words, actual, p);
        Compare(actual.cpu, expected.cpu);
      }
}

TEST(DeferredWritebackTest, LiveGprAndVectorChainsCoalesceStores) {
  std::vector<uint32_t> words;
  for (unsigned i = 0; i < 16; ++i) {
    words.push_back(0x91000400);  // add x0,x0,1
    words.push_back(0x4e218400);  // add v0.16b,v0.16b,v1.16b
  }
  ThreadState initial{};
  initial.cpu.x[0] = UINT64_MAX - 3;
  initial.cpu.v[0] = ~__uint128_t{0};
  initial.cpu.v[1] = 0x0101010101010101ULL;
  ThreadState expected{};
  expected.cpu = initial.cpu;
  expected.cpu.insn_addr = ToGuestAddr(words.data());
  for (size_t i = 0; i < words.size(); ++i) InterpretInsn(&expected);
  unsigned baseline = 0, optimized = 0;
  for (bool defer : {false, true}) {
    ThreadState state{};
    state.cpu = initial.cpu;
    TranslationMetrics metrics;
    LiteTranslateParams p;
    p.enable_integer_ir = true;
    p.enable_deferred_writeback = defer;
    p.metrics = &metrics;
    RunIR(words, state, p, defer ? &optimized : &baseline);
    Compare(state.cpu, expected.cpu);
    if (defer) {
      EXPECT_EQ(metrics.extended_value_spans, 1u);
      EXPECT_EQ(metrics.deferred_writes, 2u);  // Only the final versions reach the fixed cache.
      EXPECT_EQ(metrics.writeback_stores, 2u);
    }
  }
  EXPECT_LT(optimized, baseline);
}

TEST(DeferredWritebackTest, EveryPrefixAndSpZeroAndWidthRulesRemainExact) {
  const std::vector<uint32_t> all = {0x910007ff,
                                     0x91000bff,
                                     0x91000400,
                                     0x11000400,
                                     0x910003e1,
                                     0x910003e2,
                                     0x91000400,
                                     0x91000bff,
                                     0x4e218400,
                                     0x4e218400,
                                     0x0e211c00,
                                     0x4e218400,
                                     0x4ea01c03,
                                     0x4ea01c04,
                                     0x8b1f001f};
  for (size_t length = 1; length <= all.size(); ++length) {
    std::vector<uint32_t> words(all.begin(), all.begin() + length);
    ThreadState initial{};
    initial.cpu.x[0] = UINT64_MAX;
    initial.cpu.sp = 0x123456780;
    initial.cpu.v[0] = ~__uint128_t{0};
    initial.cpu.v[1] = (__uint128_t{0x1122334455667788} << 64) | 0x0101010101010101;
    ThreadState expected{};
    expected.cpu = initial.cpu;
    expected.cpu.insn_addr = ToGuestAddr(words.data());
    for (size_t i = 0; i < length; ++i) InterpretInsn(&expected);
    for (bool mapping : {false, true})
      for (bool lbt : {false, true}) {
        ThreadState state{};
        state.cpu = initial.cpu;
        LiteTranslateParams p;
        p.enable_integer_ir = true;
        p.enable_reg_mapping = mapping;
        p.enable_lbt = lbt;
        RunIR(words, state, p);
        Compare(state.cpu, expected.cpu);
      }
  }
}

TEST(DeferredWritebackTest, ForwardJoinAndBackedgeSignalExitSynchronize) {
  const std::vector<uint32_t> forward = {
      0x91000400, 0x91000400, 0xb4000069, 0x91000800, 0x91000800, 0x91001000, 0x91000400};
  const std::vector<uint32_t> loop = {
      0x91000400, 0x91000400, 0x4e218400, 0x4e218400, 0xf1000529, 0x54ffff61};
  for (const auto* words : {&forward, &loop})
    for (bool pending : {false, true})
      for (uint64_t count : {0u, 1u, 3u}) {
        if (words == &loop && count == 0) continue;
        ThreadState baseline{}, state{};
        baseline.cpu.x[9] = state.cpu.x[9] = count;
        baseline.cpu.v[1] = state.cpu.v[1] = 0x0101010101010101;
        if (pending) {
          baseline.pending_signals_status.store(kPendingSignalsPresent);
          state.pending_signals_status.store(kPendingSignalsPresent);
        }
        LiteTranslateParams p;
        p.enable_integer_ir = true;
        p.enable_forward_links = true;
        p.enable_deferred_writeback = false;
        RunIR(*words, baseline, p);
        p.enable_deferred_writeback = true;
        RunIR(*words, state, p);
        Compare(state.cpu, baseline.cpu);
      }
}

TEST(DeferredWritebackTest, SystemAndFpBoundariesAndIndirectExitSeeCommittedState) {
  for (uint32_t boundary : {0xd51b4420u, 0x6ea0f820u, 0xd61f0140u}) {
    // MSR FPSR,x0; FNEG v0.4s,v1.4s; BR x10. Each follows dirty X/V writes.
    const std::vector<uint32_t> words = {
        0x91000400, 0x91000800, 0x4e218400, 0x4e218400, boundary, 0x91000400, 0x4e218400};
    ThreadState baseline{}, state{};
    baseline.cpu.x[0] = state.cpu.x[0] = 17;
    baseline.cpu.x[10] = state.cpu.x[10] = 0x12345678;
    baseline.cpu.v[1] = state.cpu.v[1] = 7;
    LiteTranslateParams p;
    p.enable_integer_ir = true;
    p.enable_deferred_writeback = false;
    RunIR(words, baseline, p);
    p.enable_deferred_writeback = true;
    RunIR(words, state, p);
    Compare(state.cpu, baseline.cpu);
  }
}

ThreadState* interrupted_state;
volatile sig_atomic_t interrupt_seen;
void QueueInterrupt(int) {
  interrupt_seen = 1;
  interrupted_state->pending_signals_status.store(kPendingSignalsPresent);
}

TEST(DeferredWritebackTest, RealAsynchronousSignalExitsAtSynchronizedBackedge) {
  InitHostEntries();
  const std::vector<uint32_t> words = {0x91000400, 0x91000400, 0xf1000529, 0x54ffffa1};
  LiteTranslateParams p;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  MachineCode code;
  TranslationMetrics metrics;
  p.metrics = &metrics;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
  EXPECT_GT(metrics.deferred_writes, 0u);
  ScopedExecRegion exec(&code);
  ThreadState state{};
  constexpr uint64_t count = 100000000;
  state.cpu.x[9] = count;
  state.cpu.insn_addr = ToGuestAddr(words.data());
  SetResidence(state, kOutsideGeneratedCode);
  interrupted_state = &state;
  interrupt_seen = 0;
  struct sigaction action{}, previous{};
  action.sa_handler = QueueInterrupt;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  const pthread_t target = pthread_self();
  std::thread sender([target] {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_EQ(pthread_kill(target, SIGUSR1), 0);
  });
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
  sender.join();
  ASSERT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
  EXPECT_EQ(interrupt_seen, 1);
  EXPECT_GT(state.cpu.x[9], 0u);
  EXPECT_EQ(state.cpu.x[0], 2 * (count - state.cpu.x[9]));
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data()));
  EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
}

std::array<std::pair<uintptr_t, uintptr_t>, 4> recovery_points;
ThreadState* fault_state;
volatile sig_atomic_t fault_seen;
uint64_t state_x0_at_fault;
void Recover(int sig, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  for (auto [fault, recovery] : recovery_points) {
    if (uc->uc_mcontext.sc_pc == fault) {
      state_x0_at_fault = fault_state->cpu.x[0];
      fault_seen = 1;
      uc->uc_mcontext.sc_pc = recovery;
      return;
    }
  }
  _exit(128 + sig);
}

TEST(DeferredWritebackTest, FaultSnapshotRestoresDirtyStateAndPreloadDestination) {
  InitHostEntries();
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  for (bool store : {false, true})
    for (unsigned fault_index : {4u, 7u})
      for (unsigned mode = 0; mode < 3; ++mode) {
        uint64_t memory = 91;
        const std::vector<uint32_t> words = {0x91000400,
                                             0x91000800,
                                             0x4e218400,
                                             0x4e218400,
                                             store ? 0xf9000140u : 0xf9400140u,  // str/ldr x0,[x10]
                                             0x91000400,
                                             0x4e218400,
                                             0xf9400162,  // ldr x2,[x11]
                                             0x91000400,
                                             0x4e218400};
        ThreadState state{}, expected{};
        state.cpu.x[0] = 11;
        state.cpu.x[2] = 77;
        state.cpu.x[10] = ToGuestAddr(fault_index == 4 ? bad : &memory);
        state.cpu.x[11] = ToGuestAddr(bad);
        state.cpu.v[0] = 3;
        state.cpu.v[1] = 7;
        expected.cpu = state.cpu;
        expected.cpu.insn_addr = ToGuestAddr(words.data());
        for (unsigned i = 0; i < fault_index; ++i) InterpretInsn(&expected);
        memory = 91;
        LiteTranslateParams p;
        p.end_pc = ToGuestAddr(words.data() + words.size());
        p.allow_dispatch = false;
        p.enable_integer_ir = true;
        p.enable_deferred_writeback = mode != 0;
        p.enable_recovery_snapshots = mode == 2;
        TranslationMetrics metrics;
        p.metrics = &metrics;
        MachineCode code;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
        ScopedExecRegion exec(&code);
        ASSERT_EQ(exec.recovery_map().size(), 2u);
        recovery_points.fill({0, 0});
        unsigned index = 0;
        for (auto pair : exec.recovery_map()) recovery_points[index++] = pair;
        fault_state = &state;
        fault_seen = 0;
        state.cpu.insn_addr = ToGuestAddr(words.data());
        SetResidence(state, kOutsideGeneratedCode);
        struct sigaction action{}, previous{};
        action.sa_sigaction = Recover;
        action.sa_flags = SA_SIGINFO;
        sigemptyset(&action.sa_mask);
        ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
        EXPECT_EQ(fault_seen, 1);
        Compare(state.cpu, expected.cpu);
        if (mode == 2) {
          EXPECT_EQ(metrics.recovery_snapshots, 2u);
          EXPECT_NE(state_x0_at_fault, state.cpu.x[0]);
        } else {
          EXPECT_EQ(state_x0_at_fault, state.cpu.x[0]);
        }
      }
  EXPECT_EQ(munmap(bad, 4096), 0);
}

TEST(FpSpanTest, RealFaultCommitsFpStateAndRestoresHostEnvironment) {
  InitHostEntries();
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  const std::vector<uint32_t> words = {0x4e22cc20, 0x4e22cc23, 0xf9400145, 0x4ea2cc20, 0x4e22cc23};
  LiteTranslateParams p;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
  ScopedExecRegion exec(&code);
  ASSERT_EQ(exec.recovery_map().size(), 1u);
  recovery_points.fill({0, 0});
  recovery_points[0] = *exec.recovery_map().begin();
  for (unsigned input : {0u, 8u, 11u}) {
    ThreadState state{};
    memcpy(&state.cpu.v[0], kFpSpanInitial[0][input], 64);
    state.cpu.cached_fpcr = kFpSpanControls[5];
    state.cpu.emulated_fpsr = 0x8000002;
    state.cpu.x[10] = ToGuestAddr(bad);
    state.cpu.x[5] = 71;
    state.cpu.insn_addr = ToGuestAddr(words.data());
    SetResidence(state, kOutsideGeneratedCode);
    fault_state = &state;
    fault_seen = 0;
    struct sigaction action{}, previous{};
    action.sa_sigaction = Recover;
    action.sa_flags = SA_SIGINFO;
    sigemptyset(&action.sa_mask);
    ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
    uint64_t saved, after;
    const uint64_t sentinel = 0x140300;
    asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                 : "=&r"(saved)
                 : "r"(sentinel)
                 : "memory");
    berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
    asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                 : "=&r"(after)
                 : "r"(saved)
                 : "memory");
    ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
    EXPECT_EQ(fault_seen, 1);
    EXPECT_EQ(after, sentinel);
    EXPECT_EQ(state.cpu.x[5], 71u);
    EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 2));
    const auto& expected = kFpSpanExpected[0][1][5][input];
    for (unsigned reg = 0; reg < 4; ++reg) {
      EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[reg]), expected[2 * reg]);
      EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[reg] >> 64), expected[2 * reg + 1]);
    }
    EXPECT_EQ(state.cpu.emulated_fpsr, expected[8]);
  }
  EXPECT_EQ(munmap(bad, 4096), 0);
}

TEST(FpSpanTest, HotpathVectorMemoryFaultRestoresState) {
  InitHostEntries();
  void* bad = mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  ASSERT_EQ(mprotect(static_cast<char*>(bad) + 4096, 4096, PROT_NONE), 0);
  for (uint32_t memory : {0x3dc00148u,
                          0x3cc00148u,
                          0xad402548u,
                          0x3dc00140u,
                          0x3cc00143u,
                          0xad400d40u,
                          0x3d800140u,
                          0x3c800143u,
                          0xad000d40u}) {
    const std::vector<uint32_t> words = {0x4e22cc20, 0x4e22cc23, memory, 0x4ea2cc20, 0x4e22cc23};
    LiteTranslateParams p;
    p.end_pc = ToGuestAddr(words.data() + words.size());
    p.allow_dispatch = false;
    p.enable_integer_ir = true;
    MachineCode code;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
    ScopedExecRegion exec(&code);
    ASSERT_LE(exec.recovery_map().size(), recovery_points.size());
    recovery_points.fill({0, 0});
    unsigned index = 0;
    for (auto pair : exec.recovery_map()) recovery_points[index++] = pair;
    for (unsigned offset : {0u, 1u, 7u, 8u, 15u, 16u, 17u, 24u, 31u}) {
      const bool pair = (memory & 0xff800000u) == 0xad000000u;
      if (!pair && offset >= 16) continue;
      for (unsigned input : {0u, 8u, 11u}) {
        ThreadState state{};
        memcpy(&state.cpu.v[0], kFpSpanInitial[0][input], 64);
        state.cpu.cached_fpcr = kFpSpanControls[5];
        state.cpu.emulated_fpsr = 0x8000002;
        state.cpu.x[10] = ToGuestAddr(static_cast<char*>(bad) + 4096 - offset);
        state.cpu.x[5] = 71;
        state.cpu.insn_addr = ToGuestAddr(words.data());
        SetResidence(state, kOutsideGeneratedCode);
        fault_state = &state;
        fault_seen = 0;
        struct sigaction action{}, previous{};
        action.sa_sigaction = Recover;
        action.sa_flags = SA_SIGINFO;
        sigemptyset(&action.sa_mask);
        ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
        uint64_t saved, after;
        const uint64_t sentinel = 0x140300;
        asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                     : "=&r"(saved)
                     : "r"(sentinel)
                     : "memory");
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                     : "=&r"(after)
                     : "r"(saved)
                     : "memory");
        ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
        EXPECT_EQ(fault_seen, 1);
        EXPECT_EQ(after, sentinel);
        EXPECT_EQ(state.cpu.x[5], 71u);
        EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 2));
        const auto& expected = kFpSpanExpected[0][1][5][input];
        for (unsigned reg = 0; reg < 4; ++reg) {
          EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[reg]), expected[2 * reg]);
          EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[reg] >> 64), expected[2 * reg + 1]);
        }
        EXPECT_EQ(state.cpu.emulated_fpsr, expected[8]);
      }
    }
  }
  EXPECT_EQ(munmap(bad, 8192), 0);
}

TEST(FpSpanTest, AsynchronousSignalSynchronizesAtBackedge) {
  InitHostEntries();
  const std::vector<uint32_t> words = {0x4e22cc20, 0x4e22cc20, 0xf1000529, 0x54ffffa1};
  LiteTranslateParams p;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
  ScopedExecRegion exec(&code);
  ThreadState state{};
  constexpr uint64_t count = 100000000;
  state.cpu.x[9] = count;
  const __uint128_t lanes =
      __uint128_t{0x0000000100000001ULL} | (__uint128_t{0x0000000100000001ULL} << 64);
  state.cpu.v[1] = state.cpu.v[2] = lanes * 0x3f800000u;
  state.cpu.insn_addr = ToGuestAddr(words.data());
  SetResidence(state, kOutsideGeneratedCode);
  interrupted_state = &state;
  interrupt_seen = 0;
  struct sigaction action{}, previous{};
  action.sa_handler = QueueInterrupt;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  const pthread_t target = pthread_self();
  std::thread sender([target] {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    EXPECT_EQ(pthread_kill(target, SIGUSR1), 0);
  });
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
  sender.join();
  ASSERT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
  EXPECT_EQ(interrupt_seen, 1);
  const uint64_t iterations = count - state.cpu.x[9];
  ASSERT_GT(iterations, 0u);
  ASSERT_LT(iterations, 1u << 23);
  const float result = 2 * iterations;
  uint32_t bits;
  memcpy(&bits, &result, sizeof(bits));
  EXPECT_TRUE(state.cpu.v[0] == lanes * bits);
  EXPECT_EQ(state.cpu.emulated_fpsr, 0u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data()));
  EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
}

TEST(FpSpanTest, HotpathVectorMemoryBridgesMatchArmPrefixes) {
  for (uint32_t memory :
       {0x3dc00148u, 0x3cc00148u, 0xad402548u, 0x3d800160u, 0x3c800160u, 0xad000d60u}) {
    const std::vector<uint32_t> words = {kFpSpanWords[0][0], memory, kFpSpanWords[0][1]};
    const auto pc = ToGuestAddr(words.data());
    LiteTranslateParams p;
    p.end_pc = pc + words.size() * 4;
    p.allow_dispatch = false;
    p.enable_integer_ir = true;
    TranslationMetrics metrics;
    p.metrics = &metrics;
    InitHostEntries();
    MachineCode code;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, p)));
    EXPECT_EQ(metrics.fp_environment_entries, 1u);
    EXPECT_EQ(metrics.fp_span_instructions, 2u);
    EXPECT_GE(metrics.fp_bridge_instructions, 1u);
    ScopedExecRegion exec(&code);
    for (unsigned c = 0; c < 8; ++c)
      for (unsigned v = 0; v < 16; ++v) {
        alignas(16) uint64_t data[4] = {1, 2, 3, 4}, output[4]{};
        ThreadState state{};
        memcpy(&state.cpu.v[0], kFpSpanInitial[0][v], 64);
        state.cpu.cached_fpcr = kFpSpanControls[c];
        state.cpu.emulated_fpsr = 0x8000002;
        state.cpu.x[10] = ToGuestAddr(data);
        state.cpu.x[11] = ToGuestAddr(output);
        state.cpu.insn_addr = pc;
        SetResidence(state, kOutsideGeneratedCode);
        uint64_t saved, after;
        const uint64_t sentinel = (uint64_t{c & 3} << 8) | 0x140000;
        asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                     : "=&r"(saved)
                     : "r"(sentinel)
                     : "memory");
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
        asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                     : "=&r"(after)
                     : "r"(saved)
                     : "memory");
        EXPECT_TRUE(HostFcsrPreserved(after, sentinel));
        const auto& expected = kFpSpanExpected[0][1][c][v];
        for (unsigned reg = 0; reg < 4; ++reg) {
          EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[reg]), expected[reg * 2]);
          EXPECT_EQ(static_cast<uint64_t>(state.cpu.v[reg] >> 64), expected[reg * 2 + 1]);
        }
        EXPECT_EQ(state.cpu.emulated_fpsr, expected[8]);
        if (!(memory & (1u << 22))) {
          EXPECT_EQ(output[0], kFpSpanExpected[0][0][c][v][0]);
          EXPECT_EQ(output[1], kFpSpanExpected[0][0][c][v][1]);
        }
      }
  }
}

TEST(FpSpanTest, CachedVectorLoadsAndRepeatedInputsMatchUncachedExecution) {
  // Reload a previously classified source, overwrite an accumulator, and
  // alternate fast/slow values before another repeated-operand chain.
  const std::vector<uint32_t> words = {0x4e22cc20,
                                       0x4e22cc23,
                                       0x4e22cc20,
                                       0x3dc00141,
                                       0x4e22cc20,
                                       0x4e22cc23,
                                       0xad400d40,
                                       0x4e22cc20,
                                       0x4e22cc23,
                                       0x4ea2cc20,
                                       0xad000d60};
  for (bool wide : {false, true})
    for (unsigned misalign = 0; misalign < 16; ++misalign)
      for (unsigned c = 0; c < 8; ++c)
        for (unsigned v = 0; v < 16; ++v) {
          auto sequence = words;
          if (wide)
            for (auto& w : sequence)
              if ((w & 0x0e000000u) == 0x0e000000u) w |= 1u << 22;
          alignas(16) uint8_t storage[48];
          auto* data = storage + misalign;
          memcpy(data, kFpSpanInitial[wide ? 3 : 0][(v + 7) % 16], 32);
          alignas(16) uint64_t outputs[2][4]{};
          ThreadState states[2];
          for (unsigned mode = 0; mode < 2; ++mode) {
            auto& state = states[mode];
            state.cpu = {};
            memcpy(&state.cpu.v[0], kFpSpanInitial[wide ? 3 : 0][v], 64);
            state.cpu.cached_fpcr = kFpSpanControls[c];
            state.cpu.emulated_fpsr = 0x8000002;
            state.cpu.x[10] = ToGuestAddr(data);
            state.cpu.x[11] = ToGuestAddr(outputs[mode]);
            LiteTranslateParams p;
            p.enable_integer_ir = true;
            p.enable_reg_mapping = mode;
            p.enable_deferred_writeback = mode;
            RunIR(sequence, state, p);
            state.cpu.x[11] = 0;
          }
          Compare(states[0].cpu, states[1].cpu);
          EXPECT_EQ(memcmp(outputs[0], outputs[1], sizeof(outputs[0])), 0);
        }
}

TEST(HotpathCostTest, FixedInputsAndRetiredInstructions) {
  if (!getenv("BERBERIS_HOTPATH_BENCH")) GTEST_SKIP() << "Opt-in CPU microbenchmark";
  InitHostEntries();
  const std::vector<std::vector<uint32_t>> fixtures = {
      // Actual libMmoron e8ecc, excluding its outgoing BL.
      {0x3dc017e1,
       0x3d8003e0,
       0xd10143a0,
       0xd10143a1,
       0x6e21dc02,
       0x3cdb03a1,
       0x3dc01be0,
       0x4e20cc22,
       0xad418fe0,
       0x3dc002c1,
       0x4e23cc22,
       0x3dc002a1,
       0x4e20cc22,
       0xad408fe0,
       0x3dc00281,
       0x4e23cc22,
       0x3dc00261,
       0x4e20cc22,
       0x3c9903a2},
      // Actual graphics search loop, replacing its final RET with region exit.
      {0xf9402008,
       0xb4000168,
       0x6b09015f,
       0x5400012d,
       0xf9401808,
       0x8b0b0908,
       0xb840450b,
       0x6b01017f,
       0x540000e0,
       0x11000529,
       0x6b09015f,
       0x54ffff61,
       0x12800008,
       0x2a0803e0},
      // The observed FCVTZU W8,S0 instruction, repeated to amortize entry cost.
      std::vector<uint32_t>(32, 0x1e390008),
      {0xd503201f},
      // Stable multiplicands with a changing accumulator; checks must be
      // reused without assuming that a slow return validated the operands.
      std::vector<uint32_t>(32, 0x4e22cc20)};
  perf_event_attr attr{};
  attr.size = sizeof(attr);
  attr.type = PERF_TYPE_HARDWARE;
  attr.config = PERF_COUNT_HW_INSTRUCTIONS;
  attr.disabled = 1;
  attr.exclude_kernel = attr.exclude_hv = 1;
  attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
  const int fd = syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0);
  ASSERT_GE(fd, 0);
  for (unsigned fixture = 0; fixture < fixtures.size(); ++fixture) {
    const auto& words = fixtures[fixture];
    const auto pc = ToGuestAddr(words.data());
    LiteTranslateParams p;
    p.end_pc = pc + words.size() * 4;
    p.allow_dispatch = false;
    p.enable_integer_ir = true;
    TranslationMetrics metrics;
    p.metrics = &metrics;
    MachineCode code;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, p)));
    ScopedExecRegion exec(&code);
    alignas(16) uint64_t memory[64];
    std::fill(std::begin(memory), std::end(memory), 0x3f0000003f000000ULL);
    uint32_t search[256];
    std::fill(std::begin(search), std::end(search), 123);
    uint64_t object[16]{};
    object[6] = ToGuestAddr(search);
    object[8] = 1;
    ThreadState initial{};
    for (unsigned r = 0; r < 32; ++r)
      initial.cpu.v[r] = (__uint128_t{0x3f0000003f000000ULL} << 64) | 0x3f0000003f000000ULL;
    initial.cpu.sp = ToGuestAddr(memory);
    initial.cpu.x[29] = ToGuestAddr(memory + 32);
    for (unsigned r = 19; r <= 22; ++r) initial.cpu.x[r] = ToGuestAddr(memory + 20);
    initial.cpu.x[0] = ToGuestAddr(object);
    initial.cpu.x[1] = 789;
    initial.cpu.x[10] = 256;
    if (fixture == 2) initial.cpu.v[0] = 0x4b800001;  // positive integer >= 2^23.
    ThreadState expected{};
    expected.cpu = initial.cpu;
    expected.cpu.insn_addr = pc;
    for (unsigned n = 0; expected.cpu.insn_addr < p.end_pc; ++n) {
      ASSERT_LT(n, 4096u);
      InterpretInsn(&expected);
    }
    ThreadState state{};
    state.cpu = initial.cpu;
    state.cpu.insn_addr = pc;
    SetResidence(state, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
    Compare(state.cpu, expected.cpu);
    for (unsigned round = 0; round < 7; ++round) {
      timespec before{}, after{};
      ioctl(fd, PERF_EVENT_IOC_RESET, 0);
      ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
      constexpr unsigned calls = 20000;
      for (unsigned n = 0; n < calls; ++n) {
        // Only loop inputs change across calls; avoid whole-CPUState copies.
        state.cpu.x[0] = initial.cpu.x[0];
        state.cpu.x[1] = initial.cpu.x[1];
        state.cpu.x[9] = state.cpu.x[11] = 0;
        state.cpu.insn_addr = pc;
        SetResidence(state, kOutsideGeneratedCode);
        berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      }
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after);
      ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
      uint64_t counts[3]{};
      ASSERT_EQ(read(fd, counts, sizeof(counts)), static_cast<ssize_t>(sizeof(counts)));
      ASSERT_EQ(counts[1], counts[2]);
      auto ns = (after.tv_sec - before.tv_sec) * 1000000000LL + after.tv_nsec - before.tv_nsec;
      printf(
          "HOTPATH_COST "
          "{\"fixture\":%u,\"round\":%u,\"calls\":%u,\"instructions\":%llu,\"cpu_ns\":%lld,"
          "\"bytes\":%u,\"fp_entries\":%u}\n",
          fixture,
          round,
          calls,
          (unsigned long long)counts[0],
          (long long)ns,
          unsigned(code.install_size()),
          unsigned(metrics.fp_environment_entries));
    }
  }
  close(fd);
}

}  // namespace
}  // namespace berberis
