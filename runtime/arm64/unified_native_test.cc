// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/lite_translator/unified_native.h"

#include <asm/hwcap.h>
#include <linux/perf_event.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/auxv.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <optional>
#include <span>
#include <thread>
#include <tuple>
#include <vector>

#include "berberis/assembler/loongarch64.h"
#include "berberis/guest_os_primitives/guest_thread.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/interpreter/arm64/interpreter.h"
#include "berberis/lite_translator/lite_codegen_options.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/shared_fp_helper.h"
#include "berberis/lite_translator/translation_diagnostics.h"
#include "berberis/optimizing_translator/fp_helper_key.h"
#include "berberis/optimizing_translator/native_allocation.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/recovery_code.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"
#include "gtest/gtest.h"
#include "host_fcsr_contract.h"

namespace berberis {
namespace {
uint64_t Rand(uint64_t& x) {
  x ^= x << 13;
  x ^= x >> 7;
  return x ^= x << 17;
}
uint32_t Cbnz(unsigned r, int delta) {
  return 0xb5000000u | ((uint32_t(delta) & 0x7ffff) << 5) | r;
}
void Compare(const CPUState& a, const CPUState& b) {
  for (unsigned i = 0; i < 31; ++i) EXPECT_EQ(a.x[i], b.x[i]) << i;
  EXPECT_EQ(a.sp, b.sp);
  EXPECT_EQ(a.flags, b.flags);
  EXPECT_EQ(a.cached_fpcr, b.cached_fpcr);
  EXPECT_EQ(a.emulated_fpsr, b.emulated_fpsr);
  EXPECT_EQ(a.insn_addr, b.insn_addr);
  EXPECT_EQ(a.reservation_address, b.reservation_address);
  EXPECT_TRUE(a.reservation_value == b.reservation_value);
  for (unsigned i = 0; i < 32; ++i) EXPECT_TRUE(a.v[i] == b.v[i]) << i;
}
// berberis.data_recovery under test: BERBERIS_TEST_DATA_RECOVERY, unless a
// test sets it.
std::optional<bool> g_data_recovery;
bool TestDataRecovery() {
  return g_data_recovery.value_or(getenv("BERBERIS_TEST_DATA_RECOVERY") != nullptr);
}
// berberis.home_values under test: BERBERIS_TEST_HOME_VALUES, unless a test
// sets it.
std::optional<bool> g_home_values;
bool TestHomeValues() {
  return g_home_values.value_or(getenv("BERBERIS_TEST_HOME_VALUES") != nullptr);
}
// berberis.lazy_flags under test: BERBERIS_TEST_LAZY_FLAGS, unless a test
// sets it.
std::optional<bool> g_lazy_flags;
// berberis.lazy_fp_upper under test, set by a test: with native FP and direct
// FP memory accesses, which it needs.
std::optional<bool> g_lazy_fp_upper;
// berberis.pc_relative_addresses under test: BERBERIS_TEST_PC_RELATIVE_ADDRESSES,
// unless a test sets it.
std::optional<bool> g_pc_relative_addresses;
bool TestPcRelativeAddresses() {
  return g_pc_relative_addresses.value_or(getenv("BERBERIS_TEST_PC_RELATIVE_ADDRESSES") != nullptr);
}
void Compile(std::span<const uint32_t> words,
             MachineCode& code,
             TranslationMetrics& m,
             bool lbt = true,
             bool conditions = true,
             bool spans = true) {
  InitHostEntries();
  LiteTranslateParams p;
  p.enable_data_recovery = TestDataRecovery();
  p.enable_home_values = TestHomeValues();
  p.enable_home_residency = getenv("BERBERIS_TEST_HOME_RESIDENCY") != nullptr;
  p.enable_call_return_frequency = getenv("BERBERIS_TEST_CALL_RETURN_FREQUENCY") != nullptr;
  p.enable_forward_exit_no_poll = getenv("BERBERIS_TEST_FORWARD_EXIT_NO_POLL") != nullptr;
  p.enable_trivial_parameters = getenv("BERBERIS_TEST_TRIVIAL_PARAMETERS") != nullptr;
  p.enable_compact_branches = getenv("BERBERIS_TEST_COMPACT_BRANCHES") != nullptr;
  p.enable_narrow_results = getenv("BERBERIS_TEST_NARROW_RESULTS") != nullptr;
  p.enable_fp_memory_direct = getenv("BERBERIS_TEST_FP_MEMORY_DIRECT") != nullptr;
  p.enable_lazy_flags = g_lazy_flags.value_or(getenv("BERBERIS_TEST_LAZY_FLAGS") != nullptr);
  p.enable_loop_alignment = getenv("BERBERIS_TEST_LOOP_ALIGNMENT") != nullptr;
  p.enable_dead_parameters = getenv("BERBERIS_TEST_DEAD_PARAMETERS") != nullptr;
  p.enable_lazy_fp_upper = getenv("BERBERIS_TEST_LAZY_FP_UPPER") != nullptr;
  p.enable_known_zero_upper = getenv("BERBERIS_TEST_KNOWN_ZERO_UPPER") != nullptr;
  p.enable_unread_destination = getenv("BERBERIS_TEST_UNREAD_DESTINATION") != nullptr;
  if (g_lazy_fp_upper) {
    p.enable_native_fp = true;
    p.enable_fp_memory_direct = true;
    p.enable_lazy_fp_upper = *g_lazy_fp_upper;
  }
  p.enable_pc_relative_addresses = TestPcRelativeAddresses();
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  p.enable_unified_native = true;
  p.enable_region_optimization = getenv("BERBERIS_TEST_REGION_OPTIMIZATION") != nullptr;
  p.enable_machine_ir = getenv("BERBERIS_TEST_MACHINE_IR") != nullptr;
  p.enable_machine_scheduling = getenv("BERBERIS_TEST_MACHINE_SCHEDULING") != nullptr;
  if (const char* fp_classes = getenv("BERBERIS_TEST_FP_CLASS_ANALYSIS"))
    p.enable_fp_class_analysis = strcmp(fp_classes, "0") != 0;
  p.enable_live_range_splitting = getenv("BERBERIS_TEST_LIVE_RANGE_SPLITTING") != nullptr;
  if (const char* shared = getenv("BERBERIS_TEST_SHARED_FP_HELPERS")) {
    p.enable_shared_fp_helpers = strcmp(shared, "0") != 0;
    p.enable_fp_helper_cost_model = false;
  }
  p.enable_forward_links = true;
  p.metrics = &m;
  p.enable_lbt = lbt;
  p.enable_lbt_conditions = conditions;
  p.enable_lbt_flag_spans = spans;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p);
  ASSERT_TRUE(ok);
  ASSERT_EQ(end, p.end_pc);
  ASSERT_EQ(m.unified_native_regions, 1u);
}
void ExecuteNative(HostCodeAddr code, std::span<const uint32_t> words, ThreadState& state) {
  state.cpu.insn_addr = ToGuestAddr(words.data());
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(code));
}

TEST(UnifiedNativeTest, ProvenFpClassAnalysisIsEnabledIndependentlyByDefault) {
  LiteTranslateParams p;
  EXPECT_TRUE(p.enable_fp_class_analysis);
  EXPECT_FALSE(p.enable_region_optimization);
  EXPECT_FALSE(p.enable_machine_ir);
  EXPECT_FALSE(p.enable_machine_scheduling);
  EXPECT_FALSE(p.enable_live_range_splitting);
  EXPECT_TRUE(p.enable_shared_fp_helpers);
  EXPECT_TRUE(p.enable_fp_helper_cost_model);
}
TEST(UnifiedNativeTest, FpClassAnalysisKeepsUnprovenAndIntegerCodeUnchanged) {
  InitHostEntries();
  for (const std::vector<uint32_t>& words :
       {std::vector<uint32_t>{0x8b020020, 0x8b000003, 0xca030000},
        std::vector<uint32_t>{0x4e22cc20, 0x4e22cc23, 0x4e22cc20},
        std::vector<uint32_t>{0x52aff000, 0x72800020, 0x4e040c00, 0x4e040c01, 0x4e040c02,
                              0x4e22cc20}}) {
    LiteTranslateParams p;
    p.allow_dispatch = false;
    p.enable_integer_ir = p.enable_unified_native = true;
    p.enable_shared_fp_helpers =
        false;  // Test class analysis independently of its cost-policy consumer.
    p.end_pc = ToGuestAddr(words.data() + words.size());
    MachineCode off, on;
    p.enable_fp_class_analysis = false;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &off, p)));
    p.enable_fp_class_analysis = true;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &on, p)));
    ASSERT_EQ(off.install_size(), on.install_size());
    EXPECT_EQ(memcmp(off.AddrAs<uint8_t>(0), on.AddrAs<uint8_t>(0), off.install_size()), 0);
  }
}
TEST(UnifiedNativeTest, PartialFpClassGuardsPreserveExceptionalInputsAndPairCache) {
  InitHostEntries();
  unsigned smaller = 0;
  for (unsigned width : {32u, 64u})
    for (unsigned known = 0; known < 8; ++known) {
      for (uint64_t seed : {uint64_t{0}, uint64_t{1},
                            width == 32 ? uint64_t{0x3f800000} : uint64_t{0x3ff0000000000000},
                            width == 32 ? uint64_t{0x7f800001} : uint64_t{0x7ff0000000000001}}) {
        std::vector<uint32_t> words{0xd2800000u | (uint32_t(seed & 65535) << 5)};
        for (unsigned part = 1; part < 4; ++part)
          words.push_back(0xf2800000u | (part << 21) |
                          (uint32_t((seed >> (16 * part)) & 65535) << 5));
        for (unsigned input = 0; input < 3; ++input)
          if (known & (1u << input))
            words.push_back((width == 32 ? 0x4e040c00u : 0x4e080c00u) | ((input + 1) % 3));
        for (unsigned rd : {0u, 3u, 0u, 3u})
          words.push_back((width == 32 ? 0x4e22cc20u : 0x4e62cc20u) | rd);
        LiteTranslateParams p;
        p.allow_dispatch = false;
        p.enable_integer_ir = p.enable_unified_native = true;
        p.end_pc = ToGuestAddr(words.data() + words.size());
        MachineCode off, on;
        p.enable_fp_class_analysis = false;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &off, p)));
        p.enable_fp_class_analysis = true;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &on, p)));
        smaller += on.install_size() < off.install_size();
        ScopedExecRegion baseline(&off), candidate(&on);
        const uint64_t infinity = width == 32 ? 0x7f800000ULL : 0x7ff0000000000000ULL;
        for (unsigned control = 0; control < 16; ++control)
          for (uint64_t bits :
               {uint64_t{0}, uint64_t{1}, infinity, infinity | 1,
                infinity | (uint64_t{1} << (width == 32 ? 22 : 51)),
                width == 32 ? uint64_t{0x3f000000} : uint64_t{0x3fe0000000000000}}) {
            ThreadState expected{}, actual{};
            actual.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
            actual.cpu.emulated_fpsr = 0x08000002;
            for (unsigned r = 0; r < 32; ++r) {
              actual.cpu.v[r] = width == 32 ? __uint128_t{uint32_t(bits)} *
                                                  ((__uint128_t{1} << 96) | (__uint128_t{1} << 64) |
                                                   (__uint128_t{1} << 32) | 1)
                                            : __uint128_t{bits} | (__uint128_t{bits} << 64);
              if (r < 31) actual.cpu.x[r] = 0xfeedface12345678ULL + r;
            }
            expected.cpu = actual.cpu;
            ExecuteNative(baseline.GetHostCodeAddr(), words, expected);
            ExecuteNative(candidate.GetHostCodeAddr(), words, actual);
            Compare(actual.cpu, expected.cpu);
          }
      }
    }
  EXPECT_GT(smaller, 0u);
}
TEST(UnifiedNativeTest, FpClassOnlyCostComparison) {
  if (!getenv("BERBERIS_FP_CLASS_BENCH")) GTEST_SKIP() << "Opt-in isolated FP class benchmark";
  InitHostEntries();
  std::vector<std::pair<const char*, std::vector<uint32_t>>> fixtures;
  fixtures.push_back({"integer_only", std::vector<uint32_t>(16, 0x8b020020)});
  fixtures.push_back({"unknown_fma", std::vector<uint32_t>(16, 0x4e22cc20)});
  for (unsigned kind = 0; kind < 5; ++kind) {
    std::vector<uint32_t> words;
    if (kind == 0) words = {0x52a7f000, 0x4e040c01, 0x4e040c02};
    if (kind == 1) words = {0x529fffe0, 0x72a7efe0, 0x4e040c01, 0x4e040c02};
    if (kind == 2) words = {0x52a7f000, 0x4e040c01, 0x4e040c02};
    if (kind == 3) words = {0x52a7f000, 0x4e040c01};
    if (kind == 4) words = {0x52aff000, 0x72800020, 0x4e040c01, 0x4e040c02};
    for (unsigned i = 0; i < 16; ++i) {
      if (kind < 2 || kind == 4) words.push_back(0x4e040c00);
      words.push_back(0x4e22cc20);
    }
    fixtures.push_back(
        {std::array<const char*, 5>{"known_normal", "movk_normal", "known_multipliers",
                                    "one_known_input", "known_snan"}[kind],
         words});
  }
  perf_event_attr attr{};
  attr.size = sizeof(attr);
  attr.type = PERF_TYPE_HARDWARE;
  attr.config = PERF_COUNT_HW_INSTRUCTIONS;
  attr.disabled = 1;
  attr.exclude_kernel = attr.exclude_hv = 1;
  attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
  int fd = syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0);
  ASSERT_GE(fd, 0);
  for (const auto& [name, words] : fixtures)
    for (unsigned round = 0; round < 5; ++round)
      for (unsigned order = 0; order < 2; ++order) {
        bool enabled = (round + order) % 2;
        LiteTranslateParams p;
        p.allow_dispatch = false;
        p.enable_integer_ir = p.enable_unified_native = true;
        p.enable_fp_class_analysis = enabled;
        p.end_pc = ToGuestAddr(words.data() + words.size());
        ASSERT_FALSE(p.enable_region_optimization);
        ASSERT_FALSE(p.enable_machine_ir);
        p.enable_shared_fp_helpers = false;  // Isolate class analysis from sharing.
        ASSERT_FALSE(p.enable_live_range_splitting);
        MachineCode code;
        timespec cb{}, ce{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cb);
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ce);
        ScopedExecRegion exec(&code);
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          actual.cpu.v[r] =
              __uint128_t{0x3f000000u} *
              ((__uint128_t{1} << 96) | (__uint128_t{1} << 64) | (__uint128_t{1} << 32) | 1);
          if (r < 31) actual.cpu.x[r] = r + 7;
        }
        expected.cpu = actual.cpu;
        p.enable_fp_class_analysis = false;
        MachineCode reference;
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &reference, p)));
        ScopedExecRegion ref(&reference);
        ExecuteNative(ref.GetHostCodeAddr(), words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        timespec begin{}, end{};
        ioctl(fd, PERF_EVENT_IOC_RESET, 0);
        ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &begin);
        constexpr unsigned calls = 200000;
        for (unsigned i = 0; i < calls; ++i) ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &end);
        ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
        uint64_t counts[3]{};
        ASSERT_EQ(read(fd, counts, sizeof(counts)), ssize_t(sizeof(counts)));
        ASSERT_EQ(counts[1], counts[2]);
        auto ns = [](timespec a, timespec b) {
          return (b.tv_sec - a.tv_sec) * 1000000000LL + b.tv_nsec - a.tv_nsec;
        };
        printf(
            "FP_CLASS_COST "
            "{\"fixture\":\"%s\",\"enabled\":%u,\"round\":%u,\"calls\":%u,\"instructions\":%llu,"
            "\"cpu_ns\":%lld,\"bytes\":%u,\"compile_ns\":%lld}\n",
            name, unsigned(enabled), round, calls, (unsigned long long)counts[0], ns(begin, end),
            unsigned(code.install_size()), ns(cb, ce));
      }
  close(fd);
}

TEST(UnifiedNativeTest, SharedFpConcurrentPublicationAndForkReuse) {
  opt::FpHelperDescriptor descriptor{};
  descriptor.operation.operation = opt::FpOperation::kFma;
  descriptor.operation.lanes = 4;
  descriptor.width = 32;
  descriptor.hardware_environment = true;
  auto key = opt::EncodeFpHelperKey(descriptor);
  ASSERT_TRUE(key);
  EXPECT_EQ(opt::DecodeFpHelperKey(*key), descriptor);
  EXPECT_EQ(ResolveSharedFpHelper(0), 0u);
  EXPECT_EQ(ResolveSharedFpHelper(*key | (1ULL << 47)), 0u);
  const auto before = GetSharedFpHelperStats();
  std::array<uint64_t, 16> addresses{};
  std::vector<std::thread> threads;
  std::atomic<unsigned> ready{0};
  std::atomic<bool> start{false};
  for (unsigned i = 0; i < addresses.size(); ++i)
    threads.emplace_back([&, i] {
      ++ready;
      while (!start.load()) std::this_thread::yield();
      addresses[i] = ResolveSharedFpHelper(*key);
    });
  while (ready.load() != addresses.size()) std::this_thread::yield();
  start = true;
  for (auto& thread : threads) thread.join();
  ASSERT_NE(addresses[0], 0u);
  for (auto address : addresses) EXPECT_EQ(address, addresses[0]);
  const auto after = GetSharedFpHelperStats();
  EXPECT_LE(after.entries - before.entries, 1u);
  EXPECT_GE(after.installed_bytes, after.published_bytes);
  EXPECT_LE(after.installed_bytes, 64u * 1024 * 1024);
  auto pid = fork();
  ASSERT_GE(pid, 0);
  if (!pid) {
    bool same = ResolveSharedFpHelper(*key) == addresses[0];
    descriptor.operation.operation = opt::FpOperation::kFms;
    auto next = opt::EncodeFpHelperKey(descriptor);
    _exit(same && next && ResolveSharedFpHelper(*next) ? 0 : 1);
  }
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}
TEST(UnifiedNativeTest, SharedFpSymbolicReferencesAndCrossRegionDeduplication) {
  InitHostEntries();
  const std::vector<uint32_t> words{0x4e22cc20, 0x4e22cc20, 0x4e22d420};
  LiteTranslateParams p;
  p.allow_dispatch = false;
  p.enable_integer_ir = p.enable_unified_native = p.enable_shared_fp_helpers = true;
  p.enable_fp_helper_cost_model = false;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  p.source =
      GuestCodeView{ToGuestAddr(words.data()),
                    std::span(reinterpret_cast<const uint8_t*>(words.data()), words.size() * 4)};
  p.target_hwcap = getauxval(AT_HWCAP);
  std::vector<uint64_t> keys;
  uint32_t bytes = 0;
  for (unsigned symbolic : {1u, 0u, 0u}) {
    MachineCode code;
    code.RecordCodeReferences(true);
    p.symbolic_references = symbolic;
    const auto before = GetSharedFpHelperStats();
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
    std::vector<uint64_t> current;
    for (auto ref : code.code_references())
      if (ref.kind == CodeReferenceKind::kSharedFpHelper) {
        EXPECT_TRUE(IsValidSharedFpHelperKey(ref.value));
        current.push_back(ref.value);
      }
    ASSERT_EQ(current.size(), 3u);
    EXPECT_EQ(current[0], current[1]);
    EXPECT_NE(current[0], current[2]);
    if (symbolic) {
      keys = current;
      EXPECT_EQ(GetSharedFpHelperStats().entries, before.entries);
    } else
      EXPECT_EQ(keys, current);
    if (!symbolic) {
      if (!bytes) bytes = code.install_size();
      EXPECT_EQ(code.install_size(), bytes);
    }
  }
  MachineCode baseline;
  p.enable_shared_fp_helpers = false;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &baseline, p)));
  EXPECT_LT(bytes, baseline.install_size());
}

TEST(UnifiedNativeTest, SharedFpAdaptiveSelectionAndAggregateCost) {
  InitHostEntries();
  for (unsigned symbolic : {0u, 1u}) {
    for (unsigned length : {1u, 16u, 32u}) {
      for (unsigned regions : {1u, 2u, 8u, 32u}) {
        FpHelperSharingContext context, repeated_context;
        std::vector<std::vector<uint32_t>> sources(regions,
                                                   std::vector<uint32_t>(length, 0x4e22cc20));
        uint64_t baseline_bytes = 0, selected_bytes = 0, shared_sites = 0;
        for (const auto& words : sources) {
          LiteTranslateParams p;
          p.allow_dispatch = false;
          p.enable_integer_ir = p.enable_unified_native = true;
          p.symbolic_references = symbolic;
          p.source = GuestCodeView{
              ToGuestAddr(words.data()),
              std::span(reinterpret_cast<const uint8_t*>(words.data()), words.size() * 4)};
          p.target_hwcap = getauxval(AT_HWCAP);
          p.end_pc = ToGuestAddr(words.data() + words.size());
          p.fp_helper_sharing_context = &context;
          MachineCode baseline, selected;
          baseline.RecordCodeReferences(true);
          selected.RecordCodeReferences(true);
          p.enable_shared_fp_helpers = false;
          ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &baseline, p)));
          p.enable_shared_fp_helpers = true;
          ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &selected, p)));
          if (symbolic) {
            MachineCode repeated;
            repeated.RecordCodeReferences(true);
            p.fp_helper_sharing_context = &repeated_context;
            ASSERT_TRUE(
                std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &repeated, p)));
            ASSERT_EQ(selected.install_size(), repeated.install_size());
            EXPECT_EQ(memcmp(selected.AddrAs<uint8_t>(0), repeated.AddrAs<uint8_t>(0),
                             selected.install_size()),
                      0);
          }
          baseline_bytes +=
              baseline.install_size() + (symbolic ? baseline.code_references().size() * 8 : 0);
          selected_bytes +=
              selected.install_size() + (symbolic ? selected.code_references().size() * 8 : 0);
          for (const auto& ref : selected.code_references())
            if (ref.kind == CodeReferenceKind::kSharedFpHelper) ++shared_sites;
        }
        uint64_t helper_bytes = shared_sites ? context.entries[0].body_bytes : 0;
        // Conservatively charge the JIT linked planning entry and published
        // helper entry (32 bytes each), even for transient AOT contexts.
        const auto metadata = context.entries.capacity() * 32 + (shared_sites ? 32 : 0);
        const uint64_t total = selected_bytes + helper_bytes + metadata;
        EXPECT_EQ(shared_sites, length <= 16 ? (regions - 1) * length : 0);
        if (length <= 16 && regions >= 8) EXPECT_LT(total, baseline_bytes);
        if (length > 16) EXPECT_EQ(total, baseline_bytes);
        printf(
            "FP_POLICY_SIZE {\"symbolic\":%u,\"length\":%u,\"regions\":%u,"
            "\"local\":%llu,\"selected\":%llu,\"helper\":%llu,\"metadata\":%llu,\"total\":%llu}\n",
            symbolic, length, regions, (unsigned long long)baseline_bytes,
            (unsigned long long)selected_bytes, (unsigned long long)helper_bytes,
            (unsigned long long)metadata, (unsigned long long)total);
      }
    }
  }
}
TEST(UnifiedNativeTest, SharedFpAdaptiveLeavesKnownExceptionalAndConversionsLocal) {
  InitHostEntries();
  for (auto words : {std::vector<uint32_t>{0x1e390008},
                     std::vector<uint32_t>{0x52aff000, 0x72800020, 0x4e040c00, 0x4e040c01,
                                           0x4e040c02, 0x4e22cc20}}) {
    FpHelperSharingContext context;
    // Force a matching body into the reusable state; eligibility still wins.
    opt::FpDescriptor f{};
    f.operation = opt::FpOperation::kFma;
    f.lanes = 4;
    auto key = opt::EncodeFpHelperKey({f, 32, true});
    ASSERT_TRUE(key);
    ShouldShareFpHelper(*key, 1, 1, &context);
    LiteTranslateParams p;
    p.allow_dispatch = false;
    p.enable_integer_ir = p.enable_unified_native = p.enable_shared_fp_helpers = true;
    p.fp_helper_sharing_context = &context;
    p.end_pc = ToGuestAddr(words.data() + words.size());
    MachineCode code;
    code.RecordCodeReferences(true);
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
    for (const auto& ref : code.code_references())
      EXPECT_NE(ref.kind, CodeReferenceKind::kSharedFpHelper);
  }
}
TEST(UnifiedNativeTest, SharedFpAdaptiveHistoryBoundsAndDeterminism) {
  opt::FpDescriptor f{};
  f.operation = opt::FpOperation::kFma;
  f.lanes = 4;
  auto key = opt::EncodeFpHelperKey({f, 32, true});
  ASSERT_TRUE(key);
  FpHelperSharingContext first, second;
  const auto before = GetSharedFpHelperStats();
  EXPECT_FALSE(ShouldShareFpHelper(0, 1, 1, &first));
  EXPECT_TRUE(first.entries.empty());
  EXPECT_FALSE(ShouldShareFpHelper(*key, 1, 1, &first));
  EXPECT_FALSE(ShouldShareFpHelper(*key, 1, 1, &first));  // Same-region recompilation.
  EXPECT_FALSE(ShouldShareFpHelper(*key, 2, 32, &first));
  EXPECT_TRUE(ShouldShareFpHelper(*key, 2, 1, &first));
  EXPECT_EQ(GetSharedFpHelperStats().installed_bytes, before.installed_bytes);
  // Global JIT history cannot alter fresh artifact selection.
  ShouldShareFpHelper(*key, 3, 1);
  ShouldShareFpHelper(*key, 4, 1);
  EXPECT_FALSE(ShouldShareFpHelper(*key, 1, 1, &second));
  EXPECT_TRUE(ShouldShareFpHelper(*key, 2, 1, &second));
  EXPECT_EQ(first.entries[0].body_bytes, second.entries[0].body_bytes);
  FpHelperSharingContext full;
  full.entries.resize(512);
  EXPECT_FALSE(ShouldShareFpHelper(*key, 2, 1, &full));
  EXPECT_EQ(full.entries.size(), 512u);
  // Non-guarded conversions are never promoted even if repeatedly used.
  f.operation = opt::FpOperation::kToInt;
  f.lanes = 1;
  auto conversion = opt::EncodeFpHelperKey({f, 32, false});
  ASSERT_TRUE(conversion);
  EXPECT_FALSE(ShouldShareFpHelper(*conversion, 1, 1, &first));
  EXPECT_FALSE(ShouldShareFpHelper(*conversion, 2, 1, &first));
  EXPECT_EQ(first.entries.size(), 1u);
  f.operation = opt::FpOperation::kFma;
  f.lanes = 2;
  auto racing_key = opt::EncodeFpHelperKey({f, 64, true});
  ASSERT_TRUE(racing_key);
  std::array<bool, 16> accepted{};
  std::atomic<unsigned> ready{0};
  std::atomic<bool> start{false};
  std::vector<std::thread> threads;
  for (unsigned i = 0; i < accepted.size(); ++i)
    threads.emplace_back([&, i] {
      ready.fetch_add(1);
      while (!start.load()) std::this_thread::yield();
      accepted[i] = ShouldShareFpHelper(*racing_key, 100 + i, 1);
    });
  while (ready.load() != accepted.size()) std::this_thread::yield();
  start.store(true);
  for (auto& thread : threads) thread.join();
  EXPECT_GE(std::count(accepted.begin(), accepted.end(), true), 15);
  const pid_t child = fork();
  ASSERT_GE(child, 0);
  if (!child) _exit(ShouldShareFpHelper(*key, 999, 1) ? 0 : 1);
  int status = 0;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  EXPECT_LE(GetSharedFpHelperStats().planning_bytes, 512u * 32);
}

TEST(UnifiedNativeTest, SharedFpAdaptiveCostComparison) {
  if (!getenv("BERBERIS_SHARED_FP_POLICY_BENCH")) GTEST_SKIP() << "Opt-in shared FP benchmark";
  InitHostEntries();
  perf_event_attr attr{};
  attr.size = sizeof(attr);
  attr.type = PERF_TYPE_HARDWARE;
  attr.config = PERF_COUNT_HW_INSTRUCTIONS;
  attr.disabled = 1;
  attr.exclude_kernel = attr.exclude_hv = 1;
  attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
  int fd = syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0);
  ASSERT_GE(fd, 0);
  for (unsigned opcode : {0x4e22cc20u, 0x6e22dc20u, 0x4e22d420u, 0x4ea2d420u, 0x1e216800u})
    for (unsigned length : {1u, 16u}) {
      // FMLA v0.4s,v1.4s,v2.4s. Inputs remain unchanged across calls.
      std::vector<uint32_t> words(length, opcode);
      for (unsigned exceptional : {0u, 1u})
        for (unsigned round = 0; round < 5; ++round) {
          for (unsigned order = 0; order < 2; ++order) {
            const bool shared = (round + order) % 2;
            LiteTranslateParams p;
            p.allow_dispatch = false;
            p.enable_integer_ir = p.enable_unified_native = true;
            p.enable_shared_fp_helpers = shared;
            p.enable_fp_helper_cost_model = true;
            FpHelperSharingContext context;
            p.fp_helper_sharing_context = &context;
            // Establish reuse with a distinct retained source region; aggregate
            // footprint, including this local body, is checked separately above.
            auto first_words = words;
            auto warm_params = p;
            warm_params.end_pc = ToGuestAddr(first_words.data() + first_words.size());
            MachineCode warm;
            ASSERT_TRUE(std::get<0>(
                TryLiteTranslateRegion(ToGuestAddr(first_words.data()), &warm, warm_params)));
            p.end_pc = ToGuestAddr(words.data() + words.size());
            const auto stats_before = GetSharedFpHelperStats();
            timespec cb{}, ce{};
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cb);
            MachineCode code;
            code.RecordCodeReferences(true);
            ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ce);
            unsigned shared_refs = 0;
            for (const auto& ref : code.code_references())
              if (ref.kind == CodeReferenceKind::kSharedFpHelper) ++shared_refs;
            const bool chosen = shared && !context.entries.empty() &&
                                uint64_t(length) * 28 + 64 <= context.entries[0].body_bytes / 4;
            ASSERT_EQ(shared_refs, chosen ? length : 0);
            const auto stats_after = GetSharedFpHelperStats();
            ScopedExecRegion exec(&code);
            ThreadState state{}, expected{};
            const uint32_t bits = exceptional ? 0x7f800001u : 0x3f000000u;
            for (unsigned r = 0; r < 32; ++r) {
              for (unsigned lane = 0; lane < 4; ++lane)
                memcpy(reinterpret_cast<char*>(&state.cpu.v[r]) + lane * 4, &bits, 4);
              if (r < 31) state.cpu.x[r] = 0x1234567890abcdefULL + r;
            }
            expected.cpu = state.cpu;
            // The interpreter's SIMD FMA uses host std::fma without exact guest
            // FPSR/FPCR handling. Use the ARM-oracle-tested precise local body.
            auto reference_params = p;
            reference_params.enable_shared_fp_helpers = false;
            MachineCode reference;
            ASSERT_TRUE(std::get<0>(
                TryLiteTranslateRegion(ToGuestAddr(words.data()), &reference, reference_params)));
            ScopedExecRegion reference_exec(&reference);
            ExecuteNative(reference_exec.GetHostCodeAddr(), words, expected);
            ExecuteNative(exec.GetHostCodeAddr(), words, state);
            Compare(state.cpu, expected.cpu);
            timespec before{}, after{};
            ioctl(fd, PERF_EVENT_IOC_RESET, 0);
            ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
            constexpr unsigned calls = 200000;
            for (unsigned i = 0; i < calls; ++i)
              ExecuteNative(exec.GetHostCodeAddr(), words, state);
            clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after);
            ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
            uint64_t counts[3]{};
            ASSERT_EQ(read(fd, counts, sizeof(counts)), static_cast<ssize_t>(sizeof(counts)));
            ASSERT_EQ(counts[1], counts[2]);
            auto ns = [](timespec a, timespec b) {
              return (b.tv_sec - a.tv_sec) * 1000000000LL + b.tv_nsec - a.tv_nsec;
            };
            printf(
                "FP_POLICY_COST "
                "{\"opcode\":%u,\"selected\":%u,\"length\":%u,\"exceptional\":%u,\"shared\":%u,"
                "\"round\":%u,\"calls\":%u,"
                "\"instructions\":%llu,\"cpu_ns\":%lld,\"region_bytes\":%u,\"new_shared_bytes\":%"
                "llu,"
                "\"compile_ns\":%lld}\n",
                opcode, unsigned(chosen), length, exceptional, unsigned(shared), round, calls,
                (unsigned long long)counts[0], ns(before, after), unsigned(code.install_size()),
                (unsigned long long)(stats_after.installed_bytes - stats_before.installed_bytes),
                ns(cb, ce));
          }
        }
    }
  close(fd);
}

TEST(UnifiedNativeTest, SharedFpCostComparison) {
  if (!getenv("BERBERIS_SHARED_FP_BENCH")) GTEST_SKIP() << "Opt-in shared FP benchmark";
  InitHostEntries();
  perf_event_attr attr{};
  attr.size = sizeof(attr);
  attr.type = PERF_TYPE_HARDWARE;
  attr.config = PERF_COUNT_HW_INSTRUCTIONS;
  attr.disabled = 1;
  attr.exclude_kernel = attr.exclude_hv = 1;
  attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
  int fd = syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0);
  ASSERT_GE(fd, 0);
  for (unsigned length : {1u, 16u}) {
    // FMLA v0.4s,v1.4s,v2.4s. Inputs remain unchanged across calls.
    std::vector<uint32_t> words(length, 0x4e22cc20);
    for (unsigned exceptional : {0u, 1u})
      for (unsigned round = 0; round < 5; ++round) {
        for (unsigned order = 0; order < 2; ++order) {
          const bool shared = (round + order) % 2;
          LiteTranslateParams p;
          p.allow_dispatch = false;
          p.enable_integer_ir = p.enable_unified_native = true;
          p.enable_shared_fp_helpers = shared;
          p.enable_fp_helper_cost_model = false;
          p.end_pc = ToGuestAddr(words.data() + words.size());
          const auto stats_before = GetSharedFpHelperStats();
          timespec cb{}, ce{};
          clock_gettime(CLOCK_THREAD_CPUTIME_ID, &cb);
          MachineCode code;
          ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p)));
          clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ce);
          const auto stats_after = GetSharedFpHelperStats();
          ScopedExecRegion exec(&code);
          ThreadState state{}, expected{};
          const uint32_t bits = exceptional ? 0x7f800001u : 0x3f000000u;
          for (unsigned r = 0; r < 32; ++r) {
            for (unsigned lane = 0; lane < 4; ++lane)
              memcpy(reinterpret_cast<char*>(&state.cpu.v[r]) + lane * 4, &bits, 4);
            if (r < 31) state.cpu.x[r] = 0x1234567890abcdefULL + r;
          }
          expected.cpu = state.cpu;
          // The interpreter's SIMD FMA uses host std::fma without exact guest
          // FPSR/FPCR handling. Use the ARM-oracle-tested precise local body.
          auto reference_params = p;
          reference_params.enable_shared_fp_helpers = false;
          MachineCode reference;
          ASSERT_TRUE(std::get<0>(
              TryLiteTranslateRegion(ToGuestAddr(words.data()), &reference, reference_params)));
          ScopedExecRegion reference_exec(&reference);
          ExecuteNative(reference_exec.GetHostCodeAddr(), words, expected);
          ExecuteNative(exec.GetHostCodeAddr(), words, state);
          Compare(state.cpu, expected.cpu);
          timespec before{}, after{};
          ioctl(fd, PERF_EVENT_IOC_RESET, 0);
          ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
          clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
          constexpr unsigned calls = 200000;
          for (unsigned i = 0; i < calls; ++i) ExecuteNative(exec.GetHostCodeAddr(), words, state);
          clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after);
          ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
          uint64_t counts[3]{};
          ASSERT_EQ(read(fd, counts, sizeof(counts)), static_cast<ssize_t>(sizeof(counts)));
          ASSERT_EQ(counts[1], counts[2]);
          auto ns = [](timespec a, timespec b) {
            return (b.tv_sec - a.tv_sec) * 1000000000LL + b.tv_nsec - a.tv_nsec;
          };
          printf(
              "SHARED_FP_COST "
              "{\"length\":%u,\"exceptional\":%u,\"shared\":%u,\"round\":%u,\"calls\":%u,"
              "\"instructions\":%llu,\"cpu_ns\":%lld,\"region_bytes\":%u,\"new_shared_bytes\":%llu,"
              "\"compile_ns\":%lld}\n",
              length, exceptional, unsigned(shared), round, calls, (unsigned long long)counts[0],
              ns(before, after), unsigned(code.install_size()),
              (unsigned long long)(stats_after.installed_bytes - stats_before.installed_bytes),
              ns(cb, ce));
        }
      }
  }
  close(fd);
}

TEST(UnifiedNativeTest, EmissionInspection) {
  if (!getenv("BERBERIS_NATIVE_DUMP")) GTEST_SKIP() << "Opt-in emission inspection";
  InitHostEntries();
  const std::vector<std::pair<const char*, std::vector<uint32_t>>> fixtures = {
      {"decimal_parse", {0x2a1f03e8, 0xaa1f03e0, 0x52800149, 0x90ffffea, 0x91082d4a, 0x14000004,
                         0x11000508, 0x7100811f, 0x540001e0, 0x2a1f03ec, 0xaa0a03eb, 0x14000004,
                         0x8b2c4000, 0x2a1f03ec, 0x9100056b, 0x3940016d, 0x7100b1bf, 0x54ffff60,
                         0x34fffe8d, 0x1b09358c, 0x9100056b, 0x5100c18c, 0x17fffff9, 0xd65f03c0}},
      {"hash_bytes",
       {0x5293b8a0,
        0x5280326a,
        0xaa1f03e8,
        0x72b02380,
        0xd503201f,
        0x10041ee9,
        0x72a0200a,
        0x3868692b,
        0x91000508,
        0xf120011f,
        0x4a0b000b,
        0x1b0a7d60,
        0x54ffff61,
        0xd65f03c0}},
      {"pointer_chase",
       {0xaa1f03e0,
        0xaa1f03e8,
        0x52820009,
        0xb000004a,
        0x9124014a,
        0xb8687948,
        0x71000529,
        0x8b080000,
        0x54ffffa1,
        0xd65f03c0}},
      {"atomic_update",
       {0xd000004a,
        0xaa1f03e8,
        0x2a1f03e9,
        0xb90d095f,
        0xd000004a,
        0x9134214a,
        0x1200092c,
        0x885ffd4b,
        0x0b0c016d,
        0x880efd4d,
        0x35ffffae,
        0x11000529,
        0x8b2b4108,
        0x7108013f,
        0x54ffff01,
        0x88dffd49,
        0xca090100,
        0xd65f03c0}},
      {"indirect_calls", {0xa9bd7bfd, 0xf9000bf5, 0x52800020, 0xd503201f, 0x10040ad5, 0xa9024ff4,
                          0xaa1f03f3, 0xd503201f, 0x10040b54, 0x910003fd, 0x38736a88, 0x92400508,
                          0xf8687aa8, 0xd63f0100, 0x91000673, 0xf110027f, 0x54ffff41, 0xa9424ff4,
                          0x2a0003e0, 0xf9400bf5, 0xa8c37bfd, 0xd65f03c0}}};
  for (const auto& [name, words] : fixtures)
    for (bool native : {false, true}) {
      LiteTranslateParams p;
      const auto pc = ToGuestAddr(words.data());
      p.end_pc = pc + words.size() * 4;
      p.allow_dispatch = false;
      p.enable_integer_ir = true;
      p.enable_forward_links = true;
      p.enable_unified_native = native;
      TranslationMetrics metrics;
      p.metrics = &metrics;
      MachineCode code;
      auto [ok, end] = TryLiteTranslateRegion(pc, &code, p);
      ASSERT_TRUE(ok);
      if (native) ASSERT_EQ(metrics.unified_native_regions, 1u);
      printf("NATIVE_DUMP name=%s native=%u guest=%llu hex=",
             name,
             unsigned(native),
             (unsigned long long)((end - pc) / 4));
      for (unsigned i = 0; i < code.install_size(); ++i) printf("%02x", *code.AddrAs<uint8_t>(i));
      printf("\n");
    }
}
TEST(UnifiedNativeTest, FloatingGuardPipelineCost) {
  if (!getenv("BERBERIS_NATIVE_GUARD_BENCH")) GTEST_SKIP() << "Opt-in guard latency benchmark";
  using A = loongarch64::Assembler;
  for (unsigned variant = 0; variant < 5; ++variant) {
    MachineCode code;
    A as(&code);
    auto* loop = as.MakeLabel();
    auto* fail = as.MakeLabel();
    as.Movfcsr2gr(A::t8);
    as.Movgr2fcsr(A::zero);
    as.VxorV(A::vr0, A::vr0, A::vr0);
    as.LiOptimized(A::t0, 0x3f000000);
    as.Vreplgr2vrW(A::vr1, A::t0);
    as.LiOptimized(A::t0, variant <= 2 ? 0x157 : 0x01000000);
    as.Vreplgr2vrW(A::vr5, A::t0);
    as.LiOptimized(A::t0, 0xfe000000);
    as.Vreplgr2vrW(A::vr6, A::t0);
    as.VxorV(A::vr7, A::vr7, A::vr7);
    as.Bind(loop);
    if (variant) {
      if (variant <= 2) {
        as.VfclassS(A::vr3, A::vr0);
        as.VandV(A::vr3, A::vr3, A::vr5);
      } else {
        as.VslliW(A::vr3, A::vr0, 1);
        as.VseqW(A::vr4, A::vr3, A::vr7);
        as.VsubW(A::vr3, A::vr3, A::vr5);
        as.VsleWu(A::vr3, A::vr6, A::vr3);
        as.VxorV(A::vr3, A::vr3, A::vr4);
      }
      if (variant % 2) {
        as.VsetnezV(0, A::vr3);
        as.Movcf2gr(A::t0, 0);
      } else {
        as.Movfr2grD(A::t0, A::vr3);
        as.VbsrlV(A::vr4, A::vr3, 8);
        as.Movfr2grD(A::t1, A::vr4);
        as.Or(A::t0, A::t0, A::t1);
      }
      as.Bnez(A::t0, *fail);
    }
    as.VfmaddS(A::vr0, A::vr1, A::vr1, A::vr0);
    as.Movfcsr2gr(A::t2);
    as.AddiD(A::a0, A::a0, -1);
    as.Bnez(A::a0, *loop);
    as.Movgr2fcsr(A::t8);
    as.Ret();
    as.Bind(fail);
    as.LiOptimized(A::a0, 1);
    as.Movgr2fcsr(A::t8);
    as.Ret();
    as.Finalize();
    ScopedExecRegion exec(&code);
    auto fn = reinterpret_cast<uint64_t (*)(uint64_t)>(exec.GetHostCodeAddr());
    constexpr uint64_t count = 500000;
    ASSERT_EQ(fn(1000), 0u);
    for (unsigned round = 0; round < 7; ++round) {
      timespec before{}, after{};
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
      const auto result = fn(count);
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after);
      ASSERT_EQ(result, 0u);
      const auto ns =
          (after.tv_sec - before.tv_sec) * 1000000000LL + after.tv_nsec - before.tv_nsec;
      printf("GUARD_PIPELINE {\"variant\":%u,\"round\":%u,\"iterations\":%llu,\"cpu_ns\":%llu}\n",
             variant,
             round,
             (unsigned long long)count,
             (unsigned long long)ns);
    }
  }
}
TEST(UnifiedNativeTest, HotpathCostComparison) {
  if (!getenv("BERBERIS_NATIVE_HOTPATH_BENCH")) GTEST_SKIP() << "Opt-in CPU microbenchmark";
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
      std::vector<uint32_t>(32, 0x4e22cc20),
      std::vector<uint32_t>(32, 0x1e216800),  // Observed FMAXNM scalar leaf body.
      [] {
        std::vector<uint32_t> words;
        for (unsigned r = 0; r < 24; ++r)
          words.push_back(0x4e20cc00u | (25u << 16) | (24u << 5) | r);
        return words;
      }()};
  perf_event_attr attr{};
  attr.size = sizeof(attr);
  attr.type = PERF_TYPE_HARDWARE;
  attr.config = PERF_COUNT_HW_INSTRUCTIONS;
  attr.disabled = 1;
  attr.exclude_kernel = attr.exclude_hv = 1;
  attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
  const int fd = syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0);
  ASSERT_GE(fd, 0);
  for (unsigned fixture = 0; fixture < fixtures.size(); ++fixture)
    for (bool native : {false, true}) {
      const auto& words = fixtures[fixture];
      const auto pc = ToGuestAddr(words.data());
      LiteTranslateParams p;
      p.end_pc = pc + words.size() * 4;
      p.allow_dispatch = false;
      p.enable_integer_ir = true;
      p.enable_unified_native = native;
      TranslationMetrics metrics;
      p.metrics = &metrics;
      MachineCode code;
      ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, p)));
      if (native) ASSERT_EQ(metrics.unified_native_regions, 1u);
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
            "NATIVE_HOTPATH_COST "
            "{\"native\":%u,\"fixture\":%u,\"round\":%u,\"calls\":%u,\"instructions\":%llu,\"cpu_"
            "ns\":%lld,"
            "\"bytes\":%u,\"fp_entries\":%u}\n",
            unsigned(native),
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
// Application-independent workloads: shared expressions, constants, dependency
// chains, register pressure and control-flow joins. Each variant is checked
// against the independent ARM interpreter before its measurement loop.
TEST(UnifiedNativeTest, GenericOptimizationCostComparison) {
  if (!getenv("BERBERIS_GENERIC_OPT_BENCH")) GTEST_SKIP() << "Opt-in generic backend benchmark";
  InitHostEntries();
  std::vector<std::pair<const char*, std::vector<uint32_t>>> fixtures;
  std::vector<uint32_t> shared, constants{0xd2800541}, parallel, pressure;
  for (unsigned i = 0; i < 16; ++i) {
    shared.push_back(0x8b020023);
    shared.push_back(0x8b030000);
    constants.push_back(0x8b010023);
    constants.push_back(0xca030000);
    unsigned r = i % 8;
    parallel.push_back(0x9b027c00 | (r << 5) | r);
    parallel.push_back(0x91000400 | (r << 5) | r);
    pressure.push_back(0x8b020020 | (i + 3));
  }
  for (unsigned i = 0; i < 16; ++i) pressure.push_back(0x8b000000 | ((i + 3) << 16));
  fixtures.push_back({"shared_integer_expression", shared});
  fixtures.push_back({"constant_propagation", constants});
  fixtures.push_back({"independent_arithmetic", parallel});
  fixtures.push_back({"register_pressure", pressure});
  fixtures.push_back(
      {"cfg_expression", {0x8b020023, 0xb400004a, 0x8b020023, 0x8b020024, 0x8b040000}});
  std::vector<uint32_t> fp_constants{0x52a7f000u, 0x4e040c01u, 0x4e040c02u};
  for (unsigned i = 0; i < 16; ++i) {
    fp_constants.push_back(0x4e040c00u);
    fp_constants.push_back(0x4e22cc20u);
  }
  fixtures.push_back({"known_fp_classes", fp_constants});
  std::vector<uint32_t> left_immediate{0xd28000a1u};
  left_immediate.insert(left_immediate.end(), 32, 0x8b000020u);
  fixtures.push_back({"left_immediate", left_immediate});
  perf_event_attr attr{};
  attr.size = sizeof(attr);
  attr.type = PERF_TYPE_HARDWARE;
  attr.config = PERF_COUNT_HW_INSTRUCTIONS;
  attr.disabled = 1;
  attr.exclude_kernel = attr.exclude_hv = 1;
  attr.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
  int fd = syscall(__NR_perf_event_open, &attr, 0, -1, -1, 0);
  ASSERT_GE(fd, 0);
  for (const auto& [name, words] : fixtures) {
    for (unsigned round = 0; round < 5; ++round) {
      // Rotate variant order to avoid always giving one variant the warm CPU.
      for (unsigned order = 0; order < 7; ++order) {
        unsigned variant = (round + order) % 7;
        LiteTranslateParams p;
        p.allow_dispatch = false;
        p.enable_integer_ir = true;
        p.enable_unified_native = true;
        p.enable_region_optimization = variant == 1 || variant >= 3;
        p.enable_machine_ir = variant >= 2;
        p.enable_machine_scheduling = variant == 4;
        p.enable_fp_class_analysis = variant == 5;
        p.enable_live_range_splitting = variant == 6;
        const auto pc = ToGuestAddr(words.data());
        p.end_pc = pc + 4 * words.size();
        MachineCode code;
        TranslationMetrics metrics;
        p.metrics = &metrics;
        timespec compile_begin{}, compile_end{};
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &compile_begin);
        ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, p)));
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &compile_end);
        ASSERT_EQ(metrics.unified_native_regions, 1u);
        ScopedExecRegion exec(&code);
        ThreadState expected{}, state{};
        for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = r + 7;
        state.cpu.insn_addr = pc;
        expected.cpu = state.cpu;
        while (expected.cpu.insn_addr < p.end_pc) InterpretInsn(&expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, state);
        Compare(state.cpu, expected.cpu);
        timespec before{}, after{};
        ioctl(fd, PERF_EVENT_IOC_RESET, 0);
        ioctl(fd, PERF_EVENT_IOC_ENABLE, 0);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
        constexpr unsigned calls = 200000;
        for (unsigned i = 0; i < calls; ++i) ExecuteNative(exec.GetHostCodeAddr(), words, state);
        clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after);
        ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
        uint64_t counts[3]{};
        ASSERT_EQ(read(fd, counts, sizeof(counts)), static_cast<ssize_t>(sizeof(counts)));
        ASSERT_EQ(counts[1], counts[2]);
        const auto ns =
            (after.tv_sec - before.tv_sec) * 1000000000LL + after.tv_nsec - before.tv_nsec;
        const auto compile_ns = (compile_end.tv_sec - compile_begin.tv_sec) * 1000000000LL +
                                compile_end.tv_nsec - compile_begin.tv_nsec;
        printf(
            "GENERIC_OPT_COST "
            "{\"fixture\":\"%s\",\"variant\":%u,\"round\":%u,\"calls\":%u,\"instructions\":%llu,"
            "\"cpu_ns\":%lld,\"bytes\":%u,\"compile_ns\":%lld}\n",
            name, variant, round, calls, (unsigned long long)counts[0], (long long)ns,
            unsigned(code.install_size()), (long long)compile_ns);
      }
    }
  }
  close(fd);
}
class NoMemory : public opt::Memory {
 public:
  bool Load(uint64_t, unsigned, uint64_t&) override {
    ADD_FAILURE();
    return false;
  }
  bool Store(uint64_t, unsigned, uint64_t) override {
    ADD_FAILURE();
    return false;
  }
};
void Differential(const std::vector<uint32_t>& words,
                  unsigned trials,
                  bool lbt = true,
                  bool conditions = true,
                  bool spans = true,
                  bool vector_edges = false) {
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m, lbt, conditions, spans);
  ASSERT_EQ(m.unified_native_regions, 1u);
  ScopedExecRegion exec(&code);
  auto ir = opt::BuildArm64Region(words, ToGuestAddr(words.data()));
  ASSERT_TRUE(ir.region);
  NoMemory memory;
  uint64_t seed = 0xadf2796b123;
  for (unsigned trial = 0; trial < trials; ++trial) {
    SCOPED_TRACE(trial);
    ThreadState actual{}, expected{};
    for (auto& x : actual.cpu.x) x = Rand(seed);
    constexpr uint64_t extremes[] = {0,
                                     1,
                                     UINT64_MAX,
                                     0x8000000000000000ULL,
                                     0x7fffffffffffffffULL,
                                     0xffffffff,
                                     0x80000000,
                                     0x7fffffff};
    actual.cpu.x[0] = extremes[trial % 8];
    actual.cpu.x[1] = extremes[(trial / 8) % 8];
    actual.cpu.x[9] = trial % 7 + 1;
    actual.cpu.x[8] = trial % 2;
    actual.cpu.sp = Rand(seed);
    actual.cpu.flags = (trial / 64 + trial) & 15;
    actual.cpu.cached_fpcr = 0x1000000;
    actual.cpu.emulated_fpsr = vector_edges && !(trial & 1) ? 0x12 : 0x8000002;
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(seed)} << 64) | Rand(seed);
    if (vector_edges && trial < 16) {
      constexpr uint64_t edges[]{0,
                                 UINT64_MAX,
                                 0x8080808080808080ULL,
                                 0x7f7f7f7f7f7f7f7fULL,
                                 0x8000800080008000ULL,
                                 0x7fff7fff7fff7fffULL,
                                 0x8000000080000000ULL,
                                 0x7fffffff7fffffffULL,
                                 0x8000000000000000ULL,
                                 0x7fffffffffffffffULL,
                                 0x0101010101010101ULL,
                                 0xfefefefefefefefeULL,
                                 0x0102030405060708ULL,
                                 0x8877665544332211ULL,
                                 0x0001000200030004ULL,
                                 0xfffeffff7fff8000ULL};
      for (unsigned r = 0; r < 32; ++r)
        actual.cpu.v[r] =
            (__uint128_t{edges[(trial + r * 3 + 7) % 16]} << 64) | edges[(trial + r * 7) % 16];
    }
    opt::GuestState reference;
    for (unsigned r = 0; r < 31; ++r) reference.slots[r].low = actual.cpu.x[r];
    for (unsigned r = 0; r < 32; ++r)
      reference.slots[32 + r] = {uint64_t(actual.cpu.v[r]), uint64_t(actual.cpu.v[r] >> 64)};
    reference.slots[31].low = actual.cpu.sp;
    reference.slots[opt::kNzcvSlot].low = actual.cpu.flags;
    reference.slots[opt::kFpcrSlot].low = actual.cpu.cached_fpcr;
    reference.slots[opt::kFpsrSlot].low = actual.cpu.emulated_fpsr;
    ASSERT_EQ(opt::Execute(*ir.region, reference, memory).status, opt::ExecuteStatus::kExit);
    expected.cpu = actual.cpu;
    expected.cpu.insn_addr = ToGuestAddr(words.data());
    for (unsigned steps = 0; expected.cpu.insn_addr >= ToGuestAddr(words.data()) &&
                             expected.cpu.insn_addr < ToGuestAddr(words.data() + words.size());
         ++steps) {
      ASSERT_LT(steps, 10000u);
      InterpretInsn(&expected);
    }
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
    for (unsigned r = 0; r < 31; ++r) EXPECT_EQ(reference.slots[r].low, expected.cpu.x[r]) << r;
    for (unsigned r = 0; r < 32; ++r) {
      EXPECT_EQ(reference.slots[32 + r].low, uint64_t(expected.cpu.v[r])) << r;
      EXPECT_EQ(reference.slots[32 + r].high, uint64_t(expected.cpu.v[r] >> 64)) << r;
    }
    EXPECT_EQ(reference.slots[31].low, expected.cpu.sp);
    EXPECT_EQ(reference.slots[opt::kNzcvSlot].low, expected.cpu.flags);
    EXPECT_EQ(reference.slots[opt::kFpcrSlot].low, expected.cpu.cached_fpcr);
    EXPECT_EQ(reference.slots[opt::kFpsrSlot].low, expected.cpu.emulated_fpsr);
    EXPECT_EQ(reference.pc, expected.cpu.insn_addr);
  }
}
// A function-level unit (LiteTranslateParams::unit_entries) entered at each
// of its entries runs exactly like the interpreter and the reference IR from
// that PC: a loop back to an earlier block, code after a RET reachable only
// through an entry, and an entry whose path loops back before it.
// Diagnostics measure a function-level unit without changing its code:
// every emitted byte is attributed, the further entry is one entry stub, and
// the IR nodes' inline bytes lie within the body.
TEST(UnifiedNativeTest, FunctionUnitDiagnosticsAttributeEveryByte) {
  InitHostEntries();
  const std::vector<uint32_t> words = {
      0x91000400,  // 0: add x0, x0, #1
      0xf9400026,  // 1: ldr x6, [x1]
      0xf1000442,  // 2: subs x2, x2, #1
      0x54ffffa1,  // 3: b.ne 0
      0x94000003,  // 4: bl 7
      0x8b020003,  // 5: add x3, x0, x2 (entry: the return point)
      0xd65f03c0,  // 6: ret
      0x91000884,  // 7: add x4, x4, #2
      0xd65f03c0,  // 8: ret
  };
  const GuestAddr pc = ToGuestAddr(words.data());
  const std::vector<GuestAddr> entries = {pc + 5 * 4};
  LiteTranslateParams p;
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  p.enable_unified_native = true;
  p.enable_forward_links = true;
  p.end_pc = pc + words.size() * 4;
  p.unit_entries = &entries;
  MachineCode plain, measured;
  auto a = TryLiteTranslateRegion(pc, &plain, p);
  TranslationDiagnostics d;
  p.diagnostics = &d;
  auto b = TryLiteTranslateRegion(pc, &measured, p);
  ASSERT_TRUE(std::get<0>(a));
  ASSERT_EQ(a, b);
  ASSERT_EQ(plain.install_size(), measured.install_size());
  EXPECT_EQ(memcmp(plain.AddrAs<uint8_t>(0), measured.AddrAs<uint8_t>(0), plain.install_size()), 0);
  ASSERT_EQ(d.units.size(), 1u);
  EXPECT_TRUE(d.units[0].complete);
  EXPECT_EQ(d.TotalBytes(), measured.install_size());
  EXPECT_EQ(d.pieces[size_t(CodeArea::kEntryStub)], 1u);
  EXPECT_GE(d.pieces[size_t(CodeArea::kRecovery)], 1u);  // The load.
  EXPECT_GE(d.pieces[size_t(CodeArea::kExit)], 2u);      // The call and the RETs.
  uint64_t body = 0, nodes = 0, dispatch = 0, moves = 0;
  for (uint64_t bytes : d.bytes[size_t(CodeArea::kBody)]) body += bytes;
  for (uint64_t bytes : d.node_bytes) nodes += bytes;
  for (const auto& area : d.bytes) {
    dispatch += area[size_t(CodeCost::kDispatch)];
    moves += area[size_t(CodeCost::kStateAccess)];
  }
  EXPECT_GT(nodes, 0u);
  EXPECT_LE(nodes, body);
  EXPECT_GT(dispatch, 0u);
  EXPECT_GT(moves, 0u);
  EXPECT_GT(d.bytes[size_t(CodeArea::kEntryStub)][size_t(CodeCost::kStateAccess)], 0u);
}

// A runtime operation more than 2 KiB past the start of a function-level unit
// (beyond addi.d's 12-bit immediate) still publishes its exact guest PC. It
// used to abort the AOT worker in the assembler (libthemis.so).
TEST(UnifiedNativeTest, FunctionUnitRuntimeOperationFarFromStart) {
  InitHostEntries();
  constexpr unsigned kAdds = 700;                  // 2800 bytes before the counter read.
  std::vector<uint32_t> words(kAdds, 0x91000421);  // add x1, x1, #1
  words.push_back(0xd53be049);                     // mrs x9, cntvct_el0
  words.push_back(0xd65f03c0);                     // ret
  const GuestAddr pc = ToGuestAddr(words.data());
  const std::vector<GuestAddr> entries;
  LiteTranslateParams p;
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  p.enable_unified_native = true;
  p.enable_forward_links = true;
  p.end_pc = pc + words.size() * 4;
  p.unit_entries = &entries;
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(pc, &code, p)));
  ScopedExecRegion exec(&code);
  ThreadState state{};
  state.cpu.insn_addr = pc;
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
  EXPECT_EQ(state.cpu.x[1], kAdds);
  EXPECT_NE(state.cpu.x[9], 0u);
  EXPECT_EQ(state.cpu.insn_addr, pc + (kAdds + 1) * 4);
}

TEST(UnifiedNativeTest, FunctionUnitEntriesMatchInterpreterAndReference) {
  InitHostEntries();
  const uint32_t kCbzX4Minus3 = 0xb4000000u | ((uint32_t(-3) & 0x7ffff) << 5) | 4;
  const std::vector<uint32_t> words = {
      0x91000400,    // 0: add x0, x0, #1
      0xf1000442,    // 1: subs x2, x2, #1
      0x54ffffc1,    // 2: b.ne 0
      0x8b020003,    // 3: add x3, x0, x2
      0xd65f03c0,    // 4: ret
      0x91000884,    // 5: add x4, x4, #2 (entry; follows a RET)
      kCbzX4Minus3,  // 6: cbz x4, 3
      0x9b007c85,    // 7: mul x5, x4, x0 (entry)
      0xd65f03c0,    // 8: ret
  };
  const GuestAddr pc = ToGuestAddr(words.data());
  const std::vector<GuestAddr> entries = {pc + 5 * 4, pc + 7 * 4};
  MachineCode code;
  TranslationMetrics m;
  LiteTranslateParams p;
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  p.enable_unified_native = true;
  p.enable_forward_links = true;
  p.metrics = &m;
  p.end_pc = pc + words.size() * 4;
  p.unit_entries = &entries;
  auto [ok, end] = TryLiteTranslateRegion(pc, &code, p);
  ASSERT_TRUE(ok);
  ASSERT_EQ(end, p.end_pc);
  ASSERT_EQ(m.unified_native_regions, 1u);
  ASSERT_EQ(code.entry_points().size(), 3u);
  EXPECT_EQ(code.entry_points()[0].guest_offset, 0u);
  EXPECT_EQ(code.entry_points()[0].host_offset, 0u);
  EXPECT_EQ(code.entry_points()[1].guest_offset, 5u * 4);
  EXPECT_EQ(code.entry_points()[2].guest_offset, 7u * 4);
  EXPECT_EQ(code.entry_points()[2].guest_size, 2u * 4);
  ScopedExecRegion exec(&code);
  auto ir = opt::BuildArm64Region(words, pc, 256, {}, entries);
  ASSERT_TRUE(ir.region);
  ASSERT_EQ(ir.region->entry_count, 3u);
  ASSERT_FALSE(opt::Verify(*ir.region));
  NoMemory memory;
  uint64_t seed = 0x5eed1234;
  for (unsigned trial = 0; trial < 96; ++trial) {
    SCOPED_TRACE(trial);
    const unsigned e = trial % 3;
    const GuestAddr entry = e ? entries[e - 1] : pc;
    ThreadState actual{}, expected{};
    for (auto& x : actual.cpu.x) x = Rand(seed);
    actual.cpu.x[2] = trial % 5 + 1;                                     // Loop count.
    actual.cpu.x[4] = (trial / 3) % 4 == 0 ? uint64_t(-2) : Rand(seed);  // cbz taken or not.
    actual.cpu.sp = Rand(seed);
    actual.cpu.flags = trial & 15;
    actual.cpu.cached_fpcr = 0x1000000;
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(seed)} << 64) | Rand(seed);
    opt::GuestState reference;
    for (unsigned r = 0; r < 31; ++r) reference.slots[r].low = actual.cpu.x[r];
    for (unsigned r = 0; r < 32; ++r)
      reference.slots[32 + r] = {uint64_t(actual.cpu.v[r]), uint64_t(actual.cpu.v[r] >> 64)};
    reference.slots[31].low = actual.cpu.sp;
    reference.slots[opt::kNzcvSlot].low = actual.cpu.flags;
    reference.slots[opt::kFpcrSlot].low = actual.cpu.cached_fpcr;
    reference.slots[opt::kFpsrSlot].low = actual.cpu.emulated_fpsr;
    ASSERT_EQ(opt::Execute(*ir.region, reference, memory, 10000, e).status,
              opt::ExecuteStatus::kExit);
    expected.cpu = actual.cpu;
    expected.cpu.insn_addr = entry;
    for (unsigned steps = 0; expected.cpu.insn_addr >= pc && expected.cpu.insn_addr < p.end_pc;
         ++steps) {
      ASSERT_LT(steps, 10000u);
      InterpretInsn(&expected);
    }
    actual.cpu.insn_addr = entry;
    SetResidence(actual, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(
        &actual, AsHostCode(exec.GetHostCodeAddr() + code.entry_points()[e].host_offset));
    Compare(actual.cpu, expected.cpu);
    for (unsigned r = 0; r < 31; ++r) EXPECT_EQ(reference.slots[r].low, expected.cpu.x[r]) << r;
    EXPECT_EQ(reference.slots[opt::kNzcvSlot].low, expected.cpu.flags);
    EXPECT_EQ(reference.pc, expected.cpu.insn_addr);
  }
}

TEST(UnifiedNativeTest, DivideAndWideMultiplyExtremeInputsAndAliases) {
  for (uint32_t opcode :
       {0x1ac00800u, 0x1ac00c00u, 0x9ac00800u, 0x9ac00c00u, 0x9b407c00u, 0x9bc07c00u})
    for (unsigned rd : {0u, 1u, 2u, 31u})
      for (unsigned rn : {0u, 2u, 31u})
        for (unsigned rm : {1u, 2u, 31u}) {
          uint32_t op = opcode | (rm << 16) | (rn << 5) | rd;
          // A live flag owner must also survive the new integer instructions.
          Differential({0xeb01001f, op, 0x9a810007, 0x910004e7}, 64);
        }
  for (uint32_t opcode : {0x9b200000u, 0x9b208000u, 0x9ba00000u, 0x9ba08000u})
    for (unsigned ra : {0u, 1u, 2u, 31u})
      for (unsigned rd : {0u, 1u, 2u, 31u}) {
        uint32_t op = opcode | (1u << 16) | (ra << 10) | rd;
        Differential({0x9100054a, op, 0x9100054a, 0x9100054a}, 128);
      }
}
TEST(UnifiedNativeTest, UnaryBitOperationsAndPcAddresses) {
  for (unsigned width : {32u, 64u})
    for (unsigned op = 0; op <= 5; ++op) {
      if (width == 32 && op == 3) continue;
      for (unsigned rn : {0u, 1u, 2u, 31u})
        for (unsigned rd : {0u, 1u, 31u}) {
          uint32_t insn = (width == 64 ? 0xdac00000u : 0x5ac00000u) | (op << 10) | (rn << 5) | rd;
          Differential({0x9100054a, insn, 0x9100054a, 0x9100054a}, 128);
        }
    }
  for (bool page : {false, true})
    for (int offset : {0, 1, -1, 1048575, -1048576}) {
      uint32_t imm = uint32_t(offset) & 0x1fffff;
      uint32_t op = (page ? 0x90000000u : 0x10000000u) | ((imm & 3) << 29) | ((imm >> 2) << 5);
      Differential({op, op | 1, op | 31, 0x91000421}, 32);
      std::vector<uint32_t> words{op, op | 1, op | 31, 0x91000421};
      MachineCode code;
      TranslationMetrics m;
      Compile(words, code, m);
      ScopedExecRegion exec(&code);
      // Execute the same generated code with a guest root on a different page
      // and page offset. ADRP must derive its page from the current guest PC.
      // With pc_relative_addresses, generated code runs only at the page
      // offset it was translated for (as AOT units and persistent JIT records
      // do), and the page comes from that offset.
      void* relocated =
          mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
      ASSERT_NE(relocated, MAP_FAILED);
      const size_t page_offset =
          TestPcRelativeAddresses() ? ToGuestAddr(words.data()) & 4095 : 4076;
      auto* guest = reinterpret_cast<uint32_t*>(static_cast<char*>(relocated) + page_offset);
      std::copy(words.begin(), words.end(), guest);
      ThreadState actual{}, expected{};
      actual.cpu.insn_addr = ToGuestAddr(guest);
      expected.cpu = actual.cpu;
      for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
      SetResidence(actual, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&actual, AsHostCode(exec.GetHostCodeAddr()));
      Compare(actual.cpu, expected.cpu);
      ASSERT_EQ(munmap(relocated, 8192), 0);
    }
  for (uint32_t invalid : {0x5ac00c00u, 0xdac01800u, 0x1b407c00u, 0x5ac10800u})
    EXPECT_FALSE(opt::SupportsArm64(invalid, 0x4000));
}
TEST(UnifiedNativeTest, CallsAndIndirectBranchesReadTargetsBeforeLinkUpdate) {
  for (uint32_t opcode : {0xd61f0000u, 0xd63f0000u, 0xd65f0000u})
    for (unsigned rn : {0u, 1u, 2u, 30u, 31u}) {
      uint32_t branch = opcode | (rn << 5);
      Differential({0x91000442, 0xb10004c6, 0x9100054a, branch}, 128);
    }
  Differential({0x91000442, 0xb10004c6, 0x9100054a, 0x94000004}, 128);
  // An internal BL records a relocatable return PC and carries dirty state.
  Differential({0x94000002, 0x91000442, 0x910004c6, 0x9100054a}, 128);
}
TEST(UnifiedNativeTest, IndirectTargetSurvivesSpillsAndLinkMaterialization) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 31; ++r) words.push_back(0x91000000u | ((r + 1) << 10) | (r << 5) | r);
  words.push_back(0xd63f03c0);  // blr x30, target must be captured before overwriting LR
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  ASSERT_GT(m.unified_native_spills, 0u);
  Differential(words, 128);
}
TEST(UnifiedNativeTest, IndirectDispatchUsesLiveCacheAndHonorsPendingSignals) {
  static std::vector<uint32_t> target{0x91000400, 0x91000400, 0x91000400, 0x91000400};
  std::vector<uint32_t> caller{0x91000400, 0x91000400, 0x91000400, 0xd63f00a0};  // blr x5
  auto* cache = TranslationCache::GetInstance();
  const auto pc = ToGuestAddr(target.data());
  cache->InvalidateGuestRange(pc, pc + target.size() * 4);
  LiteTranslateParams p;
  p.enable_unified_native = true;
  p.enable_integer_ir = true;
  p.allow_dispatch = true;
  p.end_pc = ToGuestAddr(caller.data() + caller.size());
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryUnifiedNative(ToGuestAddr(caller.data()), &code, p)));
  ScopedExecRegion exec(&code);
  for (unsigned increment : {1u, 2u}) {
    SCOPED_TRACE(increment);
    // Keep each publication independent of a prior test iteration.
    cache->InvalidateGuestRange(pc, pc + target.size() * 4);
    for (auto& word : target) word = 0x91000000u | (increment << 10);
    MachineCode child;
    TranslationMetrics m;
    Compile(target, child, m);
    ScopedExecRegion child_exec(&child);
    auto* entry = cache->AddAndLockForTranslation(pc, 0);
    ASSERT_NE(entry, nullptr);
    cache->SetTranslatedAndUnlock(
        pc,
        entry,
        target.size() * 4,
        GuestCodeEntry::Kind::kLiteOptimized,
        {child_exec.GetHostCodeAddr(), static_cast<uint32_t>(child.install_size())});
    for (bool pending : {false, true})
      for (uint64_t tag : {uint64_t{0}, uint64_t{0xab00000000000000ULL}}) {
        ThreadState state{};
        state.cpu.x[5] = pc | tag;
        state.cpu.flags = 13;
        if (pending) state.pending_signals_status.store(kPendingSignalsPresent);
        ExecuteNative(exec.GetHostCodeAddr(), caller, state);
        EXPECT_EQ(state.cpu.x[0], pending ? 3u : 3u + 4 * increment);
        EXPECT_EQ(state.cpu.x[30], ToGuestAddr(caller.data() + caller.size()));
        EXPECT_EQ(state.cpu.insn_addr, (pc | tag) + (pending ? 0 : 16));
        EXPECT_EQ(state.cpu.flags, 13u);
      }
    EXPECT_TRUE(cache->InvalidateGuestRange(pc, pc + target.size() * 4));
    // Replace the invalidated slot with the normal stop sentinel. This proves
    // the caller reloads the live slot without depending on the process-wide
    // interpreter mode or executing past this four-word private fixture.
    ASSERT_TRUE(cache->SetStop(pc));
    ThreadState invalidated{};
    invalidated.cpu.x[5] = pc;
    ExecuteNative(exec.GetHostCodeAddr(), caller, invalidated);
    EXPECT_EQ(invalidated.cpu.x[0], 3u);
    EXPECT_EQ(invalidated.cpu.insn_addr, pc);
    cache->TestingClearStop(pc);
  }
}
TEST(UnifiedNativeTest, ForwardExitsSkipThePendingSignalPoll) {
  // [0, 4): target below the caller; [4, 8): caller ending in B; [8, 12):
  // target above it. Each target adds 1 to x0 four times.
  static std::vector<uint32_t> words(12, 0x91000400);
  auto* cache = TranslationCache::GetInstance();
  const auto base = ToGuestAddr(words.data());
  const GuestAddr below = base, caller = base + 16, above = base + 32;
  cache->InvalidateGuestRange(base, base + words.size() * 4);
  std::vector<std::unique_ptr<ScopedExecRegion>> targets;
  std::vector<MachineCode> codes(2);
  for (unsigned i = 0; i < 2; ++i) {
    const GuestAddr pc = i ? above : below;
    std::vector<uint32_t> body(4, 0x91000400);
    TranslationMetrics m;
    // Compile translates its own copy; the published code only adds and exits.
    Compile(body, codes[i], m);
    targets.push_back(std::make_unique<ScopedExecRegion>(&codes[i]));
    auto* entry = cache->AddAndLockForTranslation(pc, 0);
    ASSERT_NE(entry, nullptr);
    cache->SetTranslatedAndUnlock(
        pc,
        entry,
        16,
        GuestCodeEntry::Kind::kLiteOptimized,
        {targets.back()->GetHostCodeAddr(), static_cast<uint32_t>(codes[i].install_size())});
  }
  for (bool forward : {false, true})
    for (bool skip : {false, true}) {
      SCOPED_TRACE(testing::Message() << "forward " << forward << " skip " << skip);
      // b +8 (to `above`) or b -28 (to `below`) from the caller's last word.
      words[7] = forward ? 0x14000001 : 0x17fffff9;
      LiteTranslateParams p;
      p.enable_unified_native = true;
      p.enable_integer_ir = true;
      p.allow_dispatch = true;
      p.enable_forward_exit_no_poll = skip;
      p.end_pc = caller + 16;
      MachineCode code;
      ASSERT_TRUE(std::get<0>(TryUnifiedNative(caller, &code, p)));
      ScopedExecRegion exec(&code);
      const GuestAddr target = forward ? above : below;
      const bool runs = forward && skip;
      ThreadState state{};
      state.pending_signals_status.store(kPendingSignalsPresent);
      // Exits address guest PCs relative to the entry PC: enter at the caller.
      state.cpu.insn_addr = caller;
      SetResidence(state, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      // Without the poll the target runs, and stops at its own end (the
      // published code was compiled without dispatch).
      EXPECT_EQ(state.cpu.x[0], runs ? 7u : 3u);
      EXPECT_EQ(state.cpu.insn_addr, runs ? target + 16 : target);
    }
  EXPECT_TRUE(cache->InvalidateGuestRange(base, base + words.size() * 4));
}
TEST(UnifiedNativeTest, ShortDispatchWordsAddressTheSlot) {
  // lu12i.w/ori/lu32i.d/lu52i.d $t0, then ld.d $t0, $t0, 0 and jirl $zero, $t0, 0.
  const uint32_t exit[6] = {
      0x1400'000c, 0x0380'018c, 0x1600'000c, 0x0300'018c, 0x28c0'018c, 0x4c00'0180};
  const struct {
    uint64_t slot;
    bool shortened;
  } cases[] = {
      {0x7ff4'4171'7980, true},
      {0x7ff4'4171'7800, true},  // negative low 12 bits
      {0x7ff4'4171'77f8, true},
      {0x0000'0000'1000, true},
      {0x7fff'ffff'f7f8, true},  // bit 31 set: lu12i.w sign-extends it
      {0x0007'ffff'fff7'f7f8, true},
      {0x0007'ffff'ffff'f7f8, true},  // largest: rounded address below 2^51
      {0x0007'ffff'ffff'f800, false},
      {0xffff'ffff'ffff'f000, false},
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(testing::Message() << std::hex << c.slot);
    MachineCode code;
    code.AddSequence(exit, 6);
    code.AddDispatchSlotLoad(0, c.slot);
    uint32_t words[4];
    ASSERT_EQ(code.ShortDispatchWords(0, words), c.shortened);
    if (!c.shortened) continue;
    EXPECT_EQ(words[0] & 0xfe00'001fu, 0x1400'000cu);  // lu12i.w $t0
    EXPECT_EQ(words[1] & 0xfe00'001fu, 0x1600'000cu);  // lu32i.d $t0
    EXPECT_EQ(words[2] & ~(0xfffu << 10), 0x28c0'018cu);
    EXPECT_EQ(words[3], 0x4c00'0180u);
    // Execute the encodings as the hardware does.
    // lu12i.w: sign-extended si20 << 12. lu32i.d: bits 63:32 = sign-extended si20.
    const int64_t high = static_cast<int32_t>(words[0] << 7) >> 12;
    const int64_t middle = static_cast<int32_t>(words[1] << 7) >> 12;
    uint64_t t0 = static_cast<uint64_t>(high * 4096);
    t0 = (t0 & 0xffff'ffffu) | (static_cast<uint64_t>(middle) << 32);
    const int64_t low = static_cast<int32_t>(words[2] << 10) >> 20;
    EXPECT_EQ(t0 + low, c.slot);
  }
  // Anything but the expected exit stays a Li.
  for (int word : {0, 4, 5}) {
    uint32_t other[6];
    memcpy(other, exit, sizeof(other));
    other[word] ^= 1;  // $t0 -> $t1
    MachineCode code;
    code.AddSequence(other, 6);
    code.AddDispatchSlotLoad(0, 0x7ff4'4171'7980);
    uint32_t words[4];
    EXPECT_FALSE(code.ShortDispatchWords(0, words));
  }
}
TEST(UnifiedNativeTest, ShortDispatchExitsReachTheirTarget) {
  // [0, 4): three adds and B to [4, 8); [4, 8) published: four adds.
  static std::vector<uint32_t> words(8, 0x91000400);
  words[3] = 0x14000001;
  auto* cache = TranslationCache::GetInstance();
  const auto base = ToGuestAddr(words.data());
  const GuestAddr target = base + 16;
  cache->InvalidateGuestRange(base, base + words.size() * 4);
  const bool enabled = MachineCode::short_dispatch_enabled();
  MachineCode target_code;
  TranslationMetrics m;
  Compile(std::vector<uint32_t>(4, 0x91000400), target_code, m);
  ScopedExecRegion target_exec(&target_code);
  auto* entry = cache->AddAndLockForTranslation(target, 0);
  ASSERT_NE(entry, nullptr);
  cache->SetTranslatedAndUnlock(
      target,
      entry,
      16,
      GuestCodeEntry::Kind::kLiteOptimized,
      {target_exec.GetHostCodeAddr(), static_cast<uint32_t>(target_code.install_size())});
  for (bool unified : {false, true})
    for (bool shortened : {false, true}) {
      SCOPED_TRACE(testing::Message() << "unified " << unified << " short " << shortened);
      MachineCode::EnableShortDispatch(shortened);
      LiteTranslateParams p;
      p.enable_unified_native = unified;
      p.enable_integer_ir = unified;
      p.allow_dispatch = true;
      p.end_pc = base + 16;
      MachineCode code;
      ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(base, &code, p)));
      ASSERT_FALSE(code.dispatch_slot_loads().empty());
      const auto before = MachineCode::short_dispatch_stats();
      ScopedExecRegion exec(&code);
      const auto after = MachineCode::short_dispatch_stats();
      EXPECT_EQ(after.rewritten - before.rewritten,
                shortened ? code.dispatch_slot_loads().size() : 0);
      EXPECT_EQ(after.rejected, before.rejected);
      // The second word is lu32i.d once shortened, the Li's ori otherwise.
      const auto* installed = exec.get<uint32_t>();
      const uint32_t second = installed[code.dispatch_slot_loads()[0].offset / 4 + 1];
      EXPECT_EQ((second & 0xfe00'001fu) == 0x1600'000cu, shortened);
      ThreadState state{};
      state.cpu.insn_addr = base;
      SetResidence(state, kOutsideGeneratedCode);
      berberis_RunGeneratedCode(&state, AsHostCode(exec.GetHostCodeAddr()));
      EXPECT_EQ(state.cpu.x[0], 7u);
      EXPECT_EQ(state.cpu.insn_addr, target + 16);
    }
  MachineCode::EnableShortDispatch(enabled);
  EXPECT_TRUE(cache->InvalidateGuestRange(base, base + words.size() * 4));
}
TEST(UnifiedNativeTest, BarriersAndNzcvSystemAccessPreserveExactState) {
  for (unsigned option = 0; option < 16; ++option) {
    Differential({0x91000400,
                  0xd503309fu | (option << 8),
                  0xd50330bfu | (option << 8),
                  0xd50330dfu | (option << 8)},
                 64);
  }
  for (unsigned source : {0u, 1u, 2u, 31u})
    for (unsigned cc = 0; cc < 16; ++cc) {
      // The MSR overwrites prior LBT flags; CSEL must not reuse their owner.
      Differential({0xeb01001f, 0xd51b4200u | source, 0x9a810004u | (cc << 12), 0xd53b4203}, 128);
    }
  Differential({0xd51b421f, 0xd53b421f, 0xd53b4201, 0xd503201f}, 64);
}
TEST(UnifiedNativeTest, RandomIntegerProgramsMatchIndependentInterpreter) {
  uint64_t seed = 0x8734244a12;
  for (unsigned program = 0; program < 200; ++program) {
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 48; ++i) {
      auto bits = Rand(seed);
      unsigned rd = bits & 31, rn = (bits >> 5) & 31, rm = (bits >> 10) & 31;
      uint32_t wide = (bits & (1u << 15)) ? 0x80000000 : 0,
               sub = (bits & (1u << 16)) ? 0x40000000 : 0;
      if (i % 3 == 0)
        words.push_back(wide | 0x52800000u | (((bits >> 20) & 0xffff) << 5) | rd);
      else if (i % 3 == 1)
        words.push_back(wide | sub | 0x0b000000u | (rm << 16) | (rn << 5) | rd);
      else
        words.push_back(wide | sub | 0x11000000u | (((bits >> 20) & 4095) << 10) | (rn << 5) | rd);
    }
    SCOPED_TRACE(program);
    Differential(words, 8);
  }
}
TEST(UnifiedNativeTest, FlagArithmeticCarryAndExtendedOperands) {
  for (unsigned wide = 0; wide < 2; ++wide)
    for (unsigned sub = 0; sub < 2; ++sub) {
      uint32_t sf = wide << 31, op = sub << 30;
      for (unsigned flag = 0; flag < 2; ++flag) {
        const uint32_t carry = sf | op | (flag << 29) | 0x1a010002u;
        // Exercise all operand extremes and both input carry states, then consume
        // generated flags before subsequent writes can hide a wrong result.
        Differential({carry, 0x9a9f37e3, carry ^ 3, 0x9a9f77e4}, 1024);
        for (unsigned extend = 0; extend < 8; ++extend)
          for (unsigned shift : {0u, 1u, 4u}) {
            uint32_t code = sf | op | (flag << 29) | 0x0b210000u | (extend << 13) | (shift << 10);
            Differential({code | 2, code | 0, code | (31 << 5) | 31, 0x9a9f37e3}, 64);
          }
      }
      for (unsigned kind = 0; kind < 3; ++kind)
        for (unsigned shift : {0u, 1u, 31u, wide ? 63u : 7u}) {
          uint32_t code = sf | op | 0x2b010000u | (kind << 22) | (shift << 10);
          Differential({code | 2, 0x9a9f37e3, code | 31, 0x9a9f77e4}, 128);
        }
      for (unsigned imm : {0u, 1u, 4095u})
        for (unsigned shift : {0u, 1u}) {
          uint32_t code = sf | op | 0x31000000u | (shift << 22) | (imm << 10);
          Differential({code | 2, code | (31 << 5) | 31, 0x9a9f37e3, code | 0}, 128);
        }
    }
}
TEST(UnifiedNativeTest, SoftwareFlagLoweringWithoutLbt) {
  for (unsigned wide = 0; wide < 2; ++wide)
    for (unsigned sub = 0; sub < 2; ++sub) {
      const uint32_t code = (wide << 31) | (sub << 30) | 0x2b010000u;
      Differential({code | 2, 0x9a9f37e3, code | 31, 0x9a9f77e4}, 1024, false);
      const uint32_t compare = (wide << 31) | (sub << 30) | 0x3a41000fu;
      Differential({compare, 0x9a9f37e3, compare | 0x800, 0x9a9f77e4}, 128, false);
    }
}
TEST(UnifiedNativeTest, LogicalFlagsAndZeroRegister) {
  for (unsigned wide = 0; wide < 2; ++wide)
    for (unsigned invert = 0; invert < 2; ++invert)
      for (unsigned shift = 0; shift < 4; ++shift) {
        uint32_t code = (wide << 31) | 0x6a010000u | (invert << 21) | (shift << 22) | (7 << 10);
        Differential({code | 2, 0x9a9f37e3, code | 31, 0x9a9f77e4}, 128);
      }
  Differential({0xf2401c02, 0x9a9f37e3, 0x72001c1f, 0x9a9f77e4}, 128);
}
TEST(UnifiedNativeTest, ConditionalSelectCompareAndAllConditions) {
  for (unsigned wide = 0; wide < 2; ++wide)
    for (unsigned cc = 0; cc < 16; ++cc) {
      for (unsigned op = 0; op < 4; ++op) {
        uint32_t code =
            (wide << 31) | 0x1a810000u | (cc << 12) | ((op >> 1) << 30) | ((op & 1) << 10);
        Differential({code | 2, code | 0, code | 33, code | 31}, 256);
      }
      for (unsigned sub = 0; sub < 2; ++sub)
        for (unsigned immediate = 0; immediate < 2; ++immediate)
          for (unsigned nzcv = 0; nzcv < 16; ++nzcv) {
            uint32_t code =
                (wide << 31) | (sub << 30) | 0x3a410000u | (cc << 12) | (immediate << 11) | nzcv;
            Differential({code, 0x9a9f37e3, code | (31 << 5), 0x9a9f77e4}, 32);
          }
    }
}
TEST(UnifiedNativeTest, ConditionsUseTheirOwnFlagsAcrossHardwareAndSoftwareWriters) {
  for (bool lbt : {false, true})
    for (unsigned wide = 0; wide < 2; ++wide)
      for (unsigned sub = 0; sub < 2; ++sub)
        for (unsigned cc = 0; cc < 16; ++cc) {
          uint32_t arithmetic = (wide << 31) | (sub << 30) | 0x2b010002u;
          uint32_t select = (wide << 31) | 0x1a810000u | (cc << 12);
          uint32_t logical = (wide << 31) | 0x6a01001fu;
          uint32_t compare = (wide << 31) | 0x7a410000u | (cc << 12) | (15 - cc);
          Differential(
              {arithmetic, select | 3, logical, select | 4, compare, select | 5}, 256, lbt);
          // The join has two flag producers. Its first instruction cannot
          // assume the last producer encountered in code-emission order ran.
          Differential({0xb4000068, arithmetic, 0x14000002, logical, select | 3}, 128, lbt);
        }
}
TEST(UnifiedNativeTest, ConditionReuseControlsAndFlagPreservingSpans) {
  for (bool reuse : {false, true})
    for (bool spans : {false, true})
      for (unsigned cc = 0; cc < 16; ++cc) {
        uint32_t select = 0x9a810000u | (cc << 12);
        Differential({0xeb01001f, 0x910004e7, select | 3, select | 4}, 256, true, reuse, spans);
      }
}
TEST(UnifiedNativeTest, FlagAndBitBranchesAcrossJoinsAndLoops) {
  for (unsigned cc = 0; cc < 16; ++cc)
    Differential({0x54000060u | cc, 0x91000400, 0x14000002, 0xd1000400, 0x8b000021}, 256);
  for (unsigned bit = 0; bit < 64; ++bit)
    for (unsigned nonzero = 0; nonzero < 2; ++nonzero) {
      uint32_t branch = 0x36000060u | ((bit >> 5) << 31) | ((bit & 31) << 19) | (nonzero << 24);
      Differential({branch, 0x91000400, 0x14000002, 0xd1000400, 0x8b000021}, 128);
    }
  // SUBS x9,x9,#1; B.NE backedge, including the root-block entry edge.
  Differential({0x91000400, 0x91000421, 0xf1000529, 0x54ffffa1}, 128);
  // Two predecessors produce different flag values, consumed at the join.
  Differential({0xb4000068, 0xb1000402, 0x14000002, 0xf1000402, 0x9a9f37e3}, 128);
}
TEST(UnifiedNativeTest, OverwrittenPureFlagCalculationsAreNotEmitted) {
  std::vector<uint32_t> repeated{0xab01001f, 0xab01001f, 0xab01001f, 0xab010002};
  std::vector<uint32_t> minimal{0xd280001f, 0xd280001f, 0xd280001f, 0xab010002};
  MachineCode a, b;
  TranslationMetrics ma, mb;
  Compile(repeated, a, ma);
  Compile(minimal, b, mb);
  EXPECT_EQ(a.install_size(), b.install_size());
  Differential(repeated, 128);
}
TEST(UnifiedNativeTest, MoveWideDiamondsLoopsAndUnchangedState) {
  Differential({0x910003ff,
                0x110007ff,
                0x910007e3,
                0x8b03007f,
                0x528001e4,
                0x92800005,
                0xf2e12345,
                0x72824685},
               64);
  Differential({0xb4000068, 0x91000400, 0x14000002, 0xd1000400, 0x8b000021}, 64);
  Differential({0x91000400, 0x91000421, 0xd1000529, Cbnz(9, -3)}, 32);
  Differential({0xd2800069,
                0xd280004a,
                0x8b1f0002,
                0x8b1f0020,
                0x8b1f0041,
                0xd100054a,
                Cbnz(10, -4),
                0xd1000529,
                Cbnz(9, -7)},
               32);
}
std::vector<uint32_t> Pressure(bool fault) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x91000400u | (r << 5) | r);
  if (fault) words.push_back(0xf9400380);  // ldr x0,[x28], old x0 must survive fault.
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x8b000000u | (r << 16) | (25u << 5) | 25);
  return words;
}
TEST(UnifiedNativeTest, ShiftedLogicalArithmeticAndVariableShifts) {
  for (unsigned wide = 0; wide < 2; ++wide)
    for (unsigned kind = 0; kind < 4; ++kind)
      for (unsigned amount : {0u, 1u, 15u, 31u, wide ? 63u : 7u}) {
        for (unsigned opc = 0; opc < 3; ++opc)
          for (unsigned invert = 0; invert < 2; ++invert) {
            uint32_t base = (wide << 31) | 0x0a000000u | (opc << 29) | (kind << 22) |
                            (invert << 21) | (1u << 16) | (amount << 10);
            Differential({base | 2, base | 0, base | 33, base | 31}, 16);
          }
        if (kind < 3)
          for (unsigned sub = 0; sub < 2; ++sub) {
            uint32_t base = (wide << 31) | (sub << 30) | 0x0b000000u | (kind << 22) | (1u << 16) |
                            (amount << 10);
            Differential({base | 2, base | 0, base | 33, base | 31}, 16);
          }
        uint32_t variable = (wide << 31) | 0x1ac02000u | (kind << 10) | (1u << 16);
        Differential({variable | 2, variable | 0, variable | 33, variable | 31}, 16);
      }
}
TEST(UnifiedNativeTest, LogicalImmediateEncodingMatrix) {
  for (unsigned wide = 0; wide < 2; ++wide)
    for (unsigned n = 0; n <= wide; ++n)
      for (unsigned imms = 0; imms < 64; ++imms)
        for (unsigned immr : {0u, 1u, 7u, 15u, 31u, 63u}) {
          const unsigned pattern = (n << 6) | ((~imms) & 63);
          unsigned len = 0;
          for (unsigned p = pattern; p > 1; p >>= 1) ++len;
          const bool valid = len >= 1 && (imms & ((1u << len) - 1)) != ((1u << len) - 1);
          for (unsigned opc = 0; opc < 3; ++opc) {
            uint32_t code =
                (wide << 31) | (opc << 29) | 0x12000000u | (n << 22) | (immr << 16) | (imms << 10);
            ASSERT_EQ(opt::SupportsArm64(code, 0x1000), valid);
            if (valid) Differential({code | 2, code | 0, code | 33, code | 31}, 8);
          }
        }
}
TEST(UnifiedNativeTest, BitfieldsExtractAndMultiplyAliases) {
  for (unsigned wide = 0; wide < 2; ++wide) {
    unsigned width = wide ? 64 : 32;
    for (unsigned r = 0; r < width; ++r)
      for (unsigned s = 0; s < width; ++s)
        for (unsigned opc = 0; opc < 3; ++opc) {
          uint32_t code =
              (wide << 31) | (opc << 29) | 0x13000000u | (wide << 22) | (r << 16) | (s << 10);
          Differential({code | 2, code | 0, code | 33, code | 31}, 4);
        }
    for (unsigned amount = 0; amount < width; ++amount) {
      uint32_t code = (wide << 31) | (wide << 22) | 0x13800000u | (1u << 16) | (amount << 10);
      Differential({code | 2, code | 0, code | 33, code | 31}, 8);
    }
    for (unsigned sub = 0; sub < 2; ++sub)
      for (unsigned ra : {0u, 1u, 2u, 31u}) {
        uint32_t code = (wide << 31) | 0x1b000000u | (sub << 15) | (1u << 16) | (ra << 10);
        Differential({code | 2, code | 0, code | 33, code | 31}, 16);
      }
  }
}
TEST(UnifiedNativeTest, InvalidEncodingsRemainRejected) {
  for (uint32_t word : {0x0b008000u,
                        0x0bc00000u,
                        0x0a008000u,
                        0x12400000u,
                        0x13808000u,
                        0x13c00000u,
                        0xf8a00800u,  // Reserved prefetch register extension.
                        0xb9c00000u,
                        0x38200800u})
    EXPECT_FALSE(opt::SupportsArm64(word, 0x1000)) << std::hex << word;
}
TEST(UnifiedNativeTest, MixedPureOperationsPreserveSnapshotLiveAndSpilledValues) {
  uint64_t seed = 0x713984aef;
  for (unsigned program = 0; program < 200; ++program) {
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 48; ++i) {
      uint64_t r = Rand(seed);
      unsigned wide = (r >> 15) & 1, width = wide ? 64 : 32;
      uint32_t operands = (r & 31) | (((r >> 5) & 31) << 5) | (((r >> 10) & 31) << 16);
      uint32_t code;
      switch (i % 5) {
        case 0:
          code = 0x0a000000u | (((r >> 20) % 3) << 29) | (((r >> 22) & 3) << 22) |
                 (((r >> 24) & 1) << 21) | (((r >> 25) & (width - 1)) << 10) | operands;
          break;
        case 1:
          code = 0x0b000000u | (((r >> 20) & 1) << 30) | (((r >> 22) % 3) << 22) |
                 (((r >> 25) & (width - 1)) << 10) | operands;
          break;
        case 2:
          code = 0x1b000000u | (((r >> 20) & 1) << 15) | (((r >> 25) & 31) << 10) | operands;
          break;
        case 3:
          code = 0x1ac02000u | (((r >> 22) & 3) << 10) | operands;
          break;
        default:
          code = 0x13000000u | (((r >> 20) % 3) << 29) | (wide << 22) |
                 (((r >> 25) & (width - 1)) << 16) | (((r >> 32) & (width - 1)) << 10) |
                 (operands & 1023);
          break;
      }
      words.push_back(code | (wide << 31));
    }
    Differential(words, 8);
  }
}
// berberis.home_values: registers the region never changes (here x26..x30,
// LR read by the return) stay in their homes when spilled and are not written
// back at exits; the results still match the interpreter, with less code.
TEST(UnifiedNativeTest, HomeValuesMatchTheInterpreterWithLessCode) {
  auto words = Pressure(false);
  words.push_back(0xd65f03c0);  // ret
  uint32_t sizes[2];
  for (bool home : {false, true}) {
    SCOPED_TRACE(home);
    g_home_values = home;
    MachineCode code;
    TranslationMetrics m;
    Compile(words, code, m);
    sizes[home] = code.install_size();
    Differential(words, 32);
  }
  g_home_values.reset();
  EXPECT_LT(sizes[1], sizes[0]);
}
TEST(UnifiedNativeTest, RealSpillsPreserveAllLiveValues) {
  auto words = Pressure(false);
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  ASSERT_GT(m.unified_native_spills, 0u);
  Differential(words, 64);
}
thread_local ThreadState* active;
volatile sig_atomic_t fault_seen = 0;
void Fault(int sig, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  const uintptr_t pc = uc->uc_mcontext.sc_pc;
  // A data-driven target (berberis.data_recovery) restores the state here.
  auto recovery = ResolveRecovery(FindRecoveryCode(pc, active), pc, uc, active);
  if (!recovery) _exit(128 + sig);
  fault_seen = 1;
  uc->uc_mcontext.sc_pc = recovery;
}
// berberis.data_recovery: the signal handler applies a record of the code's
// table instead of running a cold stub. Both must leave the same guest state,
// with values in host registers, spills, vector registers and flags, also
// after FP work that owns the host FP environment; the table needs less code.
TEST(UnifiedNativeTest, DataRecoveryMatchesStubRecovery) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  // The words, and the code size with the table against the stubs: one
  // fault-only point keeps its stub (kSame); more share a table (kSmaller). A
  // Q load is one access or two, depending on the host's unaligned support.
  enum Size { kSame, kSmaller, kAny };
  const std::vector<std::pair<std::vector<uint32_t>, Size>> programs{
      {Pressure(true), kSame},
      {{
           0x4ee18400,  // add v0.2d, v0.2d, v1.2d
           0x4ee28421,  // add v1.2d, v1.2d, v2.2d
           0xb1000463,  // adds x3, x3, #1
           0x3dc00384,  // ldr q4, [x28] (faults)
           0x4ee18405,  // add v5.2d, v0.2d, v1.2d
           0x8b030005,  // add x5, x0, x3
       },
       kAny},
      {{
           0x1e612800,  // fadd d0, d0, d1
           0xb1000463,  // adds x3, x3, #1
           0x91000421,  // add x1, x1, #1
           0xf9400380,  // ldr x0, [x28] (faults)
           0x8b030021,  // add x1, x1, x3
           0x1e612800,  // fadd d0, d0, d1
       },
       kSame},
      {{
           0x91000442,  // add x2, x2, #1
           0xb1000463,  // adds x3, x3, #1
           0xf9400380,  // ldr x0, [x28] (faults)
           0xf9400781,  // ldr x1, [x28, #8]
           0xf9000b82,  // str x2, [x28, #16]
           0x3dc00b84,  // ldr q4, [x28, #32]
           0x8b010005,  // add x5, x0, x1
       },
       kSmaller},
  };
  for (const auto& [words, size] : programs) {
    SCOPED_TRACE(words.size());
    CPUState results[2];
    uint32_t sizes[2];
    for (bool data : {false, true}) {
      g_data_recovery = data;
      MachineCode code;
      TranslationMetrics m;
      Compile(words, code, m);
      sizes[data] = code.install_size();
      auto installed = GetDefaultCodePoolInstance()->Add(&code);
      ASSERT_NE(installed, kNullHostCodeAddr);
      ThreadState state{};
      for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1000 + 3 * r;
      state.cpu.x[28] = ToGuestAddr(bad);
      state.cpu.flags = 9;
      for (unsigned v = 0; v < 32; ++v)
        state.cpu.v[v] = (__uint128_t{0x0102030405060708u + v} << 64) | (0x1111 * (v + 1));
      active = &state;
      fault_seen = 0;
      ExecuteNative(installed, words, state);
      EXPECT_EQ(fault_seen, 1);
      results[data] = state.cpu;
    }
    g_data_recovery.reset();
    Compare(results[0], results[1]);
    if (size == kSmaller) EXPECT_LT(sizes[1], sizes[0]);
    if (size == kSame) EXPECT_EQ(sizes[1], sizes[0]);
  }
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(bad, 4096), 0);
}
// berberis.lazy_fp_upper: a fault while scalar results and S/D loads keep
// stale upper parts in their registers. Stub and table recovery both write
// those registers to the guest state with the upper parts clear, as without
// the switch (one access keeps its stub, five share a table). Stubs clear
// the registers themselves, so they get larger.
TEST(UnifiedNativeTest, LazyFpUpperRecoveryClearsStaleUpperParts) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  alignas(16) static uint8_t buffer[64];
  for (unsigned i = 0; i < sizeof(buffer); ++i) buffer[i] = uint8_t(0x3f + 7 * i);
  const std::vector<std::vector<uint32_t>> programs{
      {
          0x1e620820,  // fmul d0, d1, d2
          0x1e612803,  // fadd d3, d0, d1
          0xf9400385,  // ldr x5, [x28] (faults)
          0x1e632804,  // fadd d4, d0, d3
      },
      {
          0xfd400360,  // ldr d0, [x27]
          0xbd401b65,  // ldr s5, [x27, #24]
          0x1e230841,  // fmul s1, s2, s3
          0x1e602804,  // fadd d4, d0, d0
          0xf9400385,  // ldr x5, [x28] (faults)
          0xf9400766,  // ldr x6, [x27, #8]
          0xfd000b64,  // str d4, [x27, #16]
          0x1e2128a6,  // fadd s6, s5, s1
      },
  };
  for (const auto& words : programs) {
    SCOPED_TRACE(words.size());
    std::vector<CPUState> results;
    for (bool lazy : {false, true})
      for (bool data : {false, true}) {
        g_lazy_fp_upper = lazy;
        g_data_recovery = data;
        MachineCode code;
        TranslationMetrics m;
        Compile(words, code, m);
        auto installed = GetDefaultCodePoolInstance()->Add(&code);
        ASSERT_NE(installed, kNullHostCodeAddr);
        ThreadState state{};
        for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1000 + 3 * r;
        state.cpu.x[27] = ToGuestAddr(buffer);
        state.cpu.x[28] = ToGuestAddr(bad);
        for (unsigned v = 0; v < 32; ++v)
          state.cpu.v[v] = (__uint128_t{0x4010203040506070u + v} << 64) |
                           (0x3ff0000000000000u + (uint64_t{v} << 40));
        active = &state;
        fault_seen = 0;
        ExecuteNative(installed, words, state);
        EXPECT_EQ(fault_seen, 1);
        results.push_back(state.cpu);
      }
    g_lazy_fp_upper.reset();
    g_data_recovery.reset();
    for (unsigned i = 1; i < results.size(); ++i) {
      SCOPED_TRACE(i);
      Compare(results[0], results[i]);
    }
  }
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(bad, 4096), 0);
}
TEST(UnifiedNativeTest, RealPageFaultUsesProductionRecoveryLookupAndActivationSpills) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  auto words = Pressure(true);
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  ASSERT_GT(m.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ASSERT_NE(installed, kNullHostCodeAddr);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (unsigned trial = 0; trial < 32; ++trial) {
    ThreadState state{}, expected{};
    for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 100 + trial + r;
    state.cpu.x[28] = ToGuestAddr(bad);
    state.cpu.flags = 11;
    state.cpu.v[0] = __uint128_t{17} << 90;
    expected.cpu = state.cpu;
    for (unsigned r = 0; r < 24; ++r) ++expected.cpu.x[r];
    expected.cpu.insn_addr = ToGuestAddr(words.data() + 24);
    active = &state;
    fault_seen = 0;
    ExecuteNative(installed, words, state);
    EXPECT_EQ(fault_seen, 1);
    Compare(state.cpu, expected.cpu);
  }
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(bad, 4096), 0);
}
TEST(UnifiedNativeTest, MemoryWidthsTagsAliasesAndCommittedStoreBeforeFault) {
  for (unsigned size = 0; size < 4; ++size) {
    std::array<uint64_t, 4> memory{};
    std::vector<uint32_t> words{
        0x91000400, (size << 30) | 0x39000020u, (size << 30) | 0x39400022u, 0x91000442};
    MachineCode code;
    TranslationMetrics m;
    Compile(words, code, m);
    ScopedExecRegion exec(&code);
    ThreadState s{};
    s.cpu.x[0] = 0xfedcba987654320f;
    s.cpu.x[1] = ToGuestAddr(memory.data()) | 0xab00000000000000ULL;
    ExecuteNative(exec.GetHostCodeAddr(), words, s);
    unsigned bits = (1u << size) * 8;
    uint64_t mask = bits == 64 ? UINT64_MAX : ((uint64_t{1} << bits) - 1);
    EXPECT_EQ(s.cpu.x[2], (0xfedcba9876543210ULL & mask) + 1);
    EXPECT_EQ(memory[0], 0xfedcba9876543210ULL & mask);
  }
  uint64_t memory = 0;
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  const std::vector<uint32_t> words{0x91000400, 0xf9000020, 0xf9400040, 0x91000400};
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ASSERT_NE(installed, kNullHostCodeAddr);
  ThreadState s{};
  s.cpu.x[0] = 100;
  s.cpu.x[1] = ToGuestAddr(&memory);
  s.cpu.x[2] = ToGuestAddr(bad);
  active = &s;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  fault_seen = 0;
  ExecuteNative(installed, words, s);
  EXPECT_EQ(fault_seen, 1);
  EXPECT_EQ(s.cpu.x[0], 101u);
  EXPECT_EQ(memory, 101u);
  EXPECT_EQ(s.cpu.insn_addr, ToGuestAddr(words.data() + 2));
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(bad, 4096), 0);
}
TEST(UnifiedNativeTest, IndexedSignedMemoryMatchesIndependentInterpreter) {
  alignas(16) std::array<uint8_t, 512> data;
  for (unsigned i = 0; i < data.size(); ++i) data[i] = (i * 73 + 0x81) & 255;
  for (unsigned size = 0; size < 4; ++size)
    for (unsigned opc = 0; opc < 4; ++opc) {
      if ((opc == 2 && size == 3) || (opc == 3 && size >= 2)) continue;
      for (unsigned extend : {2u, 3u, 6u, 7u})
        for (unsigned scaled = 0; scaled < 2; ++scaled)
          for (unsigned rd : {0u, 1u, 2u, 31u}) {
            uint32_t load = (size << 30) | 0x38200800u | (opc << 22) | (extend << 13) |
                            (scaled << 12) | (1u << 16) | (2u << 5) | rd;
            std::vector<uint32_t> words{0x91000463, load, 0x91000463, 0x91000463};
            MachineCode code;
            TranslationMetrics metrics;
            Compile(words, code, metrics);
            ScopedExecRegion exec(&code);
            for (uint64_t index :
                 {uint64_t{0}, uint64_t{3}, uint64_t{0xffffffff00000003ULL}, UINT64_MAX}) {
              if ((extend == 3 || extend == 7) && index > 3 && index != UINT64_MAX) continue;
              if (extend == 2 && index == UINT64_MAX) continue;
              auto before = data;
              ThreadState actual{}, expected{};
              actual.cpu.x[0] = 0x80fedcba98765432ULL;
              actual.cpu.x[1] = index;
              actual.cpu.x[2] = ToGuestAddr(data.data() + 128);
              actual.cpu.x[3] = 9;
              expected.cpu = actual.cpu;
              expected.cpu.insn_addr = ToGuestAddr(words.data());
              for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
              auto expected_data = data;
              data = before;
              ExecuteNative(exec.GetHostCodeAddr(), words, actual);
              EXPECT_EQ(data, expected_data);
              Compare(actual.cpu, expected.cpu);
            }
          }
    }
}
TEST(UnifiedNativeTest, IndexedSignedFaultRestoresDirtyPureResultsAndAliasedDestination) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  // EOR x0,x0,x1; ROR x3,x0,#7; LDRSB x0,[x28,w27,SXTW]; ADD x3,x3,#1.
  std::vector<uint32_t> words{0xca010000, 0x93c01c03, 0x38bbcb80, 0x91000463};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ASSERT_NE(installed, kNullHostCodeAddr);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  ThreadState state{}, expected{};
  state.cpu.x[0] = 0x123456789abcdef0ULL;
  state.cpu.x[1] = UINT64_MAX;
  state.cpu.x[27] = 0xffffffff;
  state.cpu.x[28] = ToGuestAddr(bad) + 1;
  expected.cpu = state.cpu;
  expected.cpu.insn_addr = ToGuestAddr(words.data());
  InterpretInsn(&expected);
  InterpretInsn(&expected);
  active = &state;
  fault_seen = 0;
  ExecuteNative(installed, words, state);
  EXPECT_EQ(fault_seen, 1);
  Compare(state.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(bad, 4096), 0);
}
// berberis.lazy_flags: a load faults inside a counted loop. The loop's NZCV
// parameter is tagged: on the first iteration its register holds the flags of
// the SUBS before the loop, later kFlagsTag, and the recovery (a cold stub or
// the data-driven table) computes NZCV from the loop counter. The ADDS after
// the loop is computed only at the exit. All match the interpreter.
TEST(UnifiedNativeTest, LazyFlagsRecoverTaggedLoopFlags) {
  // subs x1, x1, #0; loop: ldr x2, [x0], #8; subs x1, x1, #1; b.ne loop;
  // adds x3, x2, x1.
  const std::vector<uint32_t> words{0xf1000021, 0xf8408402, 0xf1000421, 0x54ffffc1, 0xab010043};
  void* pages = mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(pages, MAP_FAILED);
  auto* data = static_cast<uint64_t*>(pages);
  for (unsigned i = 0; i < 512; ++i) data[i] = 0x1111 * i + 0x8000000000000000ULL * (i & 1);
  ASSERT_EQ(mprotect(static_cast<char*>(pages) + 4096, 4096, PROT_NONE), 0);
  const GuestAddr fault_address = ToGuestAddr(static_cast<char*>(pages) + 4096);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  g_lazy_flags = true;
  for (bool table : {false, true}) {
    SCOPED_TRACE(table);
    g_data_recovery = table;
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    auto installed = GetDefaultCodePoolInstance()->Add(&code);
    ASSERT_NE(installed, kNullHostCodeAddr);
    // Loads before the fault; 9: none faults, the counter ends the loop.
    for (unsigned loads : {0u, 1u, 3u, 9u}) {
      SCOPED_TRACE(loads);
      for (uint64_t counter : {uint64_t{5}, uint64_t{0x8000000000000005ULL}}) {
        ThreadState state{}, expected{};
        state.cpu.x[1] = loads == 9 ? 4 : counter;
        state.cpu.x[0] = loads == 9 ? ToGuestAddr(pages) : fault_address - 8 * loads;
        state.cpu.flags = 0b0110;
        state.cpu.cached_fpcr = 0x1000000;
        state.cpu.emulated_fpsr = 0x8000002;
        expected.cpu = state.cpu;
        expected.cpu.insn_addr = ToGuestAddr(words.data());
        const GuestAddr load = ToGuestAddr(&words[1]);
        while (expected.cpu.insn_addr >= ToGuestAddr(words.data()) &&
               expected.cpu.insn_addr < ToGuestAddr(words.data() + words.size()) &&
               !(expected.cpu.insn_addr == load && expected.cpu.x[0] == fault_address))
          InterpretInsn(&expected);
        active = &state;
        fault_seen = 0;
        ExecuteNative(installed, words, state);
        EXPECT_EQ(fault_seen, loads == 9 ? 0 : 1);
        Compare(state.cpu, expected.cpu);
      }
    }
  }
  g_lazy_flags.reset();
  g_data_recovery.reset();
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(pages, 8192), 0);
}

// berberis.lazy_flags: B.cond right after a flag-setting instruction branches
// on the operands themselves (LazyBranch) for every condition, both widths,
// CMP, CMN, SUBS and ADDS (operand and result forms), immediates including
// #0, and TST; the condition codes it leaves to the 0/1 path (VS, VC, add
// and logical beyond EQ, NE, MI and PL) run too. Differential's extremes give
// every signed and unsigned boundary in x0 and x1. Counted loops end on NE,
// GT and HI of the SUBS that decrements x9.
TEST(UnifiedNativeTest, LazyFlagsBranchOnTheirOperands) {
  g_lazy_flags = true;
  // b.cond +8 skips movz x3, #1; movz x4, #2 runs either way.
  auto branch = [](uint32_t setter, unsigned cc) {
    return std::vector<uint32_t>{setter, 0x54000040u | cc, 0xd2800023u, 0xd2800044u};
  };
  for (unsigned wide = 0; wide < 2; ++wide)
    for (unsigned cc = 0; cc < 16; ++cc) {
      SCOPED_TRACE(testing::Message() << "wide " << wide << " cc " << cc);
      for (unsigned sub = 0; sub < 2; ++sub) {
        const uint32_t shifted = (wide << 31) | (sub << 30) | 0x2b010000u;
        Differential(branch(shifted | 31, cc), 64);  // CMP/CMN x0, x1
        Differential(branch(shifted | 2, cc), 64);   // SUBS/ADDS x2, x0, x1
        for (unsigned imm : {0u, 1u})
          Differential(branch((wide << 31) | (sub << 30) | 0x3100001fu | (imm << 10), cc), 64);
      }
      Differential(branch((wide << 31) | 0x6a01001fu, cc), 64);  // TST x0, x1
    }
  for (uint32_t loop : {0x54ffffe1u, 0x54ffffecu, 0x54ffffe8u}) {
    Differential({0xf1000529u, loop, 0x91000421u}, 32);  // subs x9, x9, #1
    Differential({0x71000529u, loop, 0x91000421u}, 32);  // subs w9, w9, #1
  }
  g_lazy_flags.reset();
}
TEST(UnifiedNativeTest, FaultRetainsEarlierFlagsAndDiscardedLoadStillFaults) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  // ADDS x2,x0,x1; CSEL x3,x0,x1,CS; LDR xzr,[x28]; SUBS xzr,x0,x0.
  // The last instruction overwrites NZCV only on success. Recovery needs ADDS.
  std::vector<uint32_t> words{0xab010002, 0x9a812003, 0xf940039f, 0xeb00001f};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ASSERT_NE(installed, kNullHostCodeAddr);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (uint64_t value : {uint64_t{0}, UINT64_MAX, uint64_t{0x7fffffffffffffffULL}}) {
    ThreadState state{}, expected{};
    state.cpu.x[0] = value;
    state.cpu.x[1] = 1;
    state.cpu.x[28] = ToGuestAddr(bad);
    state.cpu.flags = 15;
    state.cpu.cached_fpcr = 0x1000000;
    state.cpu.emulated_fpsr = 0x8000002;
    expected.cpu = state.cpu;
    expected.cpu.insn_addr = ToGuestAddr(words.data());
    InterpretInsn(&expected);
    InterpretInsn(&expected);
    active = &state;
    fault_seen = 0;
    ExecuteNative(installed, words, state);
    EXPECT_EQ(fault_seen, 1);
    Compare(state.cpu, expected.cpu);
  }
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(bad, 4096), 0);
}
TEST(UnifiedNativeTest, FaultAfterLoopRestoresUnchangedDirtyBlockParameters) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  // A loop dirties x0 and NZCV. The faulting block caches both incoming values
  // for uses after the load; its unchanged parameters must not use stale homes.
  std::vector<uint32_t> words{0xd2800049,
                              0xb1000400,
                              0xd1000529,
                              Cbnz(9, -2),
                              0xf940039f,
                              0x8b000003,
                              0x9a818005,
                              0x8b000004};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ASSERT_NE(installed, kNullHostCodeAddr);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (uint64_t value : {uint64_t{0}, UINT64_MAX, uint64_t{0x7ffffffffffffffeULL}}) {
    ThreadState state{}, expected{};
    state.cpu.x[0] = value;
    state.cpu.x[28] = ToGuestAddr(bad);
    state.cpu.flags = 15;
    expected.cpu = state.cpu;
    expected.cpu.insn_addr = ToGuestAddr(words.data());
    for (unsigned i = 0; expected.cpu.insn_addr != ToGuestAddr(words.data() + 4); ++i) {
      ASSERT_LT(i, 16u);
      InterpretInsn(&expected);
    }
    active = &state;
    fault_seen = 0;
    ExecuteNative(installed, words, state);
    EXPECT_EQ(fault_seen, 1);
    Compare(state.cpu, expected.cpu);
  }
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(bad, 4096), 0);
}
TEST(UnifiedNativeTest, UnsupportedTailDoesNotSplitExistingRegion) {
  std::vector<uint32_t> words{0x8b0e010f, 0x910009d1, 0x394005f0, 0x394001ef, 0xd4200000};
  LiteTranslateParams p;
  p.enable_unified_native = true;
  p.enable_integer_ir = true;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  MachineCode code;
  EXPECT_FALSE(std::get<0>(TryUnifiedNative(ToGuestAddr(words.data()), &code, p)));
  EXPECT_EQ(code.install_size(), 0u);
  EXPECT_TRUE(code.code_references().empty());
}
void Interrupt(int) {
  active->pending_signals_status.store(kPendingSignalsPresent);
}

uintptr_t shared_interrupt_start = 0;
volatile sig_atomic_t shared_interrupt_seen = 0;
void InterruptSharedFp(int, siginfo_t*, void* context) {
  const auto pc = static_cast<ucontext_t*>(context)->uc_mcontext.sc_pc;
  // Require an actual interruption inside the shared leaf's prologue. Keep
  // sp unchanged throughout the leaf so the kernel signal frame cannot
  // overwrite its caller's live spills, saved a7 or return address.
  if (pc >= shared_interrupt_start && pc < shared_interrupt_start + 64) {
    shared_interrupt_seen = 1;
    active->pending_signals_status.store(kPendingSignalsPresent);
  }
}
TEST(UnifiedNativeTest, SharedFpAsyncSignalPreservesCallerFrame) {
  InitHostEntries();
  std::vector<uint32_t> words{0x91000400, 0x4e22cc20, 0x91000421, 0x17fffffd};
  LiteTranslateParams params;
  params.enable_integer_ir = params.enable_unified_native = params.enable_shared_fp_helpers = true;
  params.enable_fp_helper_cost_model = false;
  params.allow_dispatch = false;
  params.end_pc = ToGuestAddr(words.data() + words.size());
  MachineCode code;
  code.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, params)));
  shared_interrupt_start = 0;
  for (auto ref : code.code_references())
    if (ref.kind == CodeReferenceKind::kSharedFpHelper)
      shared_interrupt_start = ResolveSharedFpHelper(ref.value);
  ASSERT_NE(shared_interrupt_start, 0u);
  ScopedExecRegion exec(&code);
  ThreadState state{};
  const __uint128_t lanes =
      __uint128_t{0x0000000100000001ULL} | (__uint128_t{0x0000000100000001ULL} << 64);
  state.cpu.v[0] = state.cpu.v[1] = state.cpu.v[2] = lanes * 0x7f800001u;
  for (unsigned r = 2; r < 31; ++r) state.cpu.x[r] = 0x1234567890abcdefULL + r;
  state.cpu.cached_fpcr = 0x1000000;
  state.cpu.emulated_fpsr = 0x8000002;
  active = &state;
  shared_interrupt_seen = 0;
  struct sigaction action{}, previous{};
  action.sa_sigaction = InterruptSharedFp;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  std::atomic<bool> done{false};
  const auto target = pthread_self();
  std::thread sender([&] {
    for (unsigned i = 0; i < 10000 && !done.load(); ++i) {
      std::this_thread::sleep_for(std::chrono::microseconds(50));
      pthread_kill(target, SIGUSR1);
    }
    // A failed prologue hit must fail the test, never hang the whole suite.
    state.pending_signals_status.store(kPendingSignalsPresent);
  });
  ExecuteNative(exec.GetHostCodeAddr(), words, state);
  done = true;
  sender.join();
  ASSERT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
  active = nullptr;
  EXPECT_EQ(shared_interrupt_seen, 1);
  EXPECT_GT(state.cpu.x[0], 0u);
  EXPECT_EQ(state.cpu.x[0], state.cpu.x[1]);
  for (unsigned r = 2; r < 31; ++r) EXPECT_EQ(state.cpu.x[r], 0x1234567890abcdefULL + r);
  EXPECT_TRUE(state.cpu.v[0] == lanes * 0x7fc00001u);
  EXPECT_EQ(state.cpu.emulated_fpsr, 0x8000003u);
  EXPECT_EQ(state.cpu.cached_fpcr, 0x1000000u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data()));
}

TEST(UnifiedNativeTest, AsyncSignalLeavesInfiniteRootLoopWithCurrentState) {
  std::vector<uint32_t> words{0x91000400, 0x91000421, 0xb1000442, 0x17fffffd};
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  ScopedExecRegion exec(&code);
  ThreadState state{};
  active = &state;
  struct sigaction action{}, previous{};
  action.sa_handler = Interrupt;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  pthread_t target = pthread_self();
  std::thread sender([target] {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    pthread_kill(target, SIGUSR1);
  });
  ExecuteNative(exec.GetHostCodeAddr(), words, state);
  sender.join();
  ASSERT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
  active = nullptr;
  EXPECT_GT(state.cpu.x[0], 0u);
  EXPECT_EQ(state.cpu.x[0], state.cpu.x[1]);
  EXPECT_EQ(state.cpu.x[0], state.cpu.x[2]);
  EXPECT_EQ(state.cpu.flags, 0u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data()));
}
TEST(UnifiedNativeTest, PendingSignalIsBoundedAcrossMaximumForwardChain) {
  for (bool backedge : {false, true}) {
    std::vector<uint32_t> words;
    for (unsigned i = 0; i < 32; ++i) {
      words.push_back(0x91000400);  // add x0,x0,#1
      words.push_back(0x14000001);  // b next
    }
    if (backedge) words.back() = 0x17ffffc1;  // b root, -63 words
    MachineCode code;
    TranslationMetrics m;
    Compile(words, code, m);
    ScopedExecRegion exec(&code);
    ThreadState state{};
    state.cpu.flags = 13;
    state.pending_signals_status.store(kPendingSignalsPresent);
    ExecuteNative(exec.GetHostCodeAddr(), words, state);
    EXPECT_EQ(state.cpu.x[0], 32u);
    EXPECT_EQ(state.cpu.flags, 13u);
    EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + (backedge ? 0 : 64)));
  }
}
TEST(UnifiedNativeTest, AsyncSignalAcrossForwardChainExitsAtLoopBoundary) {
  std::vector<uint32_t> words;
  for (unsigned i = 0; i < 32; ++i) {
    words.push_back(0x91000400);
    words.push_back(0x14000001);
  }
  words.back() = 0x17ffffc1;
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  ScopedExecRegion exec(&code);
  ThreadState state{};
  active = &state;
  struct sigaction action{}, previous{};
  action.sa_handler = Interrupt;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGUSR1, &action, &previous), 0);
  pthread_t target = pthread_self();
  std::thread sender([target] {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    pthread_kill(target, SIGUSR1);
  });
  ExecuteNative(exec.GetHostCodeAddr(), words, state);
  sender.join();
  ASSERT_EQ(sigaction(SIGUSR1, &previous, nullptr), 0);
  active = nullptr;
  EXPECT_GT(state.cpu.x[0], 0u);
  EXPECT_EQ(state.cpu.x[0] % 32, 0u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data()));
}
class WindowMemory : public opt::Memory {
 public:
  WindowMemory(void* data, size_t size) : begin_(ToGuestAddr(data)), size_(size) {}
  bool Load(uint64_t address, unsigned bytes, uint64_t& value) override {
    address &= 0x00ffffffffffffffULL;
    if (address < begin_ || address - begin_ > size_ || bytes > size_ - (address - begin_))
      return false;
    value = 0;
    std::memcpy(&value, ToHostAddr<void>(address), bytes);
    return true;
  }
  bool Store(uint64_t address, unsigned bytes, uint64_t value) override {
    address &= 0x00ffffffffffffffULL;
    if (address < begin_ || address - begin_ > size_ || bytes > size_ - (address - begin_))
      return false;
    std::memcpy(ToHostAddr<void>(address), &value, bytes);
    return true;
  }

  bool CompareExchangePair(uint64_t address,
                           opt::Bits expected,
                           opt::Bits desired,
                           opt::Bits& old) override {
    address &= 0x00ffffffffffffffULL;
    if ((address & 15) || address < begin_ || address - begin_ > size_ ||
        16 > size_ - (address - begin_))
      return false;
    std::memcpy(&old, ToHostAddr<void>(address), 16);
    if (old == expected) std::memcpy(ToHostAddr<void>(address), &desired, 16);
    return true;
  }

 private:
  uint64_t begin_, size_;
};
void MemoryReference(const std::vector<uint32_t>& words,
                     const CPUState& initial,
                     const CPUState& expected,
                     void* data,
                     size_t size) {
  auto ir = opt::BuildArm64Region(words, ToGuestAddr(words.data()));
  ASSERT_TRUE(ir.region);
  opt::GuestState state;
  for (unsigned i = 0; i < 31; ++i) state.slots[i].low = initial.x[i];
  for (unsigned r = 0; r < 32; ++r)
    state.slots[32 + r] = {uint64_t(initial.v[r]), uint64_t(initial.v[r] >> 64)};
  state.slots[31].low = initial.sp;
  state.slots[opt::kNzcvSlot].low = initial.flags;
  state.slots[opt::kReservationAddressSlot].low = initial.reservation_address;
  state.slots[opt::kReservationLowSlot].low = uint64_t(initial.reservation_value);
  state.slots[opt::kReservationHighSlot].low = uint64_t(initial.reservation_value >> 64);
  WindowMemory memory(data, size);
  ASSERT_EQ(opt::Execute(*ir.region, state, memory).status, opt::ExecuteStatus::kExit);
  for (unsigned i = 0; i < 31; ++i) EXPECT_EQ(state.slots[i].low, expected.x[i]) << i;
  for (unsigned r = 0; r < 32; ++r) {
    EXPECT_EQ(state.slots[32 + r].low, uint64_t(expected.v[r])) << r;
    EXPECT_EQ(state.slots[32 + r].high, uint64_t(expected.v[r] >> 64)) << r;
  }
  EXPECT_EQ(state.slots[31].low, expected.sp);
  EXPECT_EQ(state.slots[opt::kNzcvSlot].low, expected.flags);
  EXPECT_EQ(state.pc, expected.insn_addr);
  EXPECT_EQ(state.slots[opt::kReservationAddressSlot].low, expected.reservation_address);
  EXPECT_EQ(state.slots[opt::kReservationLowSlot].low, uint64_t(expected.reservation_value));
  EXPECT_EQ(state.slots[opt::kReservationHighSlot].low, uint64_t(expected.reservation_value >> 64));
}
TEST(UnifiedNativeTest, PairMemoryAndLiteralLoadsMatchIndependentInterpreter) {
  alignas(16) std::array<uint8_t, 512> data;
  for (unsigned i = 0; i < data.size(); ++i) data[i] = (i * 73 + 0x81) & 255;
  for (unsigned opc : {0u, 1u, 2u})
    for (bool load : {false, true})
      for (unsigned mode = 0; mode < 4; ++mode) {
        if (opc == 1 && (!load || !mode)) continue;
        for (int offset : {-4, 0, 3})
          for (unsigned rn : {2u, 31u})
            for (unsigned rt : {0u, 31u}) {
              uint32_t op = 0x28000000u | (opc << 30) | (mode << 23) | (unsigned(load) << 22) |
                            ((uint32_t(offset) & 127) << 15) | (1u << 10) | (rn << 5) | rt;
              std::vector<uint32_t> words{0x91000463, op, 0x91000463, 0x91000463};
              MachineCode code;
              TranslationMetrics m;
              Compile(words, code, m);
              ScopedExecRegion exec(&code);
              auto before = data;
              ThreadState actual{}, expected{};
              actual.cpu.x[0] = 0x80fedcba98765432ULL;
              actual.cpu.x[1] = 0x71abcdef98765432ULL;
              actual.cpu.x[2] = actual.cpu.sp = ToGuestAddr(data.data() + 128);
              actual.cpu.flags = 13;
              actual.cpu.x[3] = 9;
              expected.cpu = actual.cpu;
              expected.cpu.insn_addr = ToGuestAddr(words.data());
              for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
              auto expected_data = data;
              data = before;
              MemoryReference(words, actual.cpu, expected.cpu, data.data(), data.size());
              EXPECT_EQ(data, expected_data);
              data = before;
              ExecuteNative(exec.GetHostCodeAddr(), words, actual);
              Compare(actual.cpu, expected.cpu);
              EXPECT_EQ(data, expected_data);
              data = before;
            }
      }
  for (unsigned opc = 0; opc < 4; ++opc)
    for (unsigned rt : {0u, 31u}) {
      uint32_t op = 0x18000000u | (opc << 30) | (0x7fffeu << 5) | rt;
      std::vector<uint32_t> words{0x91000463, 0xd503201f, op, 0xd503201f};
      MachineCode code;
      TranslationMetrics m;
      Compile(words, code, m);
      ScopedExecRegion exec(&code);
      ThreadState actual{}, expected{};
      actual.cpu.x[0] = 123;
      expected.cpu = actual.cpu;
      expected.cpu.insn_addr = ToGuestAddr(words.data());
      for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
      MemoryReference(words, actual.cpu, expected.cpu, words.data(), words.size() * 4);
      ExecuteNative(exec.GetHostCodeAddr(), words, actual);
      Compare(actual.cpu, expected.cpu);
    }
  for (uint32_t invalid : {0x68400440u, 0x69400040u, 0xa9c00840u, 0xe9400440u})
    EXPECT_FALSE(opt::SupportsArm64(invalid, 0x4000));
}
// berberis.pc_relative_addresses: A64 encodings for code placed next to its
// data, and the programs of the tests below.
namespace pc_relative {
uint32_t Adrp(unsigned rd, uint64_t pc, uint64_t target) {
  const auto pages = uint32_t(int64_t(target >> 12) - int64_t(pc >> 12));
  return 0x90000000u | ((pages & 3) << 29) | (((pages >> 2) & 0x7ffff) << 5) | rd;
}
uint32_t Adr(unsigned rd, uint64_t pc, uint64_t target) {
  const auto delta = uint32_t(target - pc);
  return 0x10000000u | ((delta & 3) << 29) | (((delta >> 2) & 0x7ffff) << 5) | rd;
}
// LDR (literal), with the opc and V bits of `base`: W 0x18000000, X
// 0x58000000, SW 0x98000000, S 0x1c000000, D 0x5c000000, Q 0x9c000000.
uint32_t Literal(uint32_t base, unsigned rt, uint64_t pc, uint64_t target) {
  return base | (((uint32_t(target - pc) >> 2) & 0x7ffff) << 5) | rt;
}
// LDR/STR (unsigned offset): the byte offset, a multiple of 1 << scale.
uint32_t Unsigned(uint32_t base, unsigned scale, unsigned rt, unsigned rn, uint64_t offset) {
  EXPECT_EQ(offset % (uint64_t{1} << scale), 0u);
  EXPECT_LT(offset >> scale, 4096u);
  return base | uint32_t((offset >> scale) << 10) | (rn << 5) | rt;
}
// LDUR/STUR (0xf8400000), post-index (0xf8400400) and pre-index (0xf8400c00).
uint32_t Unscaled(uint32_t base, unsigned rt, unsigned rn, int64_t offset) {
  return base | ((uint32_t(offset) & 0x1ff) << 12) | (rn << 5) | rt;
}
uint32_t Pair(uint32_t base,
              unsigned scale,
              unsigned rt,
              unsigned rt2,
              unsigned rn,
              int64_t offset) {
  return base | ((uint32_t(offset >> scale) & 127) << 15) | (rt2 << 10) | (rn << 5) | rt;
}
uint32_t AddImmediate(unsigned rd, unsigned rn, unsigned imm) {
  return 0x91000000u | (imm << 10) | (rn << 5) | rd;
}
uint32_t SubImmediate(unsigned rd, unsigned rn, unsigned imm) {
  return 0xd1000000u | (imm << 10) | (rn << 5) | rd;
}
uint32_t AddRegister(unsigned rd, unsigned rn, unsigned rm) {
  return 0x8b000000u | (rm << 16) | (rn << 5) | rd;
}
uint64_t Low(uint64_t address) {
  return address & 4095;
}
struct Builder {
  uint64_t start;
  std::vector<uint32_t> words;
  uint64_t at() const { return start + 4 * words.size(); }
  void operator()(uint32_t word) { words.push_back(word); }
};
// Code at `code`, data at t[0..3], `bad` a PROT_NONE page. Programs 0-4 run
// to their end; 5-7 fault.
constexpr unsigned kPrograms = 5, kFaultPrograms = 3;
std::vector<uint32_t> Program(unsigned which,
                              uint64_t code,
                              const std::array<uint64_t, 4>& t,
                              uint64_t bad) {
  Builder b{code, {}};
  switch (which) {
    case 0:  // Integer loads: GOT-style, every size, far, step and negative offsets.
      b(Adrp(8, b.at(), t[0]));
      b(Unsigned(0xf9400000, 3, 8, 8, Low(t[0])));  // ldr x8, [x8, #lo]
      b(Adrp(9, b.at(), t[2]));
      b(Unsigned(0xb9400000, 2, 10, 9, Low(t[2])));      // ldr w10
      b(Unsigned(0xb9800000, 2, 11, 9, Low(t[2]) + 4));  // ldrsw x11
      b(Unsigned(0x39400000, 0, 12, 9, Low(t[2]) + 1));  // ldrb w12
      b(Unsigned(0x39800000, 0, 13, 9, Low(t[2]) + 2));  // ldrsb x13
      b(Unsigned(0x79400000, 1, 14, 9, Low(t[2]) + 6));  // ldrh w14
      b(Unsigned(0x79800000, 1, 15, 9, Low(t[2]) + 8));  // ldrsh x15
      b(Adrp(16, b.at(), t[3]));
      b(Unsigned(0xf9400000, 3, 17, 16, Low(t[3])));  // ldr x17, [x16, #4080]
      b(Unscaled(0xf8400000, 19, 16, -8));            // ldur x19, [x16, #-8]
      b(Unsigned(0xf9400000, 3, 20, 9, 0x1ff8));      // ldr x20, [x9, #8184]
      b(AddRegister(21, 8, 10));
      b(AddRegister(21, 21, 17));
      break;
    case 1:  // ADRP + ADD/SUB, stores, writeback.
      b(Adrp(0, b.at(), t[1]));
      b(AddImmediate(0, 0, Low(t[1])));
      b(Unsigned(0xf9000000, 3, 1, 0, 0));   // str x1, [x0]
      b(Unsigned(0xb9000000, 2, 2, 0, 8));   // str w2, [x0, #8]
      b(Unsigned(0x39000000, 0, 3, 0, 13));  // strb w3, [x0, #13]
      b(Unsigned(0x79000000, 1, 4, 0, 14));  // strh w4, [x0, #14]
      b(Adrp(5, b.at(), t[1]));
      b(SubImmediate(6, 5, 16));
      b(Unsigned(0xf9000000, 3, 7, 6, 24));  // str x7, [x6, #24]
      b(Adrp(9, b.at(), t[2]));
      b(Unscaled(0xf8400400, 10, 9, 8));  // ldr x10, [x9], #8
      b(Unscaled(0xf8400c00, 11, 9, 8));  // ldr x11, [x9, #8]!
      b(Adr(12, b.at(), t[0]));
      b(Unsigned(0xf9400000, 3, 13, 12, 8));  // ldr x13, [x12, #8]
      b(AddRegister(14, 0, 6));
      break;
    case 2:  // FP and vector loads and stores, pairs.
      b(Adrp(8, b.at(), t[2]));
      b(Unsigned(0xfd400000, 3, 0, 8, Low(t[2])));       // ldr d0
      b(Unsigned(0xbd400000, 2, 1, 8, Low(t[2]) + 8));   // ldr s1
      b(Unsigned(0x3dc00000, 4, 2, 8, Low(t[2]) + 16));  // ldr q2
      b(AddImmediate(9, 8, Low(t[2])));
      b(Pair(0xa9400000, 3, 3, 4, 9, 32));                 // ldp x3, x4, [x9, #32]
      b(Pair(0xad400000, 4, 5, 6, 9, 48));                 // ldp q5, q6, [x9, #48]
      b(Pair(0x6d400000, 3, 7, 16, 9, -16));               // ldp d7, d16, [x9, #-16]
      b(0x1e602811);                                       // fadd d17, d0, d0
      b(0x1e212832);                                       // fadd s18, s1, s1
      b(Unsigned(0xfd000000, 3, 17, 8, Low(t[2]) + 96));   // str d17
      b(Unsigned(0xbd000000, 2, 18, 8, Low(t[2]) + 104));  // str s18
      b(Unsigned(0x3d800000, 4, 2, 8, Low(t[2]) + 112));   // str q2
      b(Pair(0xa9000000, 3, 3, 4, 9, 128));                // stp x3, x4, [x9, #128]
      b(Pair(0xad000000, 4, 5, 6, 9, 160));                // stp q5, q6, [x9, #160]
      b(Adrp(10, b.at(), t[3]));
      b(Unsigned(0x3d800000, 4, 5, 10, Low(t[3])));   // str q5, [x10, #4080]
      b(Unsigned(0x3dc00000, 4, 19, 10, Low(t[3])));  // ldr q19, [x10, #4080]
      break;
    case 3:                                          // LDR (literal) of every kind, ADR.
      b(Literal(0x58000000, 0, b.at(), t[0]));       // ldr x0
      b(Literal(0x18000000, 1, b.at(), t[0] + 8));   // ldr w1
      b(Literal(0x98000000, 2, b.at(), t[0] + 12));  // ldrsw x2
      b(Literal(0x1c000000, 3, b.at(), t[1]));       // ldr s3
      b(Literal(0x5c000000, 4, b.at(), t[1] + 8));   // ldr d4
      b(Literal(0x9c000000, 5, b.at(), t[2]));       // ldr q5
      b(Adr(6, b.at(), t[3]));
      b(Unsigned(0xf9400000, 3, 7, 6, 8));  // ldr x7, [x6, #8]
      b(0xd503201f);
      break;
    case 4: {  // ADRP in a loop and before a join.
      const uint64_t loop = b.at();
      b(Adrp(8, b.at(), t[0]));
      b(Unsigned(0xf9400000, 3, 10, 8, Low(t[0])));
      b(AddRegister(9, 9, 10));
      b(Adrp(11, b.at(), t[1]));
      b(Unsigned(0xf9000000, 3, 9, 11, Low(t[1])));  // str x9, [x11, #lo]
      b(0xf1000421);                                 // subs x1, x1, #1
      b(0x54000001 | ((uint32_t(int64_t(loop - b.at()) >> 2) & 0x7ffff) << 5));  // b.ne loop
      b(Adrp(12, b.at(), t[2]));
      b(0xb4000000 | (2 << 5) | 9);  // cbz x9, +8
      b(Unsigned(0xf9400000, 3, 13, 12, Low(t[2])));
      b(AddImmediate(14, 12, 1));
      break;
    }
    case 5:  // A load through the ADRP base faults.
      b(Adrp(8, b.at(), bad));
      b(AddImmediate(9, 9, 1));
      b(Unsigned(0xf9400000, 3, 10, 8, Low(bad) + 8));
      b(AddImmediate(11, 8, 1));
      break;
    case 6:  // A store faults after a PC-relative store.
      b(Adrp(3, b.at(), t[0]));
      b(Unsigned(0xf9000000, 3, 4, 3, Low(t[0])));
      b(Adrp(5, b.at(), bad));
      b(Unsigned(0xf9000000, 3, 6, 5, Low(bad) + 16));
      b(AddImmediate(7, 5, 2));
      break;
    case 7:  // A literal load faults.
      b(AddImmediate(2, 2, 5));
      b(Literal(0x5c000000, 4, b.at(), bad + 8));
      b(AddImmediate(3, 2, 1));
      break;
  }
  return b.words;
}
// Code and data in one mapping: data pages from 0x2000, the code within
// the first 4 KiB, and a PROT_NONE page after the data.
struct Area {
  Area() {
    const size_t page = getpagesize();
    rw = (0x8000 + page - 1) / page * page;
    base = static_cast<uint8_t*>(
        mmap(nullptr, rw + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    EXPECT_NE(base, MAP_FAILED);
    EXPECT_EQ(mprotect(base + rw, page, PROT_NONE), 0);
    for (size_t i = 0x2000; i < rw; ++i) base[i] = uint8_t(i * 37 + (i >> 8) * 11 + 0x5b);
    pattern.assign(base + 0x2000, base + rw);
    const uint64_t b = ToGuestAddr(base);
    targets = {b + 0x2010, b + 0x27f8, b + 0x3d40, b + 0x4ff0};
    bad = b + rw;
  }
  ~Area() { munmap(base, rw + getpagesize()); }
  void Reset() { memcpy(base + 0x2000, pattern.data(), pattern.size()); }
  std::vector<uint8_t> Data() const { return {base + 0x2000, base + rw}; }
  std::span<const uint32_t> Place(const std::vector<uint32_t>& words, size_t offset) {
    memcpy(base + offset, words.data(), words.size() * 4);
    return {reinterpret_cast<const uint32_t*>(base + offset), words.size()};
  }
  uint8_t* base;
  size_t rw;
  std::vector<uint8_t> pattern;
  std::array<uint64_t, 4> targets;
  uint64_t bad;
};
void InitialState(ThreadState& state) {
  for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1000 + 3 * r;
  state.cpu.x[1] = 3;
  state.cpu.flags = 9;
  for (unsigned v = 0; v < 32; ++v)
    state.cpu.v[v] = (__uint128_t{0x4010203040506070u + v} << 64) | (0x3ff0000000000000u + v);
}
}  // namespace pc_relative
// berberis.pc_relative_addresses: ADRP pages computed at translation time,
// constant additions folded into PC-relative values, and loads and stores
// addressed from s7 or another PC-relative value, at several page offsets of
// the code and the data. Matches the interpreter, with less code.
TEST(UnifiedNativeTest, PcRelativeAddressesMatchInterpreter) {
  using namespace pc_relative;
  Area area;
  for (size_t offset : {size_t{0}, size_t{0x7f8}, size_t{0xe00}})
    for (unsigned which = 0; which < kPrograms; ++which) {
      SCOPED_TRACE(testing::Message() << "offset " << offset << " program " << which);
      const uint64_t code = ToGuestAddr(area.base + offset);
      const auto words = area.Place(Program(which, code, area.targets, area.bad), offset);
      const uint64_t end = code + words.size() * 4;
      area.Reset();
      ThreadState expected{};
      InitialState(expected);
      expected.cpu.insn_addr = code;
      for (unsigned steps = 0; expected.cpu.insn_addr != end && steps < 1000; ++steps)
        InterpretInsn(&expected);
      ASSERT_EQ(expected.cpu.insn_addr, end);
      const auto expected_data = area.Data();
      uint32_t sizes[2];
      for (bool pc_relative : {false, true}) {
        SCOPED_TRACE(pc_relative);
        g_pc_relative_addresses = pc_relative;
        MachineCode machine;
        TranslationMetrics m;
        Compile(words, machine, m);
        sizes[pc_relative] = machine.install_size();
        ScopedExecRegion exec(&machine);
        area.Reset();
        ThreadState actual{};
        InitialState(actual);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        EXPECT_TRUE(area.Data() == expected_data);
      }
      g_pc_relative_addresses.reset();
      EXPECT_LT(sizes[1], sizes[0]);
      printf("PC_RELATIVE_SIZE offset=%#zx program=%u bytes %u -> %u\n",
             offset,
             which,
             sizes[0],
             sizes[1]);
    }
}
// A fault at a PC-relative access, or after one: stub and table recovery
// give the guest state of the code without the switch, including ADRP values
// that only the fault's snapshot needs and a store before the fault.
TEST(UnifiedNativeTest, PcRelativeAddressesRecover) {
  using namespace pc_relative;
  Area area;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (unsigned which = kPrograms; which < kPrograms + kFaultPrograms; ++which) {
    SCOPED_TRACE(which);
    const uint64_t code = ToGuestAddr(area.base + 0x100);
    const auto words = area.Place(Program(which, code, area.targets, area.bad), 0x100);
    std::vector<CPUState> results;
    std::vector<std::vector<uint8_t>> data;
    for (bool pc_relative : {false, true})
      for (bool table : {false, true}) {
        g_pc_relative_addresses = pc_relative;
        g_data_recovery = table;
        MachineCode machine;
        TranslationMetrics m;
        Compile(words, machine, m);
        auto installed = GetDefaultCodePoolInstance()->Add(&machine);
        ASSERT_NE(installed, kNullHostCodeAddr);
        area.Reset();
        ThreadState state{};
        InitialState(state);
        active = &state;
        fault_seen = 0;
        ExecuteNative(installed, words, state);
        EXPECT_EQ(fault_seen, 1);
        results.push_back(state.cpu);
        data.push_back(area.Data());
      }
    g_pc_relative_addresses.reset();
    g_data_recovery.reset();
    const uint64_t page = area.bad & ~uint64_t{4095};
    if (which == 5) {
      EXPECT_EQ(results[0].insn_addr, code + 8);
      EXPECT_EQ(results[0].x[8], page);
      EXPECT_EQ(results[0].x[9], 0x1000u + 3 * 9 + 1);
    } else if (which == 6) {
      EXPECT_EQ(results[0].insn_addr, code + 12);
      EXPECT_EQ(results[0].x[3], area.targets[0] & ~uint64_t{4095});
      EXPECT_EQ(results[0].x[5], page);
      EXPECT_TRUE(data[0] != area.pattern);
    } else {
      EXPECT_EQ(results[0].insn_addr, code + 4);
      EXPECT_EQ(results[0].x[2], 0x1000u + 3 * 2 + 5);
    }
    for (unsigned i = 1; i < results.size(); ++i) {
      SCOPED_TRACE(i);
      Compare(results[0], results[i]);
      EXPECT_TRUE(data[i] == data[0]);
    }
  }
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
}
// opt::FoldPcRelativeAddresses changes no value: the IR reference gives the
// same state and memory before and after (FP programs are not executable
// there).
TEST(UnifiedNativeTest, FoldPcRelativeAddressesKeepsEveryValue) {
  using namespace pc_relative;
  Area area;
  for (unsigned which : {0u, 1u, 3u, 4u}) {
    SCOPED_TRACE(which);
    const uint64_t code = ToGuestAddr(area.base + 0x7f8);
    const auto words = area.Place(Program(which, code, area.targets, area.bad), 0x7f8);
    auto built = opt::BuildArm64Region(words, code);
    ASSERT_TRUE(built.region);
    opt::Region folded = *built.region;
    EXPECT_GT(opt::FoldPcRelativeAddresses(folded), 0u);
    EXPECT_FALSE(opt::Verify(folded));
    std::vector<opt::GuestState> states;
    std::vector<std::vector<uint8_t>> data;
    for (const opt::Region* region : {&*built.region, &folded}) {
      ThreadState initial{};
      InitialState(initial);
      opt::GuestState state;
      for (unsigned i = 0; i < 31; ++i) state.slots[i].low = initial.cpu.x[i];
      for (unsigned r = 0; r < 32; ++r)
        state.slots[32 + r] = {uint64_t(initial.cpu.v[r]), uint64_t(initial.cpu.v[r] >> 64)};
      state.slots[opt::kNzcvSlot].low = initial.cpu.flags;
      area.Reset();
      WindowMemory memory(area.base, area.rw);
      ASSERT_EQ(opt::Execute(*region, state, memory).status, opt::ExecuteStatus::kExit);
      states.push_back(state);
      data.push_back(area.Data());
    }
    EXPECT_EQ(states[0].pc, states[1].pc);
    for (unsigned s = 0; s < opt::kStateSlots; ++s) {
      EXPECT_EQ(states[0].slots[s].low, states[1].slots[s].low) << s;
      EXPECT_EQ(states[0].slots[s].high, states[1].slots[s].high) << s;
    }
    EXPECT_TRUE(data[0] == data[1]);
  }
}
TEST(UnifiedNativeTest, PairSecondAccessFaultRetainsRegisterStateAndEarlierStore) {
  auto* area = static_cast<uint8_t*>(
      mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(area, MAP_FAILED);
  ASSERT_EQ(mprotect(area + 4096, 4096, PROT_NONE), 0);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (unsigned opc : {0u, 1u, 2u})
    for (bool load : {false, true}) {
      if (opc == 1 && !load) continue;
      for (unsigned mode : {1u, 2u, 3u})
        for (bool first_fault : {false, true})
          for (unsigned rn : {2u, 31u}) {
            unsigned bytes = opc == 2 ? 8 : 4;
            uint64_t address = ToGuestAddr(area + 4096 - (first_fault ? 0 : bytes));
            uint64_t base = address - (mode == 1 ? 0 : bytes);
            uint32_t op = 0x28000000u | (opc << 30) | (mode << 23) | (unsigned(load) << 22) |
                          (1u << 15) | (1u << 10) | (rn << 5);
            std::vector<uint32_t> words{0x91000400, op, 0x91000400, 0x91000400};
            MachineCode code;
            TranslationMetrics m;
            Compile(words, code, m);
            auto installed = GetDefaultCodePoolInstance()->Add(&code);
            ASSERT_NE(installed, kNullHostCodeAddr);
            uint64_t sentinel = 0x80abcdef12345678ULL;
            std::memcpy(area + 4096 - bytes, &sentinel, bytes);
            ThreadState state{};
            state.cpu.x[0] = 100;
            state.cpu.x[1] = 200;
            state.cpu.flags = 13;
            state.cpu.x[2] = state.cpu.sp = base;
            active = &state;
            fault_seen = 0;
            ExecuteNative(installed, words, state);
            EXPECT_EQ(fault_seen, 1);
            EXPECT_EQ(state.cpu.x[0], 101u);
            EXPECT_EQ(state.cpu.x[1], 200u);
            EXPECT_EQ(state.cpu.x[2], base);
            EXPECT_EQ(state.cpu.sp, base);
            EXPECT_EQ(state.cpu.flags, 13u);
            EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 1));
            uint64_t observed = 0;
            std::memcpy(&observed, area + 4096 - bytes, bytes);
            uint64_t mask = bytes == 8 ? UINT64_MAX : UINT32_MAX;
            EXPECT_EQ(observed, !load && !first_fault ? 101u : sentinel & mask);
          }
    }
  active = nullptr;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  ASSERT_EQ(munmap(area, 8192), 0);
}
TEST(UnifiedNativeTest, LiteralFaultUsesRelocatedGuestPcAndPreservesDiscardedLoad) {
  auto* area = static_cast<uint8_t*>(
      mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(area, MAP_FAILED);
  ASSERT_EQ(mprotect(area + 4096, 4096, PROT_NONE), 0);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (unsigned rt : {0u, 31u}) {
    std::vector<uint32_t> words{
        0x91000400, 0x58000000u | (1024u << 5) | rt, 0x91000400, 0xd503201f};
    MachineCode code;
    TranslationMetrics m;
    Compile(words, code, m);
    auto installed = GetDefaultCodePoolInstance()->Add(&code);
    ASSERT_NE(installed, kNullHostCodeAddr);
    std::memcpy(area, words.data(), words.size() * 4);
    ThreadState state{};
    state.cpu.x[0] = 100;
    state.cpu.insn_addr = ToGuestAddr(area);
    active = &state;
    fault_seen = 0;
    SetResidence(state, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(&state, AsHostCode(installed));
    EXPECT_EQ(fault_seen, 1);
    EXPECT_EQ(state.cpu.x[0], 101u);
    EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(area + 4));
  }
  active = nullptr;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  ASSERT_EQ(munmap(area, 8192), 0);
}
TEST(UnifiedNativeTest, IndexedWritebackMatchesIndependentInterpreter) {
  alignas(16) std::array<uint8_t, 512> data;
  for (unsigned i = 0; i < data.size(); ++i) data[i] = (i * 73 + 0x81) & 255;
  for (unsigned size = 0; size < 4; ++size)
    for (unsigned opc = 0; opc < 4; ++opc) {
      if ((opc == 2 && size == 3) || (opc == 3 && size >= 2)) continue;
      for (unsigned mode : {1u, 3u})
        for (int offset : {-16, 0, 24})
          for (unsigned rn : {2u, 31u})
            for (unsigned rt : {0u, 31u}) {
              uint32_t op = (size << 30) | 0x38000000u | (opc << 22) |
                            ((uint32_t(offset) & 511) << 12) | (mode << 10) | (rn << 5) | rt;
              std::vector<uint32_t> words{0x91000463, op, 0x91000463, 0x91000463};
              MachineCode code;
              TranslationMetrics m;
              Compile(words, code, m);
              ScopedExecRegion exec(&code);
              auto before = data;
              ThreadState actual{}, expected{};
              actual.cpu.x[0] = 0x80fedcba98765432ULL;
              actual.cpu.x[2] = actual.cpu.sp = ToGuestAddr(data.data() + 128);
              actual.cpu.flags = 13;
              actual.cpu.x[3] = 7;
              expected.cpu = actual.cpu;
              expected.cpu.insn_addr = ToGuestAddr(words.data());
              for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
              auto expected_data = data;
              data = before;
              MemoryReference(words, actual.cpu, expected.cpu, data.data(), data.size());
              EXPECT_EQ(data, expected_data);
              data = before;
              ExecuteNative(exec.GetHostCodeAddr(), words, actual);
              Compare(actual.cpu, expected.cpu);
              EXPECT_EQ(data, expected_data);
              data = before;
            }
    }
  // Architecturally constrained-unpredictable writeback/base overlaps remain
  // rejected, including store overlaps, rather than being assigned a policy.
  EXPECT_FALSE(opt::SupportsArm64(0xf8408421, 0x4000));
  EXPECT_FALSE(opt::SupportsArm64(0xf8008421, 0x4000));
}
TEST(UnifiedNativeTest, FailedIndexedAccessDoesNotCommitBaseOrDestination) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (bool store : {false, true})
    for (unsigned mode : {1u, 3u})
      for (unsigned rn : {2u, 31u}) {
        uint32_t op = (store ? 0xf8000000u : 0xf8400000u) | (8u << 12) | (mode << 10) | (rn << 5);
        std::vector<uint32_t> words{0x91000400, op, 0x91000400, 0x91000400};
        MachineCode code;
        TranslationMetrics m;
        Compile(words, code, m);
        auto installed = GetDefaultCodePoolInstance()->Add(&code);
        ASSERT_NE(installed, kNullHostCodeAddr);
        ThreadState state{};
        state.cpu.x[0] = 100;
        state.cpu.flags = 11;
        state.cpu.x[2] = state.cpu.sp = ToGuestAddr(bad);
        active = &state;
        fault_seen = 0;
        ExecuteNative(installed, words, state);
        EXPECT_EQ(fault_seen, 1);
        EXPECT_EQ(state.cpu.x[0], 101u);
        EXPECT_EQ(state.cpu.x[2], ToGuestAddr(bad));
        EXPECT_EQ(state.cpu.sp, ToGuestAddr(bad));
        EXPECT_EQ(state.cpu.flags, 11u);
        EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 1));
      }
  active = nullptr;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  ASSERT_EQ(munmap(bad, 4096), 0);
}
TEST(UnifiedNativeTest, FaultAfterIndirectNativeChainUsesCalleeActivationAndPc) {
  std::vector<uint32_t> caller{0x91000400, 0x91000400, 0x91000400, 0xd63f00a0};
  std::vector<uint32_t> callee{0x91000400, 0xf9400146, 0x91000400, 0xd503201f};
  auto* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  MachineCode child;
  TranslationMetrics m;
  Compile(callee, child, m);
  auto child_code = GetDefaultCodePoolInstance()->Add(&child);
  ASSERT_NE(child_code, kNullHostCodeAddr);
  auto pc = ToGuestAddr(callee.data());
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(pc, pc + callee.size() * 4);
  auto* entry = cache->AddAndLockForTranslation(pc, 0);
  ASSERT_NE(entry, nullptr);
  cache->SetTranslatedAndUnlock(pc,
                                entry,
                                callee.size() * 4,
                                GuestCodeEntry::Kind::kLiteOptimized,
                                {child_code, static_cast<uint32_t>(child.install_size())});
  LiteTranslateParams p;
  p.enable_unified_native = true;
  p.enable_integer_ir = true;
  p.allow_dispatch = true;
  p.end_pc = ToGuestAddr(caller.data() + caller.size());
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryUnifiedNative(ToGuestAddr(caller.data()), &code, p)));
  ScopedExecRegion exec(&code);
  ThreadState state{};
  state.cpu.x[0] = 100;
  state.cpu.x[5] = pc;
  state.cpu.x[6] = 77;
  state.cpu.x[10] = ToGuestAddr(bad);
  state.cpu.flags = 11;
  active = &state;
  fault_seen = 0;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  ExecuteNative(exec.GetHostCodeAddr(), caller, state);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  EXPECT_EQ(fault_seen, 1);
  EXPECT_EQ(state.cpu.x[0], 104u);
  EXPECT_EQ(state.cpu.x[6], 77u);
  EXPECT_EQ(state.cpu.x[30], ToGuestAddr(caller.data() + caller.size()));
  EXPECT_EQ(state.cpu.insn_addr, pc + 4);
  EXPECT_EQ(state.cpu.flags, 11u);
  EXPECT_TRUE(cache->InvalidateGuestRange(pc, pc + callee.size() * 4));
  ASSERT_EQ(munmap(bad, 4096), 0);
}
TEST(UnifiedNativeTest, UnsupportedPrefixRejectsWithoutEmissionAndDefaultStaysOff) {
  std::vector<uint32_t> words{0xd4200000, 0x91000400, 0x91000400, 0x91000400};
  LiteTranslateParams p;
  EXPECT_FALSE(p.enable_unified_native);
  p.enable_unified_native = true;
  p.enable_integer_ir = true;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  p.allow_dispatch = false;
  MachineCode code;
  auto result = TryUnifiedNative(ToGuestAddr(words.data()), &code, p);
  EXPECT_FALSE(std::get<0>(result));
  EXPECT_EQ(code.install_size(), 0u);
  EXPECT_EQ(code.code_references().size(), 0u);
}

uint32_t VectorCopy(unsigned imm4,
                    unsigned size,
                    unsigned lane,
                    unsigned rd,
                    unsigned rn,
                    bool q = true,
                    bool element_insert = false) {
  return 0x0e000400u | (uint32_t(q) << 30) | (uint32_t(element_insert) << 29) |
         (((1u << size) | (lane << (size + 1))) << 16) | (imm4 << 11) | (rn << 5) | rd;
}
TEST(UnifiedNativeTest, VectorLaneCopiesPreserveOtherLanesAndClearNarrowResults) {
  for (unsigned size = 0; size < 4; ++size)
    for (unsigned lane = 0; lane < (16u >> size); ++lane)
      for (unsigned rd : {0u, 1u, 31u}) {
        Differential({VectorCopy(3, size, lane, rd, 0),
                      VectorCopy(7, size, lane, 2, rd, size == 3),
                      VectorCopy(0, size, lane, 3, rd),
                      VectorCopy(1, size, 0, 4, 31)},
                     32);
        for (unsigned src = 0; src < (16u >> size); ++src)
          Differential({VectorCopy(src << size, size, lane, rd, 1, true, true),
                        VectorCopy(0, size, lane, 3, rd),
                        0x91000400,
                        0x91000400},
                       8);
        if (size < 3)
          Differential({VectorCopy(0, size, lane, rd, 1, false),
                        VectorCopy(1, size, 0, 3, 0, false),
                        VectorCopy(5, size, lane, 2, 1, true),
                        0x91000400},
                       32);
        if (size < 2)
          Differential({VectorCopy(5, size, lane, 2, 1, false), 0x91000400, 0x91000400, 0x91000400},
                       32);
      }
}
TEST(UnifiedNativeTest, ScalarVectorCopyClearsAllUnusedBitsAndRejectsReservedDup) {
  for (unsigned size = 0; size < 4; ++size)
    for (unsigned lane = 0; lane < (16u >> size); ++lane)
      for (unsigned rd : {0u, 1u, 31u}) {
        const uint32_t word =
            0x5e000400u | (((1u << size) | (lane << (size + 1))) << 16) | (1u << 5) | rd;
        Differential({word, 0x91000400, 0x91000400, 0x91000400}, 32);
        if (lane) EXPECT_FALSE(opt::SupportsArm64(VectorCopy(1, size, lane, rd, 0), 0x4000));
      }
}
TEST(UnifiedNativeTest, VectorSpillsParallelEdgesAndLoopsKeepBothHalves) {
  std::vector<uint32_t> pressure;
  for (unsigned r = 0; r < 24; ++r) pressure.push_back(VectorCopy(3, 3, r & 1, r, r));
  for (unsigned r = 0; r < 24; ++r) pressure.push_back(VectorCopy(7, 3, r & 1, r, r));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(pressure, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  Differential(pressure, 32);
  // Swap complete vectors using a temporary, including a root backedge.
  Differential({VectorCopy(0, 3, 0, 2, 0),
                VectorCopy(8, 3, 1, 2, 0, true, true),
                VectorCopy(0, 3, 0, 0, 1),
                VectorCopy(8, 3, 1, 0, 1, true, true),
                VectorCopy(0, 3, 0, 1, 2),
                VectorCopy(8, 3, 1, 1, 2, true, true),
                0xd1000529,
                Cbnz(9, -7)},
               64);
}
void VectorMemoryDifferential(uint32_t op, bool unaligned = false) {
  alignas(16) std::array<uint8_t, 512> data;
  for (unsigned i = 0; i < data.size(); ++i) data[i] = (i * 73 + 0x81) & 255;
  std::vector<uint32_t> words{0x91000463, op, 0x91000463, 0x91000463};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ScopedExecRegion exec(&code);
  auto before = data;
  ThreadState actual{}, expected{};
  for (unsigned r = 0; r < 32; ++r)
    actual.cpu.v[r] = (__uint128_t{0x9876543210fedcbaULL + r} << 64) | (0xabcdef0123456789ULL - r);
  actual.cpu.x[1] = 1;
  actual.cpu.x[2] = actual.cpu.sp = ToGuestAddr(data.data() + 160 + unsigned(unaligned));
  actual.cpu.flags = 13;
  expected.cpu = actual.cpu;
  expected.cpu.insn_addr = ToGuestAddr(words.data());
  for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
  auto expected_data = data;
  data = before;
  MemoryReference(words, actual.cpu, expected.cpu, data.data(), data.size());
  EXPECT_EQ(data, expected_data);
  data = before;
  ExecuteNative(exec.GetHostCodeAddr(), words, actual);
  Compare(actual.cpu, expected.cpu);
  EXPECT_EQ(data, expected_data);
}
TEST(UnifiedNativeTest, VectorMemoryWidthsAddressingWritebackAndRegister31) {
  for (unsigned size = 0; size <= 4; ++size)
    for (bool load : {false, true})
      for (unsigned rn : {2u, 31u})
        for (unsigned rt : {2u, 31u}) {
          const uint32_t bits =
              (size == 4 ? 0x00800000u : size << 30) | (unsigned(load) << 22) | (rn << 5) | rt;
          VectorMemoryDifferential(0x3d000000u | bits | (3u << 10));
          for (unsigned mode : {0u, 1u, 3u})
            for (int offset : {-16, 0, 7})
              VectorMemoryDifferential(
                  0x3c000000u | bits | ((uint32_t(offset) & 511) << 12) | (mode << 10), true);
          for (unsigned extend : {2u, 3u, 6u, 7u})
            for (unsigned scaled : {0u, 1u})
              VectorMemoryDifferential(0x3c200800u | bits | (1u << 16) | (extend << 13) |
                                       (scaled << 12));
        }
  for (uint32_t invalid : {0x7dc00000u, 0xfd800000u, 0x3c200800u, 0xec000000u, 0xdc000000u})
    EXPECT_FALSE(opt::SupportsArm64(invalid, 0x4000));
}
TEST(UnifiedNativeTest, VectorPairAndLiteralMemoryMatchIndependentInterpreter) {
  for (unsigned size = 0; size < 3; ++size)
    for (bool load : {false, true})
      for (unsigned mode = 0; mode < 4; ++mode)
        for (unsigned rn : {2u, 31u}) {
          const uint32_t word = 0x2c000000u | (size << 30) | (mode << 23) | (unsigned(load) << 22) |
                                (0x7du << 15) | (31u << 10) | (rn << 5) | 2;
          VectorMemoryDifferential(word, true);
        }
  for (unsigned opc = 0; opc < 3; ++opc) {
    std::vector<uint32_t> words{
        0x91000463, 0xd503201f, 0x1c000000u | (opc << 30) | (0x7fffeu << 5) | 31, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    ThreadState actual{}, expected{};
    expected.cpu.insn_addr = ToGuestAddr(words.data());
    for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
    MemoryReference(words, actual.cpu, expected.cpu, words.data(), words.size() * 4);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, VectorFaultRestoresDirtySpilledLanesAndDefersWriteback) {
  auto* area = static_cast<uint8_t*>(
      mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(area, MAP_FAILED);
  ASSERT_EQ(mprotect(area + 4096, 4096, PROT_NONE), 0);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (bool load : {false, true})
    for (bool pair : {false, true})
      for (unsigned successful_halves = 0; successful_halves < (pair ? 4u : 2u);
           ++successful_halves) {
        std::vector<uint32_t> words;
        for (unsigned r = 0; r < 24; ++r) words.push_back(VectorCopy(3, 3, r & 1, r, r));
        const uint32_t op =
            pair ? 0xac800000u | (2u << 15) | (1u << 10) : 0x3c800400u | (16u << 12);
        words.push_back(op | (unsigned(load) << 22) | (28u << 5));
        words.push_back(0x91000400);
        MachineCode code;
        TranslationMetrics metrics;
        Compile(words, code, metrics);
        ASSERT_GT(metrics.unified_native_spills, 0u);
        auto installed = GetDefaultCodePoolInstance()->Add(&code);
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 31; ++r) actual.cpu.x[r] = 0x12345678 + r;
        for (unsigned r = 0; r < 32; ++r)
          actual.cpu.v[r] =
              (__uint128_t{0xfedcba9876543210ULL + r} << 64) | (0x876543210abcdefULL + r);
        actual.cpu.x[28] = ToGuestAddr(area + 4096 - successful_halves * 8);
        expected.cpu = actual.cpu;
        expected.cpu.insn_addr = ToGuestAddr(words.data());
        for (unsigned i = 0; i < 24; ++i) InterpretInsn(&expected);
        std::memset(area, 0, 4096);
        active = &actual;
        fault_seen = 0;
        ExecuteNative(installed, words, actual);
        EXPECT_EQ(fault_seen, 1);
        Compare(actual.cpu, expected.cpu);
        if (!load)
          for (unsigned i = 0; i < successful_halves; ++i) {
            uint64_t value = 0;
            std::memcpy(&value, area + 4096 - successful_halves * 8 + i * 8, 8);
            EXPECT_EQ(value, uint64_t(expected.cpu.v[i / 2] >> ((i & 1) * 64)));
          }
      }
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 8192), 0);
}
TEST(UnifiedNativeTest, QLoadsUseWholeVectorOrScalarFallbackAndRecoverEveryByteBoundary) {
  const unsigned long caps = getauxval(AT_HWCAP);
  if (!(caps & HWCAP_LOONGARCH_UAL)) GTEST_SKIP() << "Requires native unaligned loads";
  const auto page = static_cast<size_t>(getpagesize());
  auto* memory = static_cast<uint8_t*>(
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(memory, MAP_FAILED);
  for (size_t i = 0; i < page; ++i) memory[i] = uint8_t(i * 37);
  ASSERT_EQ(mprotect(memory + page, page, PROT_NONE), 0);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (bool whole : {false, true}) {
    // Dirty Q0 must survive a fault even when its old allocation can be reused
    // by the load's destination. Postindex X1 commits only after success.
    const std::vector<uint32_t> words{0x4e181c00, 0x3cc10420, 0x91000400, 0xd503201f};
    LiteTranslateParams p;
    p.allow_dispatch = false;
    p.enable_integer_ir = p.enable_unified_native = true;
    p.target_hwcap = whole ? caps : caps & ~HWCAP_LOONGARCH_UAL;
    p.end_pc = ToGuestAddr(words.data() + words.size());
    MachineCode code;
    TranslationMetrics metrics;
    p.metrics = &metrics;
    ASSERT_TRUE(std::get<0>(TryUnifiedNative(ToGuestAddr(words.data()), &code, p)));
    ASSERT_EQ(metrics.unified_native_regions, 1u);
    auto installed = GetDefaultCodePoolInstance()->Add(&code);
    for (unsigned available = 0; available < 16; ++available) {
      ThreadState state{};
      state.cpu.x[0] = 0x123456789abcdef0ULL;
      state.cpu.x[1] = ToGuestAddr(memory + page - available) | 0xab00000000000000ULL;
      state.cpu.v[0] = (__uint128_t{99} << 64) | 77;
      ThreadState expected{};
      expected.cpu = state.cpu;
      expected.cpu.v[0] = (__uint128_t{state.cpu.x[0]} << 64) | 77;
      expected.cpu.insn_addr = ToGuestAddr(words.data() + 1);
      active = &state;
      fault_seen = 0;
      ExecuteNative(installed, words, state);
      EXPECT_EQ(fault_seen, 1) << whole << " available=" << available;
      Compare(state.cpu, expected.cpu);
    }
    for (unsigned offset = 0; offset < 16; ++offset) {
      ThreadState state{};
      state.cpu.x[0] = 19;
      state.cpu.x[1] = ToGuestAddr(memory + 64 + offset);
      ExecuteNative(installed, words, state);
      __uint128_t expected;
      std::memcpy(&expected, memory + 64 + offset, 16);
      EXPECT_TRUE(state.cpu.v[0] == expected);
      EXPECT_EQ(state.cpu.x[0], 20u);
      EXPECT_EQ(state.cpu.x[1], ToGuestAddr(memory + 80 + offset));
    }
  }
  active = nullptr;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  ASSERT_EQ(munmap(memory, page * 2), 0);
}
TEST(UnifiedNativeTest, PendingSignalMaterializesVectorLoopParameters) {
  std::vector<uint32_t> words{
      0x91000400, VectorCopy(3, 3, 1, 0, 0), VectorCopy(0, 3, 1, 1, 0), 0x17fffffd};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ScopedExecRegion exec(&code);
  ThreadState state{};
  state.cpu.x[0] = 123;
  state.cpu.v[0] = (__uint128_t{456} << 64) | 789;
  state.pending_signals_status.store(kPendingSignalsPresent);
  ExecuteNative(exec.GetHostCodeAddr(), words, state);
  EXPECT_EQ(state.cpu.x[0], 124u);
  EXPECT_EQ(uint64_t(state.cpu.v[0]), 789u);
  EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 124u);
  EXPECT_EQ(uint64_t(state.cpu.v[1]), 124u);
  EXPECT_EQ(uint64_t(state.cpu.v[1] >> 64), 124u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data()));
}
TEST(UnifiedNativeTest, VectorAllocationSpillsAndRecoveryKeepDisjointBanks) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) {
    words.push_back(0x91000400u | (r << 5) | r);
    words.push_back(VectorCopy(3, 3, r & 1, r, r));
  }
  words.push_back(0x3dc00380);  // LDR Q0,[X28]
  auto ir = opt::BuildArm64Region(words, 0x4000);
  ASSERT_TRUE(ir.region);
  const std::array<unsigned, 2> regs{4, 5}, vectors{9, 10};
  auto plan = opt::AllocateNative(*ir.region, regs, vectors);
  ASSERT_TRUE(plan);
  ASSERT_GT(plan->spilled_values, 0u);
  std::vector<unsigned> scalar, vector;
  for (const auto& loc : plan->locations)
    if (loc && loc->kind == opt::LocationKind::kSpill) {
      (loc->type == opt::Type::kV128 ? vector : scalar).push_back(loc->index);
      EXPECT_EQ(loc->index % (loc->type == opt::Type::kV128 ? 16 : 8), 0u);
    }
  ASSERT_FALSE(scalar.empty());
  ASSERT_FALSE(vector.empty());
  for (unsigned a : scalar)
    for (unsigned b : vector) EXPECT_TRUE(a + 8 <= b || b + 16 <= a);
  for (unsigned snap = 0; snap < ir.region->snapshots.size(); ++snap)
    EXPECT_TRUE(opt::LowerRecovery(
        *ir.region, snap, plan->locations, 1, 0, 4, {32, 32, plan->spill_bytes}));
  auto spilled = opt::AllocateNative(*ir.region, regs);
  ASSERT_TRUE(spilled);
  for (const auto& loc : spilled->locations)
    if (loc) EXPECT_NE(loc->kind, opt::LocationKind::kVector);
  const std::array<unsigned, 2> duplicate{9, 9};
  EXPECT_FALSE(opt::AllocateNative(*ir.region, regs, duplicate));
}
TEST(UnifiedNativeTest, VectorNodesRequireTargetLsxBeforePublishingCode) {
  std::vector<uint32_t> words{0x91000400, 0x91000400, 0x91000400, 0x3d800000};  // STR Q0,[X0]
  LiteTranslateParams p;
  p.enable_unified_native = true;
  p.enable_integer_ir = true;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  p.target_hwcap = 0;
  MachineCode code;
  EXPECT_FALSE(std::get<0>(TryUnifiedNative(ToGuestAddr(words.data()), &code, p)));
  EXPECT_EQ(code.install_size(), 0u);
}

#include "lsx_normal_fp_oracle.inc"
#include "math_fp_oracle.inc"
template <typename Oracle, size_t Rows>
void NativeFpOracle(const Oracle& test,
                    const uint64_t (&values)[Rows][128],
                    unsigned& forms,
                    bool cube = false,
                    bool exhaustive_half = false) {
  if (!opt::SupportsArm64(test.code[0], 0x4000)) return;
  ++forms;
  for (unsigned alias = 0; alias < 3; ++alias) {
    const uint32_t word = test.code[alias];
    SCOPED_TRACE(testing::Message() << test.name << " alias=" << alias);
    const std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ASSERT_EQ(metrics.unified_native_regions, 1u);
    ScopedExecRegion exec(&code);
    for (unsigned control = 0; control < (Rows == 3 ? 64u : 16u); ++control)
      for (unsigned block = 0; block < 16; ++block) {
        uint64_t hash = 14695981039346656037ULL;
        auto mix = [&](uint64_t value) { hash = (hash ^ value) * 1099511628211ULL; };
        const unsigned chunk = exhaustive_half ? 4096 : cube ? 256 : 8;
        for (unsigned seed = block * chunk; seed < (block + 1) * chunk; ++seed) {
          ThreadState state{};
          for (unsigned reg = 0; reg < 4; ++reg) {
            const unsigned registers[] = {1, 2, 0, 31};
            for (unsigned lane = 0; lane < 128 / test.width; ++lane) {
              const unsigned component = (reg == 0   ? seed >> 8
                                          : reg == 1 ? seed >> 4
                                          : reg == 2 ? seed
                                                     : (seed >> 8) + (seed >> 4) + seed) &
                                         15;
              const unsigned index = cube ? component + lane * 17 : seed + lane * 17 + reg * 29;
              const uint64_t value =
                  exhaustive_half ? (index & 65535)
                                  : values[test.width == 16 ? 2 : test.width == 64][index % 128];
              state.cpu.v[registers[reg]] |= __uint128_t{value} << (lane * test.width);
            }
          }
          state.cpu.x[0] = uint64_t(state.cpu.v[1]);
          state.cpu.x[1] = uint64_t(state.cpu.v[2]);
          state.cpu.x[2] = uint64_t(state.cpu.v[0]);
          state.cpu.flags = 0xb;
          state.cpu.cached_fpcr =
              ((control & 3) << 22) | (((control >> 2) & 7) << 24) | ((control >> 5) << 19);
          state.cpu.emulated_fpsr = 0x08000002;
          uint32_t saved, observed;
          constexpr uint32_t sentinel = 0x001f0300;
          asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                       : "=&r"(saved)
                       : "r"(sentinel)
                       : "memory");
          ExecuteNative(exec.GetHostCodeAddr(), words, state);
          asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                       : "=&r"(observed)
                       : "r"(saved)
                       : "memory");
          ASSERT_TRUE(HostFcsrPreserved(observed, sentinel));
          ASSERT_EQ(state.cpu.cached_fpcr,
                    ((control & 3) << 22) | (((control >> 2) & 7) << 24) | ((control >> 5) << 19));
          for (unsigned reg : {0u, 1u, 2u, 31u}) {
            mix(uint64_t(state.cpu.v[reg]));
            mix(uint64_t(state.cpu.v[reg] >> 64));
          }
          mix(state.cpu.x[0]);
          mix(state.cpu.x[1]);
          mix(uint64_t{state.cpu.flags} << 28);
          mix(state.cpu.emulated_fpsr);
          ASSERT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + words.size()));
        }
        ASSERT_EQ(hash, test.hash[alias][control][block])
            << "control=" << control << " block=" << block;
      }
  }
}
TEST(UnifiedNativeTest, FloatingPointMatchesIndependentQemuOracleAndRestoresHostFcsr) {
  unsigned math_forms = 0, ordinary_forms = 0;
  for (const auto& test : kMathFpOracle) NativeFpOracle(test, kMathFpValues, math_forms);
  for (const auto& test : kLsxNormalFpOracle)
    NativeFpOracle(test, kLsxNormalFpValues, ordinary_forms);
  // Both historical math data sets also contain eight CRC forms, now admitted.
  // The normal set additionally includes FCVTN/FCVTN2 half conversions.
  // Keep exact counts so rejection cannot hide coverage loss.
  EXPECT_EQ(math_forms, 303u);
  EXPECT_EQ(ordinary_forms, 305u);
  RecordProperty("math_forms", math_forms);
  RecordProperty("ordinary_forms", ordinary_forms);
}
TEST(UnifiedNativeTest, ReusedVectorClassificationsSurviveSlowPathsAndLoopReentry) {
  std::vector<uint32_t> words(8, 0x4e22cc20);  // FMLA v0.4s,v1.4s,v2.4s.
  words.push_back(0x4ea41c81);  // MOV v1.16b,v4.16b replaces a formerly cached operand.
  for (unsigned i = 0; i < 8; ++i) words.push_back(0x4e22cc20);
  words.push_back(0xd1000400);  // SUB x0,x0,#1.
  words.push_back(Cbnz(0, -18));
  MachineCode native, legacy;
  TranslationMetrics metrics;
  Compile(words, native, metrics);
  LiteTranslateParams p;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  p.allow_dispatch = false;
  p.enable_unified_native = false;
  p.enable_forward_links = true;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &legacy, p)));
  ScopedExecRegion fast(&native), reference(&legacy);
  constexpr uint32_t values[] = {
      0, 0x80000000, 0x3f000000, 0x3f800001, 1, 0x00800000, 0x7f800000, 0x7fc12345, 0x7f812345};
  for (uint32_t fpcr : {0u, 0x01000000u, 0x03000000u, 0x00c00000u})
    for (uint32_t input : values)
      for (uint32_t replacement : values) {
        ThreadState actual{}, expected{};
        actual.cpu.x[0] = 2;
        actual.cpu.cached_fpcr = fpcr;
        actual.cpu.emulated_fpsr = 0x08000002;
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t bits = r == 1 ? input : r == 4 ? replacement : 0x3f000000;
          const uint64_t pair = bits | (bits << 32);
          actual.cpu.v[r] = (__uint128_t{pair} << 64) | pair;
        }
        expected.cpu = actual.cpu;
        ExecuteNative(reference.GetHostCodeAddr(), words, expected);
        ExecuteNative(fast.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
      }
}
TEST(UnifiedNativeTest, DeadNumericResultRetainsStickyStatusAndLocalCallsPreserveLiveValues) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x91000400u | (r << 5) | r);
  // Every invalid result except the last is dead; all FPSR dependencies remain live.
  for (unsigned i = 0; i < 8; ++i) words.push_back(0x6e22dc20);
  words.push_back(0x4e080c60);  // DUP v0.2d, x3 overwrites the last invalid result too.
  words.push_back(0xd53b4428);  // MRS x8, FPSR.
  words.push_back(0xd53b4409);  // MRS x9, FPCR.
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  ScopedExecRegion exec(&code);
  ThreadState actual{}, expected{};
  for (unsigned r = 0; r < 31; ++r) actual.cpu.x[r] = 0x12345678 + r;
  actual.cpu.v[1] = __uint128_t{0x7f8000007f800000ULL} << 64 | 0x7f8000007f800000ULL;
  actual.cpu.cached_fpcr = 0x03000000;
  actual.cpu.emulated_fpsr = 0x08000002;
  actual.cpu.flags = 0xb;
  expected.cpu = actual.cpu;
  for (unsigned r = 0; r < 24; ++r) ++expected.cpu.x[r];
  expected.cpu.v[0] = __uint128_t{expected.cpu.x[3]} << 64 | expected.cpu.x[3];
  expected.cpu.emulated_fpsr |= 1;
  expected.cpu.x[8] = expected.cpu.emulated_fpsr;
  expected.cpu.x[9] = expected.cpu.cached_fpcr;
  expected.cpu.insn_addr = ToGuestAddr(words.data() + words.size());
  ExecuteNative(exec.GetHostCodeAddr(), words, actual);
  Compare(actual.cpu, expected.cpu);
}
TEST(UnifiedNativeTest, FloatingPointSpillsAndStatusRecoverBeforeFollowingFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x6e20dc00u | (31u << 16) | (30u << 5) | r);
  words.push_back(0xf9400380);  // LDR x0, [x28].
  words.push_back(0x91000400);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  actual.cpu.v[30] = __uint128_t{0x7f8000007f800000ULL} << 64 | 0x7f8000007f800000ULL;
  actual.cpu.cached_fpcr = 0x03000000;
  actual.cpu.emulated_fpsr = 0x08000002;
  actual.cpu.flags = 0xb;
  actual.cpu.x[28] = ToGuestAddr(area);
  expected.cpu = actual.cpu;
  for (unsigned r = 0; r < 24; ++r)
    expected.cpu.v[r] = __uint128_t{0x7fc000007fc00000ULL} << 64 | 0x7fc000007fc00000ULL;
  expected.cpu.emulated_fpsr |= 1;
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 24);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}

TEST(UnifiedNativeTest, ExplicitFpControlAndStatusWritesOrderArithmeticAcrossBranches) {
  // Set upward rounding, force an inexact operation, clear status, restore
  // round-to-nearest, then force invalid. All state remains SSA across B.
  const std::vector<uint32_t> words{0xd51b4400,
                                    0x1e222823,
                                    0xd53b4424,
                                    0xd51b443f,
                                    0x14000001,
                                    0xd51b441f,
                                    0x6e26dca7,
                                    0xd53b4428,
                                    0xd53b4409};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ScopedExecRegion exec(&code);
  ThreadState actual{};
  actual.cpu.x[0] = 1u << 22;    // Round +inf.
  actual.cpu.v[1] = 0x3f800000;  // 1.0f.
  actual.cpu.v[2] = 0x33800000;  // 2^-24: half an ulp at 1.0.
  actual.cpu.v[5] = __uint128_t{0x7f8000007f800000ULL} << 64 | 0x7f8000007f800000ULL;
  actual.cpu.emulated_fpsr = 0x08000002;
  ExecuteNative(exec.GetHostCodeAddr(), words, actual);
  EXPECT_EQ(uint64_t(actual.cpu.v[3]), 0x3f800001u);
  EXPECT_EQ(uint64_t(actual.cpu.v[3] >> 64), 0u);
  EXPECT_EQ(actual.cpu.x[4], 0x08000012u);
  EXPECT_EQ(actual.cpu.x[8], 1u);
  EXPECT_EQ(actual.cpu.emulated_fpsr, 1u);
  EXPECT_EQ(actual.cpu.x[9], 0u);
  EXPECT_EQ(actual.cpu.cached_fpcr, 0u);
  EXPECT_EQ(uint64_t(actual.cpu.v[7]), 0x7fc000007fc00000ULL);
  EXPECT_EQ(uint64_t(actual.cpu.v[7] >> 64), 0x7fc000007fc00000ULL);
}
TEST(UnifiedNativeTest, FpStateWritesTruncateAndRecoverAtMemoryFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  const std::vector<uint32_t> words{0xd51b4400, 0xd51b4421, 0xf9400043, 0xd503201f};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{};
  actual.cpu.x[0] = 0xdeadbeef03c00000ULL;
  actual.cpu.x[1] = 0xdeadbeef08000093ULL;
  actual.cpu.x[2] = ToGuestAddr(area);
  actual.cpu.x[3] = 0x76543210;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  EXPECT_EQ(actual.cpu.x[3], 0x76543210u);
  EXPECT_EQ(actual.cpu.cached_fpcr, 0x03c00000u);
  EXPECT_EQ(actual.cpu.emulated_fpsr, 0x08000093u);
  EXPECT_EQ(actual.cpu.insn_addr, ToGuestAddr(words.data() + 2));
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}

#include "fma_decode_oracle.inc"
#include "unified_fp31_oracle.inc"
TEST(UnifiedNativeTest, ScalarFusedAndDivideMatchQemuSpecialValueCube) {
  unsigned forms = 0;
  for (const auto& test : kUnifiedFp31Oracle) NativeFpOracle(test, kUnifiedFp31Values, forms, true);
  EXPECT_EQ(forms, 13u);
  RecordProperty("forms", forms);
  RecordProperty("native_executions", forms * 3 * 16 * 4096);
}
TEST(UnifiedNativeTest, ScalarFusedEveryAddendRegisterAndObservedEncoding) {
  for (const auto& test : kFmaDecodeOracle) {
    SCOPED_TRACE(testing::Message() << "word=" << std::hex << test.word);
    const std::vector<uint32_t> words{test.word, 0xd503201f, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ASSERT_EQ(metrics.unified_native_regions, 1u);
    ScopedExecRegion exec(&code);
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned seed = 0; seed < 4; ++seed) {
      ThreadState state{};
      memcpy(state.cpu.v, kFmaDecodeVectors[(test.word >> 22) & 1][seed], sizeof(state.cpu.v));
      state.cpu.flags = 0xb;
      state.cpu.sp = 0x123456780;
      for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1122334455667788ULL + r;
      const CPUState initial = state.cpu;
      ExecuteNative(exec.GetHostCodeAddr(), words, state);
      const auto* vectors = reinterpret_cast<const uint64_t*>(state.cpu.v);
      for (unsigned i = 0; i < 64; ++i) hash = (hash ^ vectors[i]) * 1099511628211ULL;
      ASSERT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + words.size()));
      EXPECT_EQ(memcmp(state.cpu.x, initial.x, sizeof(state.cpu.x)), 0);
      EXPECT_EQ(state.cpu.flags, initial.flags);
      EXPECT_EQ(state.cpu.sp, initial.sp);
      EXPECT_EQ(state.cpu.emulated_fpsr, 0u);
      EXPECT_EQ(state.cpu.cached_fpcr, 0u);
    }
    ASSERT_EQ(hash, test.hash);
  }
  RecordProperty("encodings_with_aliases", std::size(kFmaDecodeOracle));
}
TEST(UnifiedNativeTest, ScalarFusedAndDivideRecoverBothResultsAndStatusAtFollowingFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  const std::vector<uint32_t> words{0x1f420c20, 0x1e6618a4, 0xd53b4428, 0xf9400149};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState state{};
  state.cpu.v[1] = 0x3ff0000000000000ULL;
  state.cpu.v[2] = 0x4000000000000000ULL;
  state.cpu.v[3] = 0x4008000000000000ULL;
  state.cpu.v[5] = 0x3ff0000000000000ULL;
  state.cpu.x[10] = ToGuestAddr(area);
  state.cpu.x[9] = 123;
  state.cpu.emulated_fpsr = 0x08000000;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &state;
  fault_seen = 0;
  ExecuteNative(installed, words, state);
  EXPECT_EQ(fault_seen, 1);
  EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x4014000000000000ULL);
  EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0u);
  EXPECT_EQ(uint64_t(state.cpu.v[4]), 0x7ff0000000000000ULL);
  EXPECT_EQ(uint64_t(state.cpu.v[4] >> 64), 0u);
  EXPECT_EQ(state.cpu.x[8], 0x08000002u);
  EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000002u);
  EXPECT_EQ(state.cpu.x[9], 123u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 3));
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_fp32_oracle.inc"
TEST(UnifiedNativeTest, GeneralIntegerToFloatEveryScaleMatchesQemu) {
  unsigned forms = 0;
  for (const auto& test : kUnifiedFp32Oracle) NativeFpOracle(test, kUnifiedFp32Values, forms);
  EXPECT_EQ(forms, 392u);
  RecordProperty("forms", forms);
  RecordProperty("native_executions", forms * 3 * 16 * 128);
}
TEST(UnifiedNativeTest, GeneralIntegerToFloatPreservesSourceAndRecoversRoundedResultAtFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  // SCVTF S0,X1; UCVTF D31,XZR; MRS X8,FPSR; fault LDR X9,[X10].
  const std::vector<uint32_t> words{0x9e220020, 0x9e6303ff, 0xd53b4428, 0xf9400149};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState state{};
  state.cpu.x[1] = 0x7fffffffffffffffULL;
  state.cpu.x[9] = 123;
  state.cpu.x[10] = ToGuestAddr(area);
  state.cpu.sp = 0x123456789;
  state.cpu.v[31] = ~__uint128_t{0};
  state.cpu.cached_fpcr = 3u << 22;  // Toward zero: largest float below 2^63.
  state.cpu.emulated_fpsr = 0x08000002;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &state;
  fault_seen = 0;
  ExecuteNative(installed, words, state);
  EXPECT_EQ(fault_seen, 1);
  EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x5effffffu);
  EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0u);
  EXPECT_EQ(state.cpu.v[31], 0u);
  EXPECT_EQ(state.cpu.x[1], 0x7fffffffffffffffULL);
  EXPECT_EQ(state.cpu.sp, 0x123456789u);
  EXPECT_EQ(state.cpu.x[8], 0x08000012u);
  EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000012u);
  EXPECT_EQ(state.cpu.cached_fpcr, 3u << 22);
  EXPECT_EQ(state.cpu.x[9], 123u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 3));
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_fp33_oracle.inc"
TEST(UnifiedNativeTest, PrecisionConversionsMatchQemuIncludingAlternativeHalfAndFz16) {
  unsigned forms = 0;
  for (const auto& test : kUnifiedFp33Oracle) NativeFpOracle(test, kUnifiedFp33Values, forms);
  EXPECT_EQ(forms, 14u);
  RecordProperty("forms", forms);
  RecordProperty("native_executions", forms * 3 * 64 * 128);
}
TEST(UnifiedNativeTest, PrecisionConversionRecoversDirectDoubleToHalfAndStatusAtFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  // FCVT H0,D1; FCVT D2,H0; MRS X8,FPSR; fault LDR X9,[X10].
  const std::vector<uint32_t> words{0x1e63c020, 0x1ee2c002, 0xd53b4428, 0xf9400149};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState state{};
  // Just below an H midpoint, but S conversion would round up to the midpoint.
  state.cpu.v[1] = 0x3ff005ffffffffffULL;
  state.cpu.x[9] = 123;
  state.cpu.x[10] = ToGuestAddr(area);
  state.cpu.emulated_fpsr = 0x08000002;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &state;
  fault_seen = 0;
  ExecuteNative(installed, words, state);
  EXPECT_EQ(fault_seen, 1);
  EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x3c01u);
  EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0u);
  EXPECT_EQ(uint64_t(state.cpu.v[2]), 0x3ff0040000000000ULL);
  EXPECT_EQ(uint64_t(state.cpu.v[2] >> 64), 0u);
  EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000012u);
  EXPECT_EQ(state.cpu.x[8], 0x08000012u);
  EXPECT_EQ(state.cpu.x[9], 123u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 3));
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "fp_compare_oracle.inc"
TEST(UnifiedNativeTest, FpNzcvCompareAndConditionalFormsMatchIndependentQemu) {
  unsigned forms = 0, executions = 0;
  for (const auto& test : kCompareOracle) {
    ++forms;
    uint64_t hash = 14695981039346656037ULL;
    for (unsigned alias = 0; alias < 3; ++alias) {
      const std::vector<uint32_t> words{test.code[alias], 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ASSERT_EQ(metrics.unified_native_regions, 1u);
      ScopedExecRegion exec(&code);
      for (unsigned fz = 0; fz < 2; ++fz)
        for (unsigned l = 0; l < 26; ++l)
          for (unsigned r = 0; r < 26; ++r) {
            if (test.conditional && r != (l * 7 + 3) % 26) continue;
            for (unsigned flags = 0; flags < (test.conditional ? 16u : 1u); ++flags) {
              ThreadState state{};
              const auto lhs = kCompareValues[test.width == 64][l],
                         rhs = kCompareValues[test.width == 64][r];
              for (unsigned n : {0u, 1u, 31u}) memcpy(&state.cpu.v[n], &lhs, 8);
              for (unsigned m : {2u, 30u}) memcpy(&state.cpu.v[m], &rhs, 8);
              state.cpu.flags = flags;
              state.cpu.cached_fpcr = fz << 24;
              state.cpu.emulated_fpsr = 0x08000002;
              const CPUState initial = state.cpu;
              uint32_t saved, observed;
              constexpr uint32_t sentinel = 0x001f0300;
              asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                           : "=&r"(saved)
                           : "r"(sentinel)
                           : "memory");
              ExecuteNative(exec.GetHostCodeAddr(), words, state);
              asm volatile("movfcsr2gr %0, $fcsr0\nmovgr2fcsr $fcsr0, %1"
                           : "=&r"(observed)
                           : "r"(saved)
                           : "memory");
              ASSERT_EQ(observed, sentinel);
              ASSERT_EQ(state.cpu.cached_fpcr, initial.cached_fpcr);
              ASSERT_EQ(memcmp(state.cpu.v, initial.v, sizeof(state.cpu.v)), 0);
              ASSERT_EQ(memcmp(state.cpu.x, initial.x, sizeof(state.cpu.x)), 0);
              ASSERT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + words.size()));
              hash = (hash ^ (uint64_t{state.cpu.flags} << 28)) * 1099511628211ULL;
              hash = (hash ^ state.cpu.emulated_fpsr) * 1099511628211ULL;
              ++executions;
            }
          }
    }
    ASSERT_EQ(hash, test.hash) << test.name;
  }
  EXPECT_EQ(forms, 136u);
  EXPECT_EQ(executions, 351936u);
  RecordProperty("forms", forms);
  RecordProperty("native_executions", executions);
}
TEST(UnifiedNativeTest, FpConditionalSelectAllConditionsCopiesBitsWithoutExceptions) {
  unsigned executions = 0;
  for (unsigned width : {32u, 64u})
    for (unsigned cond = 0; cond < 16; ++cond)
      for (unsigned alias = 0; alias < 4; ++alias) {
        const unsigned rd = alias == 3 ? 31 : alias == 1 ? 1 : alias == 2 ? 2 : 0;
        const std::vector<uint32_t> words{
            0x1e220c20u | ((width == 64 ? 1u : 0u) << 22) | (cond << 12) | rd,
            0xd503201f,
            0xd503201f,
            0xd503201f};
        MachineCode code;
        TranslationMetrics metrics;
        Compile(words, code, metrics);
        ScopedExecRegion exec(&code);
        for (unsigned flags = 0; flags < 16; ++flags)
          for (unsigned seed = 0; seed < 26; ++seed) {
            ThreadState state{}, expected{};
            state.cpu.v[1] = (__uint128_t{UINT64_MAX} << 64) | kCompareValues[width == 64][seed];
            state.cpu.v[2] = (__uint128_t{0x1234567812345678ULL} << 64) |
                             kCompareValues[width == 64][(seed * 7 + 3) % 26];
            state.cpu.flags = flags;
            state.cpu.cached_fpcr = 0x03c00000;
            state.cpu.emulated_fpsr = 0x08000012;
            expected.cpu = state.cpu;
            expected.cpu.insn_addr = ToGuestAddr(words.data());
            for (unsigned i = 0; i < words.size(); ++i) InterpretInsn(&expected);
            ExecuteNative(exec.GetHostCodeAddr(), words, state);
            Compare(state.cpu, expected.cpu);
            ++executions;
          }
      }
  EXPECT_EQ(executions, 53248u);
  RecordProperty("native_executions", executions);
}
TEST(UnifiedNativeTest, FpConditionalCompareSkipsExceptionsAndRecoversFlagsAtFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  const std::vector<uint32_t> words{0x1e222020, 0x1e240478, 0x1e664ca0, 0xd53b4428, 0xf9400149};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (bool equal : {false, true}) {
    ThreadState state{};
    state.cpu.v[1] = 0x3f800000;
    state.cpu.v[2] = equal ? 0x3f800000 : 0x40000000;
    state.cpu.v[3] = 0x7f800001;
    state.cpu.v[4] = 1;
    state.cpu.v[5] = 0x1111222233334444ULL;
    state.cpu.v[6] = 0x5555666677778888ULL;
    state.cpu.cached_fpcr = 1u << 24;
    state.cpu.emulated_fpsr = 0x08000002;
    state.cpu.x[9] = 123;
    state.cpu.x[10] = ToGuestAddr(area);
    active = &state;
    fault_seen = 0;
    ExecuteNative(installed, words, state);
    EXPECT_EQ(fault_seen, 1);
    EXPECT_EQ(state.cpu.flags, equal ? 3u : 8u);
    EXPECT_EQ(state.cpu.emulated_fpsr, equal ? 0x08000083u : 0x08000002u);
    EXPECT_EQ(state.cpu.x[8], state.cpu.emulated_fpsr);
    EXPECT_EQ(state.cpu.v[0], state.cpu.v[equal ? 6 : 5]);
    EXPECT_EQ(state.cpu.x[9], 123u);
    EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 4));
  }
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_half34_oracle.inc"
TEST(UnifiedNativeTest, EveryHalfEncodingWidensExactlyUnderAllControlModes) {
  unsigned forms = 0;
  for (const auto& test : kUnifiedHalf34Oracle)
    NativeFpOracle(test, kUnifiedHalf34Values, forms, false, true);
  EXPECT_EQ(forms, 4u);
  RecordProperty("forms", forms);
  RecordProperty("native_executions", forms * 3 * 64 * 65536);
}
#include "unified_fp35_oracle.inc"
TEST(UnifiedNativeTest, FloatToFixedIntegerEveryScaleMatchesQemu) {
  unsigned forms = 0;
  for (const auto& test : kUnifiedFp35Oracle) NativeFpOracle(test, kUnifiedFp35Values, forms);
  EXPECT_EQ(forms, 832u);
  RecordProperty("forms", forms);
  RecordProperty("native_executions", forms * 3 * 16 * 128);
}
TEST(UnifiedNativeTest, FloatToFixedIntegerRecoversMixedDestinationsAndStatusAtFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  // FCVTZS W0,D1,#1; FCVTZU X2,D3,#64; FCVTZS V4.4S,V5.4S,#32.
  const std::vector<uint32_t> words{0x1e58fc20, 0x9e590062, 0x4f20fca4, 0xd53b4428, 0xf9400149};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState state{};
  state.cpu.v[1] = 0xc1d0000000100000ULL;  // -2^30 - .25: truncation to INT_MIN is valid.
  state.cpu.v[3] = 0x3ff0000000000000ULL;  // 1 * 2^64 saturates with IOC.
  state.cpu.v[5] = __uint128_t{0x3e800000be800000ULL} | (__uint128_t{0x000000017f800000ULL} << 64);
  state.cpu.x[9] = 123;
  state.cpu.x[10] = ToGuestAddr(area);
  state.cpu.sp = 0x123456789;
  state.cpu.cached_fpcr = 1u << 22;
  state.cpu.emulated_fpsr = 0x08000002;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &state;
  fault_seen = 0;
  ExecuteNative(installed, words, state);
  EXPECT_EQ(fault_seen, 1);
  EXPECT_EQ(state.cpu.x[0], 0x80000000u);
  EXPECT_EQ(state.cpu.x[2], UINT64_MAX);
  EXPECT_EQ(uint64_t(state.cpu.v[4]), 0x40000000c0000000ULL);
  EXPECT_EQ(uint64_t(state.cpu.v[4] >> 64), 0x7fffffffu);
  EXPECT_EQ(state.cpu.x[8], 0x08000013u);
  EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000013u);
  EXPECT_EQ(state.cpu.cached_fpcr, 1u << 22);
  EXPECT_EQ(state.cpu.x[9], 123u);
  EXPECT_EQ(state.cpu.sp, 0x123456789u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 4));
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_fp36_oracle.inc"
TEST(UnifiedNativeTest, FpScalarPairsAndVectorReductionTreeMatchQemu) {
  unsigned forms = 0;
  for (const auto& test : kUnifiedFp36Oracle) NativeFpOracle(test, kUnifiedFp36Values, forms);
  EXPECT_EQ(forms, 12u);
  RecordProperty("forms", forms);
  RecordProperty("native_executions", forms * 3 * 16 * 128);
}
TEST(UnifiedNativeTest, FloatingBitTransfersPreservePayloadAndOtherLanes) {
  unsigned cases = 0;
  for (uint32_t opcode : {0x1e204000u,
                          0x1e604000u,
                          0x1ee04000u,
                          0x1e270000u,
                          0x9e670000u,
                          0x1e260000u,
                          0x9e660000u,
                          0x9eaf0000u,
                          0x9eae0000u})
    for (unsigned rd : {0u, 1u, 31u})
      for (unsigned rn : {0u, 1u, 31u}) {
        SCOPED_TRACE(testing::Message() << std::hex << opcode << " " << rd << " " << rn);
        Differential({opcode | (rn << 5) | rd, 0xd503201f, 0xd503201f, 0xd503201f}, 64);
        cases += 64;
      }
  RecordProperty("native_executions", cases);
}
TEST(UnifiedNativeTest, StaticFpClassGuardsMatchBaselineForExceptionalAndNormalBits) {
  for (unsigned width : {32u, 64u}) {
    const unsigned fraction = width == 32 ? 23 : 52;
    const uint64_t exponent = uint64_t(width == 32 ? 255 : 2047) << fraction;
    for (uint64_t bits : {uint64_t{0}, uint64_t{1}, exponent, exponent | 1,
                          exponent | (uint64_t{1} << (fraction - 1)), uint64_t{1} << fraction,
                          (uint64_t{1} << fraction) - 1, uint64_t{1} << (width - 1), UINT64_MAX,
                          width == 32 ? uint64_t{0x3f800000} : uint64_t{0x3ff0000000000000}}) {
      std::vector<uint32_t> words{0xd2800000u | (uint32_t(bits & 65535) << 5)};
      for (unsigned part = 1; part < 4; ++part)
        words.push_back(0xf2800000u | (part << 21) |
                        (uint32_t((bits >> (part * 16)) & 65535) << 5));
      const uint32_t dup = width == 32 ? 0x4e040c00 : 0x4e080c00;
      words.insert(words.end(), {dup, dup | 1, dup | 2, width == 32 ? 0x4e22cc20u : 0x4e62cc20u,
                                 width == 32 ? 0x1e226820u : 0x1e626820u});
      // The IR reference deliberately rejects FP. Compare with the baseline
      // native lowering, which is separately covered by the ARM oracle suite.
      MachineCode baseline, optimized;
      TranslationMetrics metrics;
      LiteTranslateParams params;
      params.allow_dispatch = false;
      params.enable_fp_class_analysis = false;
      params.enable_integer_ir = params.enable_unified_native = true;
      params.end_pc = ToGuestAddr(words.data() + words.size());
      ASSERT_TRUE(
          std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &baseline, params)));
      Compile(words, optimized, metrics);
      ScopedExecRegion old_code(&baseline), new_code(&optimized);
      for (unsigned control = 0; control < 16; ++control) {
        SCOPED_TRACE(testing::Message()
                     << width << " bits=" << std::hex << bits << " control=" << control);
        ThreadState expected{}, actual{};
        actual.cpu.cached_fpcr = ((control & 3) << 22) | ((control >> 2) << 24);
        actual.cpu.emulated_fpsr = 0x08000002;
        actual.cpu.flags = 0xb;
        expected.cpu = actual.cpu;
        ExecuteNative(old_code.GetHostCodeAddr(), words, expected);
        ExecuteNative(new_code.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
      }
    }
  }
}
TEST(UnifiedNativeTest, FloatingImmediateEveryBitPatternAndDestination) {
  unsigned cases = 0;
  for (unsigned imm = 0; imm < 256; ++imm)
    for (unsigned rd : {0u, 31u}) {
      for (uint32_t base : {0x1e201000u, 0x1e601000u, 0x1ee01000u}) {
        Differential({base | (imm << 13) | rd, 0xd503201f, 0xd503201f, 0xd503201f}, 1);
        ++cases;
      }
      for (uint32_t base : {0x0f00f400u, 0x4f00f400u, 0x6f00f400u}) {
        Differential({base | ((imm >> 5) << 16) | ((imm & 31) << 5) | rd,
                      0xd503201f,
                      0xd503201f,
                      0xd503201f},
                     1);
        ++cases;
      }
    }
  EXPECT_EQ(cases, 3072u);
  RecordProperty("native_executions", cases);
}
TEST(UnifiedNativeTest, FpReductionTreeAndBitTransferRecoverAtFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  // FMAXNMV S0,V1.4S; FMOV V0.D[1],X2; FMOV X3,V0.D[1]; MRS X8,FPSR; fault.
  const std::vector<uint32_t> words{0x6e30c820, 0x9eaf0040, 0x9eae0003, 0xd53b4428, 0xf9400149};
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState state{};
  state.cpu.v[1] = __uint128_t{0x3f8000007f800001ULL} | (__uint128_t{0x4040000040000000ULL} << 64);
  state.cpu.x[2] = 0x123456789abcdef0ULL;
  state.cpu.x[9] = 123;
  state.cpu.x[10] = ToGuestAddr(area);
  state.cpu.emulated_fpsr = 0x08000002;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &state;
  fault_seen = 0;
  ExecuteNative(installed, words, state);
  EXPECT_EQ(fault_seen, 1);
  EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x40400000u);
  EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), state.cpu.x[2]);
  EXPECT_EQ(state.cpu.x[3], state.cpu.x[2]);
  EXPECT_EQ(state.cpu.x[8], 0x08000003u);
  EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000003u);
  EXPECT_EQ(state.cpu.x[9], 123u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 4));
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_memory37.inc"
TEST(UnifiedNativeTest, StructureAndLaneMemoryAllLegalFormsMatchIndependentInterpreter) {
  for (const auto& test : kUnifiedMemory37Cases) {
    SCOPED_TRACE(test.name);
    VectorMemoryDifferential(test.code, true);
  }
  RecordProperty("native_encodings", std::size(kUnifiedMemory37Cases));
}
TEST(UnifiedNativeTest, StructureEveryAccessFaultRetainsDirtySpilledRegistersAndCommittedStores) {
  auto* area = static_cast<uint8_t*>(
      mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(area, MAP_FAILED);
  ASSERT_EQ(mprotect(area + 4096, 4096, PROT_NONE), 0);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  unsigned executions = 0;
  for (const auto& fault : kUnifiedMemory37Faults) {
    const auto& test = kUnifiedMemory37Cases[fault.index];
    SCOPED_TRACE(test.name);
    std::vector<uint32_t> words;
    for (unsigned r = 0; r < 32; ++r) words.push_back(VectorCopy(3, 3, r & 1, r, r));
    words.push_back(test.code);
    words.push_back(0xd503201f);
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ASSERT_GT(metrics.unified_native_spills, 0u);
    auto installed = GetDefaultCodePoolInstance()->Add(&code);
    for (unsigned cut = 0; cut < fault.bytes; cut += fault.access) {
      SCOPED_TRACE(cut);
      ThreadState actual{}, expected{};
      for (unsigned r = 0; r < 31; ++r) actual.cpu.x[r] = 0x12345678 + r;
      for (unsigned r = 0; r < 32; ++r)
        actual.cpu.v[r] =
            (__uint128_t{0xfedcba9876543210ULL + r} << 64) | (0x876543210abcdefULL + r);
      actual.cpu.x[2] = ToGuestAddr(area + 4096 - cut);
      actual.cpu.flags = 13;
      expected.cpu = actual.cpu;
      expected.cpu.insn_addr = ToGuestAddr(words.data());
      for (unsigned i = 0; i < 32; ++i) InterpretInsn(&expected);
      std::array<uint8_t, 128> reference_data{};
      reference_data.fill(0x5a);
      ThreadState reference{};
      reference.cpu = expected.cpu;
      reference.cpu.x[2] = ToGuestAddr(reference_data.data() + 32);
      InterpretInsn(&reference);
      std::memset(area, 0x5a, 4096);
      active = &actual;
      fault_seen = 0;
      ExecuteNative(installed, words, actual);
      EXPECT_EQ(fault_seen, 1);
      Compare(actual.cpu, expected.cpu);
      if (!(test.code & (1u << 22)))
        EXPECT_EQ(std::memcmp(area + 4096 - cut, reference_data.data() + 32, cut), 0);
      ++executions;
    }
  }
  RecordProperty("native_faults", executions);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 8192), 0);
}
#include "unified_vector38.inc"
TEST(UnifiedNativeTest, IntegerVectorArithmeticLogicShiftAndPermuteMatchIndependentInterpreter) {
  unsigned encodings = 0;
  for (const auto& test : kUnifiedVector38Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      Differential({word, 0xd503201f, 0xd503201f, 0xd503201f}, 32, true, true, true, true);
      ++encodings;
      if (HasFatalFailure()) return;
    }
  EXPECT_EQ(encodings, 11656u);
  RecordProperty("native_encodings", encodings);
  RecordProperty("native_executions", encodings * 32);
}
TEST(UnifiedNativeTest, IntegerVectorLiveBanksSpillsAndLoopEdgesPreserveFullResults) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e228400u | (r << 5) | r);  // ADD .16B
  for (unsigned r = 0; r < 24; ++r)
    words.push_back(0x6e601c00u | (((r + 1) % 24) << 16) | (r << 5) | r);  // BSL
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  Differential(words, 32, true, true, true, true);
}
TEST(UnifiedNativeTest, IntegerVectorDirtySpilledValuesRecoverAtRealPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e228400u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r)
    words.push_back(0x6e601c00u | (((r + 1) % 24) << 16) | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x38193819;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x08000012;
  expected.cpu = actual.cpu;
  expected.cpu.insn_addr = ToGuestAddr(words.data());
  for (unsigned i = 0; i < 48; ++i) InterpretInsn(&expected);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_vector39.inc"
#include "unified_vector39_oracle.inc"
void VectorIrExpected(const std::vector<uint32_t>& words, ThreadState& expected) {
  auto ir = opt::BuildArm64Region(words, ToGuestAddr(words.data()));
  ASSERT_TRUE(ir.region);
  opt::GuestState state;
  NoMemory memory;
  for (unsigned i = 0; i < 31; ++i) state.slots[i].low = expected.cpu.x[i];
  state.slots[31].low = expected.cpu.sp;
  for (unsigned i = 0; i < 32; ++i)
    state.slots[32 + i] = {uint64_t(expected.cpu.v[i]), uint64_t(expected.cpu.v[i] >> 64)};
  state.slots[opt::kNzcvSlot].low = expected.cpu.flags;
  state.slots[opt::kFpcrSlot].low = expected.cpu.cached_fpcr;
  state.slots[opt::kFpsrSlot].low = expected.cpu.emulated_fpsr;
  auto result = opt::Execute(*ir.region, state, memory);
  ASSERT_EQ(result.status, opt::ExecuteStatus::kExit);
  for (unsigned i = 0; i < 31; ++i) expected.cpu.x[i] = state.slots[i].low;
  expected.cpu.sp = state.slots[31].low;
  for (unsigned i = 0; i < 32; ++i)
    expected.cpu.v[i] =
        __uint128_t(state.slots[32 + i].low) | (__uint128_t(state.slots[32 + i].high) << 64);
  expected.cpu.flags = state.slots[opt::kNzcvSlot].low;
  expected.cpu.cached_fpcr = state.slots[opt::kFpcrSlot].low;
  expected.cpu.emulated_fpsr = state.slots[opt::kFpsrSlot].low;
  expected.cpu.insn_addr = state.pc;
}

TEST(UnifiedNativeTest, IntegerVectorSaturationMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedVector39Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kVector39Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kVector39Edges[(trial + r * 3 + 7) % 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kVector39Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 352u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorSaturationExhaustsBytePairsAndStickyQc) {
  unsigned executions = 0;
  for (unsigned op = 0; op < 8; ++op) {
    const auto& test = kUnifiedVector39Cases[16 + op];  // 16B vector forms
    SCOPED_TRACE(test.name);
    uint64_t hash = 14695981039346656037ULL;
    std::vector<uint32_t> words{test.words[0], 0xd503201f, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    for (unsigned a = 0; a < 256; ++a)
      for (unsigned base = 0; base < 256; base += 16)
        for (unsigned sticky = 0; sticky < 2; ++sticky) {
          ThreadState actual{}, expected{};
          for (unsigned lane = 0; lane < 16; ++lane) {
            actual.cpu.v[1] |= __uint128_t(a) << (lane * 8);
            actual.cpu.v[2] |= __uint128_t(base + lane) << (lane * 8);
          }
          actual.cpu.v[0] = actual.cpu.v[2];
          actual.cpu.emulated_fpsr = 0x12 | (sticky << 27);
          expected.cpu = actual.cpu;
          VectorIrExpected(words, expected);
          ExecuteNative(exec.GetHostCodeAddr(), words, actual);
          ++executions;
          ASSERT_EQ(actual.cpu.v[0], expected.cpu.v[0]) << a << " " << base << " " << sticky;
          ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr)
              << a << " " << base << " " << sticky;
          hash = (hash ^ uint64_t(actual.cpu.v[0])) * 1099511628211ULL;
          hash = (hash ^ uint64_t(actual.cpu.v[0] >> 64)) * 1099511628211ULL;
          hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
        }
    EXPECT_EQ(hash, kVector39ExhaustiveHashes[op]);
  }
  EXPECT_EQ(executions, 65536u);
  RecordProperty("native_executions", executions);
  RecordProperty("active_lane_comparisons", executions * 16);
}
TEST(UnifiedNativeTest, IntegerVectorSaturationIgnoresInactiveLanesAndPreservesDeadResultStatus) {
  // All inactive bytes saturate; the participating low byte/half/word/64 bits do not.
  for (unsigned bits : {8u, 16u, 32u, 64u})
    for (bool scalar : {false, true}) {
      if (!scalar && bits != 64) continue;
      uint32_t word = scalar ? (bits == 8    ? 0x5e220c20
                                : bits == 16 ? 0x5e620c20
                                : bits == 32 ? 0x5ea20c20
                                             : 0x5ee20c20)
                             : 0x0e220c20;
      std::vector<uint32_t> words{word, 0xd53b4427, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      ThreadState actual{}, expected{};
      const __uint128_t mask = (__uint128_t{1} << bits) - 1;
      actual.cpu.v[1] = ~mask;
      actual.cpu.v[2] = ~mask;
      actual.cpu.emulated_fpsr = 0x12;
      // -1 + -1 does not saturate; set inactive lanes to signed maxima instead.
      actual.cpu.v[1] = (__uint128_t{0x7f7f7f7f7f7f7f7fULL} << 64) | 0x7f7f7f7f7f7f7f7fULL;
      if (scalar) {
        const uint64_t laneMax = (uint64_t{1} << (bits - 1)) - 1;
        actual.cpu.v[1] = 0;
        for (unsigned i = 0; i < 128 / bits; ++i)
          actual.cpu.v[1] |= __uint128_t(laneMax) << (i * bits);
      }
      actual.cpu.v[1] &= ~mask;
      actual.cpu.v[2] = actual.cpu.v[1];
      expected.cpu = actual.cpu;
      VectorIrExpected(words, expected);
      ExecuteNative(exec.GetHostCodeAddr(), words, actual);
      Compare(actual.cpu, expected.cpu);
      EXPECT_EQ(actual.cpu.emulated_fpsr, 0x12u);
      EXPECT_EQ(actual.cpu.x[7], 0x12u);
    }
  for (const std::vector<uint32_t>& words :
       {std::vector<uint32_t>{0x4e220c20, 0x6e201c00, 0xd53b4427, 0xd503201f},
        std::vector<uint32_t>{0x4e220c20, 0xd51b443f, 0x7e203820, 0xd53b4427}}) {
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    ThreadState actual{}, expected{};
    actual.cpu.v[1] = 127;
    actual.cpu.v[2] = 1;
    actual.cpu.emulated_fpsr = 0x12;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
    EXPECT_EQ(actual.cpu.emulated_fpsr, words[1] == 0x6e201c00 ? 0x08000012u : 0u);
  }
}
TEST(UnifiedNativeTest, IntegerVectorSaturationRecoversSpilledValuesAndQcAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e220c00u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x6e203800u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x39193919;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x12;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_vector40.inc"
TEST(UnifiedNativeTest, IntegerVectorHalvingAbsoluteDifferencePairAndReduction) {
  unsigned encodings = 0;
  for (const auto& test : kUnifiedVector40Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      Differential({word, 0xd503201f, 0xd503201f, 0xd503201f}, 128, true, true, true, true);
      ++encodings;
      if (HasFatalFailure()) return;
    }
  EXPECT_EQ(encodings, 468u);
  RecordProperty("native_encodings", encodings);
  RecordProperty("native_executions", encodings * 128);
}
TEST(UnifiedNativeTest, IntegerVectorPairAndHalvingKeepLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e222400u | (r << 5) | r);  // SHSUB .16B
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e22bc00u | (r << 5) | r);  // ADDP .16B
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  Differential(words, 128, true, true, true, true);
}
#include "unified_vector41.inc"
#include "unified_vector41_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorVariableShiftMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedVector41Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kVector41Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kVector41Edges[(trial + r * 3 + 7) % 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kVector41Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 128u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorVariableShiftExhaustsAllByteValuesAndCounts) {
  unsigned executions = 0;
  for (unsigned op = 0; op < 4; ++op) {
    const auto& test = kUnifiedVector41Cases[4 + op];  // 16B vector forms
    SCOPED_TRACE(test.name);
    uint64_t hash = 14695981039346656037ULL;
    std::vector<uint32_t> words{test.words[0], 0xd503201f, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    for (unsigned a = 0; a < 256; ++a)
      for (unsigned base = 0; base < 256; base += 16)
        for (unsigned sticky = 0; sticky < 2; ++sticky) {
          ThreadState actual{}, expected{};
          for (unsigned lane = 0; lane < 16; ++lane) {
            actual.cpu.v[1] |= __uint128_t(a) << (lane * 8);
            actual.cpu.v[2] |= __uint128_t(base + lane) << (lane * 8);
          }
          actual.cpu.v[0] = actual.cpu.v[2];
          actual.cpu.emulated_fpsr = 0x12 | (sticky << 27);
          expected.cpu = actual.cpu;
          VectorIrExpected(words, expected);
          ExecuteNative(exec.GetHostCodeAddr(), words, actual);
          ++executions;
          ASSERT_EQ(actual.cpu.v[0], expected.cpu.v[0]) << a << " " << base << " " << sticky;
          ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr)
              << a << " " << base << " " << sticky;
          hash = (hash ^ uint64_t(actual.cpu.v[0])) * 1099511628211ULL;
          hash = (hash ^ uint64_t(actual.cpu.v[0] >> 64)) * 1099511628211ULL;
          hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
        }
    EXPECT_EQ(hash, kVector41ExhaustiveHashes[op]);
  }
  EXPECT_EQ(executions, 32768u);
  RecordProperty("native_executions", executions);
  RecordProperty("active_lane_comparisons", executions * 16);
}
TEST(UnifiedNativeTest, IntegerVectorVariableShiftKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e224400u | (r << 5) | r);  // SSHL .16B
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x6e225400u | (r << 5) | r);  // URSHL .16B
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  Differential(words, 128, true, true, true, true);
}
#include "unified_vector42.inc"
#include "unified_vector42_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorWideningNarrowingMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedVector42Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kVector42Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kVector42Edges[(trial + r * 3 + 7) % 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kVector42Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 2248u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorWidenNarrowKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x0e228000u | (r << 5) | r);  // SMLAL .8H
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4f088c00u | (r << 5) | r);  // RSHRN2 .16B,#8
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  // Independent ARM single-instruction fixtures above also cover each operation's input aliases.
  ScopedExecRegion exec(&code);
  uint64_t random = 0x42194219;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, IntegerVectorWidenNarrowRecoversDirtySpillsAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x0e228000u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4f088c00u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x42194219;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x08000012;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_vector43.inc"
#include "unified_vector43_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorSaturatingNarrowingMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedVector43Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 128) {
          unsigned bits, shift = 0;
          if ((word & 0x0f000000) == 0x0f000000) {
            unsigned immh = (word >> 19) & 15;
            bits = 8;
            while (immh >>= 1) bits *= 2;
            shift = 2 * bits - ((word >> 16) & 127);
          } else
            bits = 8u << ((word >> 22) & 3);
          uint64_t mask = bits == 32 ? ~0ULL : (1ULL << (bits * 2)) - 1,
                   half = shift ? 1ULL << (shift - 1) : 1;
          uint64_t signedmax = (1ULL << (bits - 1)) - 1, unsignedmax = (1ULL << bits) - 1;
          uint64_t centers[] = {0,
                                1,
                                mask,
                                signedmax << shift,
                                (-(1ULL << (bits - 1))) << shift,
                                unsignedmax << shift,
                                (unsignedmax + 1) << shift,
                                (1ULL << (bits * 2 - 1)) - 1,
                                1ULL << (bits * 2 - 1),
                                half,
                                (signedmax << shift) + half,
                                (unsignedmax << shift) + half};
          for (unsigned r = 0; r < 32; ++r) {
            actual.cpu.v[r] = 0;
            for (unsigned lane = 0; lane < 128 / (bits * 2); ++lane) {
              unsigned bit = lane * bits * 2;
              uint64_t v = (centers[(trial + r * 7 + lane * 3) % 12] +
                            (uint64_t)((int)(trial / 12) % 3 - 1)) &
                           mask;
              actual.cpu.v[r] |= __uint128_t(v) << bit;
            }
          }
        }
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kVector43Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 4140u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorSaturatingNarrowIgnoresInactiveLanesAndKeepsOldLowHalf) {
  // SQXTN B0,H1: only one element participates, regardless of high-lane saturation.
  for (unsigned active : {0u, 127u, 128u, 65535u}) {
    std::vector<uint32_t> words{0x5e214820, 0xd53b4427, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    ThreadState actual{}, expected{};
    actual.cpu.v[1] = ~__uint128_t{0};
    actual.cpu.v[1] &= ~__uint128_t{65535};
    // Put positive overflowing values in every inactive halfword.
    actual.cpu.v[1] = 0;
    for (unsigned lane = 1; lane < 8; ++lane) actual.cpu.v[1] |= __uint128_t{32767} << (lane * 16);
    actual.cpu.v[1] |= active;
    actual.cpu.emulated_fpsr = 0x12;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
    EXPECT_EQ(actual.cpu.emulated_fpsr, active == 128 ? 0x08000012u : 0x12u);
  }
  // SQXTN2 preserves V0.low while replacing its high half. Dead numerical results must still set
  // QC.
  for (const std::vector<uint32_t>& words :
       {std::vector<uint32_t>{0x4e214820, 0xd53b4427, 0xd503201f, 0xd503201f},
        std::vector<uint32_t>{0x4e214820, 0x6e201c00, 0xd53b4427, 0xd503201f}}) {
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    ThreadState actual{}, expected{};
    actual.cpu.v[0] = 0x123456789abcdef0ULL;
    actual.cpu.v[1] = 128;
    actual.cpu.emulated_fpsr = 0x12;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
    EXPECT_EQ(actual.cpu.emulated_fpsr, 0x08000012u);
  }
}
TEST(UnifiedNativeTest, IntegerVectorSaturatingNarrowRecoversSpillsAndQcAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x0e228000u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e214800u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x43194319;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x12;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_vector44.inc"
#include "unified_vector44_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorSaturatingImmediateShiftMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedVector44Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 128) {
          unsigned bits = 8, immh = (word >> 19) & 15;
          while (immh >>= 1) bits *= 2;
          unsigned shift = ((word >> 16) & 127) - bits;
          uint64_t mask = bits == 64 ? ~0ULL : (1ULL << bits) - 1, sign = 1ULL << (bits - 1),
                   signedmax = sign - 1;
          uint64_t centers[] = {0,
                                1,
                                mask,
                                sign,
                                signedmax,
                                mask >> shift,
                                signedmax >> shift,
                                -(1ULL << (bits - 1 - shift)),
                                2,
                                mask - 1,
                                sign + 1,
                                signedmax - 1};
          for (unsigned r = 0; r < 32; ++r) {
            actual.cpu.v[r] = 0;
            for (unsigned lane = 0; lane < 128 / bits; ++lane) {
              unsigned bit = lane * bits;
              uint64_t v = (centers[(trial + r * 7 + lane * 3) % 12] +
                            (uint64_t)((int)(trial / 12) % 3 - 1)) &
                           mask;
              actual.cpu.v[r] |= __uint128_t(v) << bit;
            }
          }
        }

        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kVector44Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 3552u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorSaturatingImmediateShiftKeepsSpillsAndStatusAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back((kUnifiedVector44Cases[49].words[0] & ~0x3ffu) | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r)
    words.push_back((kUnifiedVector44Cases[64].words[0] & ~0x3ffu) | (r << 5) | r);
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  ScopedExecRegion exec(&code);
  uint64_t random = 0x44194419;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
#include "unified_vector45.inc"
#include "unified_vector45_oracle.inc"
TEST(UnifiedNativeTest,
     IntegerVectorLongPairReductionAndHighNarrowMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedVector45Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kVector45Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kVector45Edges[(trial + r * 3 + 7) % 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kVector45Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 232u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorLongPairAndHighNarrowKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back((kUnifiedVector45Cases[2].words[0] & ~0x3ffu) | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r)
    words.push_back((kUnifiedVector45Cases[18].words[0] & ~0x3ffu) | (r << 5) | r);
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  ScopedExecRegion exec(&code);
  uint64_t random = 0x45194519;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
#include "unified_vector46.inc"
#include "unified_vector46_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorSaturatingVariableShiftMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedVector46Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kVector46Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kVector46Edges[(trial + r * 3 + 7) % 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kVector46Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 176u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorSaturatingVariableShiftExhaustsByteValuesAndCounts) {
  unsigned executions = 0;
  for (unsigned op = 0; op < 4; ++op) {
    const auto& test = kUnifiedVector46Cases[8 + op];  // 16B vector forms
    SCOPED_TRACE(test.name);
    uint64_t hash = 14695981039346656037ULL;
    std::vector<uint32_t> words{test.words[0], 0xd503201f, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    for (unsigned a = 0; a < 256; ++a)
      for (unsigned base = 0; base < 256; base += 16)
        for (unsigned sticky = 0; sticky < 2; ++sticky) {
          ThreadState actual{}, expected{};
          for (unsigned lane = 0; lane < 16; ++lane) {
            actual.cpu.v[1] |= __uint128_t(a) << (lane * 8);
            actual.cpu.v[2] |= __uint128_t(base + lane) << (lane * 8);
          }
          actual.cpu.v[0] = actual.cpu.v[2];
          actual.cpu.emulated_fpsr = 0x12 | (sticky << 27);
          expected.cpu = actual.cpu;
          VectorIrExpected(words, expected);
          ExecuteNative(exec.GetHostCodeAddr(), words, actual);
          ++executions;
          ASSERT_EQ(actual.cpu.v[0], expected.cpu.v[0]) << a << " " << base << " " << sticky;
          ASSERT_EQ(actual.cpu.emulated_fpsr, expected.cpu.emulated_fpsr)
              << a << " " << base << " " << sticky;
          hash = (hash ^ uint64_t(actual.cpu.v[0])) * 1099511628211ULL;
          hash = (hash ^ uint64_t(actual.cpu.v[0] >> 64)) * 1099511628211ULL;
          hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
        }
    EXPECT_EQ(hash, kVector46ExhaustiveHashes[op]);
  }
  EXPECT_EQ(executions, 32768u);
  RecordProperty("native_executions", executions);
  RecordProperty("active_lane_comparisons", executions * 16);
}
TEST(UnifiedNativeTest, IntegerVectorSaturatingVariableShiftKeepsSpillsAndStatusAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back((kUnifiedVector46Cases[8].words[0] & ~0x3ffu) | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r)
    words.push_back((kUnifiedVector46Cases[11].words[0] & ~0x3ffu) | (r << 5) | r);
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  ScopedExecRegion exec(&code);
  uint64_t random = 0x46194619;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
#include "unified_immediate47.inc"
#include "unified_immediate47_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorModifiedImmediatesMatchIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (uint32_t word : kUnifiedImmediate47Codes) {
    SCOPED_TRACE(testing::Message() << "word=" << std::hex << word);
    std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
    for (unsigned trial = 0; trial < 4; ++trial) {
      ThreadState actual{}, expected{};
      for (unsigned r = 0; r < 32; ++r) {
        const uint64_t lo = Rand(random), hi = Rand(random);
        actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
      }
      if (trial < 16)
        for (unsigned r = 0; r < 32; ++r)
          actual.cpu.v[r] = __uint128_t(kImmediate47Edges[(trial + r * 7) % 16]) |
                            (__uint128_t(kImmediate47Edges[(trial + r * 3 + 7) % 16]) << 64);
      actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
      expected.cpu = actual.cpu;
      VectorIrExpected(words, expected);
      ExecuteNative(exec.GetHostCodeAddr(), words, actual);
      Compare(actual.cpu, expected.cpu);
      for (auto v : actual.cpu.v) {
        hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
        hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
      }
      hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
    }
    ASSERT_EQ(hash, kImmediate47Hashes[index]) << index;
    ++index;
  }
  EXPECT_EQ(index, 30720u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 4);
}
TEST(UnifiedNativeTest, IntegerVectorModifiedImmediatesKeepLiveSpillsAndClearInactiveHighHalf) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4f001420u | r);  // ORR .4S,#1
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x2f001420u | r);  // BIC .2S,#1, clears high64
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  ScopedExecRegion exec(&code);
  uint64_t random = 0x47194719;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
    for (unsigned r = 0; r < 24; ++r) EXPECT_EQ(uint64_t(actual.cpu.v[r] >> 64), 0u);
  }
}
#include "unified_indexed48.inc"
#include "unified_indexed48_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorIndexedMultiplyMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedIndexed48Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kIndexed48Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kIndexed48Edges[(trial + r * 3 + 7) % 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kIndexed48Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 1728u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorIndexedMultiplyKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back(0x4f7f2800u | (r << 5) | r);  // SMLAL2 .4S, H[7]
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x6f7f0800u | (r << 5) | r);  // MLA .8H, H[7]
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  // Independent ARM single-instruction fixtures above also cover each operation's input aliases.
  ScopedExecRegion exec(&code);
  uint64_t random = 0x42194219;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, IntegerVectorIndexedMultiplyRecoversDirtySpillsAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4f7f2800u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x6f7f0800u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x42194219;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x08000012;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_satmul49.inc"
#include "unified_satmul49_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorSaturatingMultiplyHighMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedSatmul49Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kSatmul49Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kSatmul49Edges[(trial + r * 3 + 7) % 16]) << 64);
        if (trial >= 16 && trial < 32)
          for (auto& v : actual.cpu.v)
            v = __uint128_t(kSatmul49Edges[trial - 16]) |
                (__uint128_t(kSatmul49Edges[trial - 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kSatmul49Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 672u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorSaturatingMultiplyHighKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back(0x4f7fd800u | (r << 5) | r);  // SMLAL2 .4S, H[7]
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4f7fc800u | (r << 5) | r);  // MLA .8H, H[7]
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  // Independent ARM single-instruction fixtures above also cover each operation's input aliases.
  ScopedExecRegion exec(&code);
  uint64_t random = 0x42194219;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, IntegerVectorSaturatingMultiplyHighRecoversDirtySpillsAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4f7fd800u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4f7fc800u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x42194219;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x08000012;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
TEST(UnifiedNativeTest,
     IntegerVectorSaturatingMultiplyHighIgnoresInactiveLanesAndKeepsDeadResultQc) {
  for (bool scalar : {false, true})
    for (bool saturate_low : {false, true})
      for (bool initially_set : {false, true}) {
        const uint32_t word = scalar ? 0x5e62b420u : 0x4e62b420u;
        std::vector<uint32_t> words{word, 0x6e201c00, 0xd53b4427, 0xd503201f};
        MachineCode code;
        TranslationMetrics metrics;
        Compile(words, code, metrics);
        ScopedExecRegion exec(&code);
        ThreadState actual{}, expected{};
        const __uint128_t source = (__uint128_t{0x8000800080008000ULL} << 64) |
                                   0x8000800080000000ULL | (saturate_low ? 0x8000 : 1);
        actual.cpu.v[1] = source;
        actual.cpu.v[2] = source;
        actual.cpu.emulated_fpsr = 0x12 | (initially_set ? 0x08000000 : 0);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        EXPECT_EQ(actual.cpu.v[0], 0u);
        EXPECT_EQ(actual.cpu.x[7],
                  0x12u | ((!scalar || saturate_low || initially_set) ? 0x08000000u : 0u));
      }
}
#include "unified_table50.inc"
#include "unified_table50_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorTableLookupMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (uint32_t word : kUnifiedTable50Codes) {
    SCOPED_TRACE(testing::Message() << "word=" << std::hex << word);
    std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
    for (unsigned trial = 0; trial < 256; ++trial) {
      ThreadState actual{}, expected{};
      for (unsigned r = 0; r < 32; ++r) {
        const uint64_t lo = Rand(random), hi = Rand(random);
        actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
      }
      if (trial < 16)
        for (unsigned r = 0; r < 32; ++r)
          actual.cpu.v[r] = __uint128_t(kTable50Edges[(trial + r * 7) % 16]) |
                            (__uint128_t(kTable50Edges[(trial + r * 3 + 7) % 16]) << 64);
      const unsigned rm = (word >> 16) & 31;
      actual.cpu.v[rm] = 0;
      for (unsigned j = 0; j < 16; ++j)
        actual.cpu.v[rm] |= __uint128_t((trial + j * 17) & 255) << (j * 8);
      actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
      expected.cpu = actual.cpu;
      VectorIrExpected(words, expected);
      ExecuteNative(exec.GetHostCodeAddr(), words, actual);
      Compare(actual.cpu, expected.cpu);
      for (auto v : actual.cpu.v) {
        hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
        hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
      }
      hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
    }
    ASSERT_EQ(hash, kTable50Hashes[index]) << index;
    ++index;
  }
  EXPECT_EQ(index, 192u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorTableLookupKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back(0x4e1f6000u | (r << 5) | r);  // SMLAL2 .4S, H[7]
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x0e1f7000u | (r << 5) | r);  // MLA .8H, H[7]
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  // Independent ARM single-instruction fixtures above also cover each operation's input aliases.
  ScopedExecRegion exec(&code);
  uint64_t random = 0x42194219;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, IntegerVectorTableLookupRecoversDirtySpillsAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e1f6000u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x0e1f7000u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x42194219;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x08000012;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_dot51.inc"
#include "unified_dot51_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorDotMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedDot51Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kDot51Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kDot51Edges[(trial + r * 3 + 7) % 16]) << 64);
        if (trial >= 16 && trial < 32)
          for (auto& v : actual.cpu.v)
            v = __uint128_t(kDot51Edges[trial - 16]) | (__uint128_t(kDot51Edges[trial - 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kDot51Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 160u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorDotKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back(0x4fbfe800u | (r << 5) | r);  // SMLAL2 .4S, H[7]
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x2e9f9400u | (r << 5) | r);  // MLA .8H, H[7]
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  // Independent ARM single-instruction fixtures above also cover each operation's input aliases.
  ScopedExecRegion exec(&code);
  uint64_t random = 0x42194219;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, IntegerVectorDotRecoversDirtySpillsAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4fbfe800u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x2e9f9400u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x42194219;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x08000012;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
TEST(UnifiedNativeTest, IntegerVectorDotUsesWordAccumulationWithoutQc) {
  for (bool uns : {false, true})
    for (unsigned byte : {128u, 255u}) {
      std::vector<uint32_t> words{
          uns ? 0x6e829420u : 0x4e829420u, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      ThreadState actual{};
      actual.cpu.v[0] = ~__uint128_t{0};
      actual.cpu.v[1] = actual.cpu.v[2] = ~__uint128_t{0} / 255 * byte;
      actual.cpu.emulated_fpsr = 0x12;
      ExecuteNative(exec.GetHostCodeAddr(), words, actual);
      const int x = uns ? int(byte) : int(byte) - 256;
      const uint32_t value = 4 * x * x - 1;
      for (unsigned i = 0; i < 4; ++i) EXPECT_EQ(uint32_t(actual.cpu.v[0] >> (i * 32)), value);
      EXPECT_EQ(actual.cpu.emulated_fpsr, 0x12u);
    }
}
#include "unified_poly52.inc"
#include "unified_poly52_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorPolynomialMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedPoly52Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 256; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kPoly52Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kPoly52Edges[(trial + r * 3 + 7) % 16]) << 64);
        if (trial >= 16 && trial < 32)
          for (auto& v : actual.cpu.v)
            v = __uint128_t(kPoly52Edges[trial - 16]) |
                (__uint128_t(kPoly52Edges[trial - 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kPoly52Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 48u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 256);
}
TEST(UnifiedNativeTest, IntegerVectorPolynomialKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back(0x4e3fe000u | (r << 5) | r);  // SMLAL2 .4S, H[7]
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x0effe000u | (r << 5) | r);  // MLA .8H, H[7]
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  // Independent ARM single-instruction fixtures above also cover each operation's input aliases.
  ScopedExecRegion exec(&code);
  uint64_t random = 0x42194219;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, IntegerVectorPolynomialRecoversDirtySpillsAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e3fe000u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x0effe000u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x42194219;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x08000012;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
TEST(UnifiedNativeTest, IntegerVectorPolynomialExhaustsByteProducts) {
  for (bool wide : {false, true}) {
    std::vector<uint32_t> words{
        wide ? 0x0e22e020u : 0x6e229c20u, 0xd503201f, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics metrics;
    Compile(words, code, metrics);
    ScopedExecRegion exec(&code);
    for (unsigned x = 0; x < 256; ++x)
      for (unsigned y = 0; y < 256; ++y) {
        ThreadState actual{};
        actual.cpu.v[1] = ~__uint128_t{0} / 255 * x;
        actual.cpu.v[2] = ~__uint128_t{0} / 255 * y;
        actual.cpu.emulated_fpsr = 0x12;
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        unsigned product = 0;
        for (unsigned bit = 0; bit < 8; ++bit)
          if (y & (1u << bit)) product ^= x << bit;
        const unsigned bits = wide ? 16 : 8, mask = wide ? 65535 : 255;
        for (unsigned lane = 0; lane < 128 / bits; ++lane)
          ASSERT_EQ(unsigned(actual.cpu.v[0] >> (lane * bits)) & mask, product & mask)
              << x << "," << y;
        ASSERT_EQ(actual.cpu.emulated_fpsr, 0x12u);
      }
  }
  RecordProperty("native_exhaustive_byte_executions", 131072);
}
#include "unified_aes53.inc"
#include "unified_aes53_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorAesMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedAes53Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 1024; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kAes53Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kAes53Edges[(trial + r * 3 + 7) % 16]) << 64);
        if (trial >= 16 && trial < 32)
          for (auto& v : actual.cpu.v)
            v = __uint128_t(kAes53Edges[trial - 16]) | (__uint128_t(kAes53Edges[trial - 16]) << 64);
        if (trial < 256) {
          const unsigned rn = (word >> 5) & 31, rd = word & 31;
          if (rd != rn) actual.cpu.v[rd] = 0;
          actual.cpu.v[rn] = 0;
          for (unsigned j = 0; j < 16; ++j)
            actual.cpu.v[rn] |= __uint128_t((trial + j * 17) & 255) << (j * 8);
        }
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kAes53Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 32u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 1024);
}
TEST(UnifiedNativeTest, IntegerVectorAesKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e284be0u | r);  // SMLAL2 .4S, H[7]
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e287800u | (r << 5) | r);  // MLA .8H, H[7]
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  // Independent ARM single-instruction fixtures above also cover each operation's input aliases.
  ScopedExecRegion exec(&code);
  uint64_t random = 0x42194219;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, IntegerVectorAesRecoversDirtySpillsAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e284be0u | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x4e287800u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x42194219;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x08000012;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
#include "unified_sha54.inc"
#include "unified_sha54_oracle.inc"
TEST(UnifiedNativeTest, IntegerVectorShaMatchesIndependentArmOracleAndIr) {
  unsigned index = 0;
  for (const auto& test : kUnifiedSha54Cases)
    for (uint32_t word : test.words) {
      SCOPED_TRACE(testing::Message() << test.name << " word=" << std::hex << word);
      std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics metrics;
      Compile(words, code, metrics);
      ScopedExecRegion exec(&code);
      uint64_t random = 0x39193919, hash = 14695981039346656037ULL;
      for (unsigned trial = 0; trial < 1024; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t lo = Rand(random), hi = Rand(random);
          actual.cpu.v[r] = __uint128_t(lo) | (__uint128_t(hi) << 64);
        }
        if (trial < 16)
          for (unsigned r = 0; r < 32; ++r)
            actual.cpu.v[r] = __uint128_t(kSha54Edges[(trial + r * 7) % 16]) |
                              (__uint128_t(kSha54Edges[(trial + r * 3 + 7) % 16]) << 64);
        if (trial >= 16 && trial < 32)
          for (auto& v : actual.cpu.v)
            v = __uint128_t(kSha54Edges[trial - 16]) | (__uint128_t(kSha54Edges[trial - 16]) << 64);
        actual.cpu.emulated_fpsr = 0x12 | ((trial & 1) << 27);
        expected.cpu = actual.cpu;
        VectorIrExpected(words, expected);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
        for (auto v : actual.cpu.v) {
          hash = (hash ^ uint64_t(v)) * 1099511628211ULL;
          hash = (hash ^ uint64_t(v >> 64)) * 1099511628211ULL;
        }
        hash = (hash ^ actual.cpu.emulated_fpsr) * 1099511628211ULL;
      }
      ASSERT_EQ(hash, kSha54Hashes[index]) << index;
      ++index;
    }
  EXPECT_EQ(index, 80u);
  RecordProperty("native_encodings", index);
  RecordProperty("native_executions", index * 1024);
}
TEST(UnifiedNativeTest, IntegerVectorShaKeepsLiveSpillsAcrossLoop) {
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back(0x5e1f4000u | (r << 5) | r);  // SMLAL2 .4S, H[7]
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x5e1f0000u | (r << 5) | r);  // MLA .8H, H[7]
  words.push_back(0xd1000529);
  words.push_back(Cbnz(9, -49));
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  // Independent ARM single-instruction fixtures above also cover each operation's input aliases.
  ScopedExecRegion exec(&code);
  uint64_t random = 0x42194219;
  for (unsigned trial = 0; trial < 128; ++trial) {
    ThreadState actual{}, expected{};
    for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
    actual.cpu.x[9] = trial % 7 + 1;
    expected.cpu = actual.cpu;
    VectorIrExpected(words, expected);
    ExecuteNative(exec.GetHostCodeAddr(), words, actual);
    Compare(actual.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, IntegerVectorShaRecoversDirtySpillsAtPageFault) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x5e1f4000u | (r << 5) | r);
  for (unsigned r = 0; r < 24; ++r) words.push_back(0x5e1f0000u | (r << 5) | r);
  words.push_back(0xf9400380);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_GT(metrics.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState actual{}, expected{};
  uint64_t random = 0x42194219;
  for (auto& v : actual.cpu.v) v = (__uint128_t{Rand(random)} << 64) | Rand(random);
  actual.cpu.x[28] = ToGuestAddr(area);
  actual.cpu.flags = 11;
  actual.cpu.emulated_fpsr = 0x08000012;
  expected.cpu = actual.cpu;
  std::vector<uint32_t> prefix(words.begin(), words.begin() + 48);
  VectorIrExpected(prefix, expected);
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 48);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &actual;
  fault_seen = 0;
  ExecuteNative(installed, words, actual);
  EXPECT_EQ(fault_seen, 1);
  Compare(actual.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}

#include "unified_integer55.inc"
uint32_t Crc55Reference(uint64_t crc, uint64_t data, unsigned bytes, bool castagnoli) {
  uint32_t result = crc;
  const uint32_t polynomial = castagnoli ? 0x82f63b78u : 0xedb88320u;
  for (unsigned byte = 0; byte < bytes; ++byte) {
    result ^= data & 255;
    data >>= 8;
    for (unsigned bit = 0; bit < 8; ++bit)
      result = result & 1 ? (result >> 1) ^ polynomial : result >> 1;
  }
  return result;
}
TEST(UnifiedNativeTest, IntegerCrcMatchesIndependentArmOracle) {
  for (unsigned form = 0; form < 8; ++form) {
    const std::vector<uint32_t> words{kInteger55Codes[form], 0xd503201f, 0xd503201f, 0x14000001};
    MachineCode code;
    TranslationMetrics m;
    Compile(words, code, m);
    ScopedExecRegion exec(&code);
    auto built = opt::BuildArm64Region(words, ToGuestAddr(words.data()));
    ASSERT_TRUE(built.region);
    for (unsigned trial = 0; trial < 1024; ++trial) {
      const auto& row = kCrc55Oracle[form * 1024 + trial];
      ASSERT_EQ(Crc55Reference(row[0], row[1], 1u << (form % 4), form >= 4), row[2]);
      ThreadState actual{}, expected{};
      actual.cpu.x[0] = row[0];
      actual.cpu.x[1] = row[1];
      actual.cpu.flags = trial & 15;
      actual.cpu.cached_fpcr = 0x1000000;
      actual.cpu.emulated_fpsr = 0x8000012;
      for (unsigned v = 0; v < 32; ++v) actual.cpu.v[v] = __uint128_t{row[0]} << 64 | row[1];
      expected.cpu = actual.cpu;
      expected.cpu.x[0] = row[2];
      expected.cpu.insn_addr = ToGuestAddr(words.data() + 4);
      opt::GuestState ref;
      for (unsigned r = 0; r < 31; ++r) ref.slots[r].low = actual.cpu.x[r];
      for (unsigned r = 0; r < 32; ++r)
        ref.slots[32 + r] = {uint64_t(actual.cpu.v[r]), uint64_t(actual.cpu.v[r] >> 64)};
      ref.slots[opt::kNzcvSlot].low = actual.cpu.flags;
      ref.slots[opt::kFpcrSlot].low = actual.cpu.cached_fpcr;
      ref.slots[opt::kFpsrSlot].low = actual.cpu.emulated_fpsr;
      NoMemory memory;
      auto result = opt::Execute(*built.region, ref, memory, 16);
      ASSERT_EQ(result.status, opt::ExecuteStatus::kExit);
      EXPECT_EQ(ref.slots[0].low, row[2]);
      ExecuteNative(exec.GetHostCodeAddr(), words, actual);
      Compare(actual.cpu, expected.cpu);
    }
  }
  RecordProperty("native_qemu_cases", 8192);
}
TEST(UnifiedNativeTest, IntegerCrcAliasesZeroRegistersAndUnusedMessageBits) {
  constexpr unsigned aliases[][3] = {{0, 1, 2},
                                     {1, 1, 2},
                                     {2, 1, 2},
                                     {3, 3, 3},
                                     {31, 1, 2},
                                     {0, 31, 2},
                                     {0, 1, 31},
                                     {31, 31, 31},
                                     {30, 29, 28},
                                     {28, 30, 30}};
  for (unsigned form = 0; form < 8; ++form)
    for (const auto& alias : aliases) {
      unsigned rd = alias[0], rn = alias[1], rm = alias[2];
      uint32_t word = (kInteger55Codes[form] & 0xffe0fc00u) | rd | (rn << 5) | (rm << 16);
      const std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0x14000001};
      MachineCode code;
      TranslationMetrics m;
      Compile(words, code, m);
      ScopedExecRegion exec(&code);
      uint64_t seed = 0x5390293;
      for (unsigned trial = 0; trial < 128; ++trial) {
        ThreadState actual{}, expected{};
        for (unsigned r = 0; r < 31; ++r) actual.cpu.x[r] = Rand(seed);
        actual.cpu.sp = Rand(seed);
        actual.cpu.flags = trial & 15;
        actual.cpu.emulated_fpsr = 0x8000012;
        expected.cpu = actual.cpu;
        if (rd != 31)
          expected.cpu.x[rd] = Crc55Reference(rn == 31 ? 0 : actual.cpu.x[rn],
                                              rm == 31 ? 0 : actual.cpu.x[rm],
                                              1u << (form % 4),
                                              form >= 4);
        expected.cpu.insn_addr = ToGuestAddr(words.data() + 4);
        ExecuteNative(exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
      }
    }
}
TEST(UnifiedNativeTest, IntegerCrcSpillLoopRecoversAtFollowingPageFault) {
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  std::vector<uint32_t> words;
  for (unsigned r = 0; r < 24; ++r)
    words.push_back((kInteger55Codes[r % 8] & 0xffe0fc00u) | r | (r << 5) | (26 << 16));
  words.push_back(0xd1000739);  // sub x25,x25,#1
  words.push_back(Cbnz(25, -25));
  words.push_back(0xf9400380);  // ldr x0,[x28]
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  ASSERT_GT(m.unified_native_spills, 0u);
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ASSERT_NE(installed, kNullHostCodeAddr);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (unsigned trial = 0; trial < 16; ++trial) {
    ThreadState actual{}, expected{};
    for (unsigned r = 0; r < 31; ++r) actual.cpu.x[r] = 0xfedcba9876543210ULL + r + trial;
    actual.cpu.x[25] = 3;
    actual.cpu.x[28] = ToGuestAddr(bad);
    actual.cpu.flags = 11;
    expected.cpu = actual.cpu;
    for (unsigned round = 0; round < 3; ++round)
      for (unsigned r = 0; r < 24; ++r)
        expected.cpu.x[r] =
            Crc55Reference(expected.cpu.x[r], expected.cpu.x[26], 1u << (r % 4), r % 8 >= 4);
    expected.cpu.x[25] = 0;
    expected.cpu.insn_addr = ToGuestAddr(words.data() + 26);
    active = &actual;
    fault_seen = 0;
    ExecuteNative(installed, words, actual);
    EXPECT_EQ(fault_seen, 1);
    Compare(actual.cpu, expected.cpu);
  }
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(bad, 4096), 0);
}
TEST(UnifiedNativeTest, IntegerFixedWidenShiftAllRegistersAndAliases) {
  for (unsigned form = 8; form < 14; ++form)
    for (unsigned rn = 0; rn < 32; ++rn)
      for (unsigned rd = 0; rd < 32; ++rd) {
        const uint32_t word = (kInteger55Codes[form] & 0xfffffc00u) | (rn << 5) | rd;
        Differential({word, 0xd503201f, 0xd503201f, 0x14000001}, 8, true, true, true, true);
      }
  RecordProperty("native_interpreter_ir_cases", 6 * 32 * 32 * 8);
}
TEST(UnifiedNativeTest, IntegerGuestIdentityAndNonfaultingPrefetch) {
  const std::vector<uint32_t> words{0xd53b00e0,
                                    0xd53b0021,
                                    0xd5380002,
                                    0xd53be003,
                                    0xf98003e0,
                                    0xf8800020,
                                    0xf8a26820,
                                    0xd50b7b20,
                                    0xd50b7e20,
                                    0x14000001};
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  ScopedExecRegion exec(&code);
  ThreadState state{};
  state.cpu.sp = UINT64_MAX;
  ExecuteNative(exec.GetHostCodeAddr(), words, state);
  EXPECT_EQ(state.cpu.x[0], 0x10u);
  EXPECT_EQ(state.cpu.x[1], 0x8444c004u);
  EXPECT_EQ(state.cpu.x[2], 0x410fd034u);
  EXPECT_EQ(state.cpu.x[3], 19200000u);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + words.size()));
}
TEST(UnifiedNativeTest, IntegerUnprivilegedMemoryWidthsAndSigns) {
  for (unsigned size = 0; size < 4; ++size)
    for (unsigned opc = 1; opc < 4; ++opc) {
      if ((opc == 2 && size == 3) || (opc == 3 && size >= 2)) continue;
      uint64_t data = 0xfedcba98876580ffULL, output = 0;
      const std::vector<uint32_t> words{(size << 30) | (opc << 22) | 0x38000820u,
                                        (size << 30) | 0x38000840u,
                                        0xd503201f,
                                        0x14000001};
      MachineCode code;
      TranslationMetrics m;
      Compile(words, code, m);
      ScopedExecRegion exec(&code);
      ThreadState state{};
      state.cpu.x[1] = ToGuestAddr(&data);
      state.cpu.x[2] = ToGuestAddr(&output);
      ExecuteNative(exec.GetHostCodeAddr(), words, state);
      const unsigned bits = 8u << size;
      const uint64_t mask = bits == 64 ? UINT64_MAX : (uint64_t{1} << bits) - 1;
      uint64_t expected = data & mask;
      if (opc >= 2) {
        const uint64_t sign = uint64_t{1} << (bits - 1);
        expected = (expected ^ sign) - sign;
      }
      if (opc == 3) expected = uint32_t(expected);
      EXPECT_EQ(state.cpu.x[0], expected);
      EXPECT_EQ(output, data & mask);
    }
}

class NativeRuntimeThread {
 public:
  NativeRuntimeThread() : thread(GuestThread::CreateForTest(CreateThreadState())) {
    CHECK(thread);
    state = thread->state();
    state->thread = thread;
    SetResidence(*state, kOutsideGeneratedCode);
  }
  ~NativeRuntimeThread() { GuestThread::Destroy(thread); }
  GuestThread* thread;
  ThreadState* state;
};
uint64_t NativeCounterNow() {
  auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
                .count();
  return (__uint128_t{uint64_t(ns)} * 19200000) / 1000000000;
}
TEST(UnifiedNativeTest, RuntimeSyscallMaterializesDirtyScalarVectorAndSpillState) {
  NativeRuntimeThread thread;
  for (unsigned nr : {172u, 64u, 0xffffu}) {
    std::vector<uint32_t> words;
    for (unsigned r = 1; r < 25; ++r)
      if (r != 8) words.push_back(0x91000400u | (r << 5) | r);
    for (unsigned r = 0; r < 24; ++r)
      words.push_back(0x6e201c00u | (r << 16) | (r << 5) | r);  // EOR vR,vR,vR.
    words.push_back(0xd4000001);
    MachineCode code;
    TranslationMetrics m;
    Compile(words, code, m);
    ASSERT_GT(m.unified_native_spills, 0u);
    ScopedExecRegion exec(&code);
    auto& state = *thread.state;
    state.cpu = {};
    for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x12345678 + r;
    state.cpu.x[8] = nr;
    state.cpu.x[0] = UINT64_MAX;
    // write(-1,0,0) must fail without reading the arbitrary guest address.
    state.cpu.x[1] = UINT64_MAX;
    state.cpu.x[2] = UINT64_MAX;
    state.cpu.flags = 11;
    state.cpu.cached_fpcr = 0x01c00000;
    state.cpu.emulated_fpsr = 0x08000090;
    for (unsigned r = 0; r < 32; ++r) state.cpu.v[r] = ~__uint128_t{0};
    ThreadState expected{};
    expected.cpu = state.cpu;
    for (unsigned r = 1; r < 25; ++r)
      if (r != 8) ++expected.cpu.x[r];
    for (unsigned r = 0; r < 24; ++r) expected.cpu.v[r] = 0;
    expected.cpu.x[0] = nr == 172 ? uint64_t(getpid()) : uint64_t(nr == 64 ? -EBADF : -ENOSYS);
    expected.cpu.insn_addr = ToGuestAddr(words.data() + words.size());
    errno = EDOM;
    ExecuteNative(exec.GetHostCodeAddr(), words, state);
    EXPECT_EQ(errno, EDOM);
    EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
    Compare(state.cpu, expected.cpu);
  }
}
TEST(UnifiedNativeTest, RuntimeCounterPreservesAllOtherStateAndZeroRegister) {
  NativeRuntimeThread thread;
  for (uint32_t base : {0xd53be020u, 0xd53be040u})
    for (unsigned rt = 0; rt < 32; ++rt) {
      const std::vector<uint32_t> words{0x91000400, 0x91000421, 0x6e221c42, base | rt};
      MachineCode code;
      TranslationMetrics m;
      Compile(words, code, m);
      ScopedExecRegion exec(&code);
      auto& state = *thread.state;
      state.cpu = {};
      for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x1234567800ULL + r;
      for (unsigned r = 0; r < 32; ++r) state.cpu.v[r] = ~__uint128_t{0};
      state.cpu.flags = 11;
      state.cpu.emulated_fpsr = 0x8000012;
      ThreadState expected{};
      expected.cpu = state.cpu;
      ++expected.cpu.x[0];
      ++expected.cpu.x[1];
      expected.cpu.v[2] = 0;
      const uint64_t lower = NativeCounterNow();
      ExecuteNative(exec.GetHostCodeAddr(), words, state);
      const uint64_t upper = NativeCounterNow();
      if (rt != 31) {
        EXPECT_GE(state.cpu.x[rt], lower);
        EXPECT_LE(state.cpu.x[rt], upper);
        expected.cpu.x[rt] = state.cpu.x[rt];
      }
      expected.cpu.insn_addr = ToGuestAddr(words.data() + 4);
      Compare(state.cpu, expected.cpu);
    }
}
TEST(UnifiedNativeTest, RuntimeBoundaryStopsBeforeUnsupportedTail) {
  const std::vector<uint32_t> words{0x91000400, 0x91000421, 0xd503201f, 0xd53be042, 0xffffffff};
  LiteTranslateParams p;
  p.enable_unified_native = true;
  p.enable_integer_ir = true;
  p.allow_dispatch = false;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  TranslationMetrics m;
  p.metrics = &m;
  MachineCode code;
  InitHostEntries();
  auto [ok, end] = TryUnifiedNative(ToGuestAddr(words.data()), &code, p);
  ASSERT_TRUE(ok);
  EXPECT_EQ(end, ToGuestAddr(words.data() + 4));
  EXPECT_EQ(m.unified_native_regions, 1u);
}
TEST(UnifiedNativeTest, RuntimeInstructionInvalidationKeepsOperandBeforeMaterialization) {
  NativeRuntimeThread thread;
  alignas(64) std::array<uint32_t, 32> target{};
  const auto pc = ToGuestAddr(target.data());
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(pc, pc + 128);
  auto* entry = cache->AddAndLockForTranslation(pc, 0);
  ASSERT_NE(entry, nullptr);
  cache->SetTranslatedAndUnlock(
      pc, entry, 4, GuestCodeEntry::Kind::kLiteTranslated, {kEntryStop, 0});
  const std::vector<uint32_t> words{0x91000400, 0x91000421, 0x91000442, 0xd50b7520};
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  ScopedExecRegion exec(&code);
  auto& state = *thread.state;
  state.cpu = {};
  state.cpu.x[0] = pc - 1;
  state.cpu.x[1] = 77;
  state.cpu.x[2] = 88;
  ExecuteNative(exec.GetHostCodeAddr(), words, state);
  EXPECT_EQ(state.cpu.x[0], pc);
  EXPECT_EQ(state.cpu.x[1], 78u);
  EXPECT_EQ(state.cpu.x[2], 89u);
  EXPECT_NE(cache->GetHostCodePtr(pc)->load(), kEntryStop);
  EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 4));
  cache->InvalidateGuestRange(pc, pc + 128);
}

TEST(UnifiedNativeTest, MemoryTagsPreserveNoMteContractAndZeroExactGranules) {
  alignas(32) std::array<uint8_t, 256> data;
  for (unsigned opc = 0; opc < 4; ++opc)
    for (unsigned mode = 0; mode < 4; ++mode)
      for (unsigned rn : {0u, 1u, 31u})
        for (unsigned rt : {0u, 1u, 31u})
          for (int offset : {-32, 0, 16, 32})
            for (unsigned residue : {0u, 16u}) {
              if (mode == 0 && opc != 1 && offset) continue;
              const uint32_t word = 0xd9200000u | (opc << 22) |
                                    ((unsigned(offset / 16) & 511) << 12) | (mode << 10) |
                                    (rn << 5) | rt;
              const std::vector<uint32_t> words{0x91000463, word, 0xd503201f, 0xd503201f};
              MachineCode code;
              TranslationMetrics m;
              Compile(words, code, m);
              ScopedExecRegion exec(&code);
              ThreadState initial{};
              for (unsigned r = 0; r < 31; ++r) initial.cpu.x[r] = 0xfc1234567800ULL + r;
              initial.cpu.flags = 11;
              const auto base = ToGuestAddr(data.data() + 96 + residue) | 0xab00000000000000ULL;
              if (rn == 31)
                initial.cpu.sp = base;
              else
                initial.cpu.x[rn] = base;
              ThreadState expected{};
              expected.cpu = initial.cpu;
              ++expected.cpu.x[3];
              if (mode == 0 && opc == 1 && rt != 31)
                expected.cpu.x[rt] &= ~UINT64_C(0x0f00000000000000);
              if (mode == 0 && opc == 3 && rt != 31) expected.cpu.x[rt] = 0;
              if (mode == 1 || mode == 3) {
                if (rn == 31)
                  expected.cpu.sp = base + offset;
                else
                  expected.cpu.x[rn] = base + offset;
              }
              expected.cpu.insn_addr = ToGuestAddr(words.data() + 4);
              std::array<uint8_t, 256> wanted;
              wanted.fill(0xa5);
              if (mode && (opc == 1 || opc == 3)) {
                const unsigned begin = 96 + residue + (mode == 1 ? 0 : offset);
                std::fill(wanted.begin() + begin, wanted.begin() + begin + (opc == 3 ? 32 : 16), 0);
              }
              for (unsigned engine = 0; engine < 3; ++engine) {
                data.fill(0xa5);
                ThreadState state{};
                state.cpu = initial.cpu;
                if (engine == 0)
                  ExecuteNative(exec.GetHostCodeAddr(), words, state);
                else if (engine == 1) {
                  state.cpu.insn_addr = ToGuestAddr(words.data());
                  for (unsigned i = 0; i < 4; ++i) InterpretInsn(&state);
                } else {
                  MemoryReference(words, initial.cpu, expected.cpu, data.data(), data.size());
                  state.cpu = expected.cpu;
                }
                SCOPED_TRACE(engine);
                Compare(state.cpu, expected.cpu);
                EXPECT_EQ(data, wanted);
              }
            }
}
TEST(UnifiedNativeTest, MemoryTagSecondGranuleFaultRetainsSpillsAndDefersWriteback) {
  const size_t page = sysconf(_SC_PAGESIZE);
  auto* data = static_cast<uint8_t*>(
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(data, MAP_FAILED);
  ASSERT_EQ(mprotect(data + page, page, PROT_NONE), 0);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (unsigned mode : {1u, 2u, 3u}) {
    std::vector<uint32_t> words;
    for (unsigned r = 1; r < 30; ++r) words.push_back(0x91000400u | (r << 5) | r);
    words.push_back(0xd9e01000u | (mode << 10));  // STZ2G x0,[x0],#16 / offset / pre.
    MachineCode code;
    TranslationMetrics m;
    Compile(words, code, m);
    ASSERT_GT(m.unified_native_spills, 0u);
    ScopedExecRegion exec(&code);
    const auto installed = GetDefaultCodePoolInstance()->Add(&code);
    ASSERT_NE(installed, kNullHostCodeAddr);
    ASSERT_EQ(exec.recovery_map().size(), 4u);
    ThreadState state{};
    state.cpu.x[0] = ToGuestAddr(data + page - (mode == 1 ? 16 : 32)) | 0xab00000000000000ULL;
    state.cpu.flags = 13;
    ThreadState expected{};
    expected.cpu = state.cpu;
    for (unsigned r = 1; r < 30; ++r) expected.cpu.x[r] = 1;
    expected.cpu.insn_addr = ToGuestAddr(words.data() + 29);
    std::memset(data + page - 32, 0xa5, 32);
    active = &state;
    fault_seen = 0;
    ExecuteNative(installed, words, state);
    EXPECT_EQ(fault_seen, 1);
    Compare(state.cpu, expected.cpu);
    for (unsigned i = 0; i < 16; ++i) {
      EXPECT_EQ(data[page - 32 + i], 0xa5u);
      EXPECT_EQ(data[page - 16 + i], 0u);
    }
  }
  active = nullptr;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  munmap(data, page * 2);
}
TEST(UnifiedNativeTest, OrderedMemoryWidthsAliasesAndZeroRegister) {
  alignas(16) std::array<uint8_t, 32> data;
  for (unsigned size = 0; size < 4; ++size)
    for (bool load : {false, true})
      for (unsigned rn : {0u, 1u, 31u})
        for (unsigned rt : {0u, 1u, 31u}) {
          uint32_t word = (load ? 0x08dffc00u : 0x089ffc00u) | (size << 30) | (rn << 5) | rt;
          const std::vector<uint32_t> words{0x91000442, word, 0xd503201f, 0xd503201f};
          MachineCode code;
          TranslationMetrics m;
          Compile(words, code, m);
          ScopedExecRegion exec(&code);
          data.fill(0xa5);
          ThreadState initial{};
          initial.cpu.x[0] = 0x123456789abcdef0;
          initial.cpu.x[1] = ~initial.cpu.x[0];
          if (rn == 31)
            initial.cpu.sp = ToGuestAddr(data.data()) | 0xab00000000000000ULL;
          else
            initial.cpu.x[rn] = ToGuestAddr(data.data()) | 0xab00000000000000ULL;
          ThreadState expected{};
          expected.cpu = initial.cpu;
          expected.cpu.x[2] = 1;
          auto wanted = data;
          uint64_t value = 0;
          if (load) {
            std::memcpy(&value, data.data(), 1u << size);
            if (rt != 31) expected.cpu.x[rt] = value;
          } else {
            value = rt == 31 ? 0 : initial.cpu.x[rt];
            std::memcpy(wanted.data(), &value, 1u << size);
          }
          expected.cpu.insn_addr = ToGuestAddr(words.data() + 4);
          ThreadState state{};
          state.cpu = initial.cpu;
          ExecuteNative(exec.GetHostCodeAddr(), words, state);
          Compare(state.cpu, expected.cpu);
          EXPECT_EQ(data, wanted);
          data.fill(0xa5);
          MemoryReference(words, initial.cpu, expected.cpu, data.data(), data.size());
          EXPECT_EQ(data, wanted);
        }
}
void PinNativeTestWorker(unsigned ordinal) {
  const long count = sysconf(_SC_NPROCESSORS_ONLN);
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(ordinal % std::max(1L, count), &set);
  EXPECT_EQ(pthread_setaffinity_np(pthread_self(), sizeof(set), &set), 0);
}
TEST(UnifiedNativeTest, OrderedMemoryReleaseAcquireMessagePassing) {
  const std::vector<uint32_t> producer{
      0xf9000020, 0xc89ffc62, 0xd503201f, 0xd503201f};  // STR x0,[x1]; STLR x2,[x3]
  const std::vector<uint32_t> consumer{
      0xc8dffc20, 0xf9400062, 0xd503201f, 0xd503201f};  // LDAR x0,[x1]; LDR x2,[x3]
  MachineCode pc, cc;
  TranslationMetrics pm, cm;
  Compile(producer, pc, pm);
  Compile(consumer, cc, cm);
  ScopedExecRegion pe(&pc), ce(&cc);
  alignas(64) uint64_t data = 0;
  alignas(64) uint64_t flag = 0;
  std::atomic<unsigned> acknowledged{0};
  std::atomic<bool> failed{false};
  std::thread writer([&] {
    PinNativeTestWorker(3);
    ThreadState state{};
    state.cpu.x[1] = ToGuestAddr(&data);
    state.cpu.x[3] = ToGuestAddr(&flag);
    for (unsigned i = 1; i <= 10000; ++i) {
      while (acknowledged.load(std::memory_order_acquire) != i - 1) std::this_thread::yield();
      state.cpu.x[0] = i;
      state.cpu.x[2] = i;
      ExecuteNative(pe.GetHostCodeAddr(), producer, state);
    }
  });
  ThreadState state{};
  state.cpu.x[1] = ToGuestAddr(&flag);
  state.cpu.x[3] = ToGuestAddr(&data);
  for (unsigned i = 1; i <= 10000; ++i) {
    do {
      ExecuteNative(ce.GetHostCodeAddr(), consumer, state);
    } while (state.cpu.x[0] != i);
    if (state.cpu.x[2] != i) failed.store(true);
    acknowledged.store(i, std::memory_order_release);
  }
  writer.join();
  EXPECT_FALSE(failed.load());
}

uint32_t AtomicWord(unsigned op,
                    unsigned size,
                    unsigned order,
                    unsigned rs,
                    unsigned rt,
                    unsigned rn) {
  if (op == 0)
    return 0x08a07c00u | (size << 30) | ((order & 1) << 22) | ((order >> 1) << 15) | (rs << 16) |
           (rn << 5) | rt;
  const unsigned field = op == 1 ? 8 : op == 2 ? 0 : op - 2;
  return 0x38200000u | (size << 30) | ((order & 1) << 23) | ((order >> 1) << 22) | (rs << 16) |
         (field << 12) | (rn << 5) | rt;
}
TEST(UnifiedNativeTest, AtomicAllWidthsOrdersAliasesAndByteNeighbors) {
  alignas(16) std::array<uint8_t, 32> data;
  uint64_t seed = 0x698674329;
  for (unsigned op = 0; op < 6; ++op)
    for (unsigned size = 0; size < 4; ++size)
      for (unsigned order = 0; order < 4; ++order)
        for (const auto regs : std::array<std::array<unsigned, 3>, 10>{{{0, 1, 2},
                                                                        {0, 0, 2},
                                                                        {2, 1, 2},
                                                                        {0, 2, 2},
                                                                        {2, 2, 2},
                                                                        {31, 1, 2},
                                                                        {0, 31, 2},
                                                                        {31, 31, 2},
                                                                        {0, 1, 31},
                                                                        {31, 31, 31}}}) {
          const unsigned rs = regs[0], rt = regs[1], rn = regs[2], bytes = 1u << size;
          const std::vector<uint32_t> words{
              AtomicWord(op, size, order, rs, rt, rn), 0x91000463, 0xd503201f, 0xd503201f};
          MachineCode code;
          TranslationMetrics m;
          Compile(words, code, m);
          ScopedExecRegion exec(&code);
          for (unsigned trial = 0; trial < 64; ++trial) {
            for (auto& byte : data) byte = Rand(seed);
            ThreadState initial{};
            for (unsigned r = 0; r < 31; ++r) initial.cpu.x[r] = Rand(seed);
            initial.cpu.flags = Rand(seed) & 15;
            const auto address =
                ToGuestAddr(data.data() + 8 + (trial % (4 / bytes ? 4 / bytes : 1)) * bytes) |
                0xab00000000000000ULL;
            if (rn == 31)
              initial.cpu.sp = address;
            else
              initial.cpu.x[rn] = address;
            const unsigned pos = (address & 0x00ffffffffffffffULL) - ToGuestAddr(data.data());
            uint64_t old = 0, operand = rs == 31 ? 0 : initial.cpu.x[rs],
                     desired = rt == 31 ? 0 : initial.cpu.x[rt];
            const uint64_t mask = size == 3 ? UINT64_MAX : ((uint64_t{1} << (bytes * 8)) - 1);
            if (op == 0 && trial % 2 == 0) std::memcpy(data.data() + pos, &operand, bytes);
            std::memcpy(&old, data.data() + pos, bytes);
            operand &= mask;
            desired &= mask;
            auto wanted = data;
            uint64_t value = old;
            switch (op) {
              case 0:
                if (old == operand) value = desired;
                break;
              case 1:
                value = operand;
                break;
              case 2:
                value = old + operand;
                break;
              case 3:
                value = old & ~operand;
                break;
              case 4:
                value = old ^ operand;
                break;
              case 5:
                value = old | operand;
                break;
            }
            std::memcpy(wanted.data() + pos, &value, bytes);
            ThreadState expected{};
            expected.cpu = initial.cpu;
            const unsigned rd = op == 0 ? rs : rt;
            if (rd != 31) expected.cpu.x[rd] = old;
            ++expected.cpu.x[3];
            expected.cpu.insn_addr = ToGuestAddr(words.data() + 4);
            const auto original = data;
            ThreadState state{};
            state.cpu = initial.cpu;
            ExecuteNative(exec.GetHostCodeAddr(), words, state);
            Compare(state.cpu, expected.cpu);
            EXPECT_EQ(data, wanted);
            data = original;
            MemoryReference(words, initial.cpu, expected.cpu, data.data(), data.size());
            EXPECT_EQ(data, wanted);
          }
        }
}
TEST(UnifiedNativeTest, AtomicContentionAndSubwordNeighbors) {
  for (unsigned size = 0; size < 4; ++size) {
    alignas(16) std::array<uint8_t, 16> data;
    data.fill(0xa5);
    const unsigned offset = size < 2 ? 1u << size : 8;
    std::memset(data.data() + offset, 0, 1u << size);
    const std::vector<uint32_t> words{
        AtomicWord(2, size, 3, 1, 2, 0), 0xd503201f, 0xd503201f, 0xd503201f};
    MachineCode code;
    TranslationMetrics m;
    Compile(words, code, m);
    ScopedExecRegion exec(&code);
    std::array<std::thread, 4> workers;
    std::array<uint64_t, 4> sums{};
    for (unsigned i = 0; i < 4; ++i)
      workers[i] = std::thread([&, i] {
        PinNativeTestWorker(i);
        ThreadState state{};
        state.cpu.x[0] = ToGuestAddr(data.data() + offset);
        state.cpu.x[1] = 1;
        for (unsigned j = 0; j < 10000; ++j) {
          ExecuteNative(exec.GetHostCodeAddr(), words, state);
          sums[i] += state.cpu.x[2];
        }
      });
    for (auto& worker : workers) worker.join();
    uint64_t result = 0;
    std::memcpy(&result, data.data() + offset, 1u << size);
    const uint64_t mask = size == 3 ? UINT64_MAX : ((uint64_t{1} << ((1u << size) * 8)) - 1);
    EXPECT_EQ(result, 40000u & mask);
    for (unsigned i = 0; i < data.size(); ++i)
      if (i < offset || i >= offset + (1u << size)) EXPECT_EQ(data[i], 0xa5u);
    uint64_t expected_sum = 0;
    for (unsigned i = 0; i < 40000; ++i) expected_sum += i & mask;
    EXPECT_EQ(sums[0] + sums[1] + sums[2] + sums[3], expected_sum);
  }
}
TEST(UnifiedNativeTest, AtomicFaultRestoresBorrowedRegistersSpillsAndOriginalDestination) {
  const size_t page = sysconf(_SC_PAGESIZE);
  auto* data = static_cast<uint64_t*>(
      mmap(nullptr, page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(data, MAP_FAILED);
  *data = 7;
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (unsigned op = 0; op < 6; ++op)
    for (unsigned size = 0; size < 4; ++size)
      for (int protection : {PROT_NONE, PROT_READ}) {
        ASSERT_EQ(mprotect(data, page, protection), 0);
        std::vector<uint32_t> words;
        for (unsigned r = 1; r < 30; ++r) words.push_back(0x91000400u | (r << 5) | r);
        words.push_back(AtomicWord(op, size, 3, 1, 2, 0));
        MachineCode code;
        TranslationMetrics m;
        Compile(words, code, m);
        ASSERT_GT(m.unified_native_spills, 0u);
        ScopedExecRegion exec(&code);
        const auto installed = GetDefaultCodePoolInstance()->Add(&code);
        ASSERT_NE(installed, kNullHostCodeAddr);
        ThreadState state{};
        state.cpu.x[0] = ToGuestAddr(data) | 0xab00000000000000ULL;
        state.cpu.x[1] = 6;
        state.cpu.flags = 13;
        state.cpu.cached_fpcr = 0x01400000;
        state.cpu.emulated_fpsr = 0x8000012;
        for (unsigned r = 0; r < 32; ++r) state.cpu.v[r] = ~__uint128_t{0};
        ThreadState expected{};
        expected.cpu = state.cpu;
        for (unsigned r = 1; r < 30; ++r) ++expected.cpu.x[r];
        expected.cpu.insn_addr = ToGuestAddr(words.data() + 29);
        active = &state;
        fault_seen = 0;
        ExecuteNative(installed, words, state);
        EXPECT_EQ(fault_seen, 1);
        Compare(state.cpu, expected.cpu);
      }
  active = nullptr;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  munmap(data, page);
}
TEST(UnifiedNativeTest, AtomicUnalignedAccessExitsBeforeAnyWrite) {
  alignas(16) std::array<uint8_t, 32> data;
  data.fill(0xa5);
  for (unsigned op = 0; op < 6; ++op)
    for (unsigned size = 1; size < 4; ++size) {
      const std::vector<uint32_t> words{
          0x91000463, AtomicWord(op, size, 3, 1, 2, 0), 0xd503201f, 0xd503201f};
      MachineCode code;
      TranslationMetrics m;
      Compile(words, code, m);
      ScopedExecRegion exec(&code);
      ThreadState state{};
      state.cpu.x[0] = ToGuestAddr(data.data() + 1);
      state.cpu.x[1] = 7;
      state.cpu.x[2] = 9;
      ThreadState expected{};
      expected.cpu = state.cpu;
      expected.cpu.x[3] = 1;
      expected.cpu.insn_addr = ToGuestAddr(words.data() + 1);
      ExecuteNative(exec.GetHostCodeAddr(), words, state);
      Compare(state.cpu, expected.cpu);
      for (auto byte : data) EXPECT_EQ(byte, 0xa5u);
    }
}

uint32_t ExclusiveLoadWord(unsigned size,
                           bool pair,
                           bool acquire,
                           unsigned rt,
                           unsigned rt2,
                           unsigned rn) {
  return (pair ? 0x087f0000u : 0x085f7c00u) | (size << 30) | (unsigned(acquire) << 15) |
         (pair ? rt2 << 10 : 0) | (rn << 5) | rt;
}
uint32_t ExclusiveStoreWord(unsigned size,
                            bool pair,
                            bool release,
                            unsigned rs,
                            unsigned rt,
                            unsigned rt2,
                            unsigned rn) {
  return (pair ? 0x08200000u : 0x08007c00u) | (size << 30) | (unsigned(release) << 15) |
         (rs << 16) | (pair ? rt2 << 10 : 0) | (rn << 5) | rt;
}
TEST(UnifiedNativeTest, ExclusiveLoadsStoresPairsAndClearMatchMemoryAndState) {
  alignas(16) std::array<uint8_t, 64> data;
  uint64_t random = 0x83965249;
  for (bool pair : {false, true})
    for (unsigned size = pair ? 2 : 0; size < 4; ++size)
      for (bool acquire : {false, true})
        for (bool release : {false, true})
          for (unsigned scenario = 0; scenario < 5; ++scenario)
            for (unsigned base : {0u, 31u}) {
              // scenario: success, CLREX, changed memory, wrong address, discarded status.
              const unsigned bytes = (1u << size) * (pair ? 2 : 1), rs = scenario == 4 ? 31 : 5;
              std::vector<uint32_t> words{ExclusiveLoadWord(size, pair, acquire, 1, 2, base),
                                          scenario == 1   ? 0xd5033f5fu
                                          : scenario == 2 ? 0x39000006u | (base << 5)
                                          : scenario == 3 ? 0x91004000u | (base << 5) | base
                                                          : 0xd503201fu,
                                          ExclusiveStoreWord(size, pair, release, rs, 3, 4, base),
                                          0xd503201f};
              MachineCode code;
              TranslationMetrics m;
              Compile(words, code, m);
              ScopedExecRegion exec(&code);
              for (unsigned trial = 0; trial < 64; ++trial) {
                for (auto& byte : data) byte = Rand(random);
                ThreadState initial{};
                for (unsigned r = 0; r < 31; ++r) initial.cpu.x[r] = Rand(random);
                initial.cpu.flags = trial & 15;
                const auto address = ToGuestAddr(data.data() + 16) | 0xab00000000000000ULL;
                if (base == 31)
                  initial.cpu.sp = address;
                else
                  initial.cpu.x[base] = address;
                initial.cpu.x[6] = data[16] ^ 255;
                initial.cpu.reservation_address = 0x1234;
                initial.cpu.reservation_value = __uint128_t{0x5566778899aabbccULL} << 64;
                const auto original = data;
                ThreadState expected{};
                expected.cpu = initial.cpu;
                uint64_t low = 0, high = uint64_t(initial.cpu.reservation_value >> 64);
                std::memcpy(&low, data.data() + 16, std::min(bytes, 8u));
                if (bytes == 16) std::memcpy(&high, data.data() + 24, 8);
                expected.cpu.reservation_value = __uint128_t(low) | (__uint128_t(high) << 64);
                expected.cpu.x[1] = pair && size == 2 ? uint32_t(low) : low;
                if (pair) expected.cpu.x[2] = size == 2 ? low >> 32 : high;
                if (scenario == 2) data[16] = initial.cpu.x[6];
                if (scenario == 3) {
                  if (base == 31)
                    expected.cpu.sp += 16;
                  else
                    expected.cpu.x[base] += 16;
                }
                if (scenario == 0 || scenario == 4) {
                  if (pair) {
                    std::memcpy(data.data() + 16, &initial.cpu.x[3], 1u << size);
                    std::memcpy(data.data() + 16 + (1u << size), &initial.cpu.x[4], 1u << size);
                  } else
                    std::memcpy(data.data() + 16, &initial.cpu.x[3], bytes);
                }
                expected.cpu.reservation_address = 0;
                if (rs != 31) expected.cpu.x[rs] = scenario == 0 ? 0 : 1;
                expected.cpu.insn_addr = ToGuestAddr(words.data() + 4);
                const auto wanted = data;
                data = original;
                ThreadState state{};
                state.cpu = initial.cpu;
                ExecuteNative(exec.GetHostCodeAddr(), words, state);
                Compare(state.cpu, expected.cpu);
                EXPECT_EQ(data, wanted);
                data = original;
                MemoryReference(words, initial.cpu, expected.cpu, data.data(), data.size());
                EXPECT_EQ(data, wanted);
              }
            }
}
TEST(UnifiedNativeTest, ExclusiveMonitorInteroperatesWithInterpreterAcrossNativeBoundary) {
  alignas(16) uint64_t data[2]{17, 29};
  for (bool pair : {false, true})
    for (unsigned size = pair ? 2 : 0; size < 4; ++size)
      for (bool native_load : {false, true}) {
        const std::vector<uint32_t> load{
            ExclusiveLoadWord(size, pair, true, 1, 2, 0), 0xd503201f, 0xd503201f, 0xd503201f};
        const std::vector<uint32_t> store{
            ExclusiveStoreWord(size, pair, true, 5, 3, 4, 0), 0xd503201f, 0xd503201f, 0xd503201f};
        MachineCode code;
        TranslationMetrics m;
        Compile(native_load ? load : store, code, m);
        ScopedExecRegion exec(&code);
        data[0] = 17;
        data[1] = 29;
        ThreadState state{};
        state.cpu.x[0] = ToGuestAddr(data);
        state.cpu.x[3] = 37;
        state.cpu.x[4] = 41;
        if (native_load) {
          ExecuteNative(exec.GetHostCodeAddr(), load, state);
          state.cpu.insn_addr = ToGuestAddr(store.data());
          InterpretInsn(&state);
        } else {
          state.cpu.insn_addr = ToGuestAddr(load.data());
          InterpretInsn(&state);
          ExecuteNative(exec.GetHostCodeAddr(), store, state);
        }
        EXPECT_EQ(state.cpu.x[5], 0u);
        EXPECT_EQ(state.cpu.reservation_address, 0u);
        uint64_t actual = 0;
        std::memcpy(&actual, data, 1u << size);
        EXPECT_EQ(actual, 37u);
        if (pair) {
          actual = 0;
          std::memcpy(&actual, reinterpret_cast<uint8_t*>(data) + (1u << size), 1u << size);
          EXPECT_EQ(actual, 41u);
        }
      }
}
TEST(UnifiedNativeTest, ExclusiveMonitorSurvivesFollowingFaultAndStoreFault) {
  const size_t page = sysconf(_SC_PAGESIZE);
  auto* data = static_cast<uint64_t*>(
      mmap(nullptr, page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(data, MAP_FAILED);
  data[0] = 17;
  data[1] = 29;
  ASSERT_EQ(mprotect(reinterpret_cast<uint8_t*>(data) + page, page, PROT_NONE), 0);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (bool pair : {false, true})
    for (unsigned size = pair ? 2 : 0; size < 4; ++size)
      for (bool store_fault : {false, true}) {
        ASSERT_EQ(mprotect(data, page, store_fault ? PROT_READ : PROT_READ | PROT_WRITE), 0);
        std::vector<uint32_t> words{ExclusiveLoadWord(size, pair, true, 1, 2, 0)};
        for (unsigned r = 3; r < 27; ++r) words.push_back(0x91000400u | (r << 5) | r);
        words.push_back(store_fault ? ExclusiveStoreWord(size, pair, true, 5, 3, 4, 0)
                                    : 0xf940039c);
        MachineCode code;
        TranslationMetrics m;
        Compile(words, code, m);
        ASSERT_GT(m.unified_native_spills, 0u);
        const auto installed = GetDefaultCodePoolInstance()->Add(&code);
        ASSERT_NE(installed, kNullHostCodeAddr);
        ThreadState state{};
        state.cpu.x[0] = ToGuestAddr(data) | 0xab00000000000000ULL;
        state.cpu.x[28] = ToGuestAddr(reinterpret_cast<uint8_t*>(data) + page);
        state.cpu.flags = 13;
        ThreadState expected{};
        expected.cpu = state.cpu;
        expected.cpu.x[1] = 17;
        if (pair) expected.cpu.x[2] = size == 2 ? 0 : 29;
        for (unsigned r = 3; r < 27; ++r) expected.cpu.x[r] = 1;
        expected.cpu.reservation_address = state.cpu.x[0];
        expected.cpu.reservation_value = 17;
        if (pair && size == 3) expected.cpu.reservation_value |= __uint128_t{29} << 64;
        expected.cpu.insn_addr = ToGuestAddr(words.data() + 25);
        active = &state;
        fault_seen = 0;
        ExecuteNative(installed, words, state);
        EXPECT_EQ(fault_seen, 1);
        Compare(state.cpu, expected.cpu);
      }
  active = nullptr;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  munmap(data, page * 2);
}
TEST(UnifiedNativeTest, ExclusiveContendedIncrementAcrossCores) {
  const std::vector<uint32_t> words{ExclusiveLoadWord(3, false, true, 1, 0, 0),
                                    0x91000421,
                                    ExclusiveStoreWord(3, false, true, 2, 1, 0, 0),
                                    0xd503201f};
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  ScopedExecRegion exec(&code);
  alignas(64) uint64_t data = 0;
  std::array<std::thread, 4> workers;
  for (unsigned i = 0; i < 4; ++i)
    workers[i] = std::thread([&, i] {
      PinNativeTestWorker(i);
      ThreadState state{};
      state.cpu.x[0] = ToGuestAddr(&data);
      for (unsigned n = 0; n < 10000;) {
        ExecuteNative(exec.GetHostCodeAddr(), words, state);
        if (state.cpu.x[2] == 0) ++n;
      }
    });
  for (auto& worker : workers) worker.join();
  EXPECT_EQ(data, 40000u);
}
TEST(UnifiedNativeTest, ExclusivePairRejectsHostWithoutScqBeforeEmission) {
  const std::vector<uint32_t> words{0xc87f0801, 0xc8251003, 0xd503201f, 0xd503201f};
  LiteTranslateParams p;
  p.enable_unified_native = true;
  p.enable_integer_ir = true;
  p.allow_dispatch = false;
  p.target_hwcap = (1UL << 4);
  p.end_pc = ToGuestAddr(words.data() + 4);
  MachineCode code;
  auto [ok, end] = TryUnifiedNative(ToGuestAddr(words.data()), &code, p);
  EXPECT_FALSE(ok);
  EXPECT_EQ(end, ToGuestAddr(words.data()));
}

TEST(UnifiedNativeTest, ThreadPointerReadsWritesAllRegistersAndZero) {
  for (unsigned source = 0; source < 32; ++source)
    for (unsigned dest = 0; dest < 32; ++dest) {
      const std::vector<uint32_t> words{
          0xd51bd040u | source, 0xd53bd040u | dest, 0xd53bd05f, 0xd503201f};
      MachineCode code;
      TranslationMetrics m;
      Compile(words, code, m);
      ScopedExecRegion exec(&code);
      ThreadState state{};
      for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0xab1234567800ULL + r;
      state.tls = 0x9876543210;
      ThreadState expected{};
      expected.cpu = state.cpu;
      const uint64_t value = source == 31 ? 0 : state.cpu.x[source];
      if (dest != 31) expected.cpu.x[dest] = value;
      expected.cpu.insn_addr = ToGuestAddr(words.data() + 4);
      ExecuteNative(exec.GetHostCodeAddr(), words, state);
      Compare(state.cpu, expected.cpu);
      EXPECT_EQ(state.tls, value);
    }
}
TEST(UnifiedNativeTest, ThreadPointerReadDependsOnThreadAndRecoversDirtyWrites) {
  const std::vector<uint32_t> words{0xd53bd041, 0xd51bd042, 0x91000463, 0xf9400004};
  MachineCode code;
  TranslationMetrics m;
  Compile(words, code, m);
  const auto installed = GetDefaultCodePoolInstance()->Add(&code);
  void* bad = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(bad, MAP_FAILED);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  for (unsigned i = 0; i < 32; ++i) {
    ThreadState state{};
    state.tls = 0x1234567800ULL + i;
    state.cpu.x[0] = ToGuestAddr(bad);
    state.cpu.x[2] = 0x9876543200ULL + i;
    active = &state;
    fault_seen = 0;
    ExecuteNative(installed, words, state);
    EXPECT_EQ(fault_seen, 1);
    EXPECT_EQ(state.cpu.x[1], 0x1234567800ULL + i);
    EXPECT_EQ(state.tls, state.cpu.x[2]);
    EXPECT_EQ(state.cpu.x[3], 1u);
    EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(words.data() + 3));
  }
  active = nullptr;
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  munmap(bad, 4096);
}
TEST(UnifiedNativeTest, EveryArchitecturalHintUsesExistingRuntimePolicy) {
  for (unsigned imm = 0; imm < 128; ++imm)
    Differential({0x91000400, 0xd503201fu | (imm << 5), 0x91000421, 0xd503201f}, 16);
}
TEST(UnifiedNativeTest, OptionalHostAtomicAndCrcInstructionsRequireCapabilities) {
  for (uint32_t word : {0x1ac14000u, 0xf8210002u}) {
    const std::vector<uint32_t> words{word, 0xd503201f, 0xd503201f, 0xd503201f};
    LiteTranslateParams p;
    p.enable_unified_native = true;
    p.enable_integer_ir = true;
    p.allow_dispatch = false;
    p.target_hwcap = (1UL << 4);
    p.end_pc = ToGuestAddr(words.data() + 4);
    MachineCode code;
    auto [ok, end] = TryUnifiedNative(ToGuestAddr(words.data()), &code, p);
    EXPECT_FALSE(ok);
    EXPECT_EQ(end, ToGuestAddr(words.data()));
  }
}

TEST(UnifiedNativeTest, VectorFastSpilledInputsPreserveExceptionalStatusAndAliases) {
  for (uint32_t opcode : {0x4e20cc00u, 0x0e20cc00u, 0x4e60cc00u}) {
    std::vector<uint32_t> words;
    for (unsigned r = 0; r < 24; ++r) words.push_back(opcode | (25u << 16) | (24u << 5) | r);
    MachineCode fast, reference;
    TranslationMetrics metrics;
    Compile(words, fast, metrics);
    ASSERT_GT(metrics.unified_native_spills, 0u);
    LiteTranslateParams p;
    p.end_pc = ToGuestAddr(words.data() + words.size());
    p.allow_dispatch = false;
    p.enable_unified_native = false;
    ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(ToGuestAddr(words.data()), &reference, p)));
    ScopedExecRegion fast_exec(&fast), reference_exec(&reference);
    const bool wide = opcode & (1u << 22);
    const std::vector<uint64_t> values = wide ? std::vector<uint64_t>{0,
                                                                      0x8000000000000000ULL,
                                                                      0x3fe0000000000000ULL,
                                                                      0x3ff0000000000001ULL,
                                                                      1,
                                                                      0x0010000000000000ULL,
                                                                      0x7ff0000000000000ULL,
                                                                      0x7ff8000000000123ULL,
                                                                      0x7ff0000000000123ULL}
                                              : std::vector<uint64_t>{0,
                                                                      0x80000000,
                                                                      0x3f000000,
                                                                      0x3f800001,
                                                                      1,
                                                                      0x00800000,
                                                                      0x7f800000,
                                                                      0x7fc00123,
                                                                      0x7f800123};
    for (uint32_t control : {0u, 0x01000000u, 0x03000000u, 0x00c00000u})
      for (auto input : values) {
        ThreadState actual{}, expected{};
        actual.cpu.cached_fpcr = control;
        actual.cpu.emulated_fpsr = 0x08000002;
        for (unsigned r = 0; r < 32; ++r) {
          const uint64_t bits = r == 24 ? input : values[2];
          const uint64_t pair = wide ? bits : bits | (bits << 32);
          actual.cpu.v[r] = (__uint128_t{pair} << 64) | pair;
        }
        expected.cpu = actual.cpu;
        ExecuteNative(reference_exec.GetHostCodeAddr(), words, expected);
        ExecuteNative(fast_exec.GetHostCodeAddr(), words, actual);
        Compare(actual.cpu, expected.cpu);
      }
  }
}
TEST(UnifiedNativeTest, ExtendedRegionMatchesInterpreterAndRetainsUnsupportedTailFallback) {
  std::vector<uint32_t> words(96, 0x91000400);  // ADD x0,x0,#1.
  Differential(words, 8);
  words[80] = 0xffffffff;
  LiteTranslateParams p;
  p.enable_unified_native = true;
  p.enable_integer_ir = true;
  p.allow_dispatch = false;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  MachineCode code;
  const auto [ok, end] = TryUnifiedNative(ToGuestAddr(words.data()), &code, p);
  ASSERT_TRUE(ok);
  EXPECT_EQ(end, ToGuestAddr(words.data() + 64));
  ScopedExecRegion exec(&code);
  ThreadState state{};
  ExecuteNative(exec.GetHostCodeAddr(), words, state);
  EXPECT_EQ(state.cpu.x[0], 64u);
  EXPECT_EQ(state.cpu.insn_addr, end);
}
TEST(UnifiedNativeTest, ExtendedRegionRestoresStateAtFaultBeyondOldBoundary) {
  void* area = mmap(nullptr, 4096, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(area, MAP_FAILED);
  std::vector<uint32_t> words(80, 0x91000400);
  words.push_back(0xf9400022);  // LDR x2,[x1], fault after former boundary.
  words.push_back(0x91000400);
  MachineCode code;
  TranslationMetrics metrics;
  Compile(words, code, metrics);
  ASSERT_EQ(metrics.unified_native_instructions, words.size());
  auto installed = GetDefaultCodePoolInstance()->Add(&code);
  ThreadState state{}, expected{};
  state.cpu.x[1] = ToGuestAddr(area);
  state.cpu.x[2] = 0x12345678;
  expected.cpu = state.cpu;
  expected.cpu.x[0] = 80;
  expected.cpu.insn_addr = ToGuestAddr(words.data() + 80);
  struct sigaction action{}, previous{};
  action.sa_sigaction = Fault;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  active = &state;
  fault_seen = 0;
  ExecuteNative(installed, words, state);
  EXPECT_EQ(fault_seen, 1);
  Compare(state.cpu, expected.cpu);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  active = nullptr;
  ASSERT_EQ(munmap(area, 4096), 0);
}
TEST(UnifiedNativeTest, ExtendedRegionBoundaryCostComparison) {
  if (!getenv("BERBERIS_NATIVE_HOTPATH_BENCH")) GTEST_SKIP() << "Opt-in region boundary benchmark";
  InitHostEntries();
  std::vector<uint32_t> words(96, 0x91000400);
  const auto pc = ToGuestAddr(words.data()), tail_pc = ToGuestAddr(words.data() + 64);
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(pc, pc + words.size() * 4);
  LiteTranslateParams p;
  p.enable_unified_native = true;
  p.enable_integer_ir = true;
  p.allow_dispatch = false;
  p.end_pc = pc + words.size() * 4;
  MachineCode full, tail, head;
  ASSERT_TRUE(std::get<0>(TryUnifiedNative(pc, &full, p)));
  ASSERT_TRUE(std::get<0>(TryUnifiedNative(tail_pc, &tail, p)));
  ScopedExecRegion full_exec(&full), tail_exec(&tail);
  auto* entry = cache->AddAndLockForTranslation(tail_pc, 0);
  ASSERT_NE(entry, nullptr);
  cache->SetTranslatedAndUnlock(
      tail_pc,
      entry,
      32 * 4,
      GuestCodeEntry::Kind::kLiteOptimized,
      {tail_exec.GetHostCodeAddr(), static_cast<uint32_t>(tail.install_size())});
  p.allow_dispatch = true;
  p.end_pc = tail_pc;
  ASSERT_TRUE(std::get<0>(TryUnifiedNative(pc, &head, p)));
  ScopedExecRegion head_exec(&head);
  for (unsigned round = 0; round < 6; ++round)
    for (unsigned sequence = 0; sequence < 2; ++sequence) {
      const bool merged = (sequence + round) % 2;
      ThreadState state{};
      timespec before{}, after{};
      constexpr unsigned calls = 100000;
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &before);
      for (unsigned i = 0; i < calls; ++i) {
        state.cpu.x[0] = 0;
        ExecuteNative(
            merged ? full_exec.GetHostCodeAddr() : head_exec.GetHostCodeAddr(), words, state);
      }
      clock_gettime(CLOCK_THREAD_CPUTIME_ID, &after);
      EXPECT_EQ(state.cpu.x[0], 96u);
      EXPECT_EQ(state.cpu.insn_addr, pc + words.size() * 4);
      const uint64_t ns =
          uint64_t(after.tv_sec - before.tv_sec) * 1000000000 + after.tv_nsec - before.tv_nsec;
      printf("REGION_BOUNDARY_COST {\"merged\":%u,\"round\":%u,\"calls\":%u,\"cpu_ns\":%llu}\n",
             unsigned(merged),
             round,
             calls,
             (unsigned long long)ns);
    }
  cache->InvalidateGuestRange(pc, pc + words.size() * 4);
}

// enable_region_tails: an early-return path placed after a RET stays in the
// region instead of exiting to a separate one; anything past the classic end
// that cannot be translated falls back to that end.
std::tuple<bool, GuestAddr, unsigned> CompileTails(const std::vector<uint32_t>& words,
                                                   MachineCode& code,
                                                   bool tails) {
  InitHostEntries();
  LiteTranslateParams p;
  p.allow_dispatch = false;
  p.enable_integer_ir = true;
  p.enable_unified_native = true;
  p.enable_forward_links = true;
  p.enable_region_tails = tails;
  TranslationMetrics m;
  p.metrics = &m;
  p.end_pc = ToGuestAddr(words.data() + words.size());
  auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p);
  return {ok, end, m.unified_native_regions};
}

TEST(UnifiedNativeTest, RegionTailsKeepEarlyReturnPathsInOneRegion) {
  // ldr w9, [x0]; cbz w9, 1f; add x1, x1, #1; ret; 1: add x1, x1, #2; ret
  const std::vector<uint32_t> words{
      0xb9400009, 0x34000069, 0x91000421, 0xd65f03c0, 0x91000821, 0xd65f03c0};
  constexpr GuestAddr kReturn = 0x123450;
  for (bool tails : {false, true}) {
    SCOPED_TRACE(tails ? "tails" : "classic");
    MachineCode code;
    auto [ok, end, regions] = CompileTails(words, code, tails);
    ASSERT_TRUE(ok);
    EXPECT_EQ(regions, 1u);
    // The classic region ends at the first RET.
    EXPECT_EQ(end, tails ? ToGuestAddr(words.data() + words.size()) : ToGuestAddr(&words[4]));
    ScopedExecRegion exec(&code);
    for (uint32_t flag : {0u, 7u}) {
      uint32_t memory = flag;
      ThreadState state{};
      state.cpu.x[0] = ToGuestAddr(&memory);
      state.cpu.x[1] = 40;
      state.cpu.x[30] = kReturn;
      ExecuteNative(exec.GetHostCodeAddr(), words, state);
      EXPECT_EQ(state.cpu.x[9], flag);
      if (flag) {
        EXPECT_EQ(state.cpu.x[1], 41u);
        EXPECT_EQ(state.cpu.insn_addr, kReturn);
      } else if (tails) {
        EXPECT_EQ(state.cpu.x[1], 42u);
        EXPECT_EQ(state.cpu.insn_addr, kReturn);
      } else {
        // The early-return path is outside the classic region.
        EXPECT_EQ(state.cpu.x[1], 40u);
        EXPECT_EQ(state.cpu.insn_addr, ToGuestAddr(&words[4]));
      }
    }
  }
}

TEST(UnifiedNativeTest, RegionTailsFallBackToTheClassicEnd) {
  // ldr w9, [x0]; cbz w9, 1f; ret; udf #0; 1: add x1, x1, #2; ret
  // The pending target lies beyond an untranslatable word.
  const std::vector<uint32_t> words{
      0xb9400009, 0x34000069, 0xd65f03c0, 0x00000000, 0x91000821, 0xd65f03c0};
  MachineCode code;
  auto [ok, end, regions] = CompileTails(words, code, true);
  ASSERT_TRUE(ok);
  EXPECT_EQ(regions, 1u);
  EXPECT_EQ(end, ToGuestAddr(&words[3]));
}

// enable_wide_hot_regions: one unified region covers up to 256 words; the
// classic window ends at 128.
TEST(UnifiedNativeTest, WideHotRegionsCoverTwiceTheClassicWindow) {
  std::vector<uint32_t> words(200, 0x91000421);  // add x1, x1, #1
  words.push_back(0xd65f03c0);                   // ret
  constexpr GuestAddr kReturn = 0x123450;
  for (bool wide : {false, true}) {
    SCOPED_TRACE(wide ? "wide" : "classic");
    InitHostEntries();
    LiteTranslateParams p;
    p.allow_dispatch = false;
    p.enable_integer_ir = true;
    p.enable_unified_native = true;
    p.enable_forward_links = true;
    p.enable_wide_hot_regions = wide;
    TranslationMetrics m;
    p.metrics = &m;
    p.end_pc = ToGuestAddr(words.data() + words.size());
    MachineCode code;
    auto [ok, end] = TryLiteTranslateRegion(ToGuestAddr(words.data()), &code, p);
    ASSERT_TRUE(ok);
    EXPECT_EQ(m.unified_native_regions, 1u);
    const GuestAddr expected_end = wide ? p.end_pc : ToGuestAddr(&words[128]);
    EXPECT_EQ(end, expected_end);
    ScopedExecRegion exec(&code);
    ThreadState state{};
    state.cpu.x[1] = 5;
    state.cpu.x[30] = kReturn;
    ExecuteNative(exec.GetHostCodeAddr(), words, state);
    EXPECT_EQ(state.cpu.x[1], wide ? 205u : 133u);
    EXPECT_EQ(state.cpu.insn_addr, wide ? kReturn : expected_end);
  }
}

TEST(UnifiedNativeTest, RegionTailsLeaveLoopNestsAlone) {
  // 1: subs x1, x1, #1; b.ne 1b; cbz x2, 2f; ret; 2: add x1, x1, #2; ret
  // The tail of a region with a loop stays outside: its exit block would
  // couple the loop's values in the allocator.
  const std::vector<uint32_t> words{
      0xf1000421, 0x54ffffe1, 0xb4000042, 0xd65f03c0, 0x91000821, 0xd65f03c0};
  MachineCode code;
  auto [ok, end, regions] = CompileTails(words, code, true);
  ASSERT_TRUE(ok);
  EXPECT_EQ(regions, 1u);
  EXPECT_EQ(end, ToGuestAddr(&words[4]));
}

TEST(UnifiedNativeTest, RegionTailsDisabledByDefaultAndKeyed) {
  EXPECT_FALSE(LiteTranslateParams{}.enable_region_tails);
  bool keyed = false;
  for (auto member : kLiteCodegenOptions)
    keyed |= member == &LiteTranslateParams::enable_region_tails;
  EXPECT_TRUE(keyed);
}
}  // namespace
}  // namespace berberis
