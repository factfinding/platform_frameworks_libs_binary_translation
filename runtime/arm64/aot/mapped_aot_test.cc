// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <asm/hwcap.h>
#include <elf.h>
#include <fcntl.h>
#include <signal.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <ucontext.h>
#include <unistd.h>
#include <zlib.h>
#include <atomic>
#include <cstring>
#include <thread>
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/unified_native.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/recovery_code.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "format.h"
#include "function_units.h"
#include "gtest/gtest.h"
#include "private_service.h"

namespace berberis {
namespace {
class MappedAotTest : public ::testing::Test {
 protected:
  void SetUp() override {
    InitHostEntries();
    char source[] = "/data/local/tmp/aot-source-XXXXXX";
    char output[] = "/data/local/tmp/aot-output-XXXXXX";
    source_ = mkstemp(source);
    output_ = mkstemp(output);
    ASSERT_GE(source_, 0);
    ASSERT_GE(output_, 0);
    source_path_ = source;
    output_path_ = output;
    std::vector<uint8_t> elf(8192);
    Elf64_Ehdr h{};
    memcpy(h.e_ident, ELFMAG, SELFMAG);
    h.e_ident[EI_CLASS] = ELFCLASS64;
    h.e_ident[EI_DATA] = ELFDATA2LSB;
    h.e_ident[EI_VERSION] = EV_CURRENT;
    h.e_type = ET_DYN;
    h.e_machine = EM_AARCH64;
    h.e_version = EV_CURRENT;
    h.e_entry = 0x11000;
    h.e_phoff = sizeof(h);
    h.e_ehsize = sizeof(h);
    h.e_phentsize = sizeof(Elf64_Phdr);
    h.e_phnum = 1;
    Elf64_Phdr segment{PT_LOAD, PF_R | PF_X, 0, 0x10000, 0, elf.size(), elf.size(), 4096};
    memcpy(elf.data(), &h, sizeof(h));
    memcpy(elf.data() + sizeof(h), &segment, sizeof(segment));
    // add x0,x0,#7; adr x1,.; ret.
    uint32_t words[]{0x91001c00, 0x10000001, 0xd65f03c0};
    memcpy(elf.data() + 4096, words, sizeof(words));
    ASSERT_TRUE(aot::WriteAt(source_, elf.data(), elf.size(), 0));
    params_.allow_dispatch = false;
    params_.enable_integer_ir = true;
    params_.enable_region_optimization = getenv("BERBERIS_TEST_REGION_OPTIMIZATION") != nullptr;
    params_.enable_machine_ir = getenv("BERBERIS_TEST_MACHINE_IR") != nullptr;
    params_.enable_machine_scheduling = getenv("BERBERIS_TEST_MACHINE_SCHEDULING") != nullptr;
    if (const char* fp_classes = getenv("BERBERIS_TEST_FP_CLASS_ANALYSIS"))
      params_.enable_fp_class_analysis = strcmp(fp_classes, "0") != 0;
    params_.enable_live_range_splitting = getenv("BERBERIS_TEST_LIVE_RANGE_SPLITTING") != nullptr;
    params_.enable_data_recovery = getenv("BERBERIS_TEST_DATA_RECOVERY") != nullptr;
    params_.enable_home_values = getenv("BERBERIS_TEST_HOME_VALUES") != nullptr;
    params_.enable_home_residency = getenv("BERBERIS_TEST_HOME_RESIDENCY") != nullptr;
    params_.enable_call_return_frequency = getenv("BERBERIS_TEST_CALL_RETURN_FREQUENCY") != nullptr;
    params_.enable_forward_exit_no_poll = getenv("BERBERIS_TEST_FORWARD_EXIT_NO_POLL") != nullptr;
    params_.enable_trivial_parameters = getenv("BERBERIS_TEST_TRIVIAL_PARAMETERS") != nullptr;
    params_.enable_compact_branches = getenv("BERBERIS_TEST_COMPACT_BRANCHES") != nullptr;
    params_.enable_narrow_results = getenv("BERBERIS_TEST_NARROW_RESULTS") != nullptr;
    params_.enable_fp_memory_direct = getenv("BERBERIS_TEST_FP_MEMORY_DIRECT") != nullptr;
    params_.enable_lazy_flags = getenv("BERBERIS_TEST_LAZY_FLAGS") != nullptr;
    params_.enable_loop_alignment = getenv("BERBERIS_TEST_LOOP_ALIGNMENT") != nullptr;
    params_.enable_dead_parameters = getenv("BERBERIS_TEST_DEAD_PARAMETERS") != nullptr;
    params_.enable_lazy_fp_upper = getenv("BERBERIS_TEST_LAZY_FP_UPPER") != nullptr;
    params_.enable_known_zero_upper = getenv("BERBERIS_TEST_KNOWN_ZERO_UPPER") != nullptr;
    params_.enable_unread_destination = getenv("BERBERIS_TEST_UNREAD_DESTINATION") != nullptr;
    params_.enable_pc_relative_addresses = getenv("BERBERIS_TEST_PC_RELATIVE_ADDRESSES") != nullptr;
    if (const char* shared = getenv("BERBERIS_TEST_SHARED_FP_HELPERS")) {
      params_.enable_shared_fp_helpers = strcmp(shared, "0") != 0;
      params_.enable_fp_helper_cost_model = false;
    }
    for (auto& map : maps_) {
      map = mmap(nullptr, 8192, PROT_READ | PROT_EXEC, MAP_PRIVATE, source_, 0);
      ASSERT_NE(map, MAP_FAILED);
      GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(map), 8192);
    }
  }
  void TearDown() override {
    for (void* p : maps_)
      if (p != MAP_FAILED) {
        GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(p), 8192);
        munmap(p, 8192);
      }
    if (source_ >= 0) close(source_);
    if (output_ >= 0) close(output_);
    unlink(source_path_.c_str());
    unlink(output_path_.c_str());
  }
  void Build() {
    AotBuildOptions options;
    options.params = params_;
    ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  }
  void BuildUnified(std::span<const uint32_t> words) {
    // Prove this exact symbolic unit is accepted by the new emitter, and cap
    // artifact units to the same boundary. A legacy-success fallback must not
    // make a test named UnifiedNative appear to establish native coverage.
    auto probe_params = params_;
    probe_params.source = GuestCodeView{
        0x11000, std::span(reinterpret_cast<const uint8_t*>(words.data()), words.size_bytes())};
    probe_params.end_pc = 0x11000 + words.size_bytes();
    probe_params.target_hwcap = getauxval(AT_HWCAP);
    probe_params.symbolic_references = true;
    MachineCode probe;
    probe.RecordCodeReferences(true);
    ASSERT_TRUE(std::get<0>(TryUnifiedNative(0x11000, &probe, probe_params)));
    AotBuildOptions options;
    options.params = params_;
    options.region_bytes = words.size_bytes();
    ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  }
  GuestAddr Pc(unsigned i = 0) { return ToGuestAddr(maps_[i]) + 4096; }
  void Run(HostCodePiece piece, GuestAddr pc, ThreadState& state) {
    state.cpu.insn_addr = pc;
    state.cpu.x[30] = pc + 12;
    SetResidence(state, kOutsideGeneratedCode);
    berberis_RunGeneratedCode(&state, AsHostCode(piece.code));
  }
  int source_ = -1, output_ = -1;
  void* maps_[2]{MAP_FAILED, MAP_FAILED};
  LiteTranslateParams params_;
  AotBuildStats stats_;
  std::string error_, source_path_, output_path_;
};

TEST_F(MappedAotTest, SystemCompileProfileUsesUnifiedNativeFlagAndCacheIdentity) {
  // The shared broker must approve the same global backend profile as clients;
  // otherwise a correct native artifact would never be requested or reused.
  struct RestoreEnv {
    const char* key = "BERBERIS_UNIFIED_NATIVE";
    bool present = getenv(key) != nullptr;
    std::string value = present ? getenv(key) : "";
    ~RestoreEnv() {
      if (present)
        setenv(key, value.c_str(), 1);
      else
        unsetenv(key);
    }
  } restore;
  ASSERT_EQ(setenv(restore.key, "0", 1), 0);
  auto disabled = aot::SystemCompileParams();
  EXPECT_FALSE(disabled.enable_unified_native);
  const auto old_key = aot::FileKey(source_, disabled);
  ASSERT_FALSE(old_key.empty());
  ASSERT_EQ(setenv(restore.key, "1", 1), 0);
  auto enabled = aot::SystemCompileParams();
  EXPECT_TRUE(enabled.enable_unified_native);
  EXPECT_TRUE(aot::OptionsFromBits(aot::OptionBits(enabled)).enable_unified_native);
  EXPECT_FALSE(aot::OptionBits(enabled) == aot::OptionBits(disabled));
  // The second schema word round-trips and is part of every key.
  LiteTranslateParams high = disabled;
  high.enable_native_fp_round = !disabled.enable_native_fp_round;
  EXPECT_EQ(aot::OptionBits(high).low, aot::OptionBits(disabled).low);
  EXPECT_NE(aot::OptionBits(high).high, aot::OptionBits(disabled).high);
  EXPECT_EQ(aot::OptionsFromBits(aot::OptionBits(high)).enable_native_fp_round,
            high.enable_native_fp_round);
  EXPECT_NE(aot::FileKey(source_, high), aot::FileKey(source_, disabled));
  EXPECT_NE(aot::FileKey(source_, enabled), old_key);
  ASSERT_EQ(setenv(restore.key, "invalid", 1), 0);
  EXPECT_FALSE(aot::SystemCompileParams().enable_unified_native);
}

TEST_F(MappedAotTest, PrivateSnapshotCompilesAndRejectsChangedLiveSource) {
  char path[] = "/data/local/tmp/aot-digest-XXXXXX";
  int digest = mkstemp(path);
  ASSERT_GE(digest, 0);
  unlink(path);
  ASSERT_TRUE(aot::SnapshotPrivateSource(source_, output_, digest));
  aot::Hash hash{}, expected{};
  uint64_t bytes;
  EXPECT_TRUE(aot::ReadAt(digest, hash.data(), hash.size(), 0));
  EXPECT_TRUE(aot::FileDigest(source_, &expected, &bytes));
  EXPECT_EQ(hash, expected);
  close(digest);
  // Compile from the separate snapshot, then bind against the actual app file.
  char artifact_path[] = "/data/local/tmp/aot-private-XXXXXX";
  int artifact = mkstemp(artifact_path);
  ASSERT_GE(artifact, 0);
  unlink(artifact_path);
  AotBuildOptions options;
  options.params = params_;
  ASSERT_TRUE(BuildMappedAot(output_, artifact, options, &stats_, &error_)) << error_;
  auto image = MappedAotImage::Open(artifact, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  HostCodePiece code{};
  size_t coverage;
  ASSERT_TRUE(image->Lookup(4096, Pc(), &code, &coverage));
  ThreadState state{};
  state.cpu.x[0] = 100;
  Run(code, Pc(), state);
  EXPECT_EQ(state.cpu.x[0], 107u);
  uint32_t changed = 0x91002000;  // add x0, x0, #8
  ASSERT_TRUE(aot::WriteAt(source_, &changed, sizeof(changed), 4096));
  EXPECT_EQ(MappedAotImage::Open(artifact, source_, params_, &error_), nullptr);
  EXPECT_FALSE(image->Lookup(4096, Pc(), &code, &coverage));
  close(artifact);
}
TEST_F(MappedAotTest, PrivateSourceRequiresAuthenticatedOwnerAndReadonlyDescriptor) {
  if (getuid() != 0) GTEST_SKIP() << "Ownership checks require device root";
  ASSERT_EQ(fchown(source_, 10107, 10107), 0);
  int fd = open(source_path_.c_str(), O_RDONLY | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  EXPECT_TRUE(aot::PrivateSourceAllowed(fd, 10107));
  EXPECT_FALSE(aot::PrivateSourceAllowed(fd, 10109));
  EXPECT_FALSE(aot::PrivateSourceAllowed(fd, 110107));
  EXPECT_FALSE(aot::PrivateSourceAllowed(source_, 10107));
  // Source permissions do not make the snapshot immutable: consistency checks
  // are required even for owner-only files, and support normal writable caches.
  ASSERT_EQ(fchmod(source_, 0666), 0);
  EXPECT_TRUE(aot::PrivateSourceAllowed(fd, 10107));
  ASSERT_EQ(fchmod(source_, 0600), 0);
  ASSERT_EQ(fchown(source_, 99000, 99000), 0);
  EXPECT_FALSE(aot::PrivateSourceAllowed(fd, 99000));
  close(fd);
}

TEST_F(MappedAotTest, PrivateSnapshotRejectsConcurrentWrites) {
  char path[] = "/data/local/tmp/aot-digest-XXXXXX";
  int digest = mkstemp(path);
  ASSERT_GE(digest, 0);
  unlink(path);
  ASSERT_EQ(ftruncate(source_, 64 * 1024 * 1024), 0);
  std::atomic<bool> stop{false}, started{false}, write_failed{false};
  std::thread writer([&] {
    uint64_t value = 0;
    while (!stop.load()) {
      ++value;
      if (!aot::WriteAt(source_, &value, sizeof(value), 16384)) write_failed = true;
      started = true;
      std::this_thread::yield();
    }
  });
  while (!started.load()) std::this_thread::yield();
  bool copied = aot::SnapshotPrivateSource(source_, output_, digest);
  stop = true;
  writer.join();
  EXPECT_FALSE(write_failed.load());
  EXPECT_FALSE(copied);
  close(digest);
}

TEST_F(MappedAotTest, PrivateSnapshotRejectsNonElf) {
  char path[] = "/data/local/tmp/aot-digest-XXXXXX";
  int digest = mkstemp(path);
  ASSERT_GE(digest, 0);
  unlink(path);
  uint32_t invalid = 0;
  ASSERT_TRUE(aot::WriteAt(source_, &invalid, sizeof(invalid), 0));
  EXPECT_FALSE(aot::SnapshotPrivateSource(source_, output_, digest));
  close(digest);
}

TEST_F(MappedAotTest, OfflineSourceDoesNotNeedGuestVirtualMapping) {
  uint32_t words[]{0x91001c00, 0xd65f03c0};
  LiteTranslateParams p = params_;
  p.source =
      GuestCodeView{0x11000, std::span(reinterpret_cast<const uint8_t*>(words), sizeof(words))};
  p.end_pc = 0x11008;
  p.target_hwcap = getauxval(AT_HWCAP);
  p.symbolic_references = true;
  MachineCode code;
  code.RecordCodeReferences(true);
  EXPECT_TRUE(std::get<0>(TryLiteTranslateRegion(0x11000, &code, p)));
  EXPECT_FALSE(code.code_references().empty());
  p.end_pc += 4;
  MachineCode invalid;
  invalid.RecordCodeReferences(true);
  EXPECT_FALSE(std::get<0>(TryLiteTranslateRegion(0x11000, &invalid, p)));
}
TEST_F(MappedAotTest, SameFileRunsAtTwoGuestAndHostAddresses) {
  Build();
  ASSERT_EQ(stats_.units, 1u);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    EXPECT_EQ(image->mapped_code_bytes(), 0u);
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    EXPECT_EQ(coverage, AotBuildOptions{}.region_bytes);
    EXPECT_GT(image->mapped_code_bytes(), 0u);
    ThreadState state{};
    state.cpu.x[0] = 100;
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.x[0], 107u);
    EXPECT_EQ(state.cpu.x[1], Pc(i) + 4);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + 12);
    // Index lifetime does not invalidate active code/recovery addresses.
    image.reset();
    state.cpu.x[0] = 200;
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.x[0], 207u);
  }
}
TEST_F(MappedAotTest, ChangedSourceAndConfigurationReject) {
  Build();
  auto wrong = params_;
  wrong.enable_integer_ir = !wrong.enable_integer_ir;
  EXPECT_EQ(MappedAotImage::Open(output_, source_, wrong, &error_), nullptr);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr);
  uint32_t changed = 0x91002000;
  ASSERT_TRUE(aot::WriteAt(source_, &changed, 4, 4096));
  HostCodePiece code{};
  size_t coverage;
  EXPECT_FALSE(image->Lookup(4096, Pc(), &code, &coverage));
  EXPECT_EQ(MappedAotImage::Open(output_, source_, params_, &error_), nullptr);
}
TEST_F(MappedAotTest, RememberedFileKeyFollowsSourceParamsAndRange) {
  const auto key = aot::FileKey(source_, params_);
  ASSERT_FALSE(key.empty());
  EXPECT_EQ(aot::FileKey(source_, params_), key);
  EXPECT_NE(aot::FileKey(source_, params_, {4096, 4096}), key);
  auto other = params_;
  other.enable_integer_ir = !other.enable_integer_ir;
  EXPECT_NE(aot::FileKey(source_, other), key);
  // A remembered key must not outlive the fstat identity it was computed
  // from. The size is part of it and, unlike coarse timestamps, always moves.
  ASSERT_EQ(ftruncate(source_, 12288), 0);
  const auto grown = aot::FileKey(source_, params_);
  EXPECT_NE(grown, key);
  ASSERT_EQ(ftruncate(source_, 8192), 0);
  EXPECT_NE(aot::FileKey(source_, params_), grown);
}

TEST_F(MappedAotTest, ExecutableSegmentsMatchElfAddress) {
  const auto segments = aot::ExecutableSegments(source_);
  ASSERT_EQ(segments.size(), 1u);
  for (uint64_t offset : {uint64_t{0}, uint64_t{4096}, uint64_t{8191}, uint64_t{8192}})
    EXPECT_EQ(aot::ElfAddress(segments, offset), aot::ElfAddress(source_, offset)) << offset;
  EXPECT_EQ(aot::ElfAddress(segments, 4096), std::optional<uint64_t>(0x11000));
  // Offsets are relative to the range: below it is no address, inside it the
  // segments read for that range apply.
  EXPECT_EQ(aot::ElfAddress(segments, 100, {4096, 0}), std::nullopt);
  EXPECT_EQ(aot::ElfAddress(segments, 4096, {4096, 0}), std::optional<uint64_t>(0x10000));
  const uint8_t not_elf = 0;
  ASSERT_TRUE(aot::WriteAt(source_, &not_elf, 1, 0));
  EXPECT_TRUE(aot::ExecutableSegments(source_).empty());
}

TEST(AotFormatTest, ProcessRuntimeIdentityIsTheLoadedImage) {
  const auto& identity = aot::ProcessRuntimeIdentity();
  EXPECT_EQ(&identity, &aot::ProcessRuntimeIdentity());
  aot::RuntimeIdentity fresh;
  EXPECT_FALSE(identity.build_id.empty());
  EXPECT_EQ(identity.build_id, fresh.build_id);
  EXPECT_EQ(identity.segments, fresh.segments);
  EXPECT_EQ(identity.anchor, fresh.anchor);
}

TEST_F(MappedAotTest, CorruptCodeAndIndexReject) {
  Build();
  aot::Header h;
  ASSERT_TRUE(aot::ReadAt(output_, &h, sizeof(h), 0));
  aot::Chunk chunk;
  ASSERT_TRUE(aot::ReadAt(output_, &chunk, sizeof(chunk), h.chunks_offset));
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr);
  uint32_t bad = 0;
  ASSERT_TRUE(aot::WriteAt(output_, &bad, 4, chunk.file_offset));
  HostCodePiece code{};
  size_t coverage;
  EXPECT_FALSE(image->Lookup(4096, Pc(), &code, &coverage));
  ASSERT_TRUE(aot::WriteAt(output_, &bad, 4, h.index_offset));
  EXPECT_EQ(MappedAotImage::Open(output_, source_, params_, &error_), nullptr);
}
TEST_F(MappedAotTest, FullAnalysisWindowParticipatesInInvalidation) {
  Build();
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr);
  HostCodePiece code{};
  size_t coverage;
  ASSERT_TRUE(image->Lookup(4096, Pc(), &code, &coverage));
  auto* cache = TranslationCache::GetInstance();
  auto* entry = cache->AddAndLockForTranslation(Pc(), 0);
  ASSERT_NE(entry, nullptr);
  cache->SetTranslatedAndUnlock(Pc(), entry, coverage, GuestCodeEntry::Kind::kLiteOptimized, code);
  EXPECT_EQ(cache->GetHostCodePtr(Pc())->load(), code.code);
  cache->InvalidateGuestRange(Pc() + 128, Pc() + 132);
  EXPECT_EQ(cache->GetHostCodePtr(Pc())->load(), kEntryNotTranslated);
}
// berberis.aot_rejection_cache: a unit whose live code differs from the file
// (an app restores or patches its code in memory) fails its source check
// once; later lookups reuse the failure, without copying and comparing the
// unit, until the invalidation epoch moves. Without the switch every lookup
// checks the unit again.
TEST_F(MappedAotTest, FailedSourceCheckIsKeptUntilTheGuestCodeChanges) {
  Build();
  // Not modified recently, so checks are kept.
  const timespec old_times[2]{{1000000000, 0}, {1000000000, 0}};
  ASSERT_EQ(futimens(source_, old_times), 0);
  // Writes the live code at Pc(), not the file.
  auto set_live = [&](uint32_t word) {
    ASSERT_EQ(mprotect(maps_[0], 8192, PROT_READ | PROT_WRITE), 0);
    memcpy(static_cast<uint8_t*>(maps_[0]) + 4096, &word, sizeof(word));
    ASSERT_EQ(mprotect(maps_[0], 8192, PROT_READ | PROT_EXEC), 0);
  };
  ASSERT_NO_FATAL_FAILURE(set_live(0x91002000));  // add x0, x0, #8; the file has #7.
  struct RestoreEnv {
    const char* key = "BERBERIS_AOT_REJECTION_CACHE";
    bool present = getenv(key) != nullptr;
    std::string value = present ? getenv(key) : "";
    ~RestoreEnv() {
      if (present)
        setenv(key, value.c_str(), 1);
      else
        unsetenv(key);
    }
  } restore;
  HostCodePiece code{};
  size_t coverage;
  for (const bool keep : {false, true}) {
    ASSERT_EQ(setenv(restore.key, keep ? "1" : "0", 1), 0);
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    const auto before = MappedAotImage::GetSourceCheckStats();
    EXPECT_FALSE(image->Lookup(4096, Pc(), &code, &coverage));
    EXPECT_STREQ(MappedAotImage::LastLookupFailure(), "source bytes");
    EXPECT_FALSE(image->Lookup(4096, Pc(), &code, &coverage));
    EXPECT_STREQ(MappedAotImage::LastLookupFailure(),
                 keep ? "source bytes (known)" : "source bytes");
    EXPECT_EQ(MappedAotImage::GetSourceCheckStats().checks - before.checks, keep ? 1u : 2u);
  }
  // A kept failure holds while the epoch does, like a passed check, also
  // after the live code is restored: guest code changes move the epoch.
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  EXPECT_FALSE(image->Lookup(4096, Pc(), &code, &coverage));
  ASSERT_NO_FATAL_FAILURE(set_live(0x91001c00));
  EXPECT_FALSE(image->Lookup(4096, Pc(), &code, &coverage));
  EXPECT_STREQ(MappedAotImage::LastLookupFailure(), "source bytes (known)");
  TranslationCache::GetInstance()->InvalidateGuestRange(Pc(), Pc() + 4);
  ASSERT_TRUE(image->Lookup(4096, Pc(), &code, &coverage)) << MappedAotImage::LastLookupFailure();
  ThreadState state{};
  state.cpu.x[0] = 100;
  Run(code, Pc(), state);
  EXPECT_EQ(state.cpu.x[0], 107u);
}
uintptr_t aot_fault, aot_recovery;
volatile sig_atomic_t aot_fault_seen;
void AotRecover(int sig, siginfo_t*, void* context) {
  auto* uc = static_cast<ucontext_t*>(context);
  if (uc->uc_mcontext.sc_pc != aot_fault) _exit(128 + sig);
  aot_fault_seen = 1;
  // A data-driven target (berberis.data_recovery) restores the state here;
  // generated code keeps the ThreadState in s8.
  uc->uc_mcontext.sc_pc = ResolveRecovery(
      aot_recovery, aot_fault, uc, reinterpret_cast<ThreadState*>(uc->uc_mcontext.sc_regs[31]));
  if (!uc->uc_mcontext.sc_pc) _exit(128 + sig);
}
TEST_F(MappedAotTest, FaultSnapshotRestoresDeferredStateFromMappedCode) {
  uint32_t words[]{0x91000400, 0x91000800, 0x4e218400, 0x4e218400, 0xf9400142, 0xd65f03c0};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  Build();
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr);
  HostCodePiece code{};
  size_t coverage;
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
  aot::Header h;
  aot::Unit u;
  aot::Recovery r;
  ASSERT_TRUE(aot::ReadAt(output_, &h, sizeof(h), 0));
  ASSERT_TRUE(aot::ReadAt(output_, &u, sizeof(u), h.index_offset));
  ASSERT_EQ(u.recovery, 1u);
  ASSERT_TRUE(aot::ReadAt(output_, &r, sizeof(r), u.recovery_offset));
  aot_fault = reinterpret_cast<uintptr_t>(code.code) + r.fault;
  aot_recovery = GetDefaultCodePoolInstance()->FindRecoveryCode(aot_fault);
  ASSERT_EQ(aot_recovery, reinterpret_cast<uintptr_t>(code.code) + r.target);
  ASSERT_EQ(mprotect(maps_[0], 8192, PROT_NONE), 0);
  ThreadState state{};
  state.cpu.x[0] = 11;
  state.cpu.x[2] = 77;
  state.cpu.x[10] = ToGuestAddr(maps_[0]);
  state.cpu.v[0] = 3;
  state.cpu.v[1] = 7;
  struct sigaction action{}, old{};
  action.sa_sigaction = AotRecover;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  aot_fault_seen = 0;
  ASSERT_EQ(sigaction(SIGSEGV, &action, &old), 0);
  Run(code, Pc(1), state);
  ASSERT_EQ(sigaction(SIGSEGV, &old, nullptr), 0);
  EXPECT_EQ(aot_fault_seen, 1);
  EXPECT_EQ(state.cpu.x[0], 14u);
  EXPECT_EQ(state.cpu.x[2], 77u);
  EXPECT_TRUE(state.cpu.v[0] == 17u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 16);
  EXPECT_EQ(mprotect(maps_[0], 8192, PROT_READ | PROT_EXEC), 0);
}
TEST_F(MappedAotTest, UnifiedNativeRelocatesAndRecoversWithoutAnonymousCodeCopy) {
  const uint32_t words[]{0x91000400, 0x91000821, 0xf9400142, 0x91000400};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  auto wrong = params_;
  wrong.enable_unified_native = false;
  EXPECT_EQ(MappedAotImage::Open(output_, source_, wrong, &error_), nullptr);
  HostCodePiece code{};
  size_t coverage = 0;
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
  aot::Header header;
  aot::Unit unit;
  aot::Recovery recovery;
  ASSERT_TRUE(aot::ReadAt(output_, &header, sizeof(header), 0));
  ASSERT_TRUE(aot::ReadAt(output_, &unit, sizeof(unit), header.index_offset));
  ASSERT_EQ(unit.guest_size, sizeof(words));
  ASSERT_EQ(unit.recovery, 1u);
  ASSERT_TRUE(aot::ReadAt(output_, &recovery, sizeof(recovery), unit.recovery_offset));
  aot_fault = code.code + recovery.fault;
  aot_recovery = GetDefaultCodePoolInstance()->FindRecoveryCode(aot_fault);
  ASSERT_EQ(aot_recovery, code.code + recovery.target);
  // Existing ownership retains the immutable mapping and recipe after wrapper destruction.
  image.reset();
  uint64_t memory = 999;
  ThreadState normal{};
  normal.cpu.x[10] = ToGuestAddr(&memory);
  Run(code, Pc(1), normal);
  EXPECT_EQ(normal.cpu.x[0], 2u);
  EXPECT_EQ(normal.cpu.x[1], 2u);
  EXPECT_EQ(normal.cpu.x[2], 999u);
  EXPECT_EQ(normal.cpu.insn_addr, Pc(1) + sizeof(words));
  ASSERT_EQ(mprotect(maps_[0], 8192, PROT_NONE), 0);
  ThreadState fault{};
  fault.cpu.x[0] = 100;
  fault.cpu.x[1] = 200;
  fault.cpu.x[2] = 77;
  fault.cpu.x[10] = ToGuestAddr(maps_[0]);
  struct sigaction action{}, previous{};
  action.sa_sigaction = AotRecover;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  aot_fault_seen = 0;
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  Run(code, Pc(1), fault);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  EXPECT_EQ(aot_fault_seen, 1);
  EXPECT_EQ(fault.cpu.x[0], 101u);
  EXPECT_EQ(fault.cpu.x[1], 202u);
  EXPECT_EQ(fault.cpu.x[2], 77u);
  EXPECT_EQ(fault.cpu.insn_addr, Pc(1) + 8);
  ASSERT_EQ(mprotect(maps_[0], 8192, PROT_READ | PROT_EXEC), 0);
}

// Version 2 (berberis.aot_function_units): one function-level unit with a
// call to a local function, looked up at its start and at the call's return
// point. Both entries run the guest code; the return point covers the rest
// of the unit and reports the whole unit as the range it depends on.
TEST_F(MappedAotTest, FunctionUnitEntriesLookUpAndRun) {
  const uint32_t words[]{
      0x91000400,  // 0: add x0, x0, #1
      0x94000003,  // 1: bl 4
      0x91000821,  // 2: add x1, x1, #2 (return point: an entry)
      0xd65f03c0,  // 3: ret
      0x91000c42,  // 4: add x2, x2, #3
      0xd65f03c0,  // 5: ret
  };
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  params_.enable_aot_function_units = true;
  AotBuildOptions options;
  options.params = params_;
  options.region_bytes = sizeof(words);  // No .eh_frame_hdr: the root's window.
  ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  aot::Header header;
  ASSERT_TRUE(aot::ReadAt(output_, &header, sizeof(header), 0));
  EXPECT_EQ(header.magic, aot::kMagic2);
  EXPECT_EQ(header.units, 1u);
  EXPECT_EQ(header.entries, 2u);
  auto version1 = params_;
  version1.enable_aot_function_units = false;
  EXPECT_EQ(MappedAotImage::Open(output_, source_, version1, &error_), nullptr);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  HostCodePiece start{}, resume{}, inner{};
  size_t start_coverage = 0, resume_coverage = 0, inner_coverage = 0;
  std::pair<GuestAddr, GuestAddr> unit{};
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &start, &start_coverage, &unit));
  EXPECT_EQ(start_coverage, sizeof(words));
  EXPECT_EQ(unit, std::pair(Pc(1), Pc(1) + sizeof(words)));
  EXPECT_FALSE(image->Lookup(4096 + 4, Pc(1) + 4, &inner, &inner_coverage));  // Not an entry.
  unit = {};
  ASSERT_TRUE(image->Lookup(4096 + 8, Pc(1) + 8, &resume, &resume_coverage, &unit));
  EXPECT_EQ(resume_coverage, sizeof(words) - 8);
  EXPECT_EQ(unit, std::pair(Pc(1), Pc(1) + sizeof(words)));
  EXPECT_NE(resume.code, start.code);
  ThreadState state{};
  state.cpu.x[0] = 10;
  state.cpu.x[1] = 20;
  state.cpu.x[2] = 30;
  Run(start, Pc(1), state);  // add x0; bl 4; add x2; ret to the return point.
  EXPECT_EQ(state.cpu.x[0], 11u);
  EXPECT_EQ(state.cpu.x[1], 20u);
  EXPECT_EQ(state.cpu.x[2], 33u);
  EXPECT_EQ(state.cpu.x[30], Pc(1) + 8);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 8);
  Run(resume, Pc(1) + 8, state);  // add x1; ret to x30 = pc + 12 (see Run).
  EXPECT_EQ(state.cpu.x[1], 22u);
  EXPECT_EQ(state.cpu.x[0], 11u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 8 + 12);
}

// Mapping changes of memory without guest code (heaps, stacks, data files)
// leave the invalidation epoch alone: an AOT lookup racing with one failed,
// and its entry stayed in JIT. Changes of executable memory still advance it.
TEST(GuestMapShadowEpochTest, OnlyChangesOfExecutableMemoryAdvanceTheEpoch) {
  auto* shadow = GuestMapShadow::GetInstance();
  auto* cache = TranslationCache::GetInstance();
  const size_t page = getpagesize();
  void* memory =
      mmap(nullptr, 2 * page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  ASSERT_NE(memory, MAP_FAILED);
  const GuestAddr data = ToGuestAddr(memory), code = data + page;
  shadow->ClearExecutable(data, 2 * page);  // Whatever an earlier test left there.
  uint64_t epoch = cache->invalidation_epoch();
  shadow->ClearExecutable(data, 2 * page);
  EXPECT_EQ(cache->invalidation_epoch(), epoch);
  shadow->SetExecutable(code, page);
  EXPECT_GT(cache->invalidation_epoch(), epoch);
  epoch = cache->invalidation_epoch();
  shadow->ClearExecutable(data, page);  // The data page holds no code.
  EXPECT_EQ(cache->invalidation_epoch(), epoch);
  shadow->ClearExecutable(data, 2 * page);  // Also the code page.
  EXPECT_GT(cache->invalidation_epoch(), epoch);
  EXPECT_FALSE(shadow->IsExecutable(code, page));
  munmap(memory, 2 * page);
}

// A call's return point is an entry also where a branch of the unit targets
// it (the join of `if (x) f();`): the callee returns through the dispatcher.
// A leader that is only a branch target is no entry.
TEST(FunctionUnitEntriesTest, ReturnPointsAreEntriesAlsoWhenBranchedTo) {
  const uint32_t words[]{
      0xb4000040,  // 0: cbz x0, 2
      0x94000063,  // 1: bl 100 (outside the window)
      0x91000421,  // 2: add x1, x1, #1 (return point and cbz target: an entry)
      0xb4000042,  // 3: cbz x2, 5
      0xd63f0060,  // 4: blr x3
      0x91000484,  // 5: add x4, x4, #1 (return point and cbz target: an entry)
      0x54ffffa1,  // 6: b.ne 3 (word 3 is only a branch target: no entry)
      0xd65f03c0,  // 7: ret
  };
  constexpr GuestAddr kStart = 0x10000;
  EXPECT_EQ(aot::FunctionUnitEntries(words, kStart),
            (std::vector<GuestAddr>{kStart + 2 * 4, kStart + 5 * 4}));
}

// A function-level unit larger than the 1 KiB of hot-profile records looks
// up and runs (units this size never did: the loader verified them with the
// hot-profile capture). The function is bounded by a .eh_frame_hdr search
// table; without one a root's window is at most 1 KiB. The unit's source
// check is kept for a file not modified recently, and an in-place write to
// the file is still rejected.
TEST_F(MappedAotTest, FunctionUnitLargerThanOneKiBLooksUpAndRuns) {
  std::vector<uint32_t> words(400, 0x91000400);  // add x0, x0, #1
  words.push_back(0xd65f03c0);                   // ret
  const uint32_t bytes = words.size() * 4;
  ASSERT_GT(bytes, 1024u);
  ASSERT_TRUE(aot::WriteAt(source_, words.data(), bytes, 4096));
  const uint32_t ret = 0xd65f03c0;  // The next function, which ends the first.
  ASSERT_TRUE(aot::WriteAt(source_, &ret, 4, 4096 + bytes));
  // PT_GNU_EH_FRAME at file offset 7680 (vaddr 0x11e00): version 1, pcrel
  // sdata4 eh_frame pointer, udata4 count 2, datarel sdata4 table.
  constexpr uint64_t kTable = 7680, kTableVaddr = 0x10000 + kTable;
  uint8_t table[28] = {1, 0x1b, 0x03, 0x3b};
  const int32_t fields[]{
      0, 2, int32_t(0x11000 - kTableVaddr), 0, int32_t(0x11000 + bytes - kTableVaddr), 0};
  memcpy(table + 4, fields, sizeof(fields));
  ASSERT_TRUE(aot::WriteAt(source_, table, sizeof(table), kTable));
  Elf64_Ehdr h{};
  ASSERT_TRUE(aot::ReadAt(source_, &h, sizeof(h), 0));
  h.e_phnum = 2;
  const Elf64_Phdr eh_frame{
      PT_GNU_EH_FRAME, PF_R, kTable, kTableVaddr, 0, sizeof(table), sizeof(table), 4};
  ASSERT_TRUE(aot::WriteAt(source_, &h, sizeof(h), 0));
  ASSERT_TRUE(aot::WriteAt(source_, &eh_frame, sizeof(eh_frame), sizeof(h) + sizeof(Elf64_Phdr)));
  params_.enable_unified_native = true;
  params_.enable_aot_function_units = true;
  AotBuildOptions options;
  options.params = params_;
  ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  ASSERT_EQ(stats_.units, 2u);
  // Not modified recently, so the first check is kept.
  const timespec old_times[2]{{1000000000, 0}, {1000000000, 0}};
  ASSERT_EQ(futimens(source_, old_times), 0);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  HostCodePiece code{};
  size_t coverage = 0;
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
  EXPECT_EQ(coverage, bytes);
  ThreadState state{};
  state.cpu.x[0] = 10;
  Run(code, Pc(1), state);
  EXPECT_EQ(state.cpu.x[0], 410u);
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 12);
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
  // An in-place write changes the file times, so the unit is checked again.
  const uint32_t changed = 0x91000800;  // add x0, x0, #2
  ASSERT_TRUE(aot::WriteAt(source_, &changed, 4, 4096 + 8));
  EXPECT_FALSE(image->Lookup(4096, Pc(1), &code, &coverage));
}

// A function window ends where its FDE's pc_range ends: code after it without
// unwind information, like a PLT stub entered for every library call, is its
// own unit. Merged into the function's unit it imported and wrote back all of
// the function's registers on each pass (2026-11-21, scimark FFT: 3.5x the
// JIT's time in the PLT).
TEST_F(MappedAotTest, FunctionUnitEndsAtItsFdeRange) {
  const uint32_t words[]{
      0x91000400,  // 0x11000 function: add x0, x0, #1
      0xd65f03c0,  //         ret
      0x91000821,  // 0x11008 stub without an FDE: add x1, x1, #2
      0xd65f03c0,  //         ret
  };
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  // .eh_frame at file offset 7168 (vaddr 0x11c00): a "zR" CIE with pcrel
  // sdata4 pointers, then the FDE of the function with pc_range 8.
  constexpr uint64_t kEhFrame = 0x11c00, kFde = kEhFrame + 20, kHeader = 0x11e00;
  std::vector<uint8_t> frame;
  auto u32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) frame.push_back(v >> (8 * i));
  };
  u32(16);  // CIE length
  u32(0);   // CIE id
  const uint8_t cie[]{1, 'z', 'R', 0, 4, 0x78, 30, 1, 0x1b, 0, 0, 0};
  frame.insert(frame.end(), std::begin(cie), std::end(cie));
  u32(16);                              // FDE length
  u32(kFde + 4 - kEhFrame);             // CIE pointer
  u32(uint32_t(0x11000 - (kFde + 8)));  // pc_begin, pcrel
  u32(8);                               // pc_range
  frame.insert(frame.end(), 4, 0);      // augmentation length, padding
  ASSERT_TRUE(aot::WriteAt(source_, frame.data(), frame.size(), kEhFrame - 0x10000));
  uint8_t header[20] = {1, 0x1b, 0x03, 0x3b};
  const int32_t fields[]{
      int32_t(kEhFrame - (kHeader + 4)), 1, int32_t(0x11000 - kHeader), int32_t(kFde - kHeader)};
  memcpy(header + 4, fields, sizeof(fields));
  ASSERT_TRUE(aot::WriteAt(source_, header, sizeof(header), kHeader - 0x10000));
  Elf64_Ehdr h{};
  ASSERT_TRUE(aot::ReadAt(source_, &h, sizeof(h), 0));
  h.e_phnum = 2;
  const Elf64_Phdr eh_frame_hdr{
      PT_GNU_EH_FRAME, PF_R, kHeader - 0x10000, kHeader, 0, sizeof(header), sizeof(header), 4};
  ASSERT_TRUE(aot::WriteAt(source_, &h, sizeof(h), 0));
  ASSERT_TRUE(
      aot::WriteAt(source_, &eh_frame_hdr, sizeof(eh_frame_hdr), sizeof(h) + sizeof(Elf64_Phdr)));
  params_.enable_unified_native = true;
  params_.enable_aot_function_units = true;
  AotBuildOptions options;
  options.params = params_;
  options.entry_vaddrs = {0x11008};  // A call into the stub, like a BL target.
  ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  EXPECT_EQ(stats_.units, 2u);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  HostCodePiece code{};
  size_t coverage = 0;
  std::pair<GuestAddr, GuestAddr> unit;
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage, &unit));
  EXPECT_EQ(unit, std::pair(Pc(1), Pc(1) + 8));
  ASSERT_TRUE(image->Lookup(4096 + 8, Pc(1) + 8, &code, &coverage, &unit));
  EXPECT_EQ(unit, std::pair(Pc(1) + 8, Pc(1) + 16));
  ThreadState state{};
  state.cpu.x[1] = 40;
  Run(code, Pc(1) + 8, state);
  EXPECT_EQ(state.cpu.x[1], 42u);
}

// berberis.aot_profile_units: a range larger than complete_function_bytes
// with a profile compiles only the functions that contain its offsets, not its
// entry points or their successors.
TEST_F(MappedAotTest, ProfileSelectsOnlyProfiledFunctions) {
  const uint32_t entry[]{0x91000400, 0xd65f03c0};     // ELF entry: add x0, x0, #1; ret
  const uint32_t profiled[]{0x91000821, 0xd65f03c0};  // +64: add x1, x1, #2; ret
  ASSERT_TRUE(aot::WriteAt(source_, entry, sizeof(entry), 4096));
  ASSERT_TRUE(aot::WriteAt(source_, profiled, sizeof(profiled), 4096 + 64));
  params_.enable_unified_native = true;
  params_.enable_aot_function_units = true;
  AotBuildOptions options;
  options.params = params_;
  options.region_bytes = sizeof(entry);  // No .eh_frame_hdr: a root's window.
  options.complete_function_bytes = 0;   // The 8 KiB segment counts as large.
  HostCodePiece code{};
  size_t coverage = 0;
  // Without a profile: the entry point's function.
  ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  EXPECT_EQ(stats_.units, 1u);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  EXPECT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
  EXPECT_FALSE(image->Lookup(4096 + 64, Pc(1) + 64, &code, &coverage));
  image.reset();
  // With one: only the profiled function, though the entry point remains.
  options.profile_offsets = {4096 + 64, 4096 + 66, 1u << 20};  // Misaligned, outside.
  ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  EXPECT_EQ(stats_.units, 1u);
  image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  EXPECT_FALSE(image->Lookup(4096, Pc(1), &code, &coverage));
  ASSERT_TRUE(image->Lookup(4096 + 64, Pc(1) + 64, &code, &coverage));
  EXPECT_EQ(coverage, sizeof(profiled));
  ThreadState state{};
  state.cpu.x[0] = 10;
  state.cpu.x[1] = 20;
  Run(code, Pc(1) + 64, state);
  EXPECT_EQ(state.cpu.x[0], 10u);
  EXPECT_EQ(state.cpu.x[1], 22u);
  image.reset();
  // A complete range ignores the profile.
  options.complete_function_bytes = kAotCompleteFunctionBytes;
  ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  EXPECT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
}

// berberis.aot_compile_threads only changes how fast a version 2 artifact is
// built: the units, their order and the shared FP helper plan are the same.
TEST_F(MappedAotTest, CompileThreadsDoNotChangeTheArtifact) {
  const int library = open("/system/lib64/arm64/libm.so", O_RDONLY | O_CLOEXEC);
  if (library < 0) GTEST_SKIP() << "no guest libm";
  auto params = aot::SystemCompileParams();
  params.enable_unified_native = true;
  params.enable_aot_function_units = true;
  std::vector<uint8_t> artifacts[2];
  AotBuildStats stats[2];
  const unsigned threads[2]{1, 4};
  for (int i = 0; i < 2; ++i) {
    AotBuildOptions options;
    options.params = params;
    options.entry_vaddrs = {0};
    options.compile_threads = threads[i];
    ASSERT_TRUE(BuildMappedAot(library, output_, options, &stats[i], &error_)) << error_;
    struct stat st{};
    ASSERT_EQ(fstat(output_, &st), 0);
    artifacts[i].resize(st.st_size);
    ASSERT_TRUE(aot::ReadAt(output_, artifacts[i].data(), st.st_size, 0));
  }
  close(library);
  // Several batches of windows, so later ones share helpers planned earlier.
  EXPECT_GT(stats[0].units, 128u);
  EXPECT_EQ(stats[0].units, stats[1].units);
  EXPECT_EQ(stats[0].rejected, stats[1].rejected);
  EXPECT_EQ(stats[0].code_bytes, stats[1].code_bytes);
  EXPECT_TRUE(artifacts[0] == artifacts[1]);
}

TEST_F(MappedAotTest, UnifiedNativeIntegerExtensionRelocatesAndRecovers) {
  const uint32_t words[]{0xca010000, 0x93c01c03, 0x38a9c942, 0x91000400};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  auto wrong = params_;
  wrong.enable_unified_native = false;
  EXPECT_EQ(MappedAotImage::Open(output_, source_, wrong, &error_), nullptr);
  HostCodePiece code{};
  size_t coverage = 0;
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
  aot::Header header;
  aot::Unit unit;
  aot::Recovery recovery;
  ASSERT_TRUE(aot::ReadAt(output_, &header, sizeof(header), 0));
  ASSERT_TRUE(aot::ReadAt(output_, &unit, sizeof(unit), header.index_offset));
  ASSERT_EQ(unit.guest_size, sizeof(words));
  ASSERT_EQ(unit.recovery, 1u);
  ASSERT_TRUE(aot::ReadAt(output_, &recovery, sizeof(recovery), unit.recovery_offset));
  aot_fault = code.code + recovery.fault;
  aot_recovery = GetDefaultCodePoolInstance()->FindRecoveryCode(aot_fault);
  ASSERT_EQ(aot_recovery, code.code + recovery.target);
  // Existing ownership retains the immutable mapping and recipe after wrapper destruction.
  image.reset();
  uint64_t memory = 0x80;
  ThreadState normal{};
  normal.cpu.x[0] = 0x100;
  normal.cpu.x[1] = 1;
  normal.cpu.x[10] = ToGuestAddr(&memory);
  Run(code, Pc(1), normal);
  EXPECT_EQ(normal.cpu.x[0], 258u);
  EXPECT_EQ(normal.cpu.x[1], 1u);
  EXPECT_EQ(normal.cpu.x[3], 0x0200000000000002ULL);
  EXPECT_EQ(normal.cpu.x[2], uint64_t(-128));
  EXPECT_EQ(normal.cpu.insn_addr, Pc(1) + sizeof(words));
  ASSERT_EQ(mprotect(maps_[0], 8192, PROT_NONE), 0);
  ThreadState fault{};
  fault.cpu.x[0] = 100;
  fault.cpu.x[1] = 200;
  fault.cpu.x[2] = 77;
  fault.cpu.x[10] = ToGuestAddr(maps_[0]);
  struct sigaction action{}, previous{};
  action.sa_sigaction = AotRecover;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  aot_fault_seen = 0;
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  Run(code, Pc(1), fault);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  EXPECT_EQ(aot_fault_seen, 1);
  EXPECT_EQ(fault.cpu.x[0], 172u);
  EXPECT_EQ(fault.cpu.x[3], (uint64_t{172} >> 7) | (uint64_t{172} << 57));
  EXPECT_EQ(fault.cpu.x[1], 200u);
  EXPECT_EQ(fault.cpu.x[2], 77u);
  EXPECT_EQ(fault.cpu.insn_addr, Pc(1) + 8);
  ASSERT_EQ(mprotect(maps_[0], 8192, PROT_READ | PROT_EXEC), 0);
}

TEST_F(MappedAotTest, UnifiedNativePcRelativeMemoryAndCallRelocate) {
  // ADR x5,.; ADRP x6,.; LDR x7, literal at pc+20; BL outside this unit.
  const uint32_t words[]{0x10000005, 0x90000006, 0x58000067, 0x94000008};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  const uint64_t literal = 0x80abcdef12345678ULL;
  ASSERT_TRUE(aot::WriteAt(source_, &literal, sizeof(literal), 4116));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.x[5], Pc(i));
    EXPECT_EQ(state.cpu.x[6], Pc(i) & ~GuestAddr{4095});
    EXPECT_EQ(state.cpu.x[7], literal);
    EXPECT_EQ(state.cpu.x[30], Pc(i) + 16);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + 44);
  }
}
TEST_F(MappedAotTest, UnifiedNativeFloatingPointLocalRoutineAndStatusRelocate) {
  // FMUL v0.4s,v1.4s,v2.4s; MRS x3,FPSR; STR Q0,[X10]; exit.
  const uint32_t words[]{0x6e22dc20, 0xd53b4423, 0x3d800140, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    uint64_t output[2]{};
    ThreadState state{};
    state.cpu.v[1] = (__uint128_t{0x7f8000007f800000ULL} << 64) | 0x7f8000007f800000ULL;
    state.cpu.cached_fpcr = 0x03000000;
    state.cpu.emulated_fpsr = 0x08000002;
    state.cpu.x[10] = ToGuestAddr(output);
    Run(code, Pc(i), state);
    EXPECT_EQ(output[0], 0x7fc000007fc00000ULL);
    EXPECT_EQ(output[1], 0x7fc000007fc00000ULL);
    EXPECT_EQ(state.cpu.x[3], 0x08000003u);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000003u);
    EXPECT_EQ(state.cpu.cached_fpcr, 0x03000000u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + 16);
  }
}

TEST_F(MappedAotTest, UnifiedNativeScalarFusedSignsAndDivideRelocate) {
  // Four distinct fused sign combinations share inputs but not semantic routines.
  // A subsequent divide by zero must update FPSR while preserving their results.
  const uint32_t words[]{
      0x1f420c20, 0x1f428c24, 0x1f620c27, 0x1f628c2b, 0x1e6618a8, 0xd53b4429, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[1] = 0x3ff0000000000000ULL;
    state.cpu.v[2] = 0x4000000000000000ULL;
    state.cpu.v[3] = 0x4008000000000000ULL;
    state.cpu.v[5] = 0x3ff0000000000000ULL;
    state.cpu.emulated_fpsr = 0x08000000;
    Run(code, Pc(i), state);
    const unsigned regs[]{0, 4, 7, 11, 8};
    const uint64_t values[]{0x4014000000000000ULL,
                            0x3ff0000000000000ULL,
                            0xc014000000000000ULL,
                            0xbff0000000000000ULL,
                            0x7ff0000000000000ULL};
    for (unsigned r = 0; r < 5; ++r) {
      EXPECT_EQ(uint64_t(state.cpu.v[regs[r]]), values[r]);
      EXPECT_EQ(uint64_t(state.cpu.v[regs[r]] >> 64), 0u);
    }
    EXPECT_EQ(state.cpu.x[9], 0x08000002u);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000002u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeGeneralIntegerFpWidthsAndScaleRelocate) {
  // UCVTF S0,X1,#64; SCVTF D2,W1; UCVTF D31,XZR; MRS X9,FPSR.
  const uint32_t words[]{0x9e030020, 0x1e620022, 0x9e6303ff, 0xd53b4429, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.x[1] = UINT64_MAX;
    state.cpu.emulated_fpsr = 0x08000002;
    Run(code, Pc(i), state);
    EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x3f800000u);
    EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0u);
    EXPECT_EQ(uint64_t(state.cpu.v[2]), 0xbff0000000000000ULL);
    EXPECT_EQ(uint64_t(state.cpu.v[2] >> 64), 0u);
    EXPECT_EQ(state.cpu.v[31], 0u);
    EXPECT_EQ(state.cpu.x[1], UINT64_MAX);
    EXPECT_EQ(state.cpu.x[9], 0x08000012u);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000012u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativePrecisionConversionsRelocateAndPreserveLowHalf) {
  // FCVTN2 V0.4S,V1.2D; FCVTL2 V2.2D,V0.4S; FCVT H3,D4; MRS X9,FPSR.
  const uint32_t words[]{0x4e616820, 0x4e617802, 0x1e63c083, 0xd53b4429, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[0] = 0xdeadbeef12345678ULL;
    state.cpu.v[1] = (__uint128_t{0x4000000000000000ULL} << 64) | 0x3ff0000000000000ULL;
    state.cpu.v[4] = 0x3ff005ffffffffffULL;
    state.cpu.emulated_fpsr = 0x08000002;
    Run(code, Pc(i), state);
    EXPECT_EQ(uint64_t(state.cpu.v[0]), 0xdeadbeef12345678ULL);
    EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0x400000003f800000ULL);
    EXPECT_EQ(state.cpu.v[2], state.cpu.v[1]);
    EXPECT_EQ(uint64_t(state.cpu.v[3]), 0x3c01u);
    EXPECT_EQ(uint64_t(state.cpu.v[3] >> 64), 0u);
    EXPECT_EQ(state.cpu.x[9], 0x08000012u);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000012u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeConditionalFpFlagsAndSelectionRelocate) {
  const uint32_t words[]{0x1e222020, 0x1e240478, 0x1e664ca0, 0xd53b4428, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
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
      Run(code, Pc(i), state);
      EXPECT_EQ(state.cpu.flags, equal ? 3u : 8u);
      EXPECT_EQ(state.cpu.emulated_fpsr, equal ? 0x08000083u : 0x08000002u);
      EXPECT_EQ(state.cpu.x[8], state.cpu.emulated_fpsr);
      EXPECT_EQ(state.cpu.v[0], state.cpu.v[equal ? 6 : 5]);
      EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
    }
  }
}

TEST_F(MappedAotTest, UnifiedNativeFloatToFixedDestinationsAndStatusRelocate) {
  const uint32_t words[]{0x1e58fc20, 0x9e590062, 0x4f20fca4, 0xd53b4428, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[1] = 0xc1d0000000100000ULL;
    state.cpu.v[3] = 0x3ff0000000000000ULL;
    state.cpu.v[5] =
        __uint128_t{0x3e800000be800000ULL} | (__uint128_t{0x000000017f800000ULL} << 64);
    state.cpu.emulated_fpsr = 0x08000002;
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.x[0], 0x80000000u);
    EXPECT_EQ(state.cpu.x[2], UINT64_MAX);
    EXPECT_EQ(uint64_t(state.cpu.v[4]), 0x40000000c0000000ULL);
    EXPECT_EQ(uint64_t(state.cpu.v[4] >> 64), 0x7fffffffu);
    EXPECT_EQ(state.cpu.x[8], 0x08000013u);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000013u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeReductionAndHighLaneTransfersRelocate) {
  const uint32_t words[]{0x6e30c820, 0x9eaf0040, 0x9eae0003, 0xd53b4428, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[1] =
        __uint128_t{0x3f8000007f800001ULL} | (__uint128_t{0x4040000040000000ULL} << 64);
    state.cpu.x[2] = 0x123456789abcdef0ULL;
    state.cpu.emulated_fpsr = 0x08000002;
    Run(code, Pc(i), state);
    EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x40400000u);
    EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), state.cpu.x[2]);
    EXPECT_EQ(state.cpu.x[3], state.cpu.x[2]);
    EXPECT_EQ(state.cpu.x[8], 0x08000003u);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000003u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeStructureWraparoundAndPostindexRelocate) {
  const uint32_t words[]{0x4cdf085e, 0x4c9f087e, 0xd503201f, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    std::array<uint32_t, 16> input{}, output{};
    for (unsigned j = 0; j < 16; ++j) input[j] = 0x12345600 + j;
    ThreadState state{};
    state.cpu.x[2] = ToGuestAddr(input.data());
    state.cpu.x[3] = ToGuestAddr(output.data());
    Run(code, Pc(i), state);
    EXPECT_EQ(input, output);
    EXPECT_EQ(state.cpu.x[2], ToGuestAddr(input.data()) + 64);
    EXPECT_EQ(state.cpu.x[3], ToGuestAddr(output.data()) + 64);
    for (unsigned r = 0; r < 4; ++r)
      for (unsigned lane = 0; lane < 4; ++lane)
        EXPECT_EQ(uint32_t(state.cpu.v[(30 + r) & 31] >> (lane * 32)), input[lane * 4 + r]);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsRelocateWithoutGuestRegisterHomes) {
  // ADD V0.16B,V1.16B,V2.16B; NOT V3.16B,V0.16B; EXT V4.16B,V0.16B,V3.16B,#8.
  const uint32_t words[]{0x4e228420, 0x6e205803, 0x6e034004, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[1] =
        __uint128_t{0x0101010101010101ULL} | (__uint128_t{0x0202020202020202ULL} << 64);
    state.cpu.v[2] =
        __uint128_t{0x0303030303030303ULL} | (__uint128_t{0x0404040404040404ULL} << 64);
    Run(code, Pc(i), state);
    EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x0404040404040404ULL);
    EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0x0606060606060606ULL);
    EXPECT_EQ(state.cpu.v[3], ~state.cpu.v[0]);
    EXPECT_EQ(uint64_t(state.cpu.v[4]), 0x0606060606060606ULL);
    EXPECT_EQ(uint64_t(state.cpu.v[4] >> 64), 0xfbfbfbfbfbfbfbfbULL);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsSaturationKeepsStickyStatusAfterRelocation) {
  const uint32_t words[]{0x5e220c20, 0x6e201c00, 0xd53b4427, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[1] = 127;
    state.cpu.v[2] = 1;
    state.cpu.emulated_fpsr = 0x12;
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.v[0], 0u);
    EXPECT_EQ(state.cpu.x[7], 0x08000012u);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000012u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsPairReductionRelocates) {
  // ADDP V0.16B,V1.16B,V2.16B; ADDV B3,V0.16B; ADDP D4,V1.2D.
  const uint32_t words[]{0x4e22bc20, 0x4e31b803, 0x5ef1b824, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[1] =
        __uint128_t{0x0101010101010101ULL} | (__uint128_t{0x0202020202020202ULL} << 64);
    state.cpu.v[2] =
        __uint128_t{0x0303030303030303ULL} | (__uint128_t{0x0404040404040404ULL} << 64);
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.v[3], 80u);
    EXPECT_EQ(state.cpu.v[4], 0x0303030303030303ULL);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsSaturatingNarrowRelocates) {
  const uint32_t words[]{0x4e214820, 0xd53b4427, 0xd503201f, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[0] = 0x123456789abcdef0ULL;
    state.cpu.v[1] =
        __uint128_t{0x0080008000800080ULL} | (__uint128_t{0x0080008000800080ULL} << 64);
    state.cpu.emulated_fpsr = 0x12;
    Run(code, Pc(i), state);
    EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x123456789abcdef0ULL);
    EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0x7f7f7f7f7f7f7f7fULL);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000012u);
    EXPECT_EQ(state.cpu.x[7], 0x08000012u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsIndexedBroadcastRelocates) {
  // MUL .8H with the highest indexed halfword; MOVI; ORR immediate.
  const uint32_t words[]{0x4f7f8820, 0x4f000403, 0x4f001423, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[1] =
        __uint128_t{0x0002000200020002ULL} | (__uint128_t{0x0003000300030003ULL} << 64);
    state.cpu.v[15] = __uint128_t{5} << 112;
    Run(code, Pc(i), state);
    EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x000a000a000a000aULL);
    EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0x000f000f000f000fULL);
    EXPECT_EQ(uint64_t(state.cpu.v[3]), 0x0000000100000001ULL);
    EXPECT_EQ(uint64_t(state.cpu.v[3] >> 64), 0x0000000100000001ULL);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsTableWrapAndExtensionRelocate) {
  const uint32_t words[]{0x4e0863c2, 0x0e0873c3, 0xd503201f, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    for (unsigned r = 0; r < 32; ++r)
      state.cpu.v[r] =
          __uint128_t{r * 0x0101010101010101ULL} | (__uint128_t{r * 0x0101010101010101ULL} << 64);
    state.cpu.v[3] = ~__uint128_t{0} / 255 * 170;
    state.cpu.v[8] =
        __uint128_t{0x3f0fff4030201000ULL} | (__uint128_t{0x3f0fff4030201000ULL} << 64);
    Run(code, Pc(i), state);
    EXPECT_EQ(uint64_t(state.cpu.v[2]), 0x011e000001001f1eULL);
    EXPECT_EQ(uint64_t(state.cpu.v[2] >> 64), 0x011e000001001f1eULL);
    EXPECT_EQ(uint64_t(state.cpu.v[3]), 0x011eaaaa01001f1eULL);
    EXPECT_EQ(uint64_t(state.cpu.v[3] >> 64), 0u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsPolynomialFullProductRelocates) {
  const uint32_t words[]{0x0ee2e020, 0xd503201f, 0xd503201f, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[1] = state.cpu.v[2] = 0x8000000000000001ULL;
    Run(code, Pc(i), state);
    EXPECT_EQ(uint64_t(state.cpu.v[0]), 1u);
    EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0x4000000000000000ULL);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsAesFixedTablesRelocate) {
  const uint32_t words[]{0x4e284820, 0x4e286802, 0x4e285823, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.v[0], ~__uint128_t{0} / 255 * 0x63);
    EXPECT_EQ(state.cpu.v[2], state.cpu.v[0]);
    EXPECT_EQ(state.cpu.v[3], ~__uint128_t{0} / 255 * 0x52);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsShaWordLoweringRelocates) {
  const uint32_t words[]{0x5e280820, 0x5e282862, 0xd503201f, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.v[1] = (~__uint128_t{0} << 32) | 0x12345678u;
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.v[0], 0x048d159eu);
    EXPECT_EQ(state.cpu.v[2], 0u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeIntegerCrcAndFixedWidenRelocate) {
  const uint32_t words[]{0x1ac14000, 0x2e213862, 0xd53be004, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.x[1] = 1;
    state.cpu.v[3] = 0x0101010101010101ULL;
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.x[0], 0x77073096u);
    EXPECT_EQ(state.cpu.x[4], 19200000u);
    EXPECT_EQ(state.cpu.v[2], (__uint128_t{0x0100010001000100ULL} << 64) | 0x0100010001000100ULL);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeThreadPointerUsesCurrentActivationAfterRelocation) {
  const uint32_t words[]{0xd53bd040, 0xd51bd041, 0xd53bd042, 0xd503201f};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.tls = 0x1234567800ULL + i;
    state.cpu.x[1] = 0x9876543200ULL + i;
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.x[0], 0x1234567800ULL + i);
    EXPECT_EQ(state.tls, state.cpu.x[1]);
    EXPECT_EQ(state.cpu.x[2], state.tls);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}
TEST_F(MappedAotTest, UnifiedNativeExclusiveMonitorRelocatesAndClears) {
  const uint32_t words[]{0xc85ffc01, 0x91000421, 0xc802fc01, 0xd503201f};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    alignas(8) uint64_t data = 7;
    ThreadState state{};
    state.cpu.x[0] = ToGuestAddr(&data);
    Run(code, Pc(i), state);
    EXPECT_EQ(data, 8u);
    EXPECT_EQ(state.cpu.x[2], 0u);
    EXPECT_EQ(state.cpu.reservation_address, 0u);
    EXPECT_EQ(state.cpu.reservation_value, 7u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}
TEST_F(MappedAotTest, UnifiedNativeAtomicRelocatesAndKeepsInputs) {
  const uint32_t words[]{0xf8210002, 0x91000463, 0xd503201f, 0xd503201f};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    alignas(8) uint64_t data = 7;
    ThreadState state{};
    state.cpu.x[0] = ToGuestAddr(&data);
    state.cpu.x[1] = 5;
    Run(code, Pc(i), state);
    EXPECT_EQ(data, 12u);
    EXPECT_EQ(state.cpu.x[2], 7u);
    EXPECT_EQ(state.cpu.x[1], 5u);
    EXPECT_EQ(state.cpu.x[3], 1u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}
TEST_F(MappedAotTest, UnifiedNativeRuntimeBoundarySymbolRelocates) {
  const uint32_t words[]{0x91000400, 0x91000421, 0xd503201f, 0xd53be05f};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    ThreadState state{};
    state.cpu.x[0] = 10;
    state.cpu.x[1] = 20;
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.x[0], 11u);
    EXPECT_EQ(state.cpu.x[1], 21u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + sizeof(words));
  }
}

TEST_F(MappedAotTest, UnifiedNativeEstimateTableAddressRelocates) {
  // FRSQRTE v0.4s,v1.4s; real table lookup, not the zero/NaN special path.
  const uint32_t words[]{0x6ea1d820, 0xd53b4423, 0x3d800140, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    uint64_t output[2]{};
    ThreadState state{};
    state.cpu.v[1] = (__uint128_t{0x3f8000003f800000ULL} << 64) | 0x3f8000003f800000ULL;
    state.cpu.cached_fpcr = 0x03000000;
    state.cpu.emulated_fpsr = 0x08000002;
    state.cpu.x[10] = ToGuestAddr(output);
    Run(code, Pc(i), state);
    EXPECT_EQ(output[0], 0x3f7f80003f7f8000ULL);
    EXPECT_EQ(output[1], 0x3f7f80003f7f8000ULL);
    EXPECT_EQ(state.cpu.x[3], 0x08000002u);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000002u);
    EXPECT_EQ(state.cpu.cached_fpcr, 0x03000000u);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + 16);
  }
}

TEST_F(MappedAotTest, UnifiedNativeVectorLiteralAndPartialWriteRelocate) {
  // LDR Q31,literal; INS V31.D[1],X0; STR Q31,[X10]; B outside unit.
  const uint32_t words[]{0x9c0000bf, 0x4e181c1f, 0x3d80015f, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  const uint64_t literal[]{0x80abcdef12345678ULL, 0x123456789abcdef0ULL};
  ASSERT_TRUE(aot::WriteAt(source_, literal, sizeof(literal), 4116));
  params_.enable_unified_native = true;
  BuildUnified(words);
  for (unsigned i = 0; i < 2; ++i) {
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    uint64_t output[2]{};
    ThreadState state{};
    state.cpu.x[0] = 0x87654321 + i;
    state.cpu.x[10] = ToGuestAddr(output);
    Run(code, Pc(i), state);
    EXPECT_EQ(output[0], literal[0]);
    EXPECT_EQ(output[1], state.cpu.x[0]);
    EXPECT_EQ(uint64_t(state.cpu.v[31]), literal[0]);
    EXPECT_EQ(uint64_t(state.cpu.v[31] >> 64), state.cpu.x[0]);
    EXPECT_EQ(state.cpu.insn_addr, Pc(i) + 16);
  }
}
TEST_F(MappedAotTest, UnifiedNativeVectorPageBoundaryFaultAfterRelocation) {
  const uint32_t words[]{0x4e181c00, 0x3cc10540, 0x91000400, 0xd503201f};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  HostCodePiece code{};
  size_t coverage = 0;
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
  aot::Header header;
  aot::Unit unit;
  aot::Recovery recovery;
  ASSERT_TRUE(aot::ReadAt(output_, &header, sizeof(header), 0));
  ASSERT_TRUE(aot::ReadAt(output_, &unit, sizeof(unit), header.index_offset));
  // UAL hosts use one whole-vector load. The scalar fallback still faults
  // at its second 64-bit access. Both must recover the uncommitted Q/base.
  const unsigned accesses = (getauxval(AT_HWCAP) & HWCAP_LOONGARCH_UAL) ? 1 : 2;
  ASSERT_EQ(unit.recovery, accesses);
  ASSERT_TRUE(aot::ReadAt(output_,
                          &recovery,
                          sizeof(recovery),
                          unit.recovery_offset + (accesses - 1) * sizeof(recovery)));
  aot_fault = code.code + recovery.fault;
  aot_recovery = GetDefaultCodePoolInstance()->FindRecoveryCode(aot_fault);
  ASSERT_EQ(aot_recovery, code.code + recovery.target);
  auto* memory = static_cast<uint8_t*>(
      mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(memory, MAP_FAILED);
  ASSERT_EQ(mprotect(memory + 4096, 4096, PROT_NONE), 0);
  ThreadState state{};
  state.cpu.x[0] = 0x87654321;
  state.cpu.v[0] = (__uint128_t{0x11111111} << 64) | 0xfedcba98;
  state.cpu.x[10] = ToGuestAddr(memory + 4088);
  struct sigaction action{}, previous{};
  action.sa_sigaction = AotRecover;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  aot_fault_seen = 0;
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  Run(code, Pc(1), state);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  EXPECT_EQ(aot_fault_seen, 1);
  EXPECT_EQ(uint64_t(state.cpu.v[0]), 0xfedcba98u);
  EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0x87654321u);
  EXPECT_EQ(state.cpu.x[10], ToGuestAddr(memory + 4088));
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 4);
  ASSERT_EQ(munmap(memory, 8192), 0);
}
TEST_F(MappedAotTest, UnifiedNativeIndirectDispatchTableRelocates) {
  const uint32_t words[]{0x91000400, 0x91000400, 0x91000400, 0xd63f00a0};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  params_.allow_dispatch = true;
  BuildUnified(words);
  auto* cache = TranslationCache::GetInstance();
  for (unsigned i = 0; i < 2; ++i) {
    SCOPED_TRACE(i);
    auto image = MappedAotImage::Open(output_, source_, params_, &error_);
    ASSERT_NE(image, nullptr) << error_;
    HostCodePiece code{};
    size_t coverage = 0;
    ASSERT_TRUE(image->Lookup(4096, Pc(i), &code, &coverage));
    auto target = Pc(i) + 128;
    ASSERT_TRUE(cache->SetStop(target));
    ThreadState state{};
    state.cpu.x[0] = 100;
    state.cpu.x[5] = target;
    Run(code, Pc(i), state);
    EXPECT_EQ(state.cpu.x[0], 103u);
    EXPECT_EQ(state.cpu.x[30], Pc(i) + 16);
    EXPECT_EQ(state.cpu.insn_addr, target);
    cache->TestingClearStop(target);
  }
}
TEST_F(MappedAotTest, UnifiedNativePairSecondFaultAfterRelocation) {
  const uint32_t words[]{0x91000400, 0xa8c10540, 0x91000400, 0xd503201f};  // ldp x0,x1,[x10],#16
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  HostCodePiece code{};
  size_t coverage = 0;
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
  aot::Header header;
  aot::Unit unit;
  aot::Recovery recovery;
  ASSERT_TRUE(aot::ReadAt(output_, &header, sizeof(header), 0));
  ASSERT_TRUE(aot::ReadAt(output_, &unit, sizeof(unit), header.index_offset));
  ASSERT_EQ(unit.recovery, 2u);
  ASSERT_TRUE(
      aot::ReadAt(output_, &recovery, sizeof(recovery), unit.recovery_offset + sizeof(recovery)));
  aot_fault = code.code + recovery.fault;
  aot_recovery = GetDefaultCodePoolInstance()->FindRecoveryCode(aot_fault);
  ASSERT_EQ(aot_recovery, code.code + recovery.target);
  auto* memory = static_cast<uint8_t*>(
      mmap(nullptr, 8192, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  ASSERT_NE(memory, MAP_FAILED);
  ASSERT_EQ(mprotect(memory + 4096, 4096, PROT_NONE), 0);
  ThreadState state{};
  state.cpu.x[0] = 100;
  state.cpu.x[1] = 200;
  state.cpu.x[10] = ToGuestAddr(memory + 4088);
  struct sigaction action{}, previous{};
  action.sa_sigaction = AotRecover;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  aot_fault_seen = 0;
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  Run(code, Pc(1), state);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  EXPECT_EQ(aot_fault_seen, 1);
  EXPECT_EQ(state.cpu.x[0], 101u);
  EXPECT_EQ(state.cpu.x[1], 200u);
  EXPECT_EQ(state.cpu.x[10], ToGuestAddr(memory + 4088));
  EXPECT_EQ(state.cpu.insn_addr, Pc(1) + 4);
  ASSERT_EQ(munmap(memory, 8192), 0);
}
TEST_F(MappedAotTest, UnifiedNativeFlagsRelocateAndRecover) {
  const uint32_t words[]{0xab010002, 0x9a812003, 0xf940015f, 0xeb00001f};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  auto wrong = params_;
  wrong.enable_unified_native = false;
  EXPECT_EQ(MappedAotImage::Open(output_, source_, wrong, &error_), nullptr);
  HostCodePiece code{};
  size_t coverage = 0;
  ASSERT_TRUE(image->Lookup(4096, Pc(1), &code, &coverage));
  aot::Header header;
  aot::Unit unit;
  aot::Recovery recovery;
  ASSERT_TRUE(aot::ReadAt(output_, &header, sizeof(header), 0));
  ASSERT_TRUE(aot::ReadAt(output_, &unit, sizeof(unit), header.index_offset));
  ASSERT_EQ(unit.guest_size, sizeof(words));
  ASSERT_EQ(unit.recovery, 1u);
  ASSERT_TRUE(aot::ReadAt(output_, &recovery, sizeof(recovery), unit.recovery_offset));
  aot_fault = code.code + recovery.fault;
  aot_recovery = GetDefaultCodePoolInstance()->FindRecoveryCode(aot_fault);
  ASSERT_EQ(aot_recovery, code.code + recovery.target);
  // Existing ownership retains the immutable mapping and recipe after wrapper destruction.
  image.reset();
  uint64_t memory = 0x80;
  ThreadState normal{};
  normal.cpu.x[0] = UINT64_MAX;
  normal.cpu.x[1] = 1;
  normal.cpu.x[10] = ToGuestAddr(&memory);
  normal.cpu.cached_fpcr = 0x1000000;
  normal.cpu.emulated_fpsr = 0x8000002;
  Run(code, Pc(1), normal);
  EXPECT_EQ(normal.cpu.x[0], UINT64_MAX);
  EXPECT_EQ(normal.cpu.flags, 6u);
  EXPECT_EQ(normal.cpu.cached_fpcr, 0x1000000u);
  EXPECT_EQ(normal.cpu.emulated_fpsr, 0x8000002u);
  EXPECT_EQ(normal.cpu.x[1], 1u);
  EXPECT_EQ(normal.cpu.x[3], UINT64_MAX);
  EXPECT_EQ(normal.cpu.x[2], 0u);
  EXPECT_EQ(normal.cpu.insn_addr, Pc(1) + sizeof(words));
  ASSERT_EQ(mprotect(maps_[0], 8192, PROT_NONE), 0);
  ThreadState fault{};
  fault.cpu.x[0] = 0x7fffffffffffffffULL;
  fault.cpu.x[1] = 1;
  fault.cpu.x[2] = 77;
  fault.cpu.x[10] = ToGuestAddr(maps_[0]);
  fault.cpu.cached_fpcr = 0x1000000;
  fault.cpu.emulated_fpsr = 0x8000002;
  struct sigaction action{}, previous{};
  action.sa_sigaction = AotRecover;
  action.sa_flags = SA_SIGINFO;
  sigemptyset(&action.sa_mask);
  aot_fault_seen = 0;
  ASSERT_EQ(sigaction(SIGSEGV, &action, &previous), 0);
  Run(code, Pc(1), fault);
  ASSERT_EQ(sigaction(SIGSEGV, &previous, nullptr), 0);
  EXPECT_EQ(aot_fault_seen, 1);
  EXPECT_EQ(fault.cpu.x[0], 0x7fffffffffffffffULL);
  EXPECT_EQ(fault.cpu.x[1], 1u);
  EXPECT_EQ(fault.cpu.x[2], 0x8000000000000000ULL);
  EXPECT_EQ(fault.cpu.x[3], 1u);
  EXPECT_EQ(fault.cpu.flags, 9u);
  EXPECT_EQ(fault.cpu.cached_fpcr, 0x1000000u);
  EXPECT_EQ(fault.cpu.emulated_fpsr, 0x8000002u);
  EXPECT_EQ(fault.cpu.insn_addr, Pc(1) + 8);
  ASSERT_EQ(mprotect(maps_[0], 8192, PROT_READ | PROT_EXEC), 0);
}

TEST_F(MappedAotTest, ArtifactSurvivesFreshExecAndAslr) {
  Build();
  std::string descriptors = std::to_string(source_) + "," + std::to_string(output_);
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (!child) {
    setenv("BERBERIS_AOT_TEST_FDS", descriptors.c_str(), 1);
    execl("/proc/self/exe", "aot-cross-exec", "--gtest_filter=AotCrossExecTest.Child", nullptr);
    _exit(127);
  }
  int status;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}
TEST_F(MappedAotTest, UnifiedNativeEstimateTableSurvivesFreshExec) {
  const uint32_t words[]{0x6ea1d820, 0xd53b4423, 0xd503201f, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  std::string descriptors = std::to_string(source_) + "," + std::to_string(output_);
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (!child) {
    setenv("BERBERIS_AOT_TEST_FDS", descriptors.c_str(), 1);
    setenv("BERBERIS_AOT_NATIVE_FP_TEST", "1", 1);
    execl("/proc/self/exe", "aot-native-fp", "--gtest_filter=AotCrossExecTest.Child", nullptr);
    _exit(127);
  }
  int status;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST_F(MappedAotTest, UnifiedNativeVectorOperationsAesTablesSurviveFreshExec) {
  const uint32_t words[]{0x4e284820, 0x4e286802, 0x4e285823, 0x14000001};
  ASSERT_TRUE(aot::WriteAt(source_, words, sizeof(words), 4096));
  params_.enable_unified_native = true;
  BuildUnified(words);
  std::string descriptors = std::to_string(source_) + "," + std::to_string(output_);
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (!child) {
    setenv("BERBERIS_AOT_TEST_FDS", descriptors.c_str(), 1);
    setenv("BERBERIS_AOT_NATIVE_AES_TEST", "1", 1);
    execl("/proc/self/exe", "aot-native-aes", "--gtest_filter=AotCrossExecTest.Child", nullptr);
    _exit(127);
  }
  int status;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

TEST_F(MappedAotTest, ZygoteForkBeforeFirstCacheUseCanConsumeAot) {
  // Start a fresh runtime image: earlier tests may have registered the legacy
  // cache's lazy atfork handlers and would hide the zygote preload regression.
  if (!getenv("BERBERIS_AOT_COLD_FORK_TEST")) {
    pid_t child = fork();
    ASSERT_GE(child, 0);
    if (!child) {
      setenv("BERBERIS_AOT_COLD_FORK_TEST", "1", 1);
      execl("/proc/self/exe",
            "aot-cold-fork",
            "--gtest_filter=MappedAotTest.ZygoteForkBeforeFirstCacheUseCanConsumeAot",
            nullptr);
      _exit(127);
    }
    int status;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_TRUE(WIFEXITED(status));
    EXPECT_EQ(WEXITSTATUS(status), 0);
    return;
  }
  Build();
  char directory[] = "/data/local/tmp/aot-cold-fork-XXXXXX";
  ASSERT_NE(mkdtemp(directory), nullptr);
  std::string artifact = std::string(directory) + "/" + aot::FileKey(source_, params_) + ".aot";
  ASSERT_EQ(link(output_path_.c_str(), artifact.c_str()), 0);
  ASSERT_EQ(fchmod(output_, 0400), 0);
  ASSERT_EQ(setenv("BERBERIS_AOT_DIR", directory, 1), 0);
  // No GetPersistentCodeCache() or TryMappedAot() has run before this fork.
  pid_t child = fork();
  ASSERT_GE(child, 0);
  if (!child) {
    HostCodePiece code{};
    size_t coverage = 0;
    if (!TryMappedAot(Pc(), params_, &code, &coverage)) _exit(2);
    ThreadState state{};
    state.cpu.x[0] = 100;
    Run(code, Pc(), state);
    _exit(state.cpu.x[0] == 107 && state.cpu.x[1] == Pc() + 4 ? 0 : 3);
  }
  int status;
  ASSERT_EQ(waitpid(child, &status, 0), child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  EXPECT_EQ(unlink(artifact.c_str()), 0);
  EXPECT_EQ(rmdir(directory), 0);
  unsetenv("BERBERIS_AOT_DIR");
}
TEST(AotCrossExecTest, Child) {
  const char* descriptors = getenv("BERBERIS_AOT_TEST_FDS");
  if (!descriptors) GTEST_SKIP() << "Run via MappedAotTest.ArtifactSurvivesFreshExecAndAslr";
  int source, artifact;
  ASSERT_EQ(sscanf(descriptors, "%d,%d", &source, &artifact), 2);
  InitHostEntries();
  void* mapping = mmap(nullptr, 8192, PROT_READ | PROT_EXEC, MAP_PRIVATE, source, 0);
  ASSERT_NE(mapping, MAP_FAILED);
  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(mapping), 8192);
  const bool native_fp = getenv("BERBERIS_AOT_NATIVE_FP_TEST") != nullptr;
  const bool native_aes = getenv("BERBERIS_AOT_NATIVE_AES_TEST") != nullptr;
  LiteTranslateParams params;
  params.enable_unified_native = native_fp || native_aes;
  params.allow_dispatch = false;
  params.enable_integer_ir = true;
  params.enable_region_optimization = getenv("BERBERIS_TEST_REGION_OPTIMIZATION") != nullptr;
  params.enable_machine_ir = getenv("BERBERIS_TEST_MACHINE_IR") != nullptr;
  params.enable_machine_scheduling = getenv("BERBERIS_TEST_MACHINE_SCHEDULING") != nullptr;
  if (const char* fp_classes = getenv("BERBERIS_TEST_FP_CLASS_ANALYSIS"))
    params.enable_fp_class_analysis = strcmp(fp_classes, "0") != 0;
  params.enable_live_range_splitting = getenv("BERBERIS_TEST_LIVE_RANGE_SPLITTING") != nullptr;
  params.enable_data_recovery = getenv("BERBERIS_TEST_DATA_RECOVERY") != nullptr;
  params.enable_home_values = getenv("BERBERIS_TEST_HOME_VALUES") != nullptr;
  params.enable_home_residency = getenv("BERBERIS_TEST_HOME_RESIDENCY") != nullptr;
  params.enable_call_return_frequency = getenv("BERBERIS_TEST_CALL_RETURN_FREQUENCY") != nullptr;
  params.enable_forward_exit_no_poll = getenv("BERBERIS_TEST_FORWARD_EXIT_NO_POLL") != nullptr;
  params.enable_trivial_parameters = getenv("BERBERIS_TEST_TRIVIAL_PARAMETERS") != nullptr;
  params.enable_compact_branches = getenv("BERBERIS_TEST_COMPACT_BRANCHES") != nullptr;
  params.enable_narrow_results = getenv("BERBERIS_TEST_NARROW_RESULTS") != nullptr;
  params.enable_fp_memory_direct = getenv("BERBERIS_TEST_FP_MEMORY_DIRECT") != nullptr;
  params.enable_lazy_flags = getenv("BERBERIS_TEST_LAZY_FLAGS") != nullptr;
  params.enable_loop_alignment = getenv("BERBERIS_TEST_LOOP_ALIGNMENT") != nullptr;
  params.enable_dead_parameters = getenv("BERBERIS_TEST_DEAD_PARAMETERS") != nullptr;
  params.enable_lazy_fp_upper = getenv("BERBERIS_TEST_LAZY_FP_UPPER") != nullptr;
  params.enable_known_zero_upper = getenv("BERBERIS_TEST_KNOWN_ZERO_UPPER") != nullptr;
  params.enable_unread_destination = getenv("BERBERIS_TEST_UNREAD_DESTINATION") != nullptr;
  params.enable_pc_relative_addresses = getenv("BERBERIS_TEST_PC_RELATIVE_ADDRESSES") != nullptr;
  if (const char* shared = getenv("BERBERIS_TEST_SHARED_FP_HELPERS")) {
    params.enable_shared_fp_helpers = strcmp(shared, "0") != 0;
    params.enable_fp_helper_cost_model = false;
  }
  std::string error;
  auto image = MappedAotImage::Open(artifact, source, params, &error);
  ASSERT_NE(image, nullptr) << error;
  GuestAddr pc = ToGuestAddr(mapping) + 4096;
  HostCodePiece code{};
  size_t coverage;
  ASSERT_TRUE(image->Lookup(4096, pc, &code, &coverage));
  ThreadState state{};
  state.cpu.x[0] = 10;
  if (native_fp) {
    state.cpu.v[1] = (__uint128_t{0x3f8000003f800000ULL} << 64) | 0x3f8000003f800000ULL;
    state.cpu.emulated_fpsr = 0x08000002;
  }
  state.cpu.x[30] = pc + 12;
  state.cpu.insn_addr = pc;
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, AsHostCode(code.code));
  if (native_aes) {
    EXPECT_EQ(state.cpu.v[0], ~__uint128_t{0} / 255 * 0x63);
    EXPECT_EQ(state.cpu.v[2], state.cpu.v[0]);
    EXPECT_EQ(state.cpu.v[3], ~__uint128_t{0} / 255 * 0x52);
    EXPECT_EQ(state.cpu.insn_addr, pc + 16);
  } else if (native_fp) {
    EXPECT_EQ(uint64_t(state.cpu.v[0]), 0x3f7f80003f7f8000ULL);
    EXPECT_EQ(uint64_t(state.cpu.v[0] >> 64), 0x3f7f80003f7f8000ULL);
    EXPECT_EQ(state.cpu.x[3], 0x08000002u);
    EXPECT_EQ(state.cpu.emulated_fpsr, 0x08000002u);
    EXPECT_EQ(state.cpu.insn_addr, pc + 16);
  } else {
    EXPECT_EQ(state.cpu.x[0], 17u);
    EXPECT_EQ(state.cpu.x[1], pc + 4);
  }
  GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(mapping), 8192);
  munmap(mapping, 8192);
}
TEST_F(MappedAotTest, MoreThan64MiBOfCodeLoadsTheLastWindowOnDemand) {
  if (!getenv("BERBERIS_AOT_STRESS")) GTEST_SKIP() << "Opt-in artifact size stress";
  params_.enable_integer_ir = false;
  params_.enable_reg_mapping = false;
  std::array<uint32_t, 64> words;
  words.fill(0xf9400001);  // ldr x1,[x0], with distinct fault recovery PCs.
  words.back() = 0xd65f03c0;
  LiteTranslateParams probe_params = params_;
  probe_params.source = GuestCodeView{
      0x11000, std::span(reinterpret_cast<const uint8_t*>(words.data()), sizeof(words))};
  probe_params.end_pc = 0x11100;
  probe_params.target_hwcap = getauxval(AT_HWCAP);
  probe_params.symbolic_references = true;
  MachineCode probe;
  probe.RecordCodeReferences(true);
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(0x11000, &probe, probe_params)));
  const uint64_t count = 65 * 1024 * 1024 / probe.install_size() + 1;
  const uint64_t total = aot::Align(4096 + count * sizeof(words));
  std::vector<uint8_t> elf(total);
  ASSERT_TRUE(aot::ReadAt(source_, elf.data(), 4096, 0));
  Elf64_Phdr segment;
  memcpy(&segment, elf.data() + sizeof(Elf64_Ehdr), sizeof(segment));
  segment.p_filesz = segment.p_memsz = total;
  memcpy(elf.data() + sizeof(Elf64_Ehdr), &segment, sizeof(segment));
  AotBuildOptions options;
  options.params = params_;
  for (uint64_t i = 0; i < count; ++i) {
    memcpy(elf.data() + 4096 + i * sizeof(words), words.data(), sizeof(words));
    options.entry_vaddrs.push_back(0x11000 + i * sizeof(words));
  }
  ASSERT_EQ(ftruncate(source_, total), 0);
  ASSERT_TRUE(aot::WriteAt(source_, elf.data(), elf.size(), 0));
  ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  EXPECT_EQ(stats_.units, count);
  EXPECT_GT(stats_.code_bytes, 64u * 1024 * 1024);
  EXPECT_GT(stats_.chunks, 8u);
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_NE(image, nullptr) << error_;
  EXPECT_EQ(image->mapped_code_bytes(), 0u);
  const uint64_t offset = 4096 + (count - 1) * sizeof(words);
  void* last =
      mmap(nullptr, 4096, PROT_READ | PROT_EXEC, MAP_PRIVATE, source_, offset & ~uint64_t{4095});
  ASSERT_NE(last, MAP_FAILED);
  GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(last), 4096);
  GuestAddr pc = ToGuestAddr(last) + (offset & 4095);
  HostCodePiece code{};
  size_t coverage;
  ASSERT_TRUE(image->Lookup(offset, pc, &code, &coverage));
  EXPECT_LE(image->mapped_code_bytes(), options.chunk_bytes);
  uint64_t memory = 0x12345678;
  ThreadState state{};
  state.cpu.x[0] = ToGuestAddr(&memory);
  Run(code, pc, state);
  EXPECT_EQ(state.cpu.x[1], memory);
  printf("AOT_STRESS code_bytes=%llu units=%llu chunks=%llu mapped_last_window=%llu\n",
         (unsigned long long)stats_.code_bytes,
         (unsigned long long)stats_.units,
         (unsigned long long)stats_.chunks,
         (unsigned long long)image->mapped_code_bytes());
  GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(last), 4096);
  munmap(last, 4096);
}
TEST_F(MappedAotTest, BindingEncodingMatchesLlvmAndCrossesPage) {
  // llvm-mc -triple=loongarch64: pcalau12i a0,1; ld.d a0,a0,-8.
  std::vector<uint8_t> code(12);
  const uint32_t li[]{0x1a000004, 0x28c00084, 0x02c01c84};
  memcpy(code.data(), li, sizeof(li));
  ASSERT_TRUE(aot::PatchBinding(code, 0, 4088));
  uint32_t words[3];
  memcpy(words, code.data(), sizeof(words));
  EXPECT_EQ(words[0], 0x1a000024u);
  EXPECT_EQ(words[1], 0x28ffe084u);
  EXPECT_EQ(words[2], 0x02c01c84u);  // Following ADDI.D must survive unchanged.
  EXPECT_FALSE(aot::PatchBinding(code, 1, 4088));
}

TEST_F(MappedAotTest, CompactBindingBoundsAndPageDisplacements) {
  for (uint32_t offset : {0u, 4088u, 4092u, 4096u, 8192u}) {
    for (uint64_t slot : {0ULL, 2040ULL, 2048ULL, 4088ULL, 4096ULL, 8192ULL, (1ULL << 30) - 8}) {
      std::vector<uint8_t> code(offset + aot::kBindingCodeBytes);
      const uint32_t original[]{0x1a000004, 0x28c00084};
      memcpy(code.data() + offset, original, sizeof(original));
      ASSERT_TRUE(aot::PatchBinding(code, offset, slot)) << "offset=" << offset << " slot=" << slot;
      uint32_t words[2];
      memcpy(words, code.data() + offset, sizeof(words));
      int64_t hi = int32_t(words[0] << 7) >> 12;
      int64_t lo = int32_t(words[1] << 10) >> 20;
      EXPECT_EQ(int64_t(offset & ~4095u) + hi * 4096 + lo, int64_t(slot));
    }
  }
  const uint32_t original[]{0x1a000004, 0x28c00084};
  std::vector<uint8_t> valid(sizeof(original));
  memcpy(valid.data(), original, sizeof(original));
  EXPECT_FALSE(aot::PatchBinding(valid, 0, 1));
  EXPECT_FALSE(aot::PatchBinding(valid, 0, 1ULL << 30));
  EXPECT_FALSE(aot::PatchBinding(valid, 4, 4096));
  for (unsigned word = 0; word < 2; ++word) {
    auto corrupt = valid;
    corrupt[word * 4] ^= 1;
    EXPECT_FALSE(aot::PatchBinding(corrupt, 0, 4096));
  }
}

TEST_F(MappedAotTest, StoredApkLibraryIsCompiledAndExecutedWithoutExtraction) {
  const std::string name = "lib/arm64-v8a/libfixture.so";
  std::vector<uint8_t> elf(8192);
  ASSERT_TRUE(aot::ReadAt(source_, elf.data(), elf.size(), 0));
  const size_t central = 4096 + elf.size();
  const size_t end = central + 46 + name.size();
  std::vector<uint8_t> zip(end + 22);
  auto u16 = [&](size_t at, uint16_t value) { memcpy(zip.data() + at, &value, 2); };
  auto u32 = [&](size_t at, uint32_t value) { memcpy(zip.data() + at, &value, 4); };
  const uint32_t crc = crc32(0, elf.data(), elf.size());
  u32(0, 0x04034b50);
  u16(4, 20);
  u32(14, crc);
  u32(18, elf.size());
  u32(22, elf.size());
  u16(26, name.size());
  u16(28, 4096 - 30 - name.size());
  memcpy(zip.data() + 30, name.data(), name.size());
  memcpy(zip.data() + 4096, elf.data(), elf.size());
  u32(central, 0x02014b50);
  u16(central + 4, 20);
  u16(central + 6, 20);
  u32(central + 16, crc);
  u32(central + 20, elf.size());
  u32(central + 24, elf.size());
  u16(central + 28, name.size());
  memcpy(zip.data() + central + 46, name.data(), name.size());
  u32(end, 0x06054b50);
  u16(end + 8, 1);
  u16(end + 10, 1);
  u32(end + 12, end - central);
  u32(end + 16, central);
  char path[] = "/data/local/tmp/aot-apk-XXXXXX";
  int apk = mkstemp(path);
  ASSERT_GE(apk, 0);
  ASSERT_TRUE(aot::WriteAt(apk, zip.data(), zip.size(), 0));
  auto ranges = aot::SourceRanges(apk);
  ASSERT_EQ(ranges.size(), 1u);
  EXPECT_EQ(ranges[0].offset, 4096u);
  EXPECT_EQ(ranges[0].size, elf.size());
  auto address = aot::ElfAddress(apk, 8192, ranges[0]);
  ASSERT_TRUE(address);
  EXPECT_EQ(*address, 0x11000u);
  AotBuildOptions options;
  options.params = params_;
  options.source_range = ranges[0];
  ASSERT_TRUE(BuildMappedAot(apk, output_, options, &stats_, &error_)) << error_;
  auto image = MappedAotImage::Open(output_, apk, params_, &error_, ranges[0]);
  ASSERT_TRUE(image) << error_;
  EXPECT_FALSE(MappedAotImage::Open(output_, apk, params_, &error_));
  void* mapped = mmap(nullptr, elf.size(), PROT_READ | PROT_EXEC, MAP_PRIVATE, apk, 4096);
  ASSERT_NE(mapped, MAP_FAILED);
  const GuestAddr base = ToGuestAddr(mapped);
  GuestMapShadow::GetInstance()->SetExecutable(base, elf.size());
  HostCodePiece code;
  size_t coverage;
  ASSERT_TRUE(image->Lookup(8192, base + 4096, &code, &coverage));
  ThreadState state{};
  state.cpu.x[0] = 5;
  Run(code, base + 4096, state);
  EXPECT_EQ(state.cpu.x[0], 12u);
  GuestMapShadow::GetInstance()->ClearExecutable(base, elf.size());
  munmap(mapped, elf.size());
  close(apk);
  unlink(path);
}
TEST_F(MappedAotTest, SourceSlicesCannotReadOutsideTheContainer) {
  AotBuildOptions options;
  options.params = params_;
  options.source_range = {4096, 8192};
  EXPECT_FALSE(BuildMappedAot(source_, output_, options, &stats_, &error_));
  aot::Hash digest;
  uint64_t size;
  EXPECT_FALSE(aot::FileDigest(source_, &digest, &size, {UINT64_MAX, 1}));
  EXPECT_FALSE(aot::FileDigest(source_, &digest, &size, {8192, 1}));
}

TEST_F(MappedAotTest, UnlinkingAnArtifactDoesNotUnmapExecutingCode) {
  Build();
  auto image = MappedAotImage::Open(output_, source_, params_, &error_);
  ASSERT_TRUE(image) << error_;
  HostCodePiece code;
  size_t coverage;
  ASSERT_TRUE(image->Lookup(4096, Pc(), &code, &coverage));
  ASSERT_EQ(unlink(output_path_.c_str()), 0);
  ThreadState state{};
  state.cpu.x[0] = 3;
  Run(code, Pc(), state);
  EXPECT_EQ(state.cpu.x[0], 10u);
}

// A stripped or packed library can lack section headers and an ELF entry. The
// dynamic segment still names the loader's roots: an init array entry stored
// in place (RELR style), a fini array entry supplied by an R_AARCH64_RELATIVE
// addend, and an exported function found through DT_HASH or DT_GNU_HASH.
std::vector<uint8_t> DynamicRootsElf(bool with_dynamic, bool gnu_hash) {
  std::vector<uint8_t> elf(8192);
  auto put = [&](uint64_t offset, const auto& value) {
    memcpy(elf.data() + offset, &value, sizeof(value));
  };
  constexpr uint64_t kBase = 0x10000, kDynamic = 0x200, kInitArray = 0x400, kFiniArray = 0x408,
                     kRela = 0x500, kHash = 0x600, kSymtab = 0x700, kStrtab = 0x800;
  const Elf64_Dyn dynamic[]{{DT_INIT_ARRAY, {kBase + kInitArray}},
                            {DT_INIT_ARRAYSZ, {8}},
                            {DT_FINI_ARRAY, {kBase + kFiniArray}},
                            {DT_FINI_ARRAYSZ, {8}},
                            {DT_RELA, {kBase + kRela}},
                            {DT_RELASZ, {sizeof(Elf64_Rela)}},
                            {DT_RELAENT, {sizeof(Elf64_Rela)}},
                            {gnu_hash ? DT_GNU_HASH : DT_HASH, {kBase + kHash}},
                            {DT_SYMTAB, {kBase + kSymtab}},
                            {DT_SYMENT, {sizeof(Elf64_Sym)}},
                            {DT_STRTAB, {kBase + kStrtab}},
                            {DT_STRSZ, {1}},
                            {DT_NULL, {0}}};
  Elf64_Ehdr h{};
  memcpy(h.e_ident, ELFMAG, SELFMAG);
  h.e_ident[EI_CLASS] = ELFCLASS64;
  h.e_ident[EI_DATA] = ELFDATA2LSB;
  h.e_ident[EI_VERSION] = EV_CURRENT;
  h.e_type = ET_DYN;
  h.e_machine = EM_AARCH64;
  h.e_version = EV_CURRENT;
  h.e_phoff = sizeof(h);
  h.e_ehsize = sizeof(h);
  h.e_phentsize = sizeof(Elf64_Phdr);
  h.e_phnum = with_dynamic ? 2 : 1;
  put(0, h);
  put(sizeof(h),
      Elf64_Phdr{PT_LOAD, PF_R | PF_W | PF_X, 0, kBase, 0, elf.size(), elf.size(), 4096});
  put(sizeof(h) + sizeof(Elf64_Phdr),
      Elf64_Phdr{PT_DYNAMIC,
                 PF_R | PF_W,
                 kDynamic,
                 kBase + kDynamic,
                 0,
                 sizeof(dynamic),
                 sizeof(dynamic),
                 8});
  put(kDynamic, dynamic);
  put(kInitArray, uint64_t{0x11000});
  put(kFiniArray, uint64_t{0});
  put(kRela,
      Elf64_Rela{kBase + kFiniArray, ELF64_R_INFO(0, 1027 /* R_AARCH64_RELATIVE */), 0x11010});
  if (gnu_hash) {
    // nbuckets, symoffset, bloom words, bloom shift; bloom; bucket; chain.
    const uint32_t header[]{1, 1, 1, 6};
    put(kHash, header);
    put(kHash + 16, ~uint64_t{0});
    put(kHash + 24, uint32_t{1});
    put(kHash + 28, uint32_t{1});  // Low bit: last symbol of the chain.
  } else {
    const uint32_t table[]{1, 2, 1, 0, 0};  // nbucket, nchain, bucket, chain
    put(kHash, table);
  }
  put(kSymtab + sizeof(Elf64_Sym),
      Elf64_Sym{0, ELF64_ST_INFO(STB_GLOBAL, STT_FUNC), STV_DEFAULT, 1, 0x11020, 8});
  for (uint64_t root : {0x1000, 0x1010, 0x1020}) {
    // add x0,x0,#7; ret.
    put(root, uint32_t{0x91001c00});
    put(root + 4, uint32_t{0xd65f03c0});
  }
  return elf;
}

TEST_F(MappedAotTest, DynamicSegmentSuppliesRootsWithoutSectionHeaders) {
  for (bool gnu_hash : {false, true}) {
    SCOPED_TRACE(gnu_hash ? "DT_GNU_HASH" : "DT_HASH");
    auto elf = DynamicRootsElf(true, gnu_hash);
    ASSERT_TRUE(aot::WriteAt(source_, elf.data(), elf.size(), 0));
    AotBuildOptions options;
    options.params = params_;
    options.entry_vaddrs = {0};  // What the system broker passes without a lookup.
    ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
    EXPECT_EQ(stats_.units, 3u);
    EXPECT_FALSE(stats_.no_entry_points);
  }
}

// The broker cannot signal a worker that runs under another UID; closing the
// cancellation pipe stops the build within a few units.
TEST_F(MappedAotTest, ClosedCancellationPipeStopsTheBuild) {
  for (bool function_units : {false, true}) {
    SCOPED_TRACE(function_units ? "version 2" : "version 1");
    int fds[2];
    ASSERT_EQ(pipe(fds), 0);
    AotBuildOptions options;
    options.params = params_;
    if (function_units) {
      options.params.enable_unified_native = true;
      options.params.enable_aot_function_units = true;
    }
    options.compile_threads = 2;
    for (uint64_t i = 0; i < 64; ++i) options.entry_vaddrs.push_back(0x11000 + i * 4);
    options.cancel_fd = fds[0];
    ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
    close(fds[1]);  // The broker cancels.
    EXPECT_FALSE(BuildMappedAot(source_, output_, options, &stats_, &error_));
    EXPECT_EQ(error_, "cancelled");
    EXPECT_FALSE(stats_.no_entry_points);
    close(fds[0]);
  }
}

TEST_F(MappedAotTest, NoEntryPointsIsReportedAndAnEntryStillCompiles) {
  auto elf = DynamicRootsElf(false, false);
  ASSERT_TRUE(aot::WriteAt(source_, elf.data(), elf.size(), 0));
  AotBuildOptions options;
  options.params = params_;
  options.entry_vaddrs = {0};
  EXPECT_FALSE(BuildMappedAot(source_, output_, options, &stats_, &error_));
  EXPECT_TRUE(stats_.no_entry_points);
  EXPECT_NE(error_.find("no supported ELF entry points"), std::string::npos) << error_;
  options.entry_vaddrs = {0x11010};
  ASSERT_TRUE(BuildMappedAot(source_, output_, options, &stats_, &error_)) << error_;
  EXPECT_EQ(stats_.units, 1u);
  EXPECT_FALSE(stats_.no_entry_points);
}
}  // namespace
}  // namespace berberis
