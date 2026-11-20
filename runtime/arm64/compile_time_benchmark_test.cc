// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// Opt-in compile-time benchmark on real ARM64 code. For each ELF file in
// BERBERIS_COMPILE_BENCH (colon-separated) it compiles 512-byte windows like
// offline AOT units with the device's profile (SystemCompileParams), once per
// allocator variant, reports compile CPU time per stage and checks that all
// variants emit identical code. A plain path samples windows at evenly spaced
// instructions of the executable segments; "path@list" takes the windows of
// list, lines of "hex-file-offset size" (for example the gear-up regions of
// an app's persistent JIT cache), evenly sampled.
//   BERBERIS_COMPILE_BENCH_SAMPLES  windows per file (default 2000)
//   BERBERIS_COMPILE_BENCH_AOT=1     build whole AOT artifacts instead, in
//                                   version 1 and version 2 (function units),
//                                   kept as /data/local/tmp/aot-bench-v<N>.aot
//   BERBERIS_COMPILE_BENCH_UNITS=1   each listed window is a function (up to
//                                   128 KiB), compiled as second-tier P1
//                                   function-level units instead
//   BERBERIS_COMPILE_BENCH_VARIANTS comma-separated variants (default "0,1"):
//                                   0 = baseline allocator, 1 = scalable
#include <elf.h>
#include <fcntl.h>
#include <sys/auxv.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
#include "aot/format.h"
#include "aot/function_units.h"
#include "berberis/assembler/machine_code.h"
#include "berberis/base/scoped_fd.h"
#include "berberis/lite_translator/guest_code_view.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/shared_fp_helper.h"
#include "berberis/lite_translator/translation_metrics.h"
#include "berberis/runtime_primitives/mapped_aot.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

uint64_t ThreadCpuNs() {
  timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

struct Window {
  GuestAddr pc;
  const uint8_t* bytes;
  uint32_t size;
};

struct Result {
  uint64_t compiled = 0, rejected = 0, guest_bytes = 0, host_bytes = 0, spills = 0;
  uint64_t cpu_ns = 0, max_ns = 0;
  TranslationMetrics metrics;
  std::vector<uint64_t> per_window_ns;
  uint64_t hash = 0xcbf29ce484222325;
  void Mix(const void* data, size_t size) {
    for (size_t i = 0; i < size; ++i)
      hash = (hash ^ static_cast<const uint8_t*>(data)[i]) * 1099511628211;
  }
};

// Executable PT_LOAD segments of a mapped ARM64 ELF.
std::vector<Elf64_Phdr> ExecutableSegments(const uint8_t* data, size_t size) {
  std::vector<Elf64_Phdr> segments;
  if (size < sizeof(Elf64_Ehdr)) return segments;
  Elf64_Ehdr h;
  memcpy(&h, data, sizeof(h));
  if (memcmp(h.e_ident, ELFMAG, SELFMAG) || h.e_machine != EM_AARCH64 ||
      h.e_phentsize != sizeof(Elf64_Phdr) || h.e_phoff + h.e_phnum * sizeof(Elf64_Phdr) > size)
    return segments;
  for (unsigned i = 0; i < h.e_phnum; ++i) {
    Elf64_Phdr p;
    memcpy(&p, data + h.e_phoff + i * sizeof(p), sizeof(p));
    if (p.p_type == PT_LOAD && (p.p_flags & PF_X) && p.p_offset + p.p_filesz <= size &&
        p.p_filesz >= 4)
      segments.push_back(p);
  }
  return segments;
}

// Windows of `list` ("hex-file-offset size" lines) inside executable
// segments, evenly sampled down to `samples`.
std::vector<Window> ListedWindows(const uint8_t* data,
                                  size_t size,
                                  const std::string& list,
                                  size_t samples,
                                  uint64_t max_bytes = 1024) {
  std::vector<Window> all;
  const auto segments = ExecutableSegments(data, size);
  FILE* f = fopen(list.c_str(), "r");
  if (!f) return all;
  unsigned long long offset, bytes;
  while (fscanf(f, "%llx %llu", &offset, &bytes) == 2) {
    for (const auto& p : segments)
      if (offset >= p.p_offset && offset < p.p_offset + p.p_filesz && !(offset & 3)) {
        const uint32_t window = std::min<uint64_t>(
            {bytes, max_bytes, (p.p_offset + p.p_filesz - offset) & ~uint64_t{3}});
        if (window) all.push_back({p.p_vaddr + (offset - p.p_offset), data + offset, window});
        break;
      }
  }
  fclose(f);
  if (all.size() <= samples) return all;
  std::vector<Window> windows;
  for (size_t i = 0; i < samples; ++i) windows.push_back(all[all.size() * i / samples]);
  return windows;
}

// Windows at evenly spaced instructions of the executable segments.
std::vector<Window> SampleWindows(const uint8_t* data, size_t size, size_t samples) {
  std::vector<Window> windows;
  const auto segments = ExecutableSegments(data, size);
  uint64_t total = 0;
  for (const auto& p : segments) total += p.p_filesz;
  for (size_t i = 0; i < samples && total; ++i) {
    uint64_t offset = (total / 4 * i / samples) * 4;
    for (const auto& p : segments) {
      if (offset >= p.p_filesz) {
        offset -= p.p_filesz;
        continue;
      }
      // Executable segments start 4-aligned in practice; align the guest PC.
      const uint64_t skew = (p.p_vaddr + offset) & 3;
      const uint64_t start = offset + ((4 - skew) & 3);
      if (start >= p.p_filesz) break;
      const uint32_t window = std::min<uint64_t>(512, (p.p_filesz - start) & ~uint64_t{3});
      if (window) windows.push_back({p.p_vaddr + start, data + p.p_offset + start, window});
      break;
    }
  }
  return windows;
}

Result Compile(const std::vector<Window>& windows, LiteTranslateParams base) {
  Result result;
  result.per_window_ns.reserve(windows.size());
  FpHelperSharingContext fp_sharing;
  base.fp_helper_sharing_context = &fp_sharing;
  for (const auto& w : windows) {
    auto local = base;
    local.source = GuestCodeView{w.pc, std::span<const uint8_t>(w.bytes, w.size)};
    local.end_pc = w.pc + w.size;
    local.symbolic_references = true;
    local.metrics = &result.metrics;
    const uint64_t begin = ThreadCpuNs();
    auto machine = std::make_unique<MachineCode>();
    machine->RecordCodeReferences(true);
    auto [ok, stop] = TryLiteTranslateRegion(w.pc, machine.get(), local);
    if (!ok && stop > w.pc) {
      // Like the AOT compiler: retry the supported prefix.
      local.end_pc = stop;
      machine = std::make_unique<MachineCode>();
      machine->RecordCodeReferences(true);
      std::tie(ok, stop) = TryLiteTranslateRegion(w.pc, machine.get(), local);
    }
    const auto& code = *machine;
    const uint64_t ns = ThreadCpuNs() - begin;
    result.cpu_ns += ns;
    result.max_ns = std::max(result.max_ns, ns);
    result.per_window_ns.push_back(ns);
    const uint64_t guest = ok && stop > w.pc ? stop - w.pc : 0;
    result.Mix(&guest, sizeof(guest));
    if (!guest || !code.install_size()) {
      ++result.rejected;
      continue;
    }
    ++result.compiled;
    result.guest_bytes += guest;
    result.host_bytes += code.install_size();
    result.Mix(code.AddrAs<uint8_t>(0), code.install_size());
    for (const auto& ref : code.code_references()) {
      result.Mix(&ref.offset, sizeof(ref.offset));
      result.Mix(&ref.kind, sizeof(ref.kind));
      result.Mix(&ref.value, sizeof(ref.value));
    }
    for (const auto& rel : code.relocations()) {
      result.Mix(&rel.type, sizeof(rel.type));
      result.Mix(&rel.pc, sizeof(rel.pc));
      result.Mix(&rel.data, sizeof(rel.data));
    }
  }
  result.spills = result.metrics.unified_native_spills;
  return result;
}

// Function-level units: each window is one function.
struct UnitResult {
  aot::FunctionUnitStats stats;
  uint64_t whole = 0, units_guest_bytes = 0, host_bytes = 0, cpu_ns = 0, max_ns = 0;
  std::vector<uint64_t> per_function_ns;
  TranslationMetrics metrics;
  uint64_t hash = 0xcbf29ce484222325;
};

UnitResult CompileUnits(const std::vector<Window>& windows, LiteTranslateParams base) {
  UnitResult result;
  FpHelperSharingContext fp_sharing;
  base.fp_helper_sharing_context = &fp_sharing;
  base.symbolic_references = true;
  for (const auto& w : windows) {
    auto local = base;
    local.source = GuestCodeView{w.pc, std::span<const uint8_t>(w.bytes, w.size)};
    local.metrics = &result.metrics;
    const uint64_t begin = ThreadCpuNs();
    auto units = aot::CompileFunctionUnits(w.pc, w.pc + w.size, local, &result.stats);
    const uint64_t ns = ThreadCpuNs() - begin;
    result.cpu_ns += ns;
    result.max_ns = std::max(result.max_ns, ns);
    result.per_function_ns.push_back(ns);
    if (units.size() == 1 && units[0].start == w.pc && units[0].end == w.pc + w.size)
      ++result.whole;
    for (const auto& unit : units) {
      result.units_guest_bytes += unit.end - unit.start;
      result.host_bytes += unit.code->install_size();
      for (uint32_t i = 0; i < unit.code->install_size(); ++i)
        result.hash = (result.hash ^ *unit.code->AddrAs<uint8_t>(i)) * 1099511628211;
    }
  }
  return result;
}

uint64_t Percentile(std::vector<uint64_t> values, double fraction) {
  if (values.empty()) return 0;
  std::sort(values.begin(), values.end());
  return values[std::min(values.size() - 1, size_t(fraction * values.size()))];
}

TEST(CompileTimeBenchmark, RealLibraries) {
  const char* files = getenv("BERBERIS_COMPILE_BENCH");
  if (!files || !*files)
    GTEST_SKIP() << "Opt-in: BERBERIS_COMPILE_BENCH=lib.so[:lib.so...] (ARM64 ELF files)";
  InitHostEntries();
  size_t samples = 2000;
  if (const char* value = getenv("BERBERIS_COMPILE_BENCH_SAMPLES"))
    samples = strtoul(value, nullptr, 0);
  std::vector<int> variants{0, 1};
  if (const char* value = getenv("BERBERIS_COMPILE_BENCH_VARIANTS")) {
    variants.clear();
    for (const char* p = value; *p;) {
      variants.push_back(strtol(p, nullptr, 10));
      p = strchr(p, ',');
      if (!p) break;
      ++p;
    }
  }
  auto base = aot::Normalize(aot::SystemCompileParams());
  std::string list = files;
  for (size_t begin = 0; begin < list.size();) {
    size_t end = list.find(':', begin);
    if (end == std::string::npos) end = list.size();
    std::string path = list.substr(begin, end - begin), windows_list;
    begin = end + 1;
    if (size_t at = path.find('@'); at != std::string::npos) {
      windows_list = path.substr(at + 1);
      path.resize(at);
    }
    if (getenv("BERBERIS_COMPILE_BENCH_AOT")) {
      ScopedFd source(open(path.c_str(), O_RDONLY | O_CLOEXEC));
      ASSERT_GE(source.Get(), 0) << path;
      for (int version : {1, 2}) {
        const std::string out = "/data/local/tmp/aot-bench-v" + std::to_string(version) + ".aot";
        unlink(out.c_str());
        ScopedFd output(open(out.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600));
        ASSERT_GE(output.Get(), 0) << out;
        AotBuildOptions options;
        options.params = base;
        options.params.enable_aot_function_units = version == 2;
        AotBuildStats stats;
        std::string error;
        const uint64_t begin = ThreadCpuNs();
        const bool ok = BuildMappedAot(source.Get(), output.Get(), options, &stats, &error);
        const uint64_t ns = ThreadCpuNs() - begin;
        aot::Header header{};
        aot::ReadAt(output.Get(), &header, sizeof(header), 0);
        printf(
            "{\"file\":\"%s\",\"mode\":\"aot\",\"version\":%d,\"ok\":%d,\"error\":\"%s\""
            ",\"units\":%" PRIu64 ",\"entries\":%" PRIu64 ",\"rejected\":%" PRIu64
            ",\"code_bytes\":%" PRIu64 ",\"file_bytes\":%" PRIu64 ",\"cpu_s\":%.1f}\n",
            path.c_str(),
            version,
            ok,
            ok ? "" : error.c_str(),
            stats.units,
            header.entries,
            stats.rejected,
            stats.code_bytes,
            stats.file_bytes,
            ns / 1e9);
        fflush(stdout);
      }
      continue;
    }
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    ASSERT_GE(fd, 0) << path;
    struct stat st{};
    ASSERT_EQ(fstat(fd, &st), 0);
    void* map = mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    ASSERT_NE(map, MAP_FAILED);
    const auto* bytes = static_cast<const uint8_t*>(map);
    const bool units = getenv("BERBERIS_COMPILE_BENCH_UNITS") != nullptr;
    auto windows =
        windows_list.empty()
            ? SampleWindows(bytes, st.st_size, samples)
            : ListedWindows(bytes, st.st_size, windows_list, samples, units ? 32768 * 4 : 1024);
    ASSERT_FALSE(windows.empty()) << path;
    // Fault the sampled pages in before timing.
    volatile uint64_t touch = 0;
    for (const auto& w : windows)
      for (uint32_t i = 0; i < w.size; i += 4) touch = touch + w.bytes[i];
    if (units) {
      uint64_t function_bytes = 0;
      for (const auto& w : windows) function_bytes += w.size;
      const auto r = CompileUnits(windows, base);
      const auto& s = r.stats;
      printf("{\"file\":\"%s\",\"mode\":\"units\",\"functions\":%zu,\"function_bytes\":%" PRIu64
             ",\"whole\":%" PRIu64 ",\"units\":%" PRIu64 ",\"windows\":%" PRIu64
             ",\"entries\":%" PRIu64 ",\"unsupported_words\":%" PRIu64 ",\"splits\":%" PRIu64
             ",\"dropped_words\":%" PRIu64 ",\"unit_guest_bytes\":%" PRIu64
             ",\"host_bytes\":%" PRIu64 ",\"spills\":%" PRIu64
             ",\"cpu_ms\":%.1f,\"decode_ms\":%.1f,\"allocate_ms\":%.1f,\"emit_ms\":%.1f"
             ",\"p50_us\":%.1f,\"p99_us\":%.1f,\"max_us\":%.1f,\"hash\":\"%016" PRIx64 "\"}\n",
             path.c_str(),
             windows.size(),
             function_bytes,
             r.whole,
             s.units,
             s.windows,
             s.entries,
             s.unsupported,
             s.splits,
             s.dropped,
             r.units_guest_bytes,
             r.host_bytes,
             r.metrics.unified_native_spills,
             r.cpu_ns / 1e6,
             r.metrics.decode_ns / 1e6,
             r.metrics.optimize_ns / 1e6,
             r.metrics.emit_ns / 1e6,
             Percentile(r.per_function_ns, 0.5) / 1e3,
             Percentile(r.per_function_ns, 0.99) / 1e3,
             r.max_ns / 1e3,
             r.hash);
      fflush(stdout);
      munmap(map, st.st_size);
      continue;
    }
    std::vector<Result> results;
    for (int variant : variants) {
      auto params = base;
      params.enable_scalable_allocation = variant == 1;
      results.push_back(Compile(windows, params));
      const auto& r = results.back();
      const auto& m = r.metrics;
      printf("{\"file\":\"%s\",\"variant\":%d,\"windows\":%zu,\"compiled\":%" PRIu64
             ",\"rejected\":%" PRIu64 ",\"guest_bytes\":%" PRIu64 ",\"host_bytes\":%" PRIu64
             ",\"unified_regions\":%" PRIu64 ",\"spills\":%" PRIu64
             ",\"cpu_ms\":%.1f"
             ",\"decode_ms\":%.1f,\"allocate_ms\":%.1f,\"emit_ms\":%.1f"
             ",\"p50_us\":%.1f,\"p99_us\":%.1f,\"max_us\":%.1f,\"hash\":\"%016" PRIx64 "\"}\n",
             path.c_str(),
             variant,
             windows.size(),
             r.compiled,
             r.rejected,
             r.guest_bytes,
             r.host_bytes,
             m.unified_native_regions,
             r.spills,
             r.cpu_ns / 1e6,
             m.decode_ns / 1e6,
             m.optimize_ns / 1e6,
             m.emit_ns / 1e6,
             Percentile(r.per_window_ns, 0.5) / 1e3,
             Percentile(r.per_window_ns, 0.99) / 1e3,
             r.max_ns / 1e3,
             r.hash);
      fflush(stdout);
    }
    for (size_t i = 1; i < results.size(); ++i)
      EXPECT_EQ(results[i].hash, results[0].hash) << path << " variant " << variants[i];
    munmap(map, st.st_size);
  }
}

}  // namespace
}  // namespace berberis
