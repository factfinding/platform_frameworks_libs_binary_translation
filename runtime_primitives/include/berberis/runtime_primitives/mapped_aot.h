// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_MAPPED_AOT_H_
#define BERBERIS_RUNTIME_PRIMITIVES_MAPPED_AOT_H_

#include <memory>
#include <string>
#include <vector>

#include "berberis/lite_translator/lite_translate_region.h"

namespace berberis {

struct AotSourceRange {
  uint64_t offset = 0;
  uint64_t size = 0;  // Zero means the remainder of a standalone file.
};

// Version 2: a source range with at most this many executable bytes compiles
// every function (complete AOT).
inline constexpr uint64_t kAotCompleteFunctionBytes = 32 * 1024 * 1024;

struct AotBuildOptions {
  AotSourceRange source_range;
  LiteTranslateParams params;
  std::vector<uint64_t> entry_vaddrs;
  uint32_t region_bytes = 512;
  // A chunk is a PC-relative addressing window, never a total coverage limit.
  uint32_t chunk_bytes = 8 * 1024 * 1024;
  // Read end of a pipe whose writer cancels the build by closing it (POLLHUP)
  // or writing to it. The broker cannot signal a worker that runs under
  // another UID, so cancellation is cooperative; -1 disables it.
  int cancel_fd = -1;
  // Version 2 only: adds the emission diagnostics of every unit the artifact
  // keeps (measurements; the code does not change).
  TranslationDiagnostics* diagnostics = nullptr;
  // Version 2: a range with more executable bytes compiles the roots found from
  // its entry points, or, with `profile_offsets` (absolute file offsets,
  // berberis.aot_profile_units), only the functions that contain them.
  uint64_t complete_function_bytes = kAotCompleteFunctionBytes;
  std::vector<uint64_t> profile_offsets;
  // Version 2: threads compiling function windows (berberis.aot_compile_threads
  // in the system worker). The artifact is the same for any count.
  unsigned compile_threads = 1;
};
struct AotBuildStats {
  uint64_t units = 0, rejected = 0, code_bytes = 0, chunks = 0, file_bytes = 0;
  uint64_t guest_bytes = 0;  // Guest code the kept units cover.
  // Set when no root produced a unit. That result is deterministic for the
  // input and configuration; only an explicit entry address can change it.
  bool no_entry_points = false;
};

// Both inputs are caller-owned descriptors. No guest code is executed. Output
// must be a new private staging file; callers publish it only after success.
bool BuildMappedAot(int source_fd,
                    int output_fd,
                    const AotBuildOptions& options,
                    AotBuildStats* stats,
                    std::string* error);

// Immutable code mappings are intentionally retained until process exit, like
// existing CodePool allocations: dispatch and signal recovery may retain PCs.
class MappedAotImage {
 public:
  static std::unique_ptr<MappedAotImage> Open(int artifact_fd,
                                              int source_fd,
                                              const LiteTranslateParams& params,
                                              std::string* error,
                                              AotSourceRange source_range = {});
  ~MappedAotImage();
  // `unit`, if not null, receives the guest range [first, second) of the
  // unit that holds the entry: code entered there can reach all of it, so an
  // installer must make it a dependency of the entry.
  bool Lookup(uint64_t file_offset,
              GuestAddr pc,
              HostCodePiece* code,
              size_t* coverage,
              std::pair<GuestAddr, GuestAddr>* unit = nullptr);
  // Why this thread's last Lookup failed: a static string, for diagnostics.
  static const char* LastLookupFailure();
  // Whole-unit source checks (live, file and artifact bytes compared) done in
  // this process, and the guest bytes they compared, for diagnostics.
  struct SourceCheckStats {
    uint64_t checks = 0, bytes = 0;
  };
  static SourceCheckStats GetSourceCheckStats();
  uint64_t mapped_code_bytes() const;

 private:
  struct Impl;
  explicit MappedAotImage(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Opt-in app-private store/service adapter. Misses always leave the JIT path
// available; there is no speculative installation byte counter.
bool TryMappedAot(GuestAddr pc,
                  const LiteTranslateParams& params,
                  HostCodePiece* code,
                  size_t* coverage,
                  std::pair<GuestAddr, GuestAddr>* unit = nullptr);
void PrepareMappedAotForFork();
void FinishMappedAotFork(bool child);

}  // namespace berberis

// The worker must dynamically link the same runtime DSO as the application.
// The exact build identity rejects stale helper/data layouts after an upgrade.
extern "C" __attribute__((visibility("default"))) int BerberisAotMain(int argc, char** argv);
#endif
