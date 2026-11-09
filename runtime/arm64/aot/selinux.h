// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_SELINUX_H_
#define BERBERIS_RUNTIME_ARM64_AOT_SELINUX_H_

#include <string>
#include <string_view>

namespace berberis::aot {
enum class SelinuxMode { kDisabled, kPermissive, kEnforcing, kUnknown };
struct SelinuxStatus {
  SelinuxMode mode = SelinuxMode::kUnknown;
  int error = 0;
};

// Diagnostic snapshot of the global mode, NOT an authorization decision or a
// guarantee that this process's domain is enforcing. No mode/policy writes.
SelinuxStatus DetectSelinuxStatus();
const char* SelinuxModeName(SelinuxMode mode);
std::string FormatSelinuxStatus(const char* role, SelinuxStatus status);
void LogSelinuxStatus(const char* role, bool also_stderr = false);

enum class AotAccessOperation { kSystemConnect, kSourceOpen, kArtifactOpen, kIndexMap, kCodeMap };
// EACCES/EPERM can also come from DAC or a noexec mount: never label these as
// proven SELinux denials. At most one log per operation per process; preserves
// errno and samples the current mode afresh. Caller retains normal JIT fallback.
void LogAotAccessFailure(AotAccessOperation operation, int error);

namespace detail {
// Read-only test seam; never installed globally and never exposed as a runtime
// property/environment override. Each probe returns 0/1 or a negative errno.
struct SelinuxProbe {
  int (*read_enforce)();
  int (*has_selinuxfs)();
};
SelinuxStatus DetectSelinuxStatus(const SelinuxProbe& probe);
int ParseEnforce(std::string_view text);
bool HasSelinuxFs(std::string_view filesystems);
}  // namespace detail
}  // namespace berberis::aot
#endif
