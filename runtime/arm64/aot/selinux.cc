// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "selinux.h"

#include <fcntl.h>
#include <linux/magic.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <sstream>

#include "berberis/base/gettid.h"
#include "berberis/base/logging.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/base/scoped_fd.h"

namespace berberis::aot {
namespace {
// Bounded reads also handle procfs/selinuxfs files reporting st_size == 0.
int ReadText(int fd, size_t limit, std::string* text) {
  text->clear();
  char bytes[256];
  for (;;) {
    ssize_t n = read(fd, bytes, sizeof(bytes));
    if (n < 0) {
      if (errno == EINTR) continue;
      return -errno;
    }
    if (!n) return 0;
    if (text->size() + n > limit) return -EOVERFLOW;
    text->append(bytes, n);
  }
}
int ReadEnforceAt(const char* path) {
  ScopedFd fd(open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  if (fd.Get() < 0) return errno == ENOTDIR ? -ENOENT : -errno;
  struct statfs filesystem{};
  if (fstatfs(fd.Get(), &filesystem)) return -errno;
  if (uint64_t(filesystem.f_type) != SELINUX_MAGIC) return -ENOENT;
  std::string text;
  int result = ReadText(fd.Get(), 16, &text);
  return result < 0 ? result : detail::ParseEnforce(text);
}
int ReadEnforce() {
  int result = ReadEnforceAt("/sys/fs/selinux/enforce");
  return result == -ENOENT ? ReadEnforceAt("/selinux/enforce") : result;
}
int HasSelinuxFs() {
  ScopedFd fd(open("/proc/filesystems", O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
  if (fd.Get() < 0) return -errno;
  struct statfs filesystem{};
  if (fstatfs(fd.Get(), &filesystem)) return -errno;
  if (uint64_t(filesystem.f_type) != PROC_SUPER_MAGIC) return -ENODEV;
  std::string text;
  int result = ReadText(fd.Get(), 65536, &text);
  // Empty/inaccessible procfs cannot establish that SELinux is disabled.
  if (result < 0) return result;
  if (text.find_first_not_of(" \t\r\n") == std::string::npos) return -ENODATA;
  return detail::HasSelinuxFs(text);
}
const char* OperationName(AotAccessOperation operation) {
  switch (operation) {
    case AotAccessOperation::kSystemConnect:
      return "system-connect";
    case AotAccessOperation::kSourceOpen:
      return "source-open";
    case AotAccessOperation::kArtifactOpen:
      return "artifact-open";
    case AotAccessOperation::kIndexMap:
      return "index-map";
    case AotAccessOperation::kCodeMap:
      return "code-map";
  }
  return "unknown";
}
}  // namespace

namespace detail {
int ParseEnforce(std::string_view text) {
  constexpr std::string_view whitespace = " \t\r\n";
  size_t start = text.find_first_not_of(whitespace);
  if (start == std::string_view::npos) return -EINVAL;
  text = text.substr(start, text.find_last_not_of(whitespace) - start + 1);
  if (text == "0") return 0;
  if (text == "1") return 1;
  return -EINVAL;
}
bool HasSelinuxFs(std::string_view filesystems) {
  std::istringstream input{std::string(filesystems)};
  std::string token;
  while (input >> token)
    if (token == "selinuxfs") return true;
  return false;
}
SelinuxStatus DetectSelinuxStatus(const SelinuxProbe& probe) {
  ScopedErrno preserve;
  int enforce = probe.read_enforce();
  if (enforce == 0) return {SelinuxMode::kPermissive, 0};
  if (enforce == 1) return {SelinuxMode::kEnforcing, 0};
  if (enforce != -ENOENT) return {SelinuxMode::kUnknown, enforce < 0 ? -enforce : EINVAL};
  // A hidden/unmounted selinuxfs inside a container is not proof of Disabled.
  // Linux registers selinuxfs only when SELinux initializes. Absence from a
  // readable /proc/filesystems establishes no active SELinux in this kernel;
  // it does not distinguish CONFIG_SECURITY_SELINUX=n from boot-time disable.
  int registered = probe.has_selinuxfs();
  if (!registered) return {SelinuxMode::kDisabled, 0};
  return {SelinuxMode::kUnknown, registered < 0 ? -registered : ENOENT};
}
}  // namespace detail

SelinuxStatus DetectSelinuxStatus() {
  return detail::DetectSelinuxStatus({ReadEnforce, HasSelinuxFs});
}
const char* SelinuxModeName(SelinuxMode mode) {
  switch (mode) {
    case SelinuxMode::kDisabled:
      return "disabled";
    case SelinuxMode::kPermissive:
      return "permissive";
    case SelinuxMode::kEnforcing:
      return "enforcing";
    case SelinuxMode::kUnknown:
      return "unknown";
  }
  return "unknown";
}
std::string FormatSelinuxStatus(const char* role, SelinuxStatus status) {
  return std::string("berberis-aot: selinux=") + SelinuxModeName(status.mode) +
         " scope=global policy=follow-system mode_change=never role=" + role +
         " detect_errno=" + std::to_string(status.error);
}
void LogSelinuxStatus(const char* role, bool also_stderr) {
  ScopedErrno preserve;
  auto status = DetectSelinuxStatus();
  const std::string message = FormatSelinuxStatus(role, status);
  if (status.mode == SelinuxMode::kUnknown)
    ALOGW("%s", message.c_str());
  else
    ALOGI("%s", message.c_str());
  if (also_stderr) fprintf(stderr, "%s\n", message.c_str());
}
void LogAotAccessFailure(AotAccessOperation operation, int error) {
  ScopedErrno preserve;
  if (error != EACCES && error != EPERM) return;
  // Lock-free, fork-safe throttling. A child receives its own per-operation
  // budget even when a parent already reported a failure before fork.
  static std::atomic<uint64_t> reported{0};
  const uint64_t pid = uint64_t(uint32_t(GetpidSyscall())) << 32;
  const uint64_t bit = uint64_t{1} << static_cast<unsigned>(operation);
  uint64_t previous = reported.load(std::memory_order_relaxed);
  for (;;) {
    uint64_t mask = (previous >> 32) == (pid >> 32) ? uint32_t(previous) : 0;
    if (mask & bit) return;
    if (reported.compare_exchange_weak(previous, pid | mask | bit, std::memory_order_relaxed))
      break;
  }
  const std::string message = FormatSelinuxStatus("consumer", DetectSelinuxStatus());
  ALOGW("%s operation=%s errno=%d fallback=jit cause=access-denied",
        message.c_str(),
        OperationName(operation),
        error);
  fprintf(stderr,
          "%s operation=%s errno=%d fallback=jit cause=access-denied\n",
          message.c_str(),
          OperationName(operation),
          error);
}
}  // namespace berberis::aot
