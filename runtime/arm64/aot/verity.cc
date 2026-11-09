// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "verity.h"

#include <linux/fsverity.h>
#include <sys/ioctl.h>
#include <sys/vfs.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include "berberis/base/config_globals.h"

namespace berberis::aot {
VerityPolicy ParseVerityPolicy(const char* value) {
  if (!value || !*value || !strcmp(value, "auto")) return VerityPolicy::kAuto;
  if (!strcmp(value, "off") || !strcmp(value, "0")) return VerityPolicy::kOff;
  return VerityPolicy::kInvalid;
}
VerityPolicy GetVerityPolicy() {
  ConfigStr config("BERBERIS_AOT_FS_VERITY", "persist.berberis.aot_fs_verity");
  return ParseVerityPolicy(config.get());
}
bool IsVerityUnsupported(int error) {
  return error == EOPNOTSUPP || error == ENOTTY || error == ENOSYS;
}
bool MeasureVerity(int fd) {
  struct {
    uint16_t algorithm, size;
    unsigned char digest[64];
  } value{};
  value.size = sizeof(value.digest);
  return !ioctl(fd, FS_IOC_MEASURE_VERITY, &value) &&
         value.algorithm == FS_VERITY_HASH_ALG_SHA256 && value.size == 32;
}
VerityResult EnableVerity(int fd, VerityPolicy policy, std::string* error) {
  if (policy == VerityPolicy::kOff) return VerityResult::kDisabled;
  if (policy == VerityPolicy::kInvalid) {
    *error = "invalid fs-verity policy (expected auto or off)";
    return VerityResult::kError;
  }
  fsverity_enable_arg arg{};
  arg.version = 1;
  arg.hash_algorithm = FS_VERITY_HASH_ALG_SHA256;
  // The kernel ABI has no default block size: zero is EINVAL. On current
  // kernels the Merkle block must fit both a page and a filesystem block.
  struct statfs filesystem{};
  if (fstatfs(fd, &filesystem)) {
    *error = std::string("fs-verity filesystem query failed: ") + strerror(errno);
    return VerityResult::kError;
  }
  arg.block_size = std::min<long>(getpagesize(), filesystem.f_bsize);
  if (!ioctl(fd, FS_IOC_ENABLE_VERITY, &arg) || errno == EEXIST) {
    if (MeasureVerity(fd)) return VerityResult::kEnabled;
    *error = "fs-verity digest could not be measured";
    return VerityResult::kError;
  }
  const int failure = errno;
  if (IsVerityUnsupported(failure)) return VerityResult::kUnsupported;
  *error = std::string("fs-verity enable failed: ") + strerror(failure);
  return VerityResult::kError;
}
}  // namespace berberis::aot
