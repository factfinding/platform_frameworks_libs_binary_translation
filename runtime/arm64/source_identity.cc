// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include "berberis/runtime_primitives/source_identity.h"

#include <sys/vfs.h>

#include <cstring>

#include "berberis/base/config_globals.h"
#include "berberis/base/scoped_errno.h"

namespace berberis {
namespace {
// linux/magic.h OVERLAYFS_SUPER_MAGIC.
constexpr uint64_t kOverlayfsSuperMagic = 0x794c7630;
}  // namespace

bool OverlayIdentityEnabled() {
  static const bool enabled = [] {
    ConfigStr config("BERBERIS_OVERLAY_IDENTITY", "berberis.overlay_identity");
    return !config.get() || strcmp(config.get(), "0") != 0;
  }();
  return enabled;
}

bool IsOverlayFile(int fd) {
  ScopedErrno preserve_errno;
  struct statfs fs{};
  return !fstatfs(fd, &fs) && uint64_t(fs.f_type) == kOverlayfsSuperMagic;
}

bool MappedFileMatches(int fd,
                       const struct stat& st,
                       uint64_t mapping_device,
                       uint64_t mapping_inode,
                       bool overlay_identity) {
  if (uint64_t(st.st_ino) != mapping_inode) return false;
  if (uint64_t(st.st_dev) == mapping_device) return true;
  return overlay_identity && IsOverlayFile(fd);
}

uint64_t PersistentDevice(int fd, const struct stat& st) {
  return IsOverlayFile(fd) ? 0 : uint64_t(st.st_dev);
}

}  // namespace berberis
