// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_RUNTIME_PRIMITIVES_SOURCE_IDENTITY_H_
#define BERBERIS_RUNTIME_PRIMITIVES_SOURCE_IDENTITY_H_

#include <sys/stat.h>

#include <cstdint>

namespace berberis {

// Identity of the file behind a guest code mapping.
//
// /proc/PID/maps and PROCMAP_QUERY report the device and inode of the file a
// VMA maps. For a file on overlayfs that is the layer's own file, while fstat
// of the overlay path reports a per-layer pseudo device and, with xino off,
// the layer's inode. Waydroid's /system and /vendor are such overlays over an
// erofs image, so an exact device comparison rejects every guest library in
// them.

// berberis.overlay_identity: default on, 0 restores the exact comparison.
bool OverlayIdentityEnabled();
bool IsOverlayFile(int fd);

// Whether `fd`, whose fstat is `st`, is the file a mapping reports as
// (mapping_device, mapping_inode): the same inode, and the same device or,
// with `overlay_identity`, any device for a file on overlayfs. A false match
// needs another file with the same inode number on another layer at the same
// path, so callers still compare the bytes they use.
bool MappedFileMatches(int fd,
                       const struct stat& st,
                       uint64_t mapping_device,
                       uint64_t mapping_inode,
                       bool overlay_identity);
inline bool MappedFileMatches(int fd,
                              const struct stat& st,
                              uint64_t mapping_device,
                              uint64_t mapping_inode) {
  return MappedFileMatches(fd, st, mapping_device, mapping_inode, OverlayIdentityEnabled());
}

// st_dev for identities that persist across mounts (AOT keys, persistent JIT
// records): 0 on overlayfs, whose pseudo devices every mount allocates anew.
// The inode, size and times still identify the file.
uint64_t PersistentDevice(int fd, const struct stat& st);

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_SOURCE_IDENTITY_H_
