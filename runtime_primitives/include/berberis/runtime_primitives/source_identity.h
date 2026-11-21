// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#ifndef BERBERIS_RUNTIME_PRIMITIVES_SOURCE_IDENTITY_H_
#define BERBERIS_RUNTIME_PRIMITIVES_SOURCE_IDENTITY_H_

#include <sys/stat.h>

#include <cstdint>

namespace berberis {

// Identity of the file behind a guest code mapping.
//
// /proc/PID/maps and PROCMAP_QUERY report a device and inode for the file a
// VMA maps. For a file on overlayfs whose layers are on different filesystems
// (xino off) that is the overlay's own device and the layer file's inode, while
// fstat of the overlay path reports the same inode but a pseudo device of the
// layer. Waydroid's /system and /vendor are such overlays (an erofs image under
// an ext4 upper layer), so an exact device comparison rejects every guest
// library in them.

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
// records): 0 on overlayfs, whose devices every mount allocates anew. The
// inode, size and times still identify the file.
uint64_t PersistentDevice(int fd, const struct stat& st);

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_SOURCE_IDENTITY_H_
