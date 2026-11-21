// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include "berberis/runtime_primitives/source_identity.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cinttypes>
#include <cstdio>
#include <vector>

#include "berberis/guest_state/guest_addr.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

// Inside the Waydroid container /system is an overlay over the erofs system
// image. The overlay tests skip where it is not.
constexpr const char* kOverlayLibrary = "/system/lib64/arm64/libc.so";
constexpr const char* kOtherOverlayLibrary = "/system/lib64/arm64/libm.so";

struct MappedFile {
  ~MappedFile() {
    if (map != MAP_FAILED) munmap(map, getpagesize());
    if (fd >= 0) close(fd);
  }
  bool Map(int file) {
    fd = file;
    if (fd < 0 || fstat(fd, &st)) return false;
    map = mmap(nullptr, getpagesize(), PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 0);
    return map != MAP_FAILED && CaptureCodeSourceRecord(ToGuestAddr(map), 4, &record);
  }
  int fd = -1;
  struct stat st{};
  void* map = MAP_FAILED;
  HotProfileRecord record;
};

bool OnOverlay(const char* path) {
  int fd = open(path, O_RDONLY | O_CLOEXEC);
  const bool overlay = fd >= 0 && IsOverlayFile(fd);
  if (fd >= 0) close(fd);
  return overlay;
}

TEST(SourceIdentityTest, OverlayMappingMatchesItsFileOnly) {
  if (!OnOverlay(kOverlayLibrary)) GTEST_SKIP() << kOverlayLibrary << " is not on overlayfs";
  MappedFile file;
  ASSERT_TRUE(file.Map(open(kOverlayLibrary, O_RDONLY | O_CLOEXEC)));
  EXPECT_EQ(file.record.path, kOverlayLibrary);
  EXPECT_EQ(file.record.mapping_inode, uint64_t(file.st.st_ino));
  printf("mapping device %" PRIx64 ", fstat device %" PRIx64 "\n",
         file.record.mapping_device,
         uint64_t(file.st.st_dev));
  EXPECT_TRUE(MappedFileMatches(
      file.fd, file.st, file.record.mapping_device, file.record.mapping_inode, true));
  // berberis.overlay_identity=0 compares devices exactly, as before.
  if (file.record.mapping_device != uint64_t(file.st.st_dev))
    EXPECT_FALSE(MappedFileMatches(
        file.fd, file.st, file.record.mapping_device, file.record.mapping_inode, false));
  // Another file on the same overlay does not match the mapping.
  int other = open(kOtherOverlayLibrary, O_RDONLY | O_CLOEXEC);
  ASSERT_GE(other, 0);
  struct stat other_st{};
  ASSERT_EQ(fstat(other, &other_st), 0);
  EXPECT_FALSE(MappedFileMatches(
      other, other_st, file.record.mapping_device, file.record.mapping_inode, true));
  close(other);
  // Identities that persist across mounts leave the pseudo device out.
  EXPECT_EQ(PersistentDevice(file.fd, file.st), 0u);
}

TEST(SourceIdentityTest, OtherFilesNeedTheExactDevice) {
  char path[] = "/data/local/tmp/source-identity-XXXXXX";
  int fd = mkstemp(path);
  ASSERT_GE(fd, 0);
  std::vector<uint8_t> page(getpagesize(), 0);
  ASSERT_EQ(write(fd, page.data(), page.size()), static_cast<ssize_t>(page.size()));
  ASSERT_FALSE(IsOverlayFile(fd));
  {
    MappedFile file;
    ASSERT_TRUE(file.Map(fd));
    const uint64_t device = file.record.mapping_device, inode = file.record.mapping_inode;
    EXPECT_EQ(device, uint64_t(file.st.st_dev));
    EXPECT_TRUE(MappedFileMatches(fd, file.st, device, inode, true));
    EXPECT_FALSE(MappedFileMatches(fd, file.st, device + 1, inode, true));
    EXPECT_FALSE(MappedFileMatches(fd, file.st, device, inode + 1, true));
    EXPECT_EQ(PersistentDevice(fd, file.st), uint64_t(file.st.st_dev));
  }
  unlink(path);
}

}  // namespace
}  // namespace berberis
