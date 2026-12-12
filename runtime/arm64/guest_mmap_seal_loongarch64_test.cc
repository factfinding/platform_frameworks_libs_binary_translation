// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <fcntl.h>
#include <linux/memfd.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>

#include "android-base/file.h"
#include "android-base/unique_fd.h"
#include "berberis/kernel_api/sys_mman_emulation.h"
#include "gtest/gtest.h"

namespace berberis {

namespace {

size_t PageSize() {
  return static_cast<size_t>(sysconf(_SC_PAGESIZE));
}

// An ashmem region as libcutils creates it without /dev/ashmem
// (memfd_create_region), made read-only as memfd_set_prot_region(PROT_READ) does.
android::base::unique_fd MakeMemfdRegion(bool read_only) {
  android::base::unique_fd fd(static_cast<int>(
      syscall(__NR_memfd_create, "berberis-ashmem-test", MFD_CLOEXEC | MFD_ALLOW_SEALING)));
  if (fd.get() < 0 || ftruncate(fd.get(), PageSize()) != 0 ||
      fcntl(fd.get(), F_ADD_SEALS, F_SEAL_GROW | F_SEAL_SHRINK) != 0 ||
      (read_only && fcntl(fd.get(), F_ADD_SEALS, F_SEAL_FUTURE_WRITE) != 0)) {
    return {};
  }
  return fd;
}

// Maps one page through the guest mmap path. Returns 0 on success, else errno.
int GuestMapErrno(int prot, int flags, int fd) {
  errno = 0;
  void* p = MmapForGuest(nullptr, PageSize(), prot, flags, fd, 0);
  if (p == MAP_FAILED) {
    return errno;
  }
  EXPECT_EQ(MunmapForGuest(p, PageSize()), 0);
  return 0;
}

TEST(GuestMmapSealTest, ReadOnlyMemfdRegionRefusesWritableMappings) {
  android::base::unique_fd fd = MakeMemfdRegion(/*read_only=*/true);
  ASSERT_GE(fd.get(), 0);

  // The host kernel maps a write-sealed memfd privately writable, so without
  // the check the guest would get this mapping too.
  void* host = mmap(nullptr, PageSize(), PROT_READ | PROT_WRITE, MAP_PRIVATE, fd.get(), 0);
  ASSERT_NE(host, MAP_FAILED);
  munmap(host, PageSize());

  // UC's WebView core (libwebviewuc.so) tests read-only regions this way.
  EXPECT_EQ(GuestMapErrno(PROT_READ | PROT_WRITE, MAP_PRIVATE, fd.get()), EPERM);
  EXPECT_EQ(GuestMapErrno(PROT_WRITE, MAP_PRIVATE, fd.get()), EPERM);
  EXPECT_EQ(GuestMapErrno(PROT_READ | PROT_WRITE, MAP_SHARED, fd.get()), EPERM);
  EXPECT_EQ(GuestMapErrno(PROT_READ, MAP_SHARED, fd.get()), 0);
  EXPECT_EQ(GuestMapErrno(PROT_READ, MAP_PRIVATE, fd.get()), 0);
}

TEST(GuestMmapSealTest, WritableFilesStillMapWritable) {
  android::base::unique_fd region = MakeMemfdRegion(/*read_only=*/false);
  ASSERT_GE(region.get(), 0);
  EXPECT_EQ(GuestMapErrno(PROT_READ | PROT_WRITE, MAP_PRIVATE, region.get()), 0);
  EXPECT_EQ(GuestMapErrno(PROT_READ | PROT_WRITE, MAP_SHARED, region.get()), 0);

  // F_GET_SEALS reports F_SEAL_SEAL for a memfd without MFD_ALLOW_SEALING.
  android::base::unique_fd unsealable(
      static_cast<int>(syscall(__NR_memfd_create, "berberis-memfd-test", MFD_CLOEXEC)));
  ASSERT_GE(unsealable.get(), 0);
  ASSERT_EQ(ftruncate(unsealable.get(), PageSize()), 0);
  EXPECT_EQ(GuestMapErrno(PROT_READ | PROT_WRITE, MAP_SHARED, unsealable.get()), 0);

  // F_GET_SEALS fails with EINVAL for a file that is not a memfd.
  TemporaryFile file;
  ASSERT_GE(file.fd, 0);
  ASSERT_EQ(ftruncate(file.fd, PageSize()), 0);
  EXPECT_EQ(GuestMapErrno(PROT_READ | PROT_WRITE, MAP_SHARED, file.fd), 0);
  EXPECT_EQ(GuestMapErrno(PROT_READ | PROT_WRITE, MAP_PRIVATE, file.fd), 0);
}

}  // namespace

}  // namespace berberis
