// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "verity.h"
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>
#include "gtest/gtest.h"
#include "system_service.h"

namespace berberis::aot {
TEST(AotVerityTest, AutoIsDefaultAndOffDoesNotTouchTheKernel) {
  EXPECT_EQ(ParseVerityPolicy(nullptr), VerityPolicy::kAuto);
  EXPECT_EQ(ParseVerityPolicy(""), VerityPolicy::kAuto);
  EXPECT_EQ(ParseVerityPolicy("auto"), VerityPolicy::kAuto);
  EXPECT_EQ(ParseVerityPolicy("off"), VerityPolicy::kOff);
  EXPECT_EQ(ParseVerityPolicy("typo"), VerityPolicy::kInvalid);
  std::string error;
  EXPECT_EQ(EnableVerity(-1, VerityPolicy::kOff, &error), VerityResult::kDisabled);
  EXPECT_EQ(EnableVerity(-1, VerityPolicy::kAuto, &error), VerityResult::kError);
  EXPECT_FALSE(error.empty());
}
TEST(AotVerityTest, OnlyLackOfSupportPermitsCompatibilityFallback) {
  for (int failure : {ENOSYS, ENOTTY, EOPNOTSUPP}) EXPECT_TRUE(IsVerityUnsupported(failure));
  for (int failure : {EIO, EPERM, EACCES, EINVAL, EKEYREJECTED, ENOSPC, ETXTBSY})
    EXPECT_FALSE(IsVerityUnsupported(failure));
}
TEST(AotVerityTest, AutoWorksOnTheActualFilesystemOrReportsUnsupported) {
  const char* directory = getenv("BERBERIS_AOT_TEST_DIRECTORY");
  std::string path = std::string(directory ? directory : "/data/local/tmp") + "/aot-verity-XXXXXX";
  int writable = mkstemp(path.data());
  ASSERT_GE(writable, 0);
  EXPECT_EQ(write(writable, "test", 4), 4);
  EXPECT_EQ(fsync(writable), 0);
  close(writable);
  int readonly = open(path.c_str(), O_RDONLY | O_CLOEXEC);
  ASSERT_GE(readonly, 0);
  std::string error;
  auto result = EnableVerity(readonly, VerityPolicy::kAuto, &error);
  EXPECT_TRUE(result == VerityResult::kEnabled || result == VerityResult::kUnsupported) << error;
  if (getenv("BERBERIS_AOT_TEST_REQUIRE_VERITY"))
    EXPECT_EQ(result, VerityResult::kEnabled) << error;
  if (result == VerityResult::kEnabled) {
    EXPECT_TRUE(MeasureVerity(readonly));
    int denied = open(path.c_str(), O_WRONLY | O_CLOEXEC);
    EXPECT_EQ(denied, -1);
    if (denied >= 0) close(denied);
  }
  char value[4];
  EXPECT_EQ(pread(readonly, value, sizeof(value), 0), 4);
  EXPECT_EQ(memcmp(value, "test", 4), 0);
  close(readonly);
  EXPECT_EQ(unlink(path.c_str()), 0);
}
TEST(AotTransportTest, TruncatedPacketsCloseReceivedDescriptors) {
  int sockets[2];
  ASSERT_EQ(socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0, sockets), 0);
  int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  SystemRequest request;
  ASSERT_TRUE(SendDescriptor(sockets[0], &request, sizeof(request), fd));
  uint64_t truncated;
  int received = -1;
  EXPECT_FALSE(ReceiveDescriptor(sockets[1], &truncated, sizeof(truncated), &received));
  EXPECT_EQ(received, -1);
  ASSERT_TRUE(SendDescriptor(sockets[0], &request, sizeof(request), fd));
  EXPECT_TRUE(ReceiveDescriptor(sockets[1], &request, sizeof(request), &received));
  EXPECT_GE(received, 0);
  if (received >= 0) {
    EXPECT_NE(fcntl(received, F_GETFD) & FD_CLOEXEC, 0);
    close(received);
  }
  close(fd);
  close(sockets[0]);
  close(sockets[1]);
}
}  // namespace berberis::aot
