// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "selinux.h"

#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <string>
#include "gtest/gtest.h"

namespace berberis::aot {
namespace {
int MissingEnforce() {
  return -ENOENT;
}
int NoFilesystem() {
  return 0;
}
int RegisteredFilesystem() {
  return 1;
}
int UnexpectedProbe() {
  ADD_FAILURE() << "A readable enforce file or a hard error needs no fallback probe";
  return 0;
}
}  // namespace

TEST(AotSelinuxTest, ParsesBothGlobalModes) {
  EXPECT_EQ(detail::ParseEnforce("0"), 0);
  EXPECT_EQ(detail::ParseEnforce("1\n"), 1);
  EXPECT_EQ(detail::ParseEnforce(" \t0\r\n"), 0);
}
TEST(AotSelinuxTest, MalformedModeIsNeverReportedDisabled) {
  for (const char* text : {"", "\n", "2", "-1", "10", "1 junk", "0 1"})
    EXPECT_EQ(detail::ParseEnforce(text), -EINVAL) << text;
  EXPECT_EQ(detail::ParseEnforce(std::string_view("0\0", 2)), -EINVAL);
  EXPECT_EQ(detail::ParseEnforce(std::string_view("1\0junk", 6)), -EINVAL);
}
TEST(AotSelinuxTest, MatchesExactFilesystemName) {
  EXPECT_TRUE(detail::HasSelinuxFs("nodev\tproc\nnodev\tselinuxfs\n\text4\n"));
  EXPECT_TRUE(detail::HasSelinuxFs("nodev selinuxfs"));
  EXPECT_FALSE(detail::HasSelinuxFs("nodev\tproc\n\text4\n"));
  EXPECT_FALSE(detail::HasSelinuxFs("nodev notselinuxfs\nnodev selinuxfs_backup\n"));
}
TEST(AotSelinuxTest, DisabledRequiresConfirmedAbsence) {
  auto status = detail::DetectSelinuxStatus({MissingEnforce, NoFilesystem});
  EXPECT_EQ(status.mode, SelinuxMode::kDisabled);
  EXPECT_EQ(status.error, 0);
}
TEST(AotSelinuxTest, HiddenOrUnmountedSelinuxFsIsUnknown) {
  auto status = detail::DetectSelinuxStatus({MissingEnforce, RegisteredFilesystem});
  EXPECT_EQ(status.mode, SelinuxMode::kUnknown);
  EXPECT_EQ(status.error, ENOENT);
}
TEST(AotSelinuxTest, PermissiveAndEnforcingUseTheReadableKernelValue) {
  auto permissive = detail::DetectSelinuxStatus({[] { return 0; }, UnexpectedProbe});
  auto enforcing = detail::DetectSelinuxStatus({[] { return 1; }, UnexpectedProbe});
  EXPECT_EQ(permissive.mode, SelinuxMode::kPermissive);
  EXPECT_EQ(enforcing.mode, SelinuxMode::kEnforcing);
  EXPECT_EQ(permissive.error, 0);
  EXPECT_EQ(enforcing.error, 0);
}
TEST(AotSelinuxTest, PermissionDenialIsNotLackOfSupport) {
  auto read_denied = detail::DetectSelinuxStatus({[] { return -EACCES; }, UnexpectedProbe});
  auto operation_denied = detail::DetectSelinuxStatus({[] { return -EPERM; }, UnexpectedProbe});
  EXPECT_EQ(read_denied.mode, SelinuxMode::kUnknown);
  EXPECT_EQ(read_denied.error, EACCES);
  EXPECT_EQ(operation_denied.mode, SelinuxMode::kUnknown);
  EXPECT_EQ(operation_denied.error, EPERM);
}
TEST(AotSelinuxTest, IoAndParseFailuresAreUnknown) {
  auto io = detail::DetectSelinuxStatus({[] { return -EIO; }, UnexpectedProbe});
  auto invalid = detail::DetectSelinuxStatus({[] { return -EINVAL; }, UnexpectedProbe});
  auto unexpected = detail::DetectSelinuxStatus({[] { return 2; }, UnexpectedProbe});
  EXPECT_EQ(io.mode, SelinuxMode::kUnknown);
  EXPECT_EQ(io.error, EIO);
  EXPECT_EQ(invalid.mode, SelinuxMode::kUnknown);
  EXPECT_EQ(invalid.error, EINVAL);
  EXPECT_EQ(unexpected.mode, SelinuxMode::kUnknown);
}
TEST(AotSelinuxTest, InaccessibleRegistryDoesNotMeanDisabled) {
  auto denied = detail::DetectSelinuxStatus({MissingEnforce, [] { return -EACCES; }});
  auto missing = detail::DetectSelinuxStatus({MissingEnforce, [] { return -ENOENT; }});
  auto empty = detail::DetectSelinuxStatus({MissingEnforce, [] { return -ENODATA; }});
  EXPECT_EQ(denied.mode, SelinuxMode::kUnknown);
  EXPECT_EQ(denied.error, EACCES);
  EXPECT_EQ(missing.mode, SelinuxMode::kUnknown);
  EXPECT_EQ(empty.mode, SelinuxMode::kUnknown);
}
TEST(AotSelinuxTest, ProbeDoesNotCacheAFormerModeOrAlterErrno) {
  static int current;
  detail::SelinuxProbe probe{[] {
                               errno = EIO;
                               return current;
                             },
                             UnexpectedProbe};
  errno = E2BIG;
  current = 0;
  EXPECT_EQ(detail::DetectSelinuxStatus(probe).mode, SelinuxMode::kPermissive);
  EXPECT_EQ(errno, E2BIG);
  current = 1;
  EXPECT_EQ(detail::DetectSelinuxStatus(probe).mode, SelinuxMode::kEnforcing);
  EXPECT_EQ(errno, E2BIG);
}
TEST(AotSelinuxTest, LogsDescribeGlobalObservationWithoutPromisingDomainEnforcement) {
  for (auto mode : {SelinuxMode::kDisabled,
                    SelinuxMode::kPermissive,
                    SelinuxMode::kEnforcing,
                    SelinuxMode::kUnknown}) {
    auto message = FormatSelinuxStatus("worker", {mode, mode == SelinuxMode::kUnknown ? EIO : 0});
    EXPECT_NE(message.find(std::string("selinux=") + SelinuxModeName(mode)), std::string::npos);
    EXPECT_NE(message.find("scope=global policy=follow-system mode_change=never role=worker"),
              std::string::npos);
    if (mode == SelinuxMode::kUnknown)
      EXPECT_NE(message.find("detect_errno=" + std::to_string(EIO)), std::string::npos);
  }
}
TEST(AotSelinuxTest, LiveProbeAndStartupLogPreserveErrno) {
  errno = E2BIG;
  auto status = DetectSelinuxStatus();
  EXPECT_EQ(errno, E2BIG);
  EXPECT_NE(std::string(SelinuxModeName(status.mode)), "");
  testing::internal::CaptureStderr();
  LogSelinuxStatus("test", true);
  EXPECT_EQ(errno, E2BIG);
  auto message = testing::internal::GetCapturedStderr();
  EXPECT_NE(message.find("policy=follow-system mode_change=never role=test"), std::string::npos);
}
TEST(AotSelinuxTest, AccessFailureLogsAreBoundedAndDoNotClaimSelinuxCausedIt) {
  testing::internal::CaptureStderr();
  // Each child has a fresh logging budget even if the parent logged already.
  // This also makes repeated/shuffled suite execution independent of globals.
  pid_t child = fork();
  if (!child) {
    errno = E2BIG;
    LogAotAccessFailure(AotAccessOperation::kSystemConnect, ENOENT);
    LogAotAccessFailure(AotAccessOperation::kSystemConnect, EACCES);
    LogAotAccessFailure(AotAccessOperation::kSystemConnect, EPERM);
    _exit(errno == E2BIG ? 0 : 1);
  }
  int status = 0;
  pid_t waited = child > 0 ? waitpid(child, &status, 0) : -1;
  auto message = testing::internal::GetCapturedStderr();
  ASSERT_GT(child, 0);
  ASSERT_EQ(waited, child);
  ASSERT_TRUE(WIFEXITED(status));
  EXPECT_EQ(WEXITSTATUS(status), 0);
  EXPECT_NE(message.find("operation=system-connect errno=" + std::to_string(EACCES)),
            std::string::npos);
  EXPECT_NE(message.find("fallback=jit cause=access-denied"), std::string::npos);
  EXPECT_EQ(message.find("berberis-aot:", message.find("berberis-aot:") + 1), std::string::npos);
  EXPECT_EQ(message.find("cause=selinux"), std::string::npos);
}
}  // namespace berberis::aot
