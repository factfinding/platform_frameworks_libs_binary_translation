/*
 * Copyright (C) 2026 The Android Open Source Project
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <elf.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>
#include <string>

#include "berberis/kernel_api/arm64_linker_view.h"
#include "berberis/kernel_api/open_emulation.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

TEST(GuestLinkerView, ReadOnlyAliasIsExactAndPreservesHostPaths) {
  EXPECT_STREQ(Arm64LinkerReadPath("/system/bin/linker64", O_RDONLY | O_CLOEXEC),
               "/system/bin/arm64/linker64");
  for (auto path : {"/apex/com.android.runtime/bin/linker64",
                    "/system/bin/arm64/linker64",
                    "/data/local/tmp/linker64",
                    "/system/bin/linker64.backup",
                    "linker64",
                    ""}) {
    EXPECT_EQ(Arm64LinkerReadPath(path, O_RDONLY), nullptr) << path;
    EXPECT_EQ(Arm64LinkerMapsPath(path),
              std::string_view(path) == kArm64LinkerPath ? kGuestSystemLinkerPath : nullptr);
  }
  EXPECT_EQ(Arm64LinkerMapsPath("/system/bin/arm64/linker64 (deleted)"), nullptr);
}

TEST(GuestLinkerView, DoesNotRedirectMutationOrPathOperations) {
  for (int flags :
       {O_WRONLY, O_RDWR, O_CREAT, O_TRUNC, O_APPEND, O_NOFOLLOW, O_DIRECTORY, O_PATH}) {
    EXPECT_EQ(Arm64LinkerReadPath(kGuestSystemLinkerPath, flags), nullptr) << flags;
  }
}

TEST(GuestLinkerView, CanonicalReadUsesGuestElfAndLeavesHostOpenUnchanged) {
  int actual = open(kArm64LinkerPath, O_RDONLY | O_CLOEXEC);
  ASSERT_GE(actual, 0);
  struct stat expected{};
  ASSERT_EQ(fstat(actual, &expected), 0);
  close(actual);

  int guest =
      OpenatForGuest(AT_FDCWD, kGuestSystemLinkerPath, ToGuestOpenFlags(O_RDONLY | O_CLOEXEC), 0);
  ASSERT_GE(guest, 0);
  struct stat observed{};
  Elf64_Ehdr elf{};
  EXPECT_EQ(fstat(guest, &observed), 0);
  EXPECT_EQ(read(guest, &elf, sizeof(elf)), static_cast<ssize_t>(sizeof(elf)));
  close(guest);
  EXPECT_EQ(observed.st_dev, expected.st_dev);
  EXPECT_EQ(observed.st_ino, expected.st_ino);
  EXPECT_EQ(elf.e_machine, EM_AARCH64);

  int host = open(kGuestSystemLinkerPath, O_RDONLY | O_CLOEXEC);
  ASSERT_GE(host, 0);
  EXPECT_EQ(read(host, &elf, sizeof(elf)), static_cast<ssize_t>(sizeof(elf)));
  close(host);
  EXPECT_EQ(elf.e_machine, EM_LOONGARCH);
}

TEST(GuestLinkerView, MapsAliasRetainsTheGuestAddressAndFileOffset) {
  int fd = open(kArm64LinkerPath, O_RDONLY | O_CLOEXEC);
  ASSERT_GE(fd, 0);
  size_t size = getpagesize();
  void* mapping = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  ASSERT_NE(mapping, MAP_FAILED);

  int maps = OpenatForGuest(AT_FDCWD, "/proc/self/maps", ToGuestOpenFlags(O_RDONLY), 0);
  ASSERT_GE(maps, 0);
  std::string content;
  char buf[4096];
  ssize_t count;
  while ((count = read(maps, buf, sizeof(buf))) > 0) {
    content.append(buf, count);
  }
  EXPECT_EQ(count, 0);
  CloseEmulatedProcSelfMapsFileDescriptor(maps);
  close(maps);

  char prefix[64];
  snprintf(prefix, sizeof(prefix), "%lx-", reinterpret_cast<uintptr_t>(mapping));
  size_t start = content.find(prefix);
  EXPECT_NE(start, std::string::npos);
  if (start != std::string::npos) {
    auto line = content.substr(start, content.find('\n', start) - start);
    EXPECT_NE(line.find("r--p 00000000"), std::string::npos) << line;
    EXPECT_NE(line.find(kGuestSystemLinkerPath), std::string::npos) << line;
    EXPECT_EQ(line.find(kArm64LinkerPath), std::string::npos) << line;
  }
  EXPECT_NE(content.find("/apex/com.android.runtime/bin/linker64"), std::string::npos);
  munmap(mapping, size);
}

// The guest /proc/cpuinfo features equal the guest AT_HWCAP
// (guest_loader_arch.cc): only features the translator executes correctly and
// natively. FP16, RDM, LRCPC, DC CVAP and CPUID are not advertised
// (tests/cpu-features-20261117 in the integration repository).
TEST(GuestCpuinfoTest, FeaturesMatchTheTranslatedSurface) {
  const std::string text = FormatGuestCpuinfo(2);
  EXPECT_NE(text.find("Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics asimddp\n"),
            std::string::npos)
      << text;
  for (const char* absent : {" fphp", " asimdhp", " cpuid", " asimdrdm", " lrcpc", " dcpop"})
    EXPECT_EQ(text.find(absent), std::string::npos) << absent;
  EXPECT_NE(text.find("processor\t: 1\n"), std::string::npos);
  EXPECT_EQ(text.find("processor\t: 2\n"), std::string::npos);
}

}  // namespace
}  // namespace berberis
