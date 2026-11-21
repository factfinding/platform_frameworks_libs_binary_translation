// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <fcntl.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "aot/format.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/mapped_aot.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {

// exit() runs static destructors while other threads keep translating: an
// app's own threads after System.exit(), or the background gear-up worker.
// The state those threads use must outlive the destructors. A destroyed
// mutex makes bionic abort ("FORTIFY: pthread_mutex_trylock called on a
// destroyed mutex", seen with g_aot_mutex), a destroyed map is a use after
// free. The child exits while a thread loops over the source lookup, the
// FileKey memo and the AOT lookup.
TEST(ExitTeardownTest, TranslationStateOutlivesStaticDestructors) {
  InitHostEntries();
  ASSERT_NE(TranslationCache::GetInstance(), nullptr);
  char path[] = "/data/local/tmp/exit-teardown-XXXXXX";
  const int fd = mkstemp(path);
  ASSERT_GE(fd, 0);
  std::vector<uint8_t> page(getpagesize(), 0);
  ASSERT_EQ(write(fd, page.data(), page.size()), static_cast<ssize_t>(page.size()));
  int output[2];
  ASSERT_EQ(pipe(output), 0);
  for (unsigned trial = 0; trial < 8; ++trial) {
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
      dup2(output[1], 2);
      void* map = mmap(nullptr, getpagesize(), PROT_READ | PROT_EXEC, MAP_PRIVATE, fd, 0);
      if (map == MAP_FAILED) _exit(3);
      const GuestAddr pc = ToGuestAddr(map);
      static std::atomic<bool> running{false};
      std::thread([pc, fd] {
        LiteTranslateParams params;
        params.enable_integer_ir = true;
        HotProfileRecord record;
        HostCodePiece code{};
        size_t coverage = 0;
        for (;;) {
          CaptureCodeSourceRecord(pc, 4, &record);
          aot::FileKey(fd, params);
          TryMappedAot(pc, params, &code, &coverage);
          running.store(true, std::memory_order_release);
        }
      }).detach();
      while (!running.load(std::memory_order_acquire)) sched_yield();
      exit(0);
    }
    int status = 0;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    EXPECT_TRUE(WIFEXITED(status) && WEXITSTATUS(status) == 0)
        << "trial " << trial << " " << status;
  }
  close(output[1]);
  std::string text;
  char buffer[4096];
  for (ssize_t n; (n = read(output[0], buffer, sizeof(buffer))) > 0;) text.append(buffer, n);
  close(output[0]);
  close(fd);
  unlink(path);
  EXPECT_EQ(text.find("destroyed"), std::string::npos) << text;
}

}  // namespace
}  // namespace berberis
