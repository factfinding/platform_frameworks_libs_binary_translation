// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <dlfcn.h>
#include <unistd.h>

#include "berberis/guest_abi/guest_call.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/native_linker_bridge.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
TEST(NativeLinkerBridgeTest, NativeHandlesSymbolsAndErrors) {
  InitBerberis();
  ASSERT_TRUE(RegisterNativeLinkerBridge());
  ASSERT_TRUE(RegisterNativeLinkerBridge());
  void* open = dlsym(RTLD_DEFAULT, "__loader_dlopen");
  void* sym = dlsym(RTLD_DEFAULT, "__loader_dlsym");
  ASSERT_NE(open, nullptr);
  ASSERT_NE(sym, nullptr);
  GuestCall load;
  load.AddArgGuestAddr(ToGuestAddr("libc.so"));
  load.AddArgInt32(RTLD_NOW);
  load.AddArgGuestAddr(0);
  void* handle = ToHostAddr<void>(load.RunResGuestAddr(ToGuestAddr(open)));
  ASSERT_NE(handle, nullptr);
  GuestCall lookup;
  lookup.AddArgGuestAddr(ToGuestAddr(handle));
  lookup.AddArgGuestAddr(ToGuestAddr("getpid"));
  lookup.AddArgGuestAddr(0);
  EXPECT_EQ(lookup.RunResGuestAddr(ToGuestAddr(sym)), ToGuestAddr(dlsym(handle, "getpid")));
  GuestCall missing;
  missing.AddArgGuestAddr(ToGuestAddr(handle));
  missing.AddArgGuestAddr(ToGuestAddr("berberis_test_nonexistent_symbol_20260919"));
  missing.AddArgGuestAddr(0);
  EXPECT_EQ(missing.RunResGuestAddr(ToGuestAddr(sym)), 0u);
  EXPECT_NE(dlerror(), nullptr);
  EXPECT_EQ(dlclose(handle), 0);
}

TEST(NativeLinkerBridgeTest, SelinuxPredicateRetainsNativeResult) {
  InitBerberis();
  ASSERT_TRUE(RegisterNativeLinkerBridge());
  void* handle = dlopen("libselinux.so", RTLD_NOW);
  ASSERT_NE(handle, nullptr) << dlerror();
  auto expected = reinterpret_cast<int (*)()>(dlsym(handle, "is_selinux_enabled"));
  ASSERT_NE(expected, nullptr);
  void* sym = dlsym(RTLD_DEFAULT, "__loader_dlsym");
  GuestCall lookup;
  lookup.AddArgGuestAddr(ToGuestAddr(handle));
  lookup.AddArgGuestAddr(ToGuestAddr("is_selinux_enabled"));
  lookup.AddArgGuestAddr(0);
  auto target = lookup.RunResGuestAddr(ToGuestAddr(sym));
  ASSERT_EQ(target, ToGuestAddr(expected));
  const int native_result = expected();
  GuestCall invoke;
  EXPECT_EQ(static_cast<int32_t>(invoke.RunResInt32(target)), native_result);
  // Keep the registered function's library loaded for the process lifetime.
}
}  // namespace
}  // namespace berberis
