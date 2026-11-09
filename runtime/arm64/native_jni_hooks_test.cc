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

#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <thread>
#include <vector>

#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_abi/guest_call.h"
#include "berberis/guest_abi/guest_params.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/native_jni_hooks.h"
#include "gtest/gtest.h"

namespace berberis {
namespace {
thread_local std::vector<uint64_t> received;
thread_local bool guest_called;
std::atomic<size_t> calls;

const char* Shorty(JNIEnv* env, jmethodID) {
  return static_cast<const char*>(env->functions->reserved1);
}
GuestAddr GuestEnv(JNIEnv* env) {
  return ToGuestAddr(env->functions->reserved0);
}
void Original(JNIEnv* env, jobject, jmethodID, va_list args) {
  received.clear();
  va_list copy;
  va_copy(copy, args);
  const char* s = Shorty(env, nullptr);
  for (++s; *s; ++s) {
    uint64_t value;
    if (*s == 'D' || *s == 'F') {
      double d = va_arg(copy, double);
      memcpy(&value, &d, 8);
    } else if (*s == 'J') {
      value = va_arg(copy, jlong);
    } else if (*s == 'L') {
      value = reinterpret_cast<uintptr_t>(va_arg(copy, jobject));
    } else {
      value = static_cast<int64_t>(va_arg(copy, int));
    }
    received.push_back(value);
  }
  va_end(copy);
  ++calls;
}
void OriginalTrampoline(HostCode, ProcessState* state) {
  auto [env, obj, method, va] = GuestParamsValues<void(JNIEnv*, jobject, jmethodID, void*)>(state);
  EXPECT_EQ(ToGuestAddr(env), GuestEnv(ToHostAddr(env)));
  EXPECT_EQ(obj, reinterpret_cast<jobject>(0x1234567890));
  EXPECT_EQ(method, reinterpret_cast<jmethodID>(0x9988776600));
  GuestVAListParams params(ToGuestAddr(va));
  received.clear();
  const char* s = Shorty(ToHostAddr(env), nullptr);
  for (++s; *s; ++s) {
    uint64_t value;
    if (*s == 'D' || *s == 'F') {
      double d = params.GetParam<double>();
      memcpy(&value, &d, 8);
    } else if (*s == 'J' || *s == 'L') {
      value = params.GetParam<uint64_t>();
    } else {
      value = static_cast<int64_t>(params.GetParam<int32_t>());
    }
    received.push_back(value);
  }
  guest_called = true;
  ++calls;
}
jclass OriginalFindClass(JNIEnv* env, const char* name) {
  EXPECT_EQ(env, env->functions->reserved2);
  EXPECT_STREQ(name, "clash/Probe");
  ++calls;
  return reinterpret_cast<jclass>(0x112233445566ULL);
}
void OriginalFindClassTrampoline(HostCode, ProcessState* state) {
  auto [guest_env, name] = GuestParamsValues<jclass(JNIEnv*, const char*)>(state);
  auto* env = static_cast<JNIEnv*>(ToHostAddr(guest_env)->functions->reserved2);
  // Match the real JNI trampoline: it resolves the host env, then rereads the
  // host table. The saved original must not redispatch an ARM64 guest hook.
  auto&& [result] = GuestReturnReference<jclass(JNIEnv*, const char*)>(state);
  result = env->functions->FindClass(env, name);
}
void Invoke(JNIEnv* env, ...) {
  va_list args;
  va_start(args, env);
  env->functions->CallVoidMethodV(env,
                                  reinterpret_cast<jobject>(0x1234567890),
                                  reinterpret_cast<jmethodID>(0x9988776600),
                                  args);
  va_end(args);
}
class NativeJniHooksTest : public ::testing::Test {
 protected:
  void SetUp() override {
    InitBerberis();
    page_size = getpagesize();
    // The registry and its tables are process-lifetime, just like ART tables.
    host = static_cast<JNINativeInterface*>(
        mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    ASSERT_NE(host, MAP_FAILED);
    host->CallVoidMethodV = Original;
    host->FindClass = OriginalFindClass;
    host->reserved2 = &host_env;
    WrapHostFunctionImpl(reinterpret_cast<HostCode>(OriginalFindClass),
                         OriginalFindClassTrampoline,
                         "test_original_FindClass");
    host->reserved0 = &guest_env;
    host->reserved1 = const_cast<char*>("V");
    host_env.functions = host;
    WrapHostFunctionImpl(
        reinterpret_cast<HostCode>(Original), OriginalTrampoline, "test_original_CallVoidMethodV");
    ASSERT_EQ(mprotect(host, page_size, PROT_READ), 0);
    guest = PrepareGuestJniHookTable(host, {GuestEnv, Shorty});
    guest_env.functions = guest;
    code = mmap(nullptr, page_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(code, MAP_FAILED);
    const uint32_t insns[] = {0x58000050, 0xd61f0200};  // ldr x16,+8; br x16
    memcpy(code, insns, sizeof(insns));
    auto original = Original;
    memcpy(static_cast<char*>(code) + 8, &original, sizeof(original));
    GuestMapShadow::GetInstance()->SetExecutable(ToGuestAddr(code), page_size);
    ASSERT_EQ(mprotect(code, page_size, PROT_READ), 0);  // Never host executable.
    guest_called = false;
    calls = 0;
  }
  void TearDown() override {
    GuestMapShadow::GetInstance()->ClearExecutable(ToGuestAddr(code), page_size);
    munmap(code, page_size);
  }
  void Hook() {
    __atomic_store_n(&const_cast<JNINativeInterface*>(guest)->CallVoidMethodV,
                     reinterpret_cast<decltype(host->CallVoidMethodV)>(code),
                     __ATOMIC_RELEASE);
  }
  void Signature(const char* s) {
    ASSERT_EQ(mprotect(host, page_size, PROT_READ | PROT_WRITE), 0);
    host->reserved1 = const_cast<char*>(s);
    const_cast<JNINativeInterface*>(guest)->reserved1 = const_cast<char*>(s);
    ASSERT_EQ(mprotect(host, page_size, PROT_READ), 0);
  }
  size_t page_size;
  JNINativeInterface* host;
  const JNINativeInterface* guest;
  JNIEnv host_env{}, guest_env{};
  void* code;
};

TEST_F(NativeJniHooksTest, GuestFindClassHookCanCallSavedOriginal) {
  auto* isolated = const_cast<JNINativeInterface*>(IsolateGuestJniTable(host));
  EXPECT_EQ(IsolateGuestJniTable(host), isolated);
  auto original = isolated->FindClass;
  ASSERT_EQ(mprotect(code, page_size, PROT_READ | PROT_WRITE), 0);
  memcpy(static_cast<char*>(code) + 8, &original, sizeof(original));
  ASSERT_EQ(mprotect(code, page_size, PROT_READ), 0);
  isolated->FindClass = reinterpret_cast<decltype(original)>(code);
  guest_env.functions = isolated;
  EXPECT_EQ(host->FindClass, OriginalFindClass);
  GuestCall call;
  call.AddArgGuestAddr(ToGuestAddr(&guest_env));
  call.AddArgGuestAddr(ToGuestAddr("clash/Probe"));
  EXPECT_EQ(call.RunResGuestAddr(ToGuestAddr(code)), 0x112233445566ULL);
  EXPECT_EQ(calls, 1u);
  EXPECT_EQ(host_env.FindClass("clash/Probe"), reinterpret_cast<jclass>(0x112233445566ULL));
  EXPECT_EQ(calls, 2u);
  isolated->FindClass = original;
}

TEST_F(NativeJniHooksTest, GuestTableMutationsStayIsolated) {
  auto* isolated = const_cast<JNINativeInterface*>(IsolateGuestJniTable(host));
  EXPECT_NE(isolated, host);
  EXPECT_EQ(isolated->GetVersion, host->GetVersion);
  isolated->reserved3 = reinterpret_cast<void*>(0x987654321ULL);
  EXPECT_NE(host->reserved3, isolated->reserved3);
  EXPECT_EQ(IsolateGuestJniTable(host)->reserved3, isolated->reserved3);
}

TEST_F(NativeJniHooksTest, IsolatedTableAndUnmodifiedForwarding) {
  EXPECT_NE(host, guest);
  EXPECT_EQ(guest->CallVoidMethodV, Original);
  EXPECT_NE(host->CallVoidMethodV, Original);
  EXPECT_EQ(PrepareGuestJniHookTable(host, {GuestEnv, Shorty}), guest);
  Invoke(&host_env);
  EXPECT_FALSE(guest_called);
  EXPECT_EQ(calls, 1u);
}
TEST_F(NativeJniHooksTest, ZeroArgumentHookRoundTrip) {
  auto dispatcher = host->CallVoidMethodV;
  Hook();
  EXPECT_EQ(host->CallVoidMethodV, dispatcher);
  Invoke(&host_env);
  EXPECT_TRUE(guest_called);
  EXPECT_TRUE(received.empty());
  EXPECT_EQ(calls, 1u);
}
TEST_F(NativeJniHooksTest, PromotedMixedArgumentsAndStackOverflow) {
  Signature("VZBCSIJFDLIIIIIIIIII");
  auto invoke = [&] {
    Invoke(&host_env,
           1,
           -128,
           65535,
           -32768,
           -1234567,
           jlong{0x123456789abcdef},
           double{1.25},
           double{-9876.5},
           reinterpret_cast<jobject>(0x778899aabb),
           0,
           1,
           2,
           3,
           4,
           5,
           6,
           7,
           8,
           9);
  };
  invoke();
  const auto expected = received;
  ASSERT_EQ(expected.size(), 19u);
  Hook();
  invoke();
  EXPECT_TRUE(guest_called);
  EXPECT_EQ(received, expected);
}
TEST_F(NativeJniHooksTest, RestoreOriginalAfterHook) {
  Hook();
  Invoke(&host_env);
  guest_called = false;
  __atomic_store_n(
      &const_cast<JNINativeInterface*>(guest)->CallVoidMethodV, Original, __ATOMIC_RELEASE);
  Invoke(&host_env);
  EXPECT_FALSE(guest_called);
  EXPECT_EQ(calls, 2u);
}
TEST_F(NativeJniHooksTest, ConcurrentHookPublicationKeepsHostDispatcher) {
  auto dispatcher = host->CallVoidMethodV;
  std::thread writer([&] {
    for (size_t i = 0; i < 1000; ++i) {
      Hook();
      __atomic_store_n(
          &const_cast<JNINativeInterface*>(guest)->CallVoidMethodV, Original, __ATOMIC_RELEASE);
    }
  });
  for (size_t i = 0; i < 1000; ++i) Invoke(&host_env);
  writer.join();
  EXPECT_EQ(host->CallVoidMethodV, dispatcher);
  EXPECT_EQ(calls, 1000u);
}
}  // namespace
}  // namespace berberis
