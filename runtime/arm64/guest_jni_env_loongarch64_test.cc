// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include <jni.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdint>

#include "berberis/guest_abi/guest_type.h"
#include "berberis/jni/jni_trampolines.h"
#include "berberis/runtime/berberis.h"
#include "gtest/gtest.h"

namespace berberis {

// jni_trampolines.cc refers to the native bridge's shorty lookup; these tests
// never call a JNI method through it.
const char* GetJMethodShorty(JNIEnv*, jmethodID) {
  return nullptr;
}

namespace {

// The members that ART's JNIEnvExt and JavaVMExt start with
// (art/runtime/jni/jni_env_ext.h, java_vm_ext.h).
struct FakeJniEnvExt {
  const JNINativeInterface* functions;
  void* self;
  void* vm;
  uint64_t locals[4];
};

struct FakeJavaVmExt {
  const JNIInvokeInterface* functions;
  void* runtime;
};

jint DetachedGetEnv(JavaVM*, void** env, jint) {
  *env = nullptr;
  return JNI_EDETACHED;
}

// Null entries are not wrapped. GetEnv answers the hidden API exemption, which
// gives up without an env.
JNINativeInterface g_table{};
JNIInvokeInterface g_invoke{};

const void* Word(const void* object, int index) {
  return static_cast<const void* const*>(object)[index];
}

void Isolated(void (*body)()) {
  pid_t pid = fork();
  ASSERT_GE(pid, 0);
  if (!pid) {
    alarm(20);
    InitBerberis();
    body();
    _exit(::testing::Test::HasFailure() ? 1 : 0);
  }
  int status = 0;
  ASSERT_EQ(waitpid(pid, &status, 0), pid);
  ASSERT_TRUE(WIFEXITED(status)) << "child status=" << status;
  EXPECT_EQ(WEXITSTATUS(status), 0);
}

// Protection SDKs read env->self_, env->vm_ and vm->runtime_ directly, as on a
// device where the guest gets ART's own objects.
TEST(GuestJniEnvTest, GuestCopiesCarryArtMembers) {
  Isolated([] {
    g_invoke.GetEnv = DetachedGetEnv;
    FakeJavaVmExt host_vm{&g_invoke, reinterpret_cast<void*>(0x7000002000)};
    FakeJniEnvExt early{&g_table, reinterpret_cast<void*>(0x7000001000), &host_vm, {}};
    FakeJniEnvExt late{&g_table, reinterpret_cast<void*>(0x7000003000), &host_vm, {}};

    // An env copied before the JavaVM is known names the host JavaVM.
    auto early_guest = ToGuestJNIEnv(reinterpret_cast<JNIEnv*>(&early));
    JNIEnv* early_copy = ToHostAddr(early_guest);
    ASSERT_NE(early_copy, reinterpret_cast<JNIEnv*>(&early));
    EXPECT_EQ(Word(early_copy, 0), &g_table);
    EXPECT_EQ(Word(early_copy, 1), early.self);
    EXPECT_EQ(Word(early_copy, 2), &host_vm);

    auto guest_vm = ToGuestJavaVM(reinterpret_cast<JavaVM*>(&host_vm));
    JavaVM* vm_copy = ToHostAddr(guest_vm);
    ASSERT_NE(vm_copy, reinterpret_cast<JavaVM*>(&host_vm));
    EXPECT_EQ(Word(vm_copy, 0), &g_invoke);
    EXPECT_EQ(Word(vm_copy, 1), host_vm.runtime);
    // From then on it names the guest JavaVM, as GetJavaVM reports it.
    EXPECT_EQ(Word(early_copy, 2), vm_copy);

    auto late_guest = ToGuestJNIEnv(reinterpret_cast<JNIEnv*>(&late));
    JNIEnv* late_copy = ToHostAddr(late_guest);
    EXPECT_EQ(Word(late_copy, 1), late.self);
    EXPECT_EQ(Word(late_copy, 2), vm_copy);

    EXPECT_EQ(ToHostAddr(ToGuestJNIEnv(reinterpret_cast<JNIEnv*>(&early))), early_copy);
    EXPECT_EQ(ToHostJNIEnv(early_guest), reinterpret_cast<JNIEnv*>(&early));
    EXPECT_EQ(ToHostJNIEnv(late_guest), reinterpret_cast<JNIEnv*>(&late));
    EXPECT_EQ(ToHostJavaVM(guest_vm), reinterpret_cast<JavaVM*>(&host_vm));
  });
}

}  // namespace

}  // namespace berberis
