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

#include "gtest/gtest.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "berberis/guest_abi/guest_call.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/runtime/berberis.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"
#include "berberis/test_utils/guest_exec_region.h"

#include "digitalis_extra_egl_mesa_procs.h"

namespace berberis {
namespace {

using GLenum_t = uint32_t;
using GLuint_t = uint32_t;
using GLint_t = int32_t;
using GLsizei_t = int32_t;

int g_tag;
size_t g_count;
uint64_t g_received[8];

template <typename T>
uint64_t Widen(T value) {
  if constexpr (std::is_pointer_v<T>) {
    return reinterpret_cast<uintptr_t>(value);
  } else if constexpr (std::is_signed_v<T>) {
    return static_cast<uint64_t>(static_cast<int64_t>(value));
  } else {
    return static_cast<uint64_t>(value);
  }
}

// Stands for the host driver's entry point, declared with the gl.xml prototype.
// kTag keeps the instances apart even where two prototypes are the same.
template <int kTag, typename... Args>
void HostProc(Args... args) {
  g_tag = kTag;
  g_count = 0;
  ((g_received[g_count++] = Widen(args)), ...);
}

// What the guest leaves in x<index>: 32-bit parameters come with garbage in
// the upper half, which an ARM64 caller is free to leave there, and signed ones
// are negative.
template <typename T>
uint64_t GuestValue(size_t index) {
  if constexpr (std::is_pointer_v<T>) {
    return 0x0000'7f00'1234'5000ULL + index * 0x10;
  } else if constexpr (std::is_signed_v<T>) {
    return 0x5a5a'5a5a'ffff'fff0ULL + index;
  } else {
    return 0xa5a5'a5a5'0000'8d40ULL + index;
  }
}

// What the host procedure must receive for GuestValue<T>(index).
template <typename T>
uint64_t HostValue(size_t index) {
  if constexpr (std::is_pointer_v<T>) {
    return GuestValue<T>(index);
  } else {
    return Widen(static_cast<T>(GuestValue<T>(index)));
  }
}

// Guest code that tail-calls `target`, as a guest caller reaches the pointer
// eglGetProcAddress returned: ldr x16, 8; br x16; .quad target.
GuestAddr GuestTailCall(void (*target)()) {
  const uintptr_t address = reinterpret_cast<uintptr_t>(target);
  const uint32_t code[] = {
      0x58000050, 0xd61f0200, static_cast<uint32_t>(address), static_cast<uint32_t>(address >> 32)};
  return MakeGuestExecRegion(code);
}

// Wraps HostProc<kTag, Args...> with the table entry for `name`, calls it from
// guest code and checks every parameter arrives with its host width.
template <int kTag, typename... Args>
void ExpectGuestCallable(const char* name) {
  SCOPED_TRACE(name);
  const ExtraEglProc* proc = FindMesaEglProc(name);
  ASSERT_NE(proc, nullptr);
  EXPECT_STREQ(proc->name, name);

  void (*host_proc)(Args...) = HostProc<kTag, Args...>;
  proc->wrap(reinterpret_cast<HostCode>(host_proc), proc->name);
  EXPECT_EQ(UnwrapHostFunction(ToGuestAddr(reinterpret_cast<void*>(host_proc))),
            reinterpret_cast<void*>(host_proc));

  constexpr size_t kCount = sizeof...(Args);
  uint64_t guest[kCount];
  uint64_t expected[kCount];
  size_t index = 0;
  ((guest[index] = GuestValue<Args>(index), expected[index] = HostValue<Args>(index), ++index),
   ...);

  GuestCall call;
  for (size_t i = 0; i < kCount; ++i) {
    call.AddArgInt64(guest[i]);
  }
  g_tag = 0;
  g_count = 0;
  call.RunVoid(GuestTailCall(reinterpret_cast<void (*)()>(host_proc)));

  EXPECT_EQ(g_tag, kTag);
  ASSERT_EQ(g_count, kCount);
  for (size_t i = 0; i < kCount; ++i) {
    EXPECT_EQ(g_received[i], expected[i]) << "parameter " << i;
  }
}

class DigitalisExtraEglMesaProcsTest : public ::testing::Test {
 protected:
  void SetUp() override { InitBerberis(); }
};

TEST_F(DigitalisExtraEglMesaProcsTest, CoversOnlyTheMissingMesaProcs) {
  // Upstream marshals these itself; the table must not claim them.
  EXPECT_EQ(FindMesaEglProc("glRenderbufferStorageMultisample"), nullptr);
  EXPECT_EQ(FindMesaEglProc("glFramebufferTextureMultiviewOVR"), nullptr);
  EXPECT_EQ(FindMesaEglProc("glGetInteger64v"), nullptr);
  // ANGLE procs are not advertised by Mesa.
  EXPECT_EQ(FindMesaEglProc("glGetIntegervRobustANGLE"), nullptr);
  EXPECT_EQ(FindMesaEglProc(""), nullptr);
}

TEST_F(DigitalisExtraEglMesaProcsTest, AmdFramebufferMultisampleAdvanced) {
  // The call that crashed Taobao's UC WebView core.
  ExpectGuestCallable<1, GLenum_t, GLsizei_t, GLsizei_t, GLenum_t, GLsizei_t, GLsizei_t>(
      "glRenderbufferStorageMultisampleAdvancedAMD");
  ExpectGuestCallable<2, GLuint_t, GLsizei_t, GLsizei_t, GLenum_t, GLsizei_t, GLsizei_t>(
      "glNamedRenderbufferStorageMultisampleAdvancedAMD");
}

TEST_F(DigitalisExtraEglMesaProcsTest, ExtDisjointTimerQuery) {
  ExpectGuestCallable<3, GLenum_t, void*>("glGetInteger64vEXT");
}

TEST_F(DigitalisExtraEglMesaProcsTest, ExtTextureStorageCompression) {
  ExpectGuestCallable<4, GLenum_t, GLsizei_t, GLenum_t, GLsizei_t, GLsizei_t, const void*>(
      "glTexStorageAttribs2DEXT");
  ExpectGuestCallable<5,
                      GLenum_t,
                      GLsizei_t,
                      GLenum_t,
                      GLsizei_t,
                      GLsizei_t,
                      GLsizei_t,
                      const void*>("glTexStorageAttribs3DEXT");
}

TEST_F(DigitalisExtraEglMesaProcsTest, MesaFramebufferFlipY) {
  ExpectGuestCallable<6, GLenum_t, GLenum_t, GLint_t>("glFramebufferParameteriMESA");
  ExpectGuestCallable<7, GLenum_t, GLenum_t, void*>("glGetFramebufferParameterivMESA");
}

TEST_F(DigitalisExtraEglMesaProcsTest, NvTimelineSemaphore) {
  ExpectGuestCallable<8, GLsizei_t, void*>("glCreateSemaphoresNV");
  ExpectGuestCallable<9, GLuint_t, GLenum_t, void*>("glGetSemaphoreParameterivNV");
  ExpectGuestCallable<10, GLuint_t, GLenum_t, const void*>("glSemaphoreParameterivNV");
}

TEST_F(DigitalisExtraEglMesaProcsTest, OvrMultiview) {
  ExpectGuestCallable<11, GLuint_t, GLenum_t, GLuint_t, GLint_t, GLint_t, GLsizei_t>(
      "glNamedFramebufferTextureMultiviewOVR");
}

}  // namespace
}  // namespace berberis
