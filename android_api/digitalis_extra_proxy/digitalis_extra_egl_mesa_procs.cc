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

// GLES extension entry points that a Mesa driver can advertise but that the
// upstream libEGL proxy cannot make guest-callable. The upstream
// eglGetProcAddress trampoline returns NULL for them, while Chromium-based
// engines decide from GL_EXTENSIONS alone and call the pointer: UC's WebView
// core in Taobao jumped to address 0 through
// glRenderbufferStorageMultisampleAdvancedAMD, which radeonsi advertises.
//
// The list is every extension of Mesa's extensions_table.h with ES2 support,
// expanded with the gles2 commands gl.xml lists for it, minus the entries of the
// upstream kOpenGLTrampolines table (tests/gl-procs-20261211/ in the integration
// repository). Prototypes follow gl.xml. Pointer parameters marshal as void*:
// guest and host share the address space and the pointee layouts.

#if defined(__loongarch__)

#include "digitalis_extra_egl_mesa_procs.h"

#include <cstdint>
#include <cstring>

#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/runtime_primitives/host_code.h"

namespace berberis {
namespace {

using GLenum_t = uint32_t;
using GLuint_t = uint32_t;
using GLint_t = int32_t;
using GLsizei_t = int32_t;

template <typename FuncPtr>
void WrapAs(HostCode fn, const char* name) {
  WrapHostFunctionImpl(fn, GetTrampolineFunc<FuncPtr>(), name);
}

constexpr ExtraEglProc kMesaProcs[] = {
    // GL_AMD_framebuffer_multisample_advanced
    {"glNamedRenderbufferStorageMultisampleAdvancedAMD",
     WrapAs<void (*)(GLuint_t, GLsizei_t, GLsizei_t, GLenum_t, GLsizei_t, GLsizei_t)>},
    {"glRenderbufferStorageMultisampleAdvancedAMD",
     WrapAs<void (*)(GLenum_t, GLsizei_t, GLsizei_t, GLenum_t, GLsizei_t, GLsizei_t)>},

    // GL_EXT_disjoint_timer_query
    {"glGetInteger64vEXT", WrapAs<void (*)(GLenum_t, void*)>},

    // GL_EXT_texture_storage_compression
    {"glTexStorageAttribs2DEXT",
     WrapAs<void (*)(GLenum_t, GLsizei_t, GLenum_t, GLsizei_t, GLsizei_t, const void*)>},
    {"glTexStorageAttribs3DEXT",
     WrapAs<void (*)(GLenum_t, GLsizei_t, GLenum_t, GLsizei_t, GLsizei_t, GLsizei_t, const void*)>},

    // GL_MESA_framebuffer_flip_y
    {"glFramebufferParameteriMESA", WrapAs<void (*)(GLenum_t, GLenum_t, GLint_t)>},
    {"glGetFramebufferParameterivMESA", WrapAs<void (*)(GLenum_t, GLenum_t, void*)>},

    // GL_NV_timeline_semaphore
    {"glCreateSemaphoresNV", WrapAs<void (*)(GLsizei_t, void*)>},
    {"glGetSemaphoreParameterivNV", WrapAs<void (*)(GLuint_t, GLenum_t, void*)>},
    {"glSemaphoreParameterivNV", WrapAs<void (*)(GLuint_t, GLenum_t, const void*)>},

    // GL_OVR_multiview (the named variant comes with direct state access)
    {"glNamedFramebufferTextureMultiviewOVR",
     WrapAs<void (*)(GLuint_t, GLenum_t, GLuint_t, GLint_t, GLint_t, GLsizei_t)>},
};

}  // namespace

const ExtraEglProc* FindMesaEglProc(const char* name) {
  for (const auto& proc : kMesaProcs) {
    if (strcmp(proc.name, name) == 0) {
      return &proc;
    }
  }
  return nullptr;
}

}  // namespace berberis

#endif  // defined(__loongarch__)
