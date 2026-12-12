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

#ifndef BERBERIS_ANDROID_API_DIGITALIS_EXTRA_PROXY_DIGITALIS_EXTRA_EGL_MESA_PROCS_H_
#define BERBERIS_ANDROID_API_DIGITALIS_EXTRA_PROXY_DIGITALIS_EXTRA_EGL_MESA_PROCS_H_

#include "berberis/runtime_primitives/host_code.h"

namespace berberis {

// A GLES entry point that eglGetProcAddress can return and the upstream libEGL
// proxy cannot make guest-callable.
struct ExtraEglProc {
  const char* name;
  // Makes `fn`, the host driver's entry point for `name`, callable from guest
  // code with the entry point's exact signature.
  void (*wrap)(HostCode fn, const char* name);
};

// Returns the entry for `name` if it belongs to a GLES extension that a Mesa
// driver can advertise and the upstream proxy has no trampoline for it, or
// nullptr otherwise.
const ExtraEglProc* FindMesaEglProc(const char* name);

}  // namespace berberis

#endif  // BERBERIS_ANDROID_API_DIGITALIS_EXTRA_PROXY_DIGITALIS_EXTRA_EGL_MESA_PROCS_H_
