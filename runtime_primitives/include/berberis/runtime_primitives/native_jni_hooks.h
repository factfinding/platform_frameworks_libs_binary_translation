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

#ifndef BERBERIS_RUNTIME_PRIMITIVES_NATIVE_JNI_HOOKS_H_
#define BERBERIS_RUNTIME_PRIMITIVES_NATIVE_JNI_HOOKS_H_

#include <jni.h>
#include <stdarg.h>
#include "berberis/guest_state/guest_addr.h"

namespace berberis {
struct GuestJniHookCallbacks {
  GuestAddr (*guest_env)(JNIEnv*);
  const char* (*shorty)(JNIEnv*, jmethodID);
};

// Keep guest-installed function pointers separate from native JNI dispatch.
// Saved original entries keep their existing native-to-guest trampolines.
// The returned table is shared by guest JNIEnv objects for this host table.
const JNINativeInterface* IsolateGuestJniTable(const JNINativeInterface* host);

// Call only after registering the original JNI entry points as guest trampolines.
// Returns a process-lifetime, page-isolated table for guest-side mutations and
// installs a typed host dispatcher before exposing it to the guest.
const JNINativeInterface* PrepareGuestJniHookTable(const JNINativeInterface* host,
                                                   GuestJniHookCallbacks callbacks);

// Build an AAPCS64 va_list using stack slots (both register save areas exhausted).
void RunGuestJniVoidHook(GuestAddr target,
                         GuestAddr env,
                         jobject object,
                         jmethodID method,
                         const char* shorty,
                         va_list args);
}  // namespace berberis
#endif
