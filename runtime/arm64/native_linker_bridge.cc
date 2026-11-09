// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include "berberis/runtime_primitives/native_linker_bridge.h"

#include <dlfcn.h>
#include <cstring>
#include <mutex>

#include "berberis/base/tracing.h"
#include "berberis/guest_abi/function_wrappers.h"

namespace berberis {
namespace {
using LoaderOpen = void* (*)(const char*, int, const void*);
using LoaderSym = void* (*)(void*, const char*, const void*);

void TrampolineLoaderSym(HostCode callee, ThreadState* state) {
  auto [handle, name, caller] = GuestParamsValues<LoaderSym>(state);
  auto function = reinterpret_cast<LoaderSym>(const_cast<void*>(callee));
  void* symbol = function(handle, name, caller);
  if (symbol && strcmp(name, "is_selinux_enabled") == 0) {
    // Preserve the real host result, including errors; do not fabricate a
    // security/environment status. Other function signatures need an audit.
    WrapHostFunction(reinterpret_cast<int (*)()>(symbol), "is_selinux_enabled");
  }
  auto&& [result] = GuestReturnReference<LoaderSym>(state);
  result = symbol;
}
}  // namespace

bool RegisterNativeLinkerBridge() {
  static std::once_flag once;
  static bool registered = false;
  std::call_once(once, [] {
    auto open = reinterpret_cast<LoaderOpen>(dlsym(RTLD_DEFAULT, "__loader_dlopen"));
    auto sym = reinterpret_cast<LoaderSym>(dlsym(RTLD_DEFAULT, "__loader_dlsym"));
    if (!open || !sym) return;
    WrapHostFunction(open, "__loader_dlopen");
    WrapHostFunctionImpl(reinterpret_cast<HostCode>(sym), TrampolineLoaderSym, "__loader_dlsym");
    registered = true;
    TRACE_AND_ALOGI("Registered native linker dlopen/dlsym bridge");
  });
  return registered;
}
}  // namespace berberis
