// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_PRIMITIVES_NATIVE_LINKER_BRIDGE_H_
#define BERBERIS_RUNTIME_PRIMITIVES_NATIVE_LINKER_BRIDGE_H_
namespace berberis {
// Register only audited native linker ABIs; preserve native handles, namespaces,
// errors and results. This does not make arbitrary dlsym results guest-callable.
bool RegisterNativeLinkerBridge();
}  // namespace berberis
#endif
