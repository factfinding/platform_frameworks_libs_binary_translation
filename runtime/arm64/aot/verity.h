// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_VERITY_H_
#define BERBERIS_RUNTIME_ARM64_AOT_VERITY_H_

#include <string>

namespace berberis::aot {
enum class VerityPolicy { kAuto, kOff, kInvalid };
enum class VerityResult { kEnabled, kUnsupported, kDisabled, kError };
VerityPolicy ParseVerityPolicy(const char* value);
VerityPolicy GetVerityPolicy();
bool IsVerityUnsupported(int error);
// fd must be read-only, with ALL writable descriptors closed before this call.
// Unsupported is a normal compatibility outcome; all other errors fail publication.
VerityResult EnableVerity(int fd, VerityPolicy policy, std::string* error);
// True only when the kernel confirms protection. Does not authenticate provenance.
bool MeasureVerity(int fd);
}  // namespace berberis::aot
#endif
