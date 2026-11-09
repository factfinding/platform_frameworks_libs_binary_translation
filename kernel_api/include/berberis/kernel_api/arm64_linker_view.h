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

#ifndef BERBERIS_KERNEL_API_ARM64_LINKER_VIEW_H_
#define BERBERIS_KERNEL_API_ARM64_LINKER_VIEW_H_

#include <fcntl.h>

#include <string_view>

namespace berberis {

inline constexpr char kArm64LinkerPath[] = "/system/bin/arm64/linker64";
inline constexpr char kGuestSystemLinkerPath[] = "/system/bin/linker64";

// Keep the guest's conventional linker name consistent between maps and file
// reads. Custom loaders inspect both to locate their own soinfo and publish
// unpacked symbols. Mixing the host ELF with guest mappings loses those symbols.
// The native APEX linker remains visible under its actual path: some guests
// deliberately inspect host libraries, and must still be able to do so.
inline const char* Arm64LinkerMapsPath(std::string_view path) {
  return path == kArm64LinkerPath ? kGuestSystemLinkerPath : nullptr;
}

inline const char* Arm64LinkerReadPath(std::string_view path, int host_flags) {
  if ((host_flags & O_ACCMODE) != O_RDONLY ||
      (host_flags & (O_CREAT | O_TRUNC | O_APPEND | O_NOFOLLOW | O_DIRECTORY | O_PATH))) {
    return nullptr;
  }
  return path == kGuestSystemLinkerPath ? kArm64LinkerPath : nullptr;
}

}  // namespace berberis

#endif  // BERBERIS_KERNEL_API_ARM64_LINKER_VIEW_H_
