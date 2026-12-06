/*
 * Copyright (C) 2015 The Android Open Source Project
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

#ifndef BERBERIS_BASE_CONFIG_GLOBALS_H_
#define BERBERIS_BASE_CONFIG_GLOBALS_H_

#include <cstdint>
#include <string_view>

namespace berberis {

class ConfigStr {
 public:
  ConfigStr(const char* env_name, const char* prop_name);
  [[nodiscard]] const char* get() const { return value_; }

 private:
  const char* value_ = nullptr;
};

void SetMainExecutableRealPath(std::string_view path);
const char* GetMainExecutableRealPath();
const char** GetMainExecutableRealPathPointer();

void SetAppPackageName(std::string_view name);
const char* GetAppPackageName();

void SetAppPrivateDir(std::string_view name);
const char* GetAppPrivateDir();

// True in zygote, zygote64, webview_zygote and app zygotes (<process>_zygote),
// which can run guest code in their preload. Such a process must stay forkable:
// ART aborts the fork unless the process is single-threaded (checked before
// the native bridge's preZygoteFork callback), and the fork fails on open
// descriptors it does not recognize. So it starts no translator threads and
// keeps no cache or AOT files open; its children start them as usual.
bool InZygoteProcess();

const char* GetTracingConfig();

const char* GetTranslationModeConfig();

const char* GetJitThresholdConfig();

const char* GetProfilingConfig();
// True when `name` is one of the comma-separated entries of a
// berberis.profiling value (e.g. "com.a.b,com.c.d"). "1" is not special here.
bool ProfilingConfigSelects(const char* config, const char* name);

uintptr_t GetEntryPointOverride();

enum ConfigFlag {
  kTopByteIgnore,
  kDisableHeavyOptimizations,
  kDisableRegMap,
  kDisableAdjacentRegionsTranslation,
  kVerboseTranslation,
  kAccurateSigsegv,
  kDisableIntrinsicInlining,
  kMergeProfilesForSameModeRegions,
  kPrintTranslatedAddrs,
  kDeterministicTracing,
  kPrintIRs,
  kPrintIRsAsDot,
  kPrintCodePoolSize,
  // A convenience flag with no specific implied feature. Use it to conduct local experiments
  // without recompilation and without the need to add a new flag.
  kLocalExperiment,
  // A convenience flag which enables a custom platform capability.
  kPlatformCustomCPUCapability,
  kNumConfigFlags
};

[[nodiscard]] bool IsConfigFlagSet(ConfigFlag flag);

}  // namespace berberis

#endif  // BERBERIS_BASE_CONFIG_GLOBALS_H_
