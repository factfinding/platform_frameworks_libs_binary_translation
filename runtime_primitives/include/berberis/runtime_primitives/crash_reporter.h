/*
 * Copyright (C) 2023 The Android Open Source Project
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

#ifndef BERBERIS_RUNTIME_PRIMITIVES_CRASH_REPORTER_H_
#define BERBERIS_RUNTIME_PRIMITIVES_CRASH_REPORTER_H_

#include <csignal>

namespace berberis {

void InitCrashReporter();
void HandleFatalSignal(int sig, siginfo_t* info, void* context);

// A recovery HandleFatalSignal tries for a kernel-originated NULL-page
// SIGSEGV/SIGBUS before it reports the crash: returns true when it has pointed
// 'context' at recovery code. Guest signal handling sets it (only it can find
// the current guest thread); null until then.
using FatalSignalRecovery = bool (*)(int sig, siginfo_t* info, void* context);
void SetFatalSignalRecovery(FatalSignalRecovery recovery);
// The recoveries HandleFatalSignal tries first. Returns true when 'context'
// now resumes in recovery code; a wrapped host call's recovery does not return.
bool RecoverFatalSignal(int sig, siginfo_t* info, void* context);

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_CRASH_REPORTER_H_
