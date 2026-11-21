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

#ifndef BERBERIS_RUNTIME_PRIMITIVES_RECOVERY_CODE_H_
#define BERBERIS_RUNTIME_PRIMITIVES_RECOVERY_CODE_H_

#include <cstdint>
#include <initializer_list>
#include <utility>

#include "berberis/guest_state/guest_state_opaque.h"

namespace berberis {

// Can only be called one time during single-threaded initialization.
void InitExtraRecoveryCodeUnsafe(
    std::initializer_list<std::pair<uintptr_t, uintptr_t>> fault_recovery_pairs);

uintptr_t FindRecoveryCode(uintptr_t fault_addr, ThreadState* state);

// berberis.data_recovery: a recovery address with bit 0 set is the shared
// recovery tail of a code object whose recovery records are data. The handler
// applies the record for `fault_addr` from the interrupted host context
// (`ucontext`) to `state` and returns the tail to resume at, or 0 if it has
// no record. Async-signal-safe.
using DataRecoveryHandler = uintptr_t (*)(uintptr_t tail,
                                          uintptr_t fault_addr,
                                          void* ucontext,
                                          ThreadState* state);
void SetDataRecoveryHandler(DataRecoveryHandler handler);

// What a signal handler resumes at for `recovery_addr` (from FindRecoveryCode)
// after a fault at `fault_addr`: the address itself, or for a data-driven tail
// the result of the registered handler (0 if none is registered or it failed).
uintptr_t ResolveRecovery(uintptr_t recovery_addr,
                          uintptr_t fault_addr,
                          void* ucontext,
                          ThreadState* state);

}  // namespace berberis

#endif  // BERBERIS_RUNTIME_PRIMITIVES_RECOVERY_CODE_H_
