/*
 * Copyright (C) 2026 utzcoz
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

#ifndef BERBERIS_INTERPRETER_ARM64_INTERPRETER_H_
#define BERBERIS_INTERPRETER_ARM64_INTERPRETER_H_

#include "berberis/guest_state/guest_state.h"

namespace berberis {
class TranslationCache;
}

namespace berberis {

enum class InterpreterCacheLookupMode {
  // Check every next PC so execution can enter a translation installed at a
  // sequential address.
  kAll,
  // Skip sequential lookups when no translated code can exist, but continue
  // checking control-flow targets for host wrappers and special handlers.
  kNonSequentialOnly,
};

void InitInterpreter();
void InterpretInsn(ThreadState* state);
// Diagnostic observer, selected once per batch. The ordinary interpreter loop
// has no per-instruction callback or monitoring branch. Counts are attempts,
// including instructions that subsequently fault.
struct InterpreterObserver {
  void* context = nullptr;
  void (*record)(void*, GuestAddr, uint32_t, bool, uint32_t) = nullptr;
  uint32_t tag = 0;
};
// Batch interpreter — reuses Interpreter/Decoder objects across instructions
// to eliminate per-instruction construction overhead (~3x faster).
void InterpretBatch(
    ThreadState* state,
    int max_insns,
    TranslationCache* cache,
    InterpreterCacheLookupMode cache_lookup_mode = InterpreterCacheLookupMode::kAll);
void InterpretBatchObserved(ThreadState* state,
                            int max_insns,
                            TranslationCache* cache,
                            InterpreterCacheLookupMode cache_lookup_mode,
                            InterpreterObserver observer);

}  // namespace berberis

#endif  // BERBERIS_INTERPRETER_ARM64_INTERPRETER_H_
