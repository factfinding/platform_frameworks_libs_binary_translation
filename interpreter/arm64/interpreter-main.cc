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

// This translation unit always interprets an LP64 guest, independently of
// the host architecture selected by Soong.
#ifndef BERBERIS_GUEST_LP64
#define BERBERIS_GUEST_LP64 1
#endif

#include "berberis/interpreter/arm64/interpreter.h"

#include "berberis/decoder/arm64/decoder.h"
#include "berberis/decoder/arm64/semantics_player.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/guest_state/guest_state_opaque.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"

#include "../faulty_memory_accesses.h"

#include "interpreter.h"

namespace berberis {

void InitInterpreter() {
  AddFaultyMemoryAccessRecoveryCode();
}

void InterpretInsn(ThreadState* state) {
  GuestAddr pc = state->cpu.insn_addr;
  Interpreter interpreter(state);
  SemanticsPlayer sem_player(&interpreter);
  Decoder decoder(&sem_player);
  uint8_t insn_len = decoder.Decode(ToHostAddr<const uint16_t>(pc));
  interpreter.FinalizeInsn(insn_len);
}

template <bool kObserve>
__attribute__((always_inline)) static inline void InterpretBatchImpl(
    ThreadState* state,
    int max_insns,
    TranslationCache* cache,
    InterpreterCacheLookupMode cache_lookup_mode,
    InterpreterObserver observer) {
  // Create interpreter/decoder ONCE and reuse across instructions.
  // This eliminates per-instruction construction overhead (~60% of cost).
  Interpreter interpreter(state);
  SemanticsPlayer sem_player(&interpreter);
  Decoder decoder(&sem_player);

  for (int i = 0; i < max_insns; i++) {
    GuestAddr pc = state->cpu.insn_addr;
    if (pc == 0 || ArePendingSignalsPresent(*state)) break;

    if constexpr (kObserve) {
      observer.record(observer.context, pc, *ToHostAddr<const uint32_t>(pc), i == 0, observer.tag);
    }

    interpreter.Reset();
    uint8_t insn_len = decoder.Decode(ToHostAddr<const uint16_t>(pc));
    interpreter.FinalizeInsn(insn_len);

    // If a memory fault occurred, HandleHostSignal queued it as pending.
    // Break so ExecuteGuest can deliver the signal to the guest handler.
    if (interpreter.HasException()) {
      break;
    }

    GuestAddr new_pc = state->cpu.insn_addr;
    if (new_pc == 0) break;

    // An indirect branch may leave guest code and land on an exact host
    // function while this batch is still running.  Such a target can already
    // look executable in the coarse GuestMapShadow, so stop before decoding
    // host instructions and let a registered hook install its wrapper.
    if (new_pc != pc + insn_len && TryHandleNoExecHook(state)) {
      break;
    }

    // JIT-enabled runtimes must check every instruction so that execution can
    // enter a translation installed at the next sequential PC.  An
    // interpreter-only runtime has no such translations, but still must check
    // non-sequential targets for wrapped host calls and special entries.
    if (cache_lookup_mode == InterpreterCacheLookupMode::kAll || new_pc != pc + insn_len) {
      auto code = cache->GetHostCodePtr(new_pc)->load();
      if (code != kEntryInterpret && code != kEntryNotTranslated && code != kEntryTranslating) {
        break;
      }
    }
  }
}

void InterpretBatchObserved(ThreadState* state,
                            int max_insns,
                            TranslationCache* cache,
                            InterpreterCacheLookupMode mode,
                            InterpreterObserver observer) {
  if (observer.record) {
    InterpretBatchImpl<true>(state, max_insns, cache, mode, observer);
  } else {
    InterpretBatchImpl<false>(state, max_insns, cache, mode, observer);
  }
}

void InterpretBatch(ThreadState* state,
                    int max_insns,
                    TranslationCache* cache,
                    InterpreterCacheLookupMode mode) {
  InterpretBatchImpl<false>(state, max_insns, cache, mode, {});
}

}  // namespace berberis
