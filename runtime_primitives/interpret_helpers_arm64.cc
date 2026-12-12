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

#include "berberis/runtime_primitives/interpret_helpers.h"

#include <signal.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <cstdint>
#include <cstring>

#include "berberis/base/checks.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime_primitives/guest_breakpoint.h"

namespace berberis {

void UndefinedInsn(GuestAddr pc) {
  auto* addr = ToHostAddr<const uint32_t>(pc);
  // ARM64 instructions are always 4 bytes.
  uint32_t code;
  memcpy(&code, addr, sizeof(code));
  TRACE_AND_ALOGE("Undefined arm64 instruction 0x%" PRIx32 " at %p", code, addr);
  RaiseGuestFaultSignal(SIGILL);
}

void BreakpointInsn(ThreadState* state) {
  GuestAddr pc = state->cpu.insn_addr;
  // BRK #imm delivers a synchronous SIGTRAP. The host signal handler routes it
  // to the guest's SIGTRAP action with the guest PC at the BRK instruction, so a
  // guest debugger or sanitizer trap-handler can read the breakpoint immediate
  // from the faulting instruction. With no guest handler installed the default
  // SIGTRAP action terminates — the architecturally-correct outcome for BRK
  // (and strictly better than the previous illegal-instruction SIGILL).
  auto* addr = ToHostAddr<const uint32_t>(pc);
  uint32_t code;
  memcpy(&code, addr, sizeof(code));
  TRACE("BRK arm64 instruction 0x%" PRIx32 " at %p -> SIGTRAP", code, addr);
#if defined(__loongarch__)
  // The tracer stops us before host signal delivery. Give the ptrace bridge a
  // stable guest register file while leaving the real host syscall context
  // untouched, so PTRACE_CONT resumes this function safely.
  GuestBreakpoint stop{kGuestBreakpointMagic,
                       reinterpret_cast<uint64_t>(&state->cpu),
                       pc,
                       static_cast<uint32_t>(syscall(__NR_gettid)),
                       static_cast<uint32_t>(syscall(__NR_getpid))};
  siginfo_t info{};
  info.si_signo = SIGTRAP;
  info.si_code = SI_QUEUE;
  info.si_errno = kGuestBreakpointTag;
  info.si_pid = stop.pid;
  info.si_uid = getuid();
  info.si_value.sival_ptr = &stop;
  CHECK_EQ(syscall(__NR_rt_tgsigqueueinfo, stop.pid, stop.tid, SIGTRAP, &info), 0);
#else
  RaiseGuestFaultSignal(SIGTRAP);
#endif
}

}  // namespace berberis
