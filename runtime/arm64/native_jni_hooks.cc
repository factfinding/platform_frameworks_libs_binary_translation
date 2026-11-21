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

#include "berberis/runtime_primitives/native_jni_hooks.h"

#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <vector>

#include "berberis/base/checks.h"
#include "berberis/base/forever_alloc.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_abi/guest_call.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"

namespace berberis {
namespace {
using VoidMethodV = decltype(JNINativeInterface::CallVoidMethodV);
struct Table {
  JNINativeInterface* guest;
  VoidMethodV original;
  GuestJniHookCallbacks callbacks;
};
// Tables and dispatchers are process-lifetime, including after guest threads
// exit and while exit() runs static destructors: never destroyed.
std::mutex& g_tables_mutex = *NewForever<std::mutex>();
auto& g_tables = *NewForever<std::map<const JNINativeInterface*, Table>>();

int PageProtection(uintptr_t address) {
  FILE* maps = fopen("/proc/self/maps", "re");
  if (!maps) return -1;
  char* line = nullptr;
  size_t capacity = 0;
  int prot = -1;
  while (getline(&line, &capacity, maps) >= 0) {
    unsigned long start, end;
    char permissions[5]{};
    if (sscanf(line, "%lx-%lx %4s", &start, &end, permissions) == 3 && address >= start &&
        address < end) {
      prot = (permissions[0] == 'r' ? PROT_READ : 0) | (permissions[1] == 'w' ? PROT_WRITE : 0) |
             (permissions[2] == 'x' ? PROT_EXEC : 0);
      break;
    }
  }
  free(line);
  fclose(maps);
  return prot;
}

void DispatchVoidMethodV(JNIEnv* env, jobject object, jmethodID method, va_list args) {
  Table table;
  {
    std::lock_guard<std::mutex> lock(g_tables_mutex);
    auto it = g_tables.find(env->functions);
    CHECK(it != g_tables.end());
    table = it->second;
  }
  // The guest publishes the hook with a naturally aligned pointer store. Never
  // copy it into the host table, even transiently, or another host thread could
  // enter ARM64 code directly. Do not hold the registry lock across JNI reentry.
  auto target = __atomic_load_n(&table.guest->CallVoidMethodV, __ATOMIC_ACQUIRE);
  if (target == table.original) {
    table.original(env, object, method, args);
    return;
  }
  GuestAddr pc = reinterpret_cast<GuestAddr>(target);
  if (!GuestMapShadow::GetInstance()->IsExecutable(pc, 1)) {
    // A guest may restore a native entry rather than installing ARM64 code.
    target(env, object, method, args);
    return;
  }
  static std::atomic_flag reported = ATOMIC_FLAG_INIT;
  if (!reported.test_and_set(std::memory_order_relaxed)) {
    TRACE_AND_ALOGI("JNI hook bridge: dispatching ARM64 CallVoidMethodV hook=%p",
                    reinterpret_cast<void*>(pc));
  }
  RunGuestJniVoidHook(pc,
                      table.callbacks.guest_env(env),
                      object,
                      method,
                      table.callbacks.shorty(env, method),
                      args);
}
}  // namespace

void RunGuestJniVoidHook(GuestAddr target,
                         GuestAddr env,
                         jobject object,
                         jmethodID method,
                         const char* shorty,
                         va_list args) {
  CHECK(shorty);
  CHECK_EQ(shorty[0], 'V');
  // JNI varargs use C default promotions. In particular float is a double and
  // all narrow integers are int. Each promoted JNI type occupies one 8-byte
  // AAPCS64 stack slot. Keep a valid stack address for zero-argument methods.
  std::vector<uint64_t> slots(strlen(shorty), 0);
  va_list copy;
  va_copy(copy, args);
  for (size_t i = 1; shorty[i]; ++i) {
    switch (shorty[i]) {
      case 'Z':
      case 'B':
      case 'C':
      case 'S':
      case 'I':
        slots[i - 1] = static_cast<int64_t>(va_arg(copy, int));
        break;
      case 'J':
        slots[i - 1] = va_arg(copy, jlong);
        break;
      case 'F':
      case 'D': {
        double value = va_arg(copy, double);
        memcpy(&slots[i - 1], &value, sizeof(value));
        break;
      }
      case 'L':
        slots[i - 1] = reinterpret_cast<uintptr_t>(va_arg(copy, jobject));
        break;
      default:
        FATAL("Unexpected JNI hook shorty '%c'", shorty[i]);
    }
  }
  va_end(copy);
  struct Arm64VaList {
    GuestAddr stack;
    GuestAddr gr_top;
    GuestAddr vr_top;
    int32_t gr_offs;
    int32_t vr_offs;
  } guest_args{ToGuestAddr(slots.data()), 0, 0, 0, 0};
  static_assert(sizeof(Arm64VaList) == 32);
  GuestCall call;
  call.AddArgGuestAddr(env);
  call.AddArgGuestAddr(ToGuestAddr(object));
  call.AddArgGuestAddr(ToGuestAddr(method));
  call.AddArgGuestAddr(ToGuestAddr(&guest_args));
  call.RunVoid(target);
}

const JNINativeInterface* IsolateGuestJniTable(const JNINativeInterface* host) {
  ScopedErrno scoped_errno;
  static auto& mutex = *NewForever<std::mutex>();
  static auto& tables = *NewForever<std::map<const JNINativeInterface*, JNINativeInterface*>>();
  std::lock_guard<std::mutex> lock(mutex);
  if (auto it = tables.find(host); it != tables.end()) return it->second;
  const size_t page_size = getpagesize();
  const size_t size = (sizeof(*host) + page_size - 1) & ~(page_size - 1);
  auto* guest = static_cast<JNINativeInterface*>(
      mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_NE(guest, MAP_FAILED);
  memcpy(guest, host, sizeof(*guest));
  tables.emplace(host, guest);
  return guest;
}

const JNINativeInterface* PrepareGuestJniHookTable(const JNINativeInterface* host,
                                                   GuestJniHookCallbacks callbacks) {
  ScopedErrno scoped_errno;
  std::lock_guard<std::mutex> lock(g_tables_mutex);
  if (auto it = g_tables.find(host); it != g_tables.end()) return it->second.guest;
  const size_t page_size = getpagesize();
  const size_t size = (sizeof(*host) + page_size - 1) & ~(page_size - 1);
  auto* guest = static_cast<JNINativeInterface*>(
      mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
  CHECK_NE(guest, MAP_FAILED);
  memcpy(guest, host, sizeof(*guest));
  auto* slot = &const_cast<JNINativeInterface*>(host)->CallVoidMethodV;
  const auto address = reinterpret_cast<uintptr_t>(slot);
  const int prot = PageProtection(address);
  CHECK_GE(prot, 0);
  void* page = reinterpret_cast<void*>(address & ~(page_size - 1));
  if (!(prot & PROT_WRITE)) CHECK_EQ(mprotect(page, page_size, prot | PROT_WRITE), 0);
  g_tables.emplace(host, Table{guest, host->CallVoidMethodV, callbacks});
  __atomic_store_n(slot, DispatchVoidMethodV, __ATOMIC_RELEASE);
  if (!(prot & PROT_WRITE)) CHECK_EQ(mprotect(page, page_size, prot), 0);
  TRACE_AND_ALOGI("JNI hook bridge: isolated guest table=%p host=%p", guest, host);
  return guest;
}
}  // namespace berberis
