// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// berberis.host_libm (default off, not keyed): the math functions of the
// guest libm run as the host libm's, each through its own trampoline.
//
// The guest libm of the native bridge already forwards expf and powf: they
// are 4-byte stubs that its constructor intercepts (native_bridge_intercept_
// symbol -> InterceptGuestSymbol), with the C++ boundary as the trampoline.
// When that interception of expf runs, ForwardGuestLibm looks up the
// functions below in the dynamic symbol table of the same guest libm (the file
// mapped at the stub) and registers each guest entry point like a proxied
// symbol, with the standard trampoline for the C++ path. MakeTrampolineCallable
// then installs this file's trampoline for them and for the two stubs. The
// guest code stays in place: with the switch off, or for an app that turns it
// off (berberis.host_libm.<lower-case package>), nothing is registered and the
// guest libm runs as before. Each guest libm instance (one per linker
// namespace) is forwarded when it intercepts expf.
//
// The host and the guest libm are the same bionic sources (msun and ARM's
// optimized-routines). For these 44 functions their results are identical
// bit for bit over millions of inputs each, NaNs aside
// (tests/libm-20261129/libmcmp.c), and neither sets errno.
//
// A trampoline does what RunHostCallFromGuest and the standard trampoline do,
// without C++, like berberis.leaf_host_calls:
// - Arguments come from d0/d1 (s0/s1) and, for sincos, x0/x1. The result is
//   stored as the standard trampoline stores it: the low 8 (4) bytes of v0,
//   the rest of v0 unchanged.
// - FCSR is not switched. Generated code leaves it in the guest's rounding
//   mode, so the host function rounds as the guest libm would, and the Flags
//   it raises are guest Flags, as the guest libm's would be on ARM: pending
//   with berberis.deferred_fpsr_flags, folded at the next exit otherwise.
// - insn_addr is the wrapper's PC and the thread is outside generated code
//   during the call, so an asynchronous signal stays pending and the return
//   exits generated code when one is.
// - No fault recovery: unlike the audited libc leaves, these functions move
//   $sp, and only sincos takes pointers. A fault there is an ordinary crash,
//   as on ARM.
// Then berberis_LeafHostCallReturn dispatches to the guest LR.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE  // sincos, sincosf
#endif

#include <elf.h>
#include <fcntl.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>

#include "berberis/base/config_globals.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"
#include "berberis/runtime_primitives/translation_cache.h"

namespace berberis {

// Signatures of the forwarded functions, by kind.
using HostLibmSigD1 = double(double);
using HostLibmSigD2 = double(double, double);
using HostLibmSigDsc = void(double, double*, double*);
using HostLibmSigF1 = float(float);
using HostLibmSigF2 = float(float, float);
using HostLibmSigFsc = void(float, float*, float*);

// name, kind. expf and powf are the proxied stubs; the others are forwarded
// by ForwardGuestLibm.
// clang-format off
#define BERBERIS_HOST_LIBM_FUNCTIONS(X)                                                       \
  X(sin, D1) X(cos, D1) X(tan, D1) X(asin, D1) X(acos, D1) X(atan, D1) X(sinh, D1)           \
  X(cosh, D1) X(tanh, D1) X(exp, D1) X(exp2, D1) X(expm1, D1) X(log, D1) X(log2, D1)         \
  X(log10, D1) X(log1p, D1) X(cbrt, D1) X(atan2, D2) X(pow, D2) X(hypot, D2) X(fmod, D2)     \
  X(sincos, Dsc) X(sinf, F1) X(cosf, F1) X(tanf, F1) X(asinf, F1) X(acosf, F1) X(atanf, F1)  \
  X(sinhf, F1) X(coshf, F1) X(tanhf, F1) X(expf, F1) X(exp2f, F1) X(expm1f, F1) X(logf, F1)  \
  X(log2f, F1) X(log10f, F1) X(log1pf, F1) X(cbrtf, F1) X(atan2f, F2) X(powf, F2)            \
  X(hypotf, F2) X(fmodf, F2) X(sincosf, Fsc)
// clang-format on

extern "C" {

struct HostLibmFunctions {
#define BERBERIS_FIELD(name, kind) HostLibmSig##kind* name##_fn;
  BERBERIS_HOST_LIBM_FUNCTIONS(BERBERIS_FIELD)
#undef BERBERIS_FIELD
};
// Read by the trampolines' inline assembly. Relocated before any code runs.
[[gnu::used]]
__attribute__((visibility("hidden"))) HostLibmFunctions berberis_host_libm_functions = {
#define BERBERIS_INIT(name, kind) static_cast<HostLibmSig##kind*>(::name),
    BERBERIS_HOST_LIBM_FUNCTIONS(BERBERIS_INIT)
#undef BERBERIS_INIT
};
static_assert(sizeof(HostLibmFunctions) < 2048);
static_assert(offsetof(ThreadState, cpu.v) + 32 < 2048);
static_assert(offsetof(ThreadState, cpu.x) + 16 < 2048);

// runtime_library_loongarch64.cc: the main table for the return's dispatch and
// the common tail of the leaf trampolines.
extern __attribute__((visibility("hidden"))) const void* berberis_leaf_dispatch_table;

// clang-format off
#define BERBERIS_LOAD_D1 "fld.d $fa0, $s8, %[V0]\n"
#define BERBERIS_LOAD_D2 BERBERIS_LOAD_D1 "fld.d $fa1, $s8, %[V1]\n"
#define BERBERIS_LOAD_Dsc BERBERIS_LOAD_D1 "ld.d $a0, $s8, %[X0]\n" "ld.d $a1, $s8, %[X1]\n"
#define BERBERIS_LOAD_F1 "fld.s $fa0, $s8, %[V0]\n"
#define BERBERIS_LOAD_F2 BERBERIS_LOAD_F1 "fld.s $fa1, $s8, %[V1]\n"
#define BERBERIS_LOAD_Fsc BERBERIS_LOAD_F1 "ld.d $a0, $s8, %[X0]\n" "ld.d $a1, $s8, %[X1]\n"
#define BERBERIS_STORE_D1 "fst.d $fa0, $s8, %[V0]\n"
#define BERBERIS_STORE_D2 BERBERIS_STORE_D1
#define BERBERIS_STORE_Dsc ""
#define BERBERIS_STORE_F1 "fst.s $fa0, $s8, %[V0]\n"
#define BERBERIS_STORE_F2 BERBERIS_STORE_F1
#define BERBERIS_STORE_Fsc ""

#define BERBERIS_ENTRY(name, kind)                                                 \
  [[gnu::naked]] [[gnu::noinline]] __attribute__((visibility("hidden"))) void      \
  berberis_entry_HostLibm_##name() {                                               \
    asm("st.d $s7, $s8, %[InsnAddr]\n"                                             \
        "addi.w $t0, $zero, %[OutsideGeneratedCode]\n"                             \
        "st.b $t0, $s8, %[Residence]\n"                                            \
        BERBERIS_LOAD_##kind                                                       \
        "la.local $t0, berberis_host_libm_functions\n"                             \
        "ld.d $t0, $t0, %[Function]\n"                                             \
        "jirl $ra, $t0, 0\n"                                                       \
        BERBERIS_STORE_##kind                                                      \
        "b berberis_LeafHostCallReturn\n"                                          \
        ::[InsnAddr] "I"(offsetof(ThreadState, cpu.insn_addr)),                    \
        [Residence] "I"(offsetof(ThreadState, residence)),                         \
        [OutsideGeneratedCode] "I"(kOutsideGeneratedCode),                         \
        [V0] "I"(offsetof(ThreadState, cpu.v)),                                    \
        [V1] "I"(offsetof(ThreadState, cpu.v) + 16),                               \
        [X0] "I"(offsetof(ThreadState, cpu.x)),                                    \
        [X1] "I"(offsetof(ThreadState, cpu.x) + 8),                                \
        [Function] "I"(offsetof(HostLibmFunctions, name##_fn)));                   \
  }
// clang-format on
BERBERIS_HOST_LIBM_FUNCTIONS(BERBERIS_ENTRY)
#undef BERBERIS_ENTRY

}  // extern "C"

namespace {

struct HostLibmEntry {
  const char* name;
  HostCode function;
  void (*entry)();
  TrampolineFunc standard;  // For the C++ path (RunHostCallFromGuest).
};

template <typename Visit>
void ForEachHostLibmEntry(const Visit& visit) {
  const auto& f = berberis_host_libm_functions;
#define BERBERIS_VISIT(name, kind)                    \
  visit(HostLibmEntry{#name,                          \
                      AsHostCode(f.name##_fn),        \
                      berberis_entry_HostLibm_##name, \
                      GetTrampolineFunc<HostLibmSig##kind>()});
  BERBERIS_HOST_LIBM_FUNCTIONS(BERBERIS_VISIT)
#undef BERBERIS_VISIT
}

std::atomic<int> g_host_libm_override{-1};  // -1: use configuration.

// The file mapped at 'addr' in /proc/self/maps.
bool MappedPath(GuestAddr addr, std::string* path) {
  FILE* maps = fopen("/proc/self/maps", "re");
  if (!maps) return false;
  char line[1024];
  bool found = false;
  while (fgets(line, sizeof(line), maps)) {
    uintptr_t start = 0, end = 0;
    int name = 0;
    if (sscanf(line, "%" SCNxPTR "-%" SCNxPTR " %*s %*s %*s %*s %n", &start, &end, &name) < 2 ||
        addr < start || addr >= end || !name) {
      continue;
    }
    std::string text(line + name);
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
    if (!text.empty() && text[0] == '/') {
      *path = text;
      found = true;
    }
    break;
  }
  fclose(maps);
  return found;
}

struct GuestSymbol {
  uint64_t value;
  uint64_t size;
  unsigned char type;
  bool defined;
};

// The .dynsym entries of an aarch64 ELF file, by name.
bool ReadDynamicSymbols(const char* path, std::map<std::string, GuestSymbol>* symbols) {
  const int fd = open(path, O_RDONLY | O_CLOEXEC);
  if (fd < 0) return false;
  struct stat st{};
  if (fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(sizeof(Elf64_Ehdr))) {
    close(fd);
    return false;
  }
  const size_t size = static_cast<size_t>(st.st_size);
  void* map = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (map == MAP_FAILED) return false;
  const auto* base = static_cast<const uint8_t*>(map);
  const auto* header = reinterpret_cast<const Elf64_Ehdr*>(base);
  bool ok = memcmp(header->e_ident, ELFMAG, SELFMAG) == 0 &&
            header->e_ident[EI_CLASS] == ELFCLASS64 && header->e_machine == EM_AARCH64 &&
            header->e_shentsize == sizeof(Elf64_Shdr) && header->e_shoff <= size &&
            header->e_shnum <= (size - header->e_shoff) / sizeof(Elf64_Shdr);
  bool found = false;
  for (unsigned i = 0; ok && i < header->e_shnum; ++i) {
    const auto* sections = reinterpret_cast<const Elf64_Shdr*>(base + header->e_shoff);
    const Elf64_Shdr& table = sections[i];
    if (table.sh_type != SHT_DYNSYM) continue;
    if (table.sh_link >= header->e_shnum || table.sh_offset > size ||
        table.sh_size > size - table.sh_offset) {
      ok = false;
      break;
    }
    const Elf64_Shdr& strings = sections[table.sh_link];
    if (strings.sh_offset > size || strings.sh_size > size - strings.sh_offset) {
      ok = false;
      break;
    }
    const char* names = reinterpret_cast<const char*>(base + strings.sh_offset);
    const auto* entries = reinterpret_cast<const Elf64_Sym*>(base + table.sh_offset);
    for (size_t k = 0; k < table.sh_size / sizeof(Elf64_Sym); ++k) {
      const Elf64_Sym& symbol = entries[k];
      if (symbol.st_name >= strings.sh_size ||
          !memchr(names + symbol.st_name, 0, strings.sh_size - symbol.st_name)) {
        continue;
      }
      (*symbols)[names + symbol.st_name] = {
          symbol.st_value,
          symbol.st_size,
          static_cast<unsigned char>(ELF64_ST_TYPE(symbol.st_info)),
          symbol.st_shndx != SHN_UNDEF};
    }
    found = true;
    break;
  }
  munmap(map, size);
  return ok && found;
}

}  // namespace

bool HostLibmEnabled() {
  if (int forced = g_host_libm_override.load(std::memory_order_relaxed); forced >= 0) return forced;
  ConfigStr config("BERBERIS_HOST_LIBM", "berberis.host_libm");
  const char* value = config.get();
  std::string key;
  if (const char* package = GetAppPackageName()) {
    // Lower case, like berberis.fz_ignore.<package>: Waydroid lower-cases the
    // [properties] keys of waydroid.cfg.
    key = std::string("berberis.host_libm.") + package;
    for (char& c : key) c = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
    ConfigStr app_config("BERBERIS_HOST_LIBM", key.c_str());
    if (app_config.get() && *app_config.get()) return strcmp(app_config.get(), "1") == 0;
  }
  return value && strcmp(value, "1") == 0;
}

void SetHostLibmForTesting(int enabled) {
  g_host_libm_override.store(enabled < 0 ? -1 : enabled != 0, std::memory_order_relaxed);
}

HostCode FindHostLibmEntry(HostCode function, const char* name) {
  if (!name) return nullptr;
  HostCode result = nullptr;
  ForEachHostLibmEntry([&](const HostLibmEntry& entry) {
    if (!result && entry.function == function && !strcmp(entry.name, name))
      result = AsHostCode(entry.entry);
  });
  if (!result || !HostLibmEnabled()) return nullptr;
  berberis_leaf_dispatch_table = TranslationCache::GetInstance()->main_table_ptr();
  return result;
}

bool ReadGuestDynamicSymbol(const char* path, const char* name, uint64_t* value, uint64_t* size) {
  std::map<std::string, GuestSymbol> symbols;
  if (!ReadDynamicSymbols(path, &symbols)) return false;
  auto it = symbols.find(name);
  if (it == symbols.end() || !it->second.defined) return false;
  *value = it->second.value;
  *size = it->second.size;
  return true;
}

size_t ForwardGuestLibmFile(const char* path, GuestAddr intercepted) {
  std::map<std::string, GuestSymbol> symbols;
  if (!ReadDynamicSymbols(path, &symbols)) {
    TRACE("berberis.host_libm: no dynamic symbols in %s", path);
    return 0;
  }
  auto stub = symbols.find("expf");
  if (stub == symbols.end() || !stub->second.defined || stub->second.value > intercepted) return 0;
  // Shared libraries load at a page-aligned bias.
  const GuestAddr bias = intercepted - stub->second.value;
  if (bias & 0xfff) {
    TRACE("berberis.host_libm: expf of %s at %p is not at its symbol's offset",
          path,
          ToHostAddr<void>(intercepted));
    return 0;
  }
  size_t count = 0;
  ForEachHostLibmEntry([&](const HostLibmEntry& entry) {
    // The proxied stubs are registered by the proxy library itself.
    if (!strcmp(entry.name, "expf") || !strcmp(entry.name, "powf")) return;
    auto it = symbols.find(entry.name);
    // A defined function longer than a stub: the guest implementation.
    if (it == symbols.end() || !it->second.defined || it->second.type != STT_FUNC ||
        it->second.size <= 8) {
      return;
    }
    // An address that already has an entry (translated, or wrapped by an
    // earlier interception) keeps it.
    MakeTrampolineCallable(
        bias + it->second.value, false, entry.standard, entry.function, entry.name);
    ++count;
  });
  TRACE("berberis.host_libm: %zu functions of %s (bias %p) registered",
        count,
        path,
        ToHostAddr<void>(bias));
  return count;
}

size_t ForwardGuestLibm(GuestAddr intercepted, const char* library_name, const char* name) {
  if (!library_name || !name || strcmp(library_name, "libm.so") || strcmp(name, "expf") ||
      !HostLibmEnabled()) {
    return 0;
  }
  std::string path;
  if (!MappedPath(intercepted, &path)) return 0;
  return ForwardGuestLibmFile(path.c_str(), intercepted);
}

}  // namespace berberis
