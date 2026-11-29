// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
//
// berberis.host_libm: guest libm functions registered for the host libm's
// dispatch to their own trampolines. Each case runs from generated code
// (berberis_RunGeneratedCode) through that trampoline and through the C++
// boundary with the standard trampoline, and compares.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE  // sincos, sincosf
#endif

#include <fcntl.h>
#include <math.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>

#include "gtest/gtest.h"

#include "berberis/assembler/machine_code.h"
#include "berberis/guest_abi/function_wrappers.h"
#include "berberis/guest_state/guest_addr.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/runtime_primitives/host_code.h"
#include "berberis/runtime_primitives/host_function_wrapper_impl.h"
#include "berberis/runtime_primitives/runtime_library.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "berberis/test_utils/scoped_exec_region.h"

namespace berberis {

extern "C" void berberis_entry_WrappedHostCall();

namespace {

// Guest PCs: wrappers at 0..15, a return region at 40, the stop at 63.
alignas(16) std::array<uint32_t, 64> g_pcs;
GuestAddr Pc(size_t i) {
  return ToGuestAddr(&g_pcs[i]);
}
constexpr size_t kReturnRegion = 40;
constexpr size_t kStop = 63;
alignas(16) uint8_t g_buffer[64];

enum class Kind { kD1, kD2, kDsc, kF1, kF2, kFsc };
using D1 = double(double);
using D2 = double(double, double);
using Dsc = void(double, double*, double*);
using F1 = float(float);
using F2 = float(float, float);
using Fsc = void(float, float*, float*);

struct Function {
  const char* name;
  Kind kind;
  void* host;
};

// clang-format off
#define BERBERIS_TEST_FUNCTION(name, kind) \
  Function{#name, Kind::k##kind, reinterpret_cast<void*>(static_cast<kind*>(::name))}
const Function kFunctions[] = {
    BERBERIS_TEST_FUNCTION(sin, D1),     BERBERIS_TEST_FUNCTION(cos, D1),
    BERBERIS_TEST_FUNCTION(tan, D1),     BERBERIS_TEST_FUNCTION(asin, D1),
    BERBERIS_TEST_FUNCTION(acos, D1),    BERBERIS_TEST_FUNCTION(atan, D1),
    BERBERIS_TEST_FUNCTION(sinh, D1),    BERBERIS_TEST_FUNCTION(cosh, D1),
    BERBERIS_TEST_FUNCTION(tanh, D1),    BERBERIS_TEST_FUNCTION(exp, D1),
    BERBERIS_TEST_FUNCTION(exp2, D1),    BERBERIS_TEST_FUNCTION(expm1, D1),
    BERBERIS_TEST_FUNCTION(log, D1),     BERBERIS_TEST_FUNCTION(log2, D1),
    BERBERIS_TEST_FUNCTION(log10, D1),   BERBERIS_TEST_FUNCTION(log1p, D1),
    BERBERIS_TEST_FUNCTION(cbrt, D1),    BERBERIS_TEST_FUNCTION(atan2, D2),
    BERBERIS_TEST_FUNCTION(pow, D2),     BERBERIS_TEST_FUNCTION(hypot, D2),
    BERBERIS_TEST_FUNCTION(fmod, D2),    BERBERIS_TEST_FUNCTION(sincos, Dsc),
    BERBERIS_TEST_FUNCTION(sinf, F1),    BERBERIS_TEST_FUNCTION(cosf, F1),
    BERBERIS_TEST_FUNCTION(tanf, F1),    BERBERIS_TEST_FUNCTION(asinf, F1),
    BERBERIS_TEST_FUNCTION(acosf, F1),   BERBERIS_TEST_FUNCTION(atanf, F1),
    BERBERIS_TEST_FUNCTION(sinhf, F1),   BERBERIS_TEST_FUNCTION(coshf, F1),
    BERBERIS_TEST_FUNCTION(tanhf, F1),   BERBERIS_TEST_FUNCTION(expf, F1),
    BERBERIS_TEST_FUNCTION(exp2f, F1),   BERBERIS_TEST_FUNCTION(expm1f, F1),
    BERBERIS_TEST_FUNCTION(logf, F1),    BERBERIS_TEST_FUNCTION(log2f, F1),
    BERBERIS_TEST_FUNCTION(log10f, F1),  BERBERIS_TEST_FUNCTION(log1pf, F1),
    BERBERIS_TEST_FUNCTION(cbrtf, F1),   BERBERIS_TEST_FUNCTION(atan2f, F2),
    BERBERIS_TEST_FUNCTION(powf, F2),    BERBERIS_TEST_FUNCTION(hypotf, F2),
    BERBERIS_TEST_FUNCTION(fmodf, F2),   BERBERIS_TEST_FUNCTION(sincosf, Fsc),
};
#undef BERBERIS_TEST_FUNCTION
// clang-format on

TrampolineFunc Standard(Kind kind) {
  switch (kind) {
    case Kind::kD1:
      return GetTrampolineFunc<D1>();
    case Kind::kD2:
      return GetTrampolineFunc<D2>();
    case Kind::kDsc:
      return GetTrampolineFunc<Dsc>();
    case Kind::kF1:
      return GetTrampolineFunc<F1>();
    case Kind::kF2:
      return GetTrampolineFunc<F2>();
    case Kind::kFsc:
      return GetTrampolineFunc<Fsc>();
  }
  return nullptr;
}

// Registers 'host' as the guest symbol 'name' at Pc(i) with its standard
// trampoline, as proxy_library_builder.cc and ForwardGuestLibm do, and returns
// the trampoline the translation cache dispatches to.
HostCode Register(size_t i, Kind kind, void* host, const char* name, int libm) {
  InitHostEntries();
  auto* cache = TranslationCache::GetInstance();
  cache->InvalidateGuestRange(Pc(i), Pc(i) + 4);
  SetHostLibmForTesting(libm);
  MakeTrampolineCallable(Pc(i), false, Standard(kind), AsHostCode(host), name);
  SetHostLibmForTesting(-1);
  return AsHostCode(cache->GetHostCodePtr(Pc(i))->load());
}

void RunThrough(ThreadState& state, HostCode trampoline, GuestAddr wrapper) {
  state.cpu.insn_addr = wrapper;
  SetResidence(state, kOutsideGeneratedCode);
  berberis_RunGeneratedCode(&state, trampoline);
}

GuestAddr At(size_t offset) {
  return ToGuestAddr(g_buffer + offset);
}

uint8_t VectorFill(size_t i) {
  return uint8_t(i * 13 + 5);
}

// The guest state before a call (ThreadState is neither copyable nor
// movable): recognizable registers, the inputs in the low bytes of v0 and v1
// and the pointers in x0 and x1.
void Prepare(ThreadState& state, Kind kind, double a, double b) {
  for (unsigned r = 0; r < 31; ++r) state.cpu.x[r] = 0x5a5a'0000'0000'1000u + r;
  auto* v = reinterpret_cast<uint8_t*>(&state.cpu.v);
  for (size_t i = 0; i < sizeof(state.cpu.v); ++i) v[i] = VectorFill(i);
  if (kind == Kind::kF1 || kind == Kind::kF2 || kind == Kind::kFsc) {
    const float fa = float(a), fb = float(b);
    memcpy(v, &fa, 4);
    memcpy(v + 16, &fb, 4);
  } else {
    memcpy(v, &a, 8);
    memcpy(v + 16, &b, 8);
  }
  if (kind == Kind::kDsc || kind == Kind::kFsc) {
    state.cpu.x[0] = At(0);
    state.cpu.x[1] = At(16);
  }
  state.cpu.x[30] = Pc(kStop);
}

// The host function's result bits for the same inputs, as the guest's v0 (or
// buffer) should hold them.
std::vector<uint8_t> Expected(const Function& f, double a, double b) {
  std::vector<uint8_t> bytes(16);
  const float fa = float(a), fb = float(b);
  switch (f.kind) {
    case Kind::kD1: {
      double r = reinterpret_cast<D1*>(f.host)(a);
      memcpy(bytes.data(), &r, 8);
      bytes.resize(8);
      break;
    }
    case Kind::kD2: {
      double r = reinterpret_cast<D2*>(f.host)(a, b);
      memcpy(bytes.data(), &r, 8);
      bytes.resize(8);
      break;
    }
    case Kind::kDsc: {
      double s, c;
      reinterpret_cast<Dsc*>(f.host)(a, &s, &c);
      memcpy(bytes.data(), &s, 8);
      memcpy(bytes.data() + 8, &c, 8);
      break;
    }
    case Kind::kF1: {
      float r = reinterpret_cast<F1*>(f.host)(fa);
      memcpy(bytes.data(), &r, 4);
      bytes.resize(4);
      break;
    }
    case Kind::kF2: {
      float r = reinterpret_cast<F2*>(f.host)(fa, fb);
      memcpy(bytes.data(), &r, 4);
      bytes.resize(4);
      break;
    }
    case Kind::kFsc: {
      float s, c;
      reinterpret_cast<Fsc*>(f.host)(fa, &s, &c);
      memcpy(bytes.data(), &s, 4);
      memcpy(bytes.data() + 4, &c, 4);
      bytes.resize(8);
      break;
    }
  }
  return bytes;
}

class HostLibmTest : public ::testing::Test {
 protected:
  void SetUp() override {
    InitHostEntries();
    ASSERT_TRUE(TranslationCache::GetInstance()->SetStop(Pc(kStop)));
  }
  void TearDown() override { TranslationCache::GetInstance()->TestingClearStop(Pc(kStop)); }
};

TEST_F(HostLibmTest, RegistrationNeedsTheSwitchTheFunctionAndTheName) {
  const HostCode boundary = AsHostCode(berberis_entry_WrappedHostCall);
  void* sin_fn = reinterpret_cast<void*>(static_cast<D1*>(::sin));
  void* cos_fn = reinterpret_cast<void*>(static_cast<D1*>(::cos));
  EXPECT_EQ(Register(0, Kind::kD1, sin_fn, "sin", 0), boundary);
  EXPECT_NE(Register(0, Kind::kD1, sin_fn, "sin", 1), boundary);
  EXPECT_EQ(Register(1, Kind::kD1, sin_fn, "cos", 1), boundary);
  EXPECT_EQ(Register(1, Kind::kD1, cos_fn, "sin", 1), boundary);
  EXPECT_EQ(Register(1, Kind::kD1, reinterpret_cast<void*>(static_cast<D1*>(::floor)), "floor", 1),
            boundary);
  EXPECT_NE(Register(1, Kind::kD1, cos_fn, "cos", 1), Register(0, Kind::kD1, sin_fn, "sin", 1));
  // The proxied stubs too.
  void* expf_fn = reinterpret_cast<void*>(static_cast<F1*>(::expf));
  EXPECT_EQ(Register(2, Kind::kF1, expf_fn, "expf", 0), boundary);
  EXPECT_NE(Register(2, Kind::kF1, expf_fn, "expf", 1), boundary);
  for (const Function& f : kFunctions) {
    SCOPED_TRACE(f.name);
    EXPECT_EQ(FindHostLibmEntry(AsHostCode(f.host), f.name) != nullptr, HostLibmEnabled());
    SetHostLibmForTesting(1);
    EXPECT_NE(FindHostLibmEntry(AsHostCode(f.host), f.name), nullptr);
    SetHostLibmForTesting(-1);
  }
}

// Every function through both trampolines from the same state: the same
// registers (FPSR aside: the boundary reconciles host Flags, the trampoline
// leaves them pending), and the host function's result.
TEST_F(HostLibmTest, EntriesMatchTheBoundaryAndTheHostFunctions) {
  const double kInputs[][2] = {
      {0.5, 1.5},
      {-2.75, 3.0},
      {3.0, -0.5},
      {100.25, 0.25},
      {1e-310, 2.0},
      {-0.0, -0.0},
      {1e300, 1e-300},
      {INFINITY, 2.0},
      {NAN, 1.0},
      {-1.0, 0.5},
      {0.75, INFINITY},
      {6.5, 2.25},
  };
  struct Result {
    std::array<uint64_t, 31> x;
    std::array<uint8_t, sizeof(CPUState::v)> v;
    std::array<uint8_t, sizeof(g_buffer)> buffer;
  };
  for (const Function& f : kFunctions) {
    for (const auto& in : kInputs) {
      SCOPED_TRACE(testing::Message() << f.name << "(" << in[0] << ", " << in[1] << ")");
      Result results[2];
      for (int libm : {0, 1}) {
        const HostCode trampoline = Register(0, f.kind, f.host, f.name, libm);
        ASSERT_EQ(trampoline == AsHostCode(berberis_entry_WrappedHostCall), libm == 0);
        memset(g_buffer, 0xa5, sizeof(g_buffer));
        ThreadState state{};
        Prepare(state, f.kind, in[0], in[1]);
        RunThrough(state, trampoline, Pc(0));
        EXPECT_EQ(state.cpu.insn_addr, Pc(kStop));
        EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
        EXPECT_EQ(state.leaf_host_call_sp, 0u);
        Result& result = results[libm];
        memcpy(result.x.data(), state.cpu.x, sizeof(result.x));
        memcpy(result.v.data(), &state.cpu.v, sizeof(result.v));
        memcpy(result.buffer.data(), g_buffer, sizeof(g_buffer));
      }
      for (unsigned r = 0; r < 31; ++r) EXPECT_EQ(results[1].x[r], results[0].x[r]) << "x" << r;
      EXPECT_EQ(results[1].v, results[0].v);
      EXPECT_EQ(results[1].buffer, results[0].buffer);
      const std::vector<uint8_t> expected = Expected(f, in[0], in[1]);
      if (f.kind == Kind::kFsc) {
        // sincosf wrote 4 bytes at At(0) and 4 at At(16).
        EXPECT_EQ(memcmp(results[1].buffer.data(), expected.data(), 4), 0);
        EXPECT_EQ(memcmp(results[1].buffer.data() + 16, expected.data() + 4, 4), 0);
      } else if (f.kind == Kind::kDsc) {
        EXPECT_EQ(memcmp(results[1].buffer.data(), expected.data(), 8), 0);
        EXPECT_EQ(memcmp(results[1].buffer.data() + 16, expected.data() + 8, 8), 0);
      } else {
        EXPECT_EQ(memcmp(results[1].v.data(), expected.data(), expected.size()), 0);
        // The rest of v0 keeps the guest's bytes, as with the standard trampoline.
        for (size_t i = expected.size(); i < 16; ++i)
          EXPECT_EQ(results[1].v[i], VectorFill(i)) << "v0 byte " << i;
      }
    }
  }
}

// The return dispatches to LR's translation, or leaves generated code with LR
// as the PC when a signal is pending, like the boundary.
TEST_F(HostLibmTest, ReturnDispatchesToLrOrExitsWithAPendingSignal) {
  g_pcs[kReturnRegion] = 0xd28000e5;      // movz x5, #7
  g_pcs[kReturnRegion + 1] = 0xd503201f;  // nop (region end)
  LiteTranslateParams p;
  p.allow_dispatch = false;
  p.code_readable = [](GuestAddr, size_t) { return true; };
  p.end_pc = Pc(kReturnRegion + 1);
  MachineCode code;
  ASSERT_TRUE(std::get<0>(TryLiteTranslateRegion(Pc(kReturnRegion), &code, p)));
  ScopedExecRegion exec(&code);
  auto* cache = TranslationCache::GetInstance();
  GuestCodeEntry* entry = cache->AddAndLockForTranslation(Pc(kReturnRegion), 0);
  ASSERT_TRUE(entry);
  cache->SetTranslatedAndUnlock(Pc(kReturnRegion),
                                entry,
                                4,
                                GuestCodeEntry::Kind::kLiteTranslated,
                                {exec.GetHostCodeAddr(), uint32_t(code.install_size())});
  void* pow_fn = reinterpret_cast<void*>(static_cast<D2*>(::pow));
  for (int libm : {0, 1}) {
    const HostCode trampoline = Register(0, Kind::kD2, pow_fn, "pow", libm);
    for (bool pending : {false, true}) {
      SCOPED_TRACE(testing::Message() << "libm " << libm << " pending " << pending);
      ThreadState state{};
      Prepare(state, Kind::kD2, 2.0, 10.0);
      state.cpu.x[30] = Pc(kReturnRegion);
      if (pending) state.pending_signals_status.store(kPendingSignalsPresent);
      RunThrough(state, trampoline, Pc(0));
      double result;
      memcpy(&result, &state.cpu.v, 8);
      EXPECT_EQ(result, 1024.0);
      EXPECT_EQ(state.cpu.x[5], pending ? 0x5a5a'0000'0000'1005u : 7u);
      EXPECT_EQ(state.cpu.insn_addr, Pc(pending ? kReturnRegion : kReturnRegion + 1));
      EXPECT_EQ(GetResidence(state), kOutsideGeneratedCode);
      EXPECT_EQ(state.pending_signals_status.load(),
                pending ? kPendingSignalsPresent : kPendingSignalsDisabled);
    }
  }
  cache->InvalidateGuestRange(Pc(kReturnRegion), Pc(kReturnRegion + 2));
}

// The guest libm of the system image, mapped (not loaded) into this process:
// ForwardGuestLibm finds it through /proc/self/maps by its expf stub and
// registers its guest entry points.
class HostLibmForwardTest : public HostLibmTest {
 protected:
  static constexpr const char* kPath = "/system/lib64/arm64/libm.so";
  void SetUp() override {
    HostLibmTest::SetUp();
    const int fd = open(kPath, O_RDONLY | O_CLOEXEC);
    if (fd < 0) GTEST_SKIP() << "no guest libm at " << kPath;
    struct stat st{};
    ASSERT_EQ(fstat(fd, &st), 0);
    size_ = size_t(st.st_size);
    map_ = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    ASSERT_NE(map_, MAP_FAILED);
    base_ = ToGuestAddr(map_);
  }
  void TearDown() override {
    SetHostLibmForTesting(-1);
    if (map_ && map_ != MAP_FAILED) {
      TranslationCache::GetInstance()->InvalidateGuestRange(base_, base_ + size_);
      munmap(map_, size_);
    }
    HostLibmTest::TearDown();
  }
  GuestAddr Symbol(const char* name) {
    uint64_t value = 0, size = 0;
    EXPECT_TRUE(ReadGuestDynamicSymbol(kPath, name, &value, &size)) << name;
    return base_ + value;
  }
  void* map_ = nullptr;
  size_t size_ = 0;
  GuestAddr base_ = 0;
};

TEST_F(HostLibmForwardTest, RegistersTheGuestLibmBehindItsExpfStub) {
  uint64_t value = 0, size = 0;
  ASSERT_TRUE(ReadGuestDynamicSymbol(kPath, "expf", &value, &size));
  EXPECT_EQ(size, 4u);  // The native bridge's stub.
  const GuestAddr expf_stub = base_ + value;
  ASSERT_LT(value, size_);
  SetHostLibmForTesting(0);
  EXPECT_EQ(ForwardGuestLibm(expf_stub, "libm.so", "expf"), 0u);
  SetHostLibmForTesting(1);
  EXPECT_EQ(ForwardGuestLibm(expf_stub, "libm.so", "powf"), 0u);
  EXPECT_EQ(ForwardGuestLibm(expf_stub, "libc.so", "expf"), 0u);
  EXPECT_EQ(ForwardGuestLibm(expf_stub + 4, "libm.so", "expf"), 0u);  // Not at its symbol.
  EXPECT_EQ(ForwardGuestLibm(expf_stub, "libm.so", "expf"), std::size(kFunctions) - 2);
  auto* cache = TranslationCache::GetInstance();
  for (const Function& f : kFunctions) {
    if (!strcmp(f.name, "expf") || !strcmp(f.name, "powf")) continue;
    SCOPED_TRACE(f.name);
    const GuestAddr pc = Symbol(f.name);
    EXPECT_EQ(AsHostCode(cache->GetHostCodePtr(pc)->load()),
              FindHostLibmEntry(AsHostCode(f.host), f.name));
  }
  // Calls through the registered guest entry points.
  ThreadState state{};
  Prepare(state, Kind::kD1, 0.5, 0);
  RunThrough(state, AsHostCode(cache->GetHostCodePtr(Symbol("sin"))->load()), Symbol("sin"));
  double sine;
  memcpy(&sine, &state.cpu.v, 8);
  EXPECT_EQ(sine, ::sin(0.5));
  EXPECT_EQ(state.cpu.insn_addr, Pc(kStop));
  ThreadState state2{};
  Prepare(state2, Kind::kFsc, 2.0, 0);
  RunThrough(
      state2, AsHostCode(cache->GetHostCodePtr(Symbol("sincosf"))->load()), Symbol("sincosf"));
  EXPECT_EQ(state2.cpu.insn_addr, Pc(kStop));
  float s, c, guest_s, guest_c;
  ::sincosf(2.0f, &s, &c);
  memcpy(&guest_s, g_buffer, 4);
  memcpy(&guest_c, g_buffer + 16, 4);
  EXPECT_EQ(guest_s, s);
  EXPECT_EQ(guest_c, c);
  // A second interception of the same instance keeps the entries.
  EXPECT_EQ(ForwardGuestLibm(expf_stub, "libm.so", "expf"), std::size(kFunctions) - 2);
  EXPECT_EQ(AsHostCode(cache->GetHostCodePtr(Symbol("sin"))->load()),
            FindHostLibmEntry(AsHostCode(static_cast<D1*>(::sin)), "sin"));
  SetHostLibmForTesting(-1);
}

}  // namespace
}  // namespace berberis
