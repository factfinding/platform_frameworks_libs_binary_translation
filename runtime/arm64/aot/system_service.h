// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_SYSTEM_SERVICE_H_
#define BERBERIS_RUNTIME_ARM64_AOT_SYSTEM_SERVICE_H_
#include "format.h"

namespace berberis::aot {
// Fixed-width little-endian protocol; Android/LoongArch64 and the Java client
// use the same layout. Every request carries exactly one read-only regular fd.
constexpr uint64_t kSystemProtocol = 0x335359534f544142;  // B A T O S Y S 3
// Protocol 2 requests had no flags_high (56 bytes). The package manager app
// (aot_manager, ReconcileJob.java) ships with the system image, not with this
// library, so the broker keeps accepting its protocol 2 kReconcile request and
// answers it in protocol 2. When the protocol changes again, update the app and
// keep accepting the previous kReconcile request.
constexpr uint64_t kLegacySystemProtocol = 0x325359534f544142;  // B A T O S Y S 2
constexpr size_t kLegacySystemRequestSize = 56;
constexpr const char* kSystemSocket = "/dev/socket/berberis_aot";
// kControl carries a pipe with one command line (control.h) from root, system
// or shell; the reply carries a memfd with a JSON document. kProfile
// (profile.h) carries an installed source; `entry` absolute file offsets in
// its range follow in a second message, and the client reads no reply.
enum class Operation : uint64_t {
  kLookup = 1,
  kReconcile = 2,
  kPrivateLookup = 3,
  kControl = 4,
  kProfile = 5
};
enum class Status : uint64_t { kHit = 0, kMiss = 1, kDenied = 2, kInvalid = 3, kAccepted = 4 };
struct SystemRequest {
  uint64_t magic = kSystemProtocol;
  Operation operation = Operation::kLookup;
  uint64_t flags = 0, hwcap = 0, entry = 0, source_offset = 0, source_size = 0;
  uint64_t flags_high = 0;  // OptionWords::high.
  OptionWords Options() const { return {flags, flags_high}; }
};
struct SystemReply {
  uint64_t magic = kSystemProtocol;
  Status status = Status::kInvalid;
  uint64_t verity = 0, reserved = 0;
};
static_assert(sizeof(SystemRequest) == 64 && sizeof(SystemReply) == 32);
bool SendDescriptor(int socket, const void* data, size_t size, int fd);
bool ReceiveDescriptor(int socket, void* data, size_t size, int* fd);
// Receives a request and its descriptor. A protocol 2 kReconcile request comes
// back in protocol 3 form with *legacy set; its reply must carry
// kLegacySystemProtocol. Other protocol 2 requests are rejected.
bool ReceiveSystemRequest(int socket, SystemRequest* request, int* fd, bool* legacy);
// Returns a caller-owned read-only artifact fd, or -1 without delaying the JIT
// for compilation. Private-store mode continues to use the legacy local adapter.
int LookupSystemArtifact(int source,
                         uint64_t entry,
                         AotSourceRange range,
                         const LiteTranslateParams& params,
                         bool* verity);
int SystemMain(int argc, char** argv);
}  // namespace berberis::aot
#endif
