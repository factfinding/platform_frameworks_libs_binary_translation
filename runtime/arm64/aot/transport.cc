// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "profile.h"
#include "selinux.h"
#include "system_service.h"

#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <cstring>
#include "berberis/base/config_globals.h"
#include "berberis/base/scoped_fd.h"

namespace berberis::aot {
bool SendDescriptor(int socket, const void* data, size_t size, int fd) {
  iovec iov{const_cast<void*>(data), size};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
  msghdr message{};
  message.msg_iov = &iov;
  message.msg_iovlen = 1;
  if (fd >= 0) {
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    auto* c = CMSG_FIRSTHDR(&message);
    c->cmsg_level = SOL_SOCKET;
    c->cmsg_type = SCM_RIGHTS;
    c->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(c), &fd, sizeof(fd));
  }
  return sendmsg(socket, &message, MSG_NOSIGNAL | MSG_DONTWAIT) == ssize_t(size);
}
namespace {
// Receives one message of at most `size` bytes and at most one descriptor.
// Returns its length, or -1 without a descriptor if it was truncated or
// carried more descriptors.
ssize_t ReceiveMessage(int socket, void* data, size_t size, int* fd) {
  *fd = -1;
  iovec iov{data, size};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int) * 16)]{};
  msghdr message{};
  message.msg_iov = &iov;
  message.msg_iovlen = 1;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  ssize_t n = recvmsg(socket, &message, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
  unsigned count = 0;
  for (auto* c = CMSG_FIRSTHDR(&message); c; c = CMSG_NXTHDR(&message, c)) {
    if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS || c->cmsg_len < CMSG_LEN(0))
      continue;
    const auto* descriptors = reinterpret_cast<const int*>(CMSG_DATA(c));
    for (size_t i = 0; i < (c->cmsg_len - CMSG_LEN(0)) / sizeof(int); ++i) {
      if (++count == 1)
        *fd = descriptors[i];
      else
        close(descriptors[i]);
    }
  }
  if (n < 0 || (message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) || count > 1) {
    if (*fd >= 0) close(*fd);
    *fd = -1;
    return -1;
  }
  return n;
}
bool Reject(int* fd) {
  if (*fd >= 0) close(*fd);
  *fd = -1;
  return false;
}
}  // namespace
bool ReceiveDescriptor(int socket, void* data, size_t size, int* fd) {
  return ReceiveMessage(socket, data, size, fd) == ssize_t(size) || Reject(fd);
}
bool ReceiveSystemRequest(int socket, SystemRequest* request, int* fd, bool* legacy) {
  *request = {};
  *legacy = false;
  const ssize_t n = ReceiveMessage(socket, request, sizeof(*request), fd);
  if (n == ssize_t(sizeof(*request))) return true;
  if (n != ssize_t(kLegacySystemRequestSize) || request->magic != kLegacySystemProtocol ||
      request->operation != Operation::kReconcile)
    return Reject(fd);
  request->magic = kSystemProtocol;
  request->flags_high = 0;
  *legacy = true;
  return true;
}
namespace {
// Connects `socket` to the system broker, or to the process-local socket of a
// private test daemon, and checks that system or root serves it.
bool ConnectSystemBroker(int socket, bool log_failure) {
  const char* path = getenv("BERBERIS_AOT_SYSTEM_SOCKET");
  if (!path || !*path) path = kSystemSocket;
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  if (strlen(path) >= sizeof(address.sun_path)) return false;
  strcpy(address.sun_path, path);
  if (socket < 0 || connect(socket, reinterpret_cast<sockaddr*>(&address), sizeof(address))) {
    if (log_failure) LogAotAccessFailure(AotAccessOperation::kSystemConnect, errno);
    return false;
  }
  ucred credentials{};
  socklen_t length = sizeof(credentials);
  return !getsockopt(socket, SOL_SOCKET, SO_PEERCRED, &credentials, &length) &&
         (credentials.uid == 1000 || credentials.uid == 0);
}
}  // namespace
int LookupSystemArtifact(int source,
                         uint64_t entry,
                         AotSourceRange range,
                         const LiteTranslateParams& params,
                         bool* verity) {
  ConfigStr enabled("BERBERIS_AOT_SYSTEM", "persist.berberis.aot_system");
  if (enabled.get() && !strcmp(enabled.get(), "0")) return -1;
  ScopedFd socket_fd(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
  if (!ConnectSystemBroker(socket_fd.Get(), true)) return -1;
  auto p = Normalize(params);
  const auto bits = OptionBits(p);
  SystemRequest request{kSystemProtocol,
                        Operation::kLookup,
                        bits.low,
                        *p.target_hwcap,
                        entry,
                        range.offset,
                        range.size,
                        bits.high};
  struct stat source_stat{};
  if (!fstat(source, &source_stat) && source_stat.st_uid == getuid() &&
      getuid() % 100000 >= 10000 && getuid() % 100000 <= 19999)
    request.operation = Operation::kPrivateLookup;
  if (!SendDescriptor(socket_fd.Get(), &request, sizeof(request), source)) return -1;
  pollfd ready{socket_fd.Get(), POLLIN, 0};
  if (poll(&ready, 1, 20) <= 0) return -1;
  SystemReply reply;
  int received = -1;
  if (!ReceiveDescriptor(socket_fd.Get(), &reply, sizeof(reply), &received)) return -1;
  if (reply.magic != kSystemProtocol || reply.status != Status::kHit || reply.verity > 1 ||
      reply.reserved || received < 0) {
    if (received >= 0) close(received);
    return -1;
  }
  *verity = reply.verity;
  return received;
}
bool SendSystemProfile(int source, AotSourceRange range, std::span<const uint64_t> offsets) {
  if (offsets.empty() || offsets.size() > kMaxProfileBatch) return false;
  ConfigStr enabled("BERBERIS_AOT_SYSTEM", "persist.berberis.aot_system");
  if (enabled.get() && !strcmp(enabled.get(), "0")) return false;
  ScopedFd socket_fd(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
  if (!ConnectSystemBroker(socket_fd.Get(), false)) return false;
  SystemRequest request;
  request.operation = Operation::kProfile;
  request.entry = offsets.size();
  request.source_offset = range.offset;
  request.source_size = range.size;
  return SendDescriptor(socket_fd.Get(), &request, sizeof(request), source) &&
         send(socket_fd.Get(), offsets.data(), offsets.size_bytes(), MSG_NOSIGNAL | MSG_DONTWAIT) ==
             ssize_t(offsets.size_bytes());
}
}  // namespace berberis::aot
