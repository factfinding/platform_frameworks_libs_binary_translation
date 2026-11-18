// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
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
bool ReceiveDescriptor(int socket, void* data, size_t size, int* fd) {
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
  if (n != ssize_t(size) || (message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) || count > 1) {
    if (*fd >= 0) close(*fd);
    *fd = -1;
    return false;
  }
  return true;
}
int LookupSystemArtifact(int source,
                         uint64_t entry,
                         AotSourceRange range,
                         const LiteTranslateParams& params,
                         bool* verity) {
  ConfigStr enabled("BERBERIS_AOT_SYSTEM", "persist.berberis.aot_system");
  if (enabled.get() && !strcmp(enabled.get(), "0")) return -1;
  // A process-local override is for private test daemons, not a system property.
  const char* path = getenv("BERBERIS_AOT_SYSTEM_SOCKET");
  if (!path || !*path) path = kSystemSocket;
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  if (strlen(path) >= sizeof(address.sun_path)) return -1;
  strcpy(address.sun_path, path);
  ScopedFd socket_fd(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
  if (socket_fd.Get() < 0 ||
      connect(socket_fd.Get(), reinterpret_cast<sockaddr*>(&address), sizeof(address))) {
    LogAotAccessFailure(AotAccessOperation::kSystemConnect, errno);
    return -1;
  }
  ucred credentials{};
  socklen_t length = sizeof(credentials);
  if (getsockopt(socket_fd.Get(), SOL_SOCKET, SO_PEERCRED, &credentials, &length) ||
      (credentials.uid != 1000 && credentials.uid != 0))
    return -1;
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
}  // namespace berberis::aot
