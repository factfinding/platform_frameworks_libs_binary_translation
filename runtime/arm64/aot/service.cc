// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <android-base/unique_fd.h>
#include "background.h"
#include "format.h"
#include "selinux.h"
#include "system_service.h"
#include "verity.h"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/auxv.h>
#include <sys/file.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <optional>

#include "berberis/base/scoped_fd.h"
#include "berberis/runtime_primitives/runtime_library.h"

namespace berberis::aot {
namespace {
bool Address(const std::string& directory, sockaddr_un* address) {
  const std::string path = directory + "/compiler.sock";
  if (path.size() >= sizeof(address->sun_path)) return false;
  *address = {};
  address->sun_family = AF_UNIX;
  memcpy(address->sun_path, path.c_str(), path.size() + 1);
  return true;
}
bool PrivateDirectory(const char* path) {
  if (mkdir(path, 0700) && errno != EEXIST) return false;
  struct stat st{};
  return !lstat(path, &st) && S_ISDIR(st.st_mode) && st.st_uid == getuid() && !(st.st_mode & 0077);
}
bool Publish(int source, const std::string& directory, const AotBuildOptions& options) {
  const std::string key = FileKey(source, options.params, options.source_range);
  if (key.empty()) return false;
  std::string temporary = directory + "/.building-XXXXXX";
  android::base::unique_fd output(mkstemp(temporary.data()));
  if (output.get() < 0) return false;
  fcntl(output.get(), F_SETFD, FD_CLOEXEC);
  AotBuildStats stats;
  std::string error;
  bool ok = BuildMappedAot(source, output.get(), options, &stats, &error);
  if (ok && FileKey(source, options.params, options.source_range) != key) {
    error = "source changed during compilation";
    ok = false;
  }
  if (ok) ok = !fsync(output.get());
  output.reset();
  ScopedFd readonly(open(temporary.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
  if (ok) ok = EnableVerity(readonly.Get(), GetVerityPolicy(), &error) != VerityResult::kError;
  if (ok) ok = !fchmod(readonly.Get(), 0400) && !fsync(readonly.Get());
  if (ok) ok = !rename(temporary.c_str(), (directory + "/" + key + ".aot").c_str());
  if (ok) {
    ScopedFd dir(open(directory.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW));
    ok = dir.Get() >= 0 && !fsync(dir.Get());
  }
  if (!ok) {
    unlink(temporary.c_str());
    fprintf(stderr, "AOT: %s (%s)\n", error.c_str(), strerror(errno));
  } else
    printf(
        "{\"artifact\":\"%s.aot\",\"units\":%llu,\"rejected\":%llu,\"code_bytes\":%llu,\"chunks\":%"
        "llu,\"file_bytes\":%llu}\n",
        key.c_str(),
        (unsigned long long)stats.units,
        (unsigned long long)stats.rejected,
        (unsigned long long)stats.code_bytes,
        (unsigned long long)stats.chunks,
        (unsigned long long)stats.file_bytes);
  fflush(stdout);
  return ok;
}
int Serve(const std::string& directory) {
  ScopedFd singleton(open(
      (directory + "/.service.lock").c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600));
  struct stat lock_stat{};
  if (singleton.Get() < 0 || fstat(singleton.Get(), &lock_stat) || !S_ISREG(lock_stat.st_mode) ||
      lock_stat.st_uid != getuid() || (lock_stat.st_mode & 0077) ||
      flock(singleton.Get(), LOCK_EX | LOCK_NB)) {
    fprintf(stderr, "AOT service is already running or store lock is invalid\n");
    return 1;
  }

  sockaddr_un address{};
  if (!Address(directory, &address)) return 2;
  struct stat socket_stat{};
  if (!lstat(address.sun_path, &socket_stat)) {
    if (!S_ISSOCK(socket_stat.st_mode) || socket_stat.st_uid != getuid() ||
        unlink(address.sun_path))
      return 1;
  } else if (errno != ENOENT)
    return 1;
  ScopedFd server(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
  if (server.Get() < 0 ||
      bind(server.Get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)) ||
      listen(server.Get(), 16)) {
    perror("AOT listen");
    return 1;
  }
  chmod(address.sun_path, 0600);
  for (;;) {
    ScopedFd client(accept4(server.Get(), nullptr, nullptr, SOCK_CLOEXEC));
    if (client.Get() < 0) {
      if (errno == EINTR) continue;
      return 1;
    }
    ucred cred{};
    socklen_t size = sizeof(cred);
    if (getsockopt(client.Get(), SOL_SOCKET, SO_PEERCRED, &cred, &size) || cred.uid != getuid())
      continue;
    pollfd ready{client.Get(), POLLIN, 0};
    if (poll(&ready, 1, 100) <= 0) continue;
    Request request{};
    iovec iov{&request, sizeof(request)};
    alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int) * 8)]{};
    msghdr message{};
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    message.msg_control = control;
    message.msg_controllen = sizeof(control);
    ssize_t n = recvmsg(client.Get(), &message, MSG_CMSG_CLOEXEC | MSG_DONTWAIT);
    std::vector<int> descriptors;
    for (auto* c = CMSG_FIRSTHDR(&message); c; c = CMSG_NXTHDR(&message, c)) {
      if (c->cmsg_level != SOL_SOCKET || c->cmsg_type != SCM_RIGHTS || c->cmsg_len < CMSG_LEN(0))
        continue;
      auto* fds = reinterpret_cast<int*>(CMSG_DATA(c));
      for (size_t i = 0; i < (c->cmsg_len - CMSG_LEN(0)) / sizeof(int); ++i)
        descriptors.push_back(fds[i]);
    }
    bool valid = n == sizeof(request) && !(message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) &&
                 descriptors.size() == 1 && request.magic == kMagic &&
                 !(request.hwcap & ~getauxval(AT_HWCAP));
    auto params = OptionsFromBits(request.Options());
    params.target_hwcap = request.hwcap;
    valid = valid && OptionBits(params) == request.Options();
    struct stat st{};
    if (valid) valid = !fstat(descriptors[0], &st) && S_ISREG(st.st_mode);
    if (valid) {
      // One worker at a time bounds peak compiler memory. Each worker is a new
      // process; all analysis arenas die with it, never with an app process.
      pid_t worker = fork();
      if (!worker) {
        close(server.Get());
        close(client.Get());
        EnterIdleScheduling();
        AotBuildOptions options;
        options.params = params;
        options.source_range = {request.source_offset, request.source_size};
        options.entry_vaddrs = {request.entry};
        _exit(Publish(descriptors[0], directory, options) ? 0 : 1);
      }
      if (worker > 0) {
        int status;
        while (waitpid(worker, &status, 0) < 0 && errno == EINTR) {
        }
      }
    }
    for (int fd : descriptors) close(fd);
  }
}
}  // namespace
bool RequestCompilation(const std::string& directory,
                        int source_fd,
                        uint64_t entry,
                        const LiteTranslateParams& params,
                        AotSourceRange range) {
  sockaddr_un address{};
  if (!Address(directory, &address)) return false;
  ScopedFd socket_fd(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0));
  if (socket_fd.Get() < 0 ||
      connect(socket_fd.Get(), reinterpret_cast<sockaddr*>(&address), sizeof(address)))
    return false;
  ucred cred{};
  socklen_t size = sizeof(cred);
  if (getsockopt(socket_fd.Get(), SOL_SOCKET, SO_PEERCRED, &cred, &size) || cred.uid != getuid())
    return false;
  auto p = Normalize(params);
  const auto bits = OptionBits(p);
  Request request{kMagic, bits.low, *p.target_hwcap, entry, range.offset, range.size, bits.high};
  iovec iov{&request, sizeof(request)};
  alignas(cmsghdr) char control[CMSG_SPACE(sizeof(int))]{};
  msghdr message{};
  message.msg_iov = &iov;
  message.msg_iovlen = 1;
  message.msg_control = control;
  message.msg_controllen = sizeof(control);
  auto* c = CMSG_FIRSTHDR(&message);
  c->cmsg_level = SOL_SOCKET;
  c->cmsg_type = SCM_RIGHTS;
  c->cmsg_len = CMSG_LEN(sizeof(int));
  memcpy(CMSG_DATA(c), &source_fd, sizeof(int));
  return sendmsg(socket_fd.Get(), &message, MSG_NOSIGNAL | MSG_DONTWAIT) == sizeof(request);
}
}  // namespace berberis::aot

extern "C" int BerberisAotMain(int argc, char** argv) {
  using namespace berberis;
  if (argc == 2 && !strcmp(argv[1], "selinux-status")) {
    aot::LogSelinuxStatus("probe", true);
    return 0;
  }
  if (argc >= 2 && (!strcmp(argv[1], "serve-system") || !strcmp(argv[1], "system-sync") ||
                    !strcmp(argv[1], "private-snapshot") || !strcmp(argv[1], "worker") ||
                    !strcmp(argv[1], "ctl"))) {
    InitHostEntries();
    return aot::SystemMain(argc, argv);
  }
  if (argc < 3 || (strcmp(argv[1], "serve") && strcmp(argv[1], "compile"))) {
    fprintf(stderr,
            "usage: berberis_aot serve PRIVATE_STORE\n"
            "       berberis_aot compile ELF PRIVATE_STORE [--flags=NUMBER] [--flags-high=NUMBER] "
            "[ENTRY_VADDR ...]\n"
            "       berberis_aot selinux-status\n");
    return 2;
  }
  InitHostEntries();
  if (!strcmp(argv[1], "serve")) {
    if (argc != 3 || !aot::PrivateDirectory(argv[2])) return 2;
    aot::LogSelinuxStatus("private-service", true);
    return aot::Serve(argv[2]);
  }
  if (argc < 4 || !aot::PrivateDirectory(argv[3])) return 2;
  aot::LogSelinuxStatus("compiler", true);
  ScopedFd source(open(argv[2], O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  if (source.Get() < 0) {
    perror("AOT source");
    return 1;
  }
  AotBuildOptions options;
  options.params.enable_integer_ir = true;
  options.params.enable_forward_links = true;
  std::optional<aot::OptionWords> bits;
  for (int i = 4; i < argc; ++i) {
    const bool low = !strncmp(argv[i], "--flags=", 8);
    const bool high = !strncmp(argv[i], "--flags-high=", 13);
    const char* value = argv[i] + (low ? 8 : high ? 13 : 0);
    char* end;
    errno = 0;
    uint64_t number = strtoull(value, &end, 0);
    if (errno || end == value || *end) return 2;
    if (low || high) {
      if (!bits) bits.emplace();
      (low ? bits->low : bits->high) = number;
    } else {
      options.entry_vaddrs.push_back(number);
    }
  }
  if (bits) {
    options.params = aot::OptionsFromBits(*bits);
    if (aot::OptionBits(options.params) != *bits) return 2;
  }
  return aot::Publish(source.Get(), argv[3], options) ? 0 : 1;
}
