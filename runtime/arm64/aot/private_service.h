// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_PRIVATE_SERVICE_H_
#define BERBERIS_RUNTIME_ARM64_AOT_PRIVATE_SERVICE_H_
#include <sys/types.h>
#include <map>
#include <memory>
#include "system_service.h"

namespace berberis::aot {
// No app-supplied pathname is opened by the broker. A private source must be a
// regular read-only descriptor owned by the authenticated, installed app UID.
bool PrivateSourceAllowed(int fd, uid_t uid);
bool SnapshotPrivateSource(int source, int snapshot, int digest);
pid_t StartIsolatedAotWorker(const std::string& worker,
                             const char* mode,
                             const std::vector<uint64_t>& args,
                             size_t descriptor_count);
int PrivateSnapshotMain(int argc, char** argv);
class PrivateAotRepository {
 public:
  PrivateAotRepository(std::string store, std::string worker);
  ~PrivateAotRepository();
  void Reconcile(const std::map<uid_t, std::string>& generations);
  // Always returns promptly; copying, hashing and compilation run in a worker.
  int Lookup(int source, uid_t uid, const SystemRequest& request, bool* verity);
  void Tick();

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace berberis::aot
#endif
