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
                             size_t descriptor_count,
                             int inherited_fd = -1);
int PrivateSnapshotMain(int argc, char** argv);
class PrivateAotRepository {
 public:
  PrivateAotRepository(std::string store, std::string worker);
  ~PrivateAotRepository();
  void Reconcile(const std::map<uid_t, std::string>& generations);
  // Always returns promptly; copying, hashing and compilation run in a worker.
  // Without `compile`, only an existing artifact is returned.
  int Lookup(int source,
             uid_t uid,
             const SystemRequest& request,
             bool* verity,
             bool compile = true);
  void Tick();

  // While paused no snapshot or compiler starts and the running one is killed;
  // a cancelled job is not a failure and is requested again by later lookups.
  void SetPaused(bool paused);
  // Removes every private artifact of an app id (all users) and cancels its
  // running job. Returns the bytes removed.
  uint64_t ClearApp(uint32_t app_id);
  struct Usage {
    uint64_t artifacts = 0, bytes = 0;
  };
  // Published artifacts per full UID.
  std::map<uid_t, Usage> Stats() const;
  struct Active {
    uid_t uid;
    bool compiling;  // false while the snapshot worker copies the source.
    pid_t pid;
    uint64_t budget;
  };
  // Returns false when no private job runs.
  bool ActiveJob(Active* active) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace berberis::aot
#endif
