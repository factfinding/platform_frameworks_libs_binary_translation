// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "system_service.h"
#include "background.h"
#include "control.h"
#include "private_service.h"
#include "profile.h"
#include "selinux.h"
#include "verity.h"

#include <android-base/unique_fd.h>
#include <dirent.h>
#include <fcntl.h>
#include <grp.h>
#include <linux/capability.h>
#include <poll.h>
#include <signal.h>
#include <sys/auxv.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <functional>
#include <iterator>
#include <map>
#include <set>
#include <sstream>
#include <utility>
#include <vector>

#include "berberis/base/logging.h"

namespace berberis::aot {
namespace {
using android::base::unique_fd;
constexpr uid_t kSystemUid = 1000;
constexpr uid_t kWorkerUid = 65534;
constexpr size_t kMaxManifest = 8 * 1024 * 1024;  // Control metadata, never code capacity.
constexpr size_t kMaxPendingJobs = 1024;          // Bound broker memory, not artifact size.
constexpr size_t kMaxPolicy = 256 * 1024;
constexpr uid_t kShellUid = 2000;
// Guest system libraries of the native bridge: every ARM64 application loads
// them, so they are sources of their own (policy `system`) whose artifacts
// serve any UID. /system/bin/arm64 is not listable by system (root:shell
// 0751), so its guest linker is named.
constexpr const char* kSystemSourceDirectory = "/system/lib64/arm64";
constexpr const char* kSystemSourceFiles[] = {"/system/bin/arm64/linker64"};
bool Number(std::string_view text, uint64_t* value) {
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), *value);
  return error == std::errc() && end == text.data() + text.size();
}
bool TrustedFile(int fd) {
  struct stat st{};
  return fd >= 0 && !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size >= 0 &&
         (st.st_uid == 0 || st.st_uid == kSystemUid) && !(st.st_mode & 0022);
}
bool InstalledPath(const std::string& path) {
  if (path.find("/../") != std::string::npos || path.find("/./") != std::string::npos ||
      path.find('\0') != std::string::npos || path.find('\r') != std::string::npos)
    return false;
  for (const char* prefix :
       {"/data/app/", "/system/", "/system_ext/", "/product/", "/vendor/", "/apex/"})
    if (path.starts_with(prefix)) return true;
  return false;
}
unique_fd OpenSource(const std::string& path) {
  unique_fd fd(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK));
  if (!TrustedFile(fd.get())) fd.reset();
  return fd;
}
std::string SourceId(int fd) {
  return FileKey(fd, LiteTranslateParams{});
}
bool ReadText(int fd, size_t limit, std::string* text) {
  struct stat st{};
  if (fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_size < 0 || uint64_t(st.st_size) > limit)
    return false;
  text->resize(st.st_size);
  return ReadAt(fd, text->data(), text->size(), 0);
}
bool StoreText(const std::string& path, const std::string& text) {
  std::string temporary = path + ".tmp-XXXXXX";
  unique_fd fd(mkostemp(temporary.data(), O_CLOEXEC));
  bool ok = fd >= 0 && WriteAt(fd, text.data(), text.size(), 0) && !fsync(fd) &&
            !fchmod(fd, 0600) && !rename(temporary.c_str(), path.c_str());
  if (!ok) unlink(temporary.c_str());
  return ok;
}
struct Source {
  std::string path;
  bool system = false;  // A guest system library (kSystemSourceDirectory).
  std::set<uid_t> users;
  std::vector<AotSourceRange> ranges;
  std::vector<std::string> profile_keys;  // ProfileKey() of each range.
};
struct Job {
  std::string id, key, path;
  AotBuildOptions options;
  unsigned failures = 0;  // Recorded failed attempts at this key.
  bool rebuild = false;   // Requested through the control interface.
  std::string profile;    // berberis.aot_profile_units: its profile key, if any.
};
bool ProfileUnits(const LiteTranslateParams& params) {
  return params.enable_aot_function_units && AotProfileUnitsEnabled();
}
// Adds the guest system libraries (kSystemSourceDirectory, kSystemSourceFiles)
// to an inventory. They belong to no package; an application that lists one of
// them too does not change that.
void AddSystemSources(std::map<std::string, Source>* sources) {
  std::vector<std::string> paths(std::begin(kSystemSourceFiles), std::end(kSystemSourceFiles));
  if (DIR* directory = opendir(kSystemSourceDirectory)) {
    while (auto* entry = readdir(directory)) {
      const std::string name = entry->d_name;
      if (name.ends_with(".so")) paths.push_back(std::string(kSystemSourceDirectory) + "/" + name);
    }
    closedir(directory);
  }
  std::sort(paths.begin(), paths.end());
  for (const auto& path : paths) {
    auto source = OpenSource(path);
    if (source < 0) continue;
    auto ranges = SourceRanges(source);  // Empty unless an ARM64 ELF file.
    const std::string id = ranges.empty() ? std::string() : SourceId(source);
    if (id.empty()) continue;
    auto& record = (*sources)[id];
    if (record.path.empty()) {
      record.path = path;
      record.ranges = std::move(ranges);
      for (auto range : record.ranges) record.profile_keys.push_back(ProfileKey(source, range));
    }
    record.system = true;
  }
}

class Broker {
 public:
  Broker(std::string store, std::string worker)
      : store_(std::move(store)), worker_(std::move(worker)), private_(store_, worker_) {}
  bool Reconcile(const std::string& manifest, bool persist) {
    if (!manifest.starts_with("BERBERIS-PACKAGES-1\n") || manifest.size() > kMaxManifest)
      return false;
    std::map<std::string, Source> next;
    std::istringstream input(manifest.substr(strlen("BERBERIS-PACKAGES-1\n")));
    std::string line;
    while (std::getline(input, line)) {
      if (line.empty()) continue;
      const size_t tab = line.find('\t');
      uint64_t uid;
      if (tab == std::string::npos || !Number(std::string_view(line).substr(0, tab), &uid) ||
          uid > UINT32_MAX || !InstalledPath(line.substr(tab + 1)))
        return false;
      const std::string path = line.substr(tab + 1);
      auto source = OpenSource(path);
      if (source < 0) continue;  // A concurrent package replacement is reconciled again.
      const std::string id = SourceId(source);
      if (id.empty()) continue;
      auto& record = next[id];
      if (record.path.empty()) {
        record.path = path;
        record.ranges = SourceRanges(source);
        for (auto range : record.ranges) record.profile_keys.push_back(ProfileKey(source, range));
      }
      record.users.insert(uid);
    }
    AddSystemSources(&next);
    if (persist && !StoreText(store_ + "/packages", manifest)) return false;
    sources_ = std::move(next);
    // Package/source generations prevent reuse after uninstall, UID recycling or
    // package replacement. Full Android UIDs keep separate users isolated.
    std::map<uid_t, std::string> identities, generations;
    for (const auto& [id, source] : sources_)
      for (uid_t uid : source.users) identities[uid] += id + "\n";
    for (const auto& [uid, text] : identities)
      generations[uid] =
          Hex(Digest(std::span(reinterpret_cast<const uint8_t*>(text.data()), text.size())));
    private_.Reconcile(generations);
    // Unlink only files belonging to this private repository. Live file mappings
    // remain valid after unlink; no executing process is unmapped during cleanup.
    GarbageCollect();
    LoadPackages();
    Requeue("reconciled");
    return true;
  }
  // Rebuilds the queues from the inventory and the policy: the guest system
  // libraries, applications set on and requested rebuilds first, then other
  // allowed sources, then due retries.
  void Requeue(const char* why) {
    queued_.clear();
    priority_.clear();
    jobs_.clear();
    retries_.clear();
    auto params = SystemCompileParams();
    std::set<std::string> rebuilding;
    for (const auto& [key, id] : rebuild_) rebuilding.insert(id);
    // Two passes so that the pending-job bound never crowds out preferred work.
    // Within each, the guest system libraries go ahead of the applications'
    // sources: every application loads them (sources_ is ordered by id, which
    // otherwise interleaved them with the applications set on).
    for (bool first : {true, false})
      for (bool system : {true, false})
        for (const auto& [id, source] : sources_) {
          if (source.system != system) continue;
          const AotDecision decision = Decide(source);
          if (first != (decision == AotDecision::kPriority || rebuilding.contains(id))) continue;
          for (auto range : source.ranges) Queue(id, source, range, params, 0, decision);
        }
    // Sources that never failed come first; a retry never delays new work.
    std::stable_sort(retries_.begin(), retries_.end(), [](const Job& a, const Job& b) {
      return a.failures < b.failures;
    });
    // A policy change can withdraw running jobs; that is not a failure.
    for (auto& slot : slots_)
      if (slot.child > 0 && !slot.job.rebuild && DecideId(slot.job.id) == AotDecision::kSkip)
        Cancel(slot);
    fprintf(stderr,
            "berberis-aotd: %s sources=%zu priority=%zu queued=%zu retries=%zu\n",
            why,
            sources_.size(),
            priority_.size(),
            jobs_.size(),
            retries_.size());
    ALOGI("berberis-aot: %s sources=%zu priority=%zu queued=%zu retries=%zu",
          why,
          sources_.size(),
          priority_.size(),
          jobs_.size(),
          retries_.size());
  }
  void Load() {
    LoadPolicy();
    private_.SetPaused(policy_.paused);
    unique_fd fd(open((store_ + "/packages").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    std::string text;
    if (TrustedFile(fd) && ReadText(fd, kMaxManifest, &text)) Reconcile(text, false);
    // Unpublished staging files left by a killed broker are safe to discard.
    DIR* directory = opendir(store_.c_str());
    if (!directory) return;
    while (auto* entry = readdir(directory)) {
      std::string name = entry->d_name;
      if (name.starts_with(".building-") || name.find(".tmp-") != std::string::npos)
        unlink((store_ + "/" + name).c_str());
    }
    closedir(directory);
  }
  void Handle(int client) {
    ucred peer{};
    socklen_t length = sizeof(peer);
    if (getsockopt(client, SOL_SOCKET, SO_PEERCRED, &peer, &length)) return;
    pollfd ready{client, POLLIN, 0};
    if (poll(&ready, 1, 40) <= 0) return;
    SystemRequest request;
    int received = -1;
    bool legacy = false;
    if (!ReceiveSystemRequest(client, &request, &received, &legacy)) return;
    unique_fd source(received);
    SystemReply reply;
    if (legacy) reply.magic = kLegacySystemProtocol;
    auto respond = [&](Status status, int artifact = -1, bool verity = false) {
      reply.status = status;
      reply.verity = verity;
      SendDescriptor(client, &reply, sizeof(reply), artifact);
    };
    if (source < 0 || request.magic != kSystemProtocol ||
        (fcntl(source, F_GETFL) & O_ACCMODE) != O_RDONLY)
      return respond(Status::kInvalid);
    if (request.operation == Operation::kReconcile) {
      if (peer.uid != kSystemUid && peer.uid != 0) return respond(Status::kDenied);
      std::string text;
      return respond(ReadText(source, kMaxManifest, &text) && Reconcile(text, true)
                         ? Status::kAccepted
                         : Status::kInvalid);
    }
    if (request.operation == Operation::kControl) {
      if (peer.uid != 0 && peer.uid != kSystemUid && peer.uid != kShellUid)
        return respond(Status::kDenied);
      std::string text, response, error = "invalid control request";
      ControlCommand command;
      const bool ok = ReadControl(source, &text) && ParseControlCommand(text, &command) &&
                      Control(command, &response, &error);
      unique_fd document(MemoryText(ok ? response : "{\"error\":" + JsonString(error) + "}\n"));
      return respond(ok ? Status::kAccepted : Status::kInvalid, document);
    }
    if (request.operation == Operation::kPrivateLookup) {
      if (!PrivateSourceAllowed(source, peer.uid)) return respond(Status::kDenied);
      const auto approved = SystemCompileParams();
      if (request.Options() != OptionBits(approved) || request.hwcap != *approved.target_hwcap)
        return respond(Status::kMiss);
      bool verity = false;
      // Existing artifacts keep serving; the policy only governs new compiles.
      const bool compile =
          !policy_.paused && DecideCompile(policy_, PackagesOfUid(peer.uid)) != AotDecision::kSkip;
      unique_fd artifact(private_.Lookup(source, peer.uid, request, &verity, compile));
      return respond(artifact >= 0 ? Status::kHit : Status::kMiss, artifact, verity);
    }
    if (request.operation == Operation::kProfile)
      return respond(ReceiveProfile(client, source, peer.uid, request));
    if (request.operation != Operation::kLookup || !TrustedFile(source) ||
        (request.hwcap & ~getauxval(AT_HWCAP)))
      return respond(Status::kInvalid);
    const std::string id = SourceId(source);
    auto record = sources_.find(id);
    if (record == sources_.end() || !UsableBy(record->second, peer.uid))
      return respond(Status::kDenied);
    // Verify the installed pathname still resolves to the registered inode.
    // This also closes the interval before the package-change broadcast arrives.
    auto current = OpenSource(record->second.path);
    if (current < 0 || SourceId(current) != id) return respond(Status::kMiss);
    AotSourceRange range{request.source_offset, request.source_size};
    if (std::none_of(record->second.ranges.begin(), record->second.ranges.end(), [&](auto r) {
          return r.offset == range.offset && r.size == range.size;
        }))
      return respond(Status::kInvalid);
    auto params = OptionsFromBits(request.Options());
    params.target_hwcap = request.hwcap;
    if (OptionBits(params) != request.Options()) return respond(Status::kInvalid);
    // Applications cannot create arbitrarily many flag/HWCAP variants in the
    // shared repository. Process-local experimental profiles keep using JIT or
    // the same-UID private adapter; system policy owns the shared compile profile.
    const auto approved = SystemCompileParams();
    if (request.Options() != OptionBits(approved) || request.hwcap != *approved.target_hwcap)
      return respond(Status::kMiss);
    const std::string key = FileKey(source, params, range);
    bool verity = false;
    auto artifact = OpenArtifact(key, id, &verity);
    if (artifact >= 0) return respond(Status::kHit, artifact, verity);
    Queue(id, record->second, range, params, request.entry, Decide(record->second));
    respond(Status::kMiss);
  }
  void Tick() {
    private_.Tick();
    bool requeue = false;
    for (auto& slot : slots_) {
      if (slot.child <= 0) continue;
      int status;
      pid_t result = waitpid(slot.child, &status, WNOHANG);
      if (!result || (result < 0 && errno == EINTR)) continue;
      requeue |= Complete(slot, result, status);
    }
    // The requeue that cancelled a job skipped it while it was running; queue
    // it again if it is still wanted (a rebuild, or a cleared source).
    if (requeue) Requeue("cancelled");
    if (const time_t now = time(nullptr); now - profile_tick_ >= 60) {
      profile_tick_ = now;
      MaintainProfiles(now);
    }
    for (auto& slot : slots_) {
      if (policy_.paused || Running() >= policy_.workers) break;
      if (slot.child <= 0 && !StartNext(slot)) break;
    }
  }

 private:
  // berberis.aot_profile_units: the profile of a large source range.
  struct ProfileState {
    Profile profile;
    std::string id;  // The source.
    AotSourceRange range;
    time_t changed = 0;  // When it last grew.
    bool dirty = false;  // Grown since it was stored.
  };
  ProfileState& LoadProfile(const std::string& key, const std::string& id, AotSourceRange range) {
    auto [it, inserted] = profiles_.try_emplace(key);
    auto& state = it->second;
    if (inserted) {
      unique_fd fd(
          open((store_ + "/" + key + ".profile").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
      struct stat st{};
      if (TrustedFile(fd) && !fstat(fd, &st) && ReadProfile(fd, &state.profile))
        state.changed = st.st_mtime;
      else
        state.profile = {};
    }
    state.id = id;
    state.range = range;
    return state;
  }
  bool SaveProfile(const std::string& key, ProfileState& state) {
    if (!state.dirty) return true;
    state.dirty = !StoreText(store_ + "/" + key + ".profile", FormatProfile(state.profile));
    return !state.dirty;
  }
  bool ProfileCounts(const std::string& key, uint64_t* count, uint64_t* compiled) {
    if (auto found = profiles_.find(key); found != profiles_.end()) {
      *count = found->second.profile.offsets.size();
      *compiled = found->second.profile.compiled;
      return true;
    }
    unique_fd fd(
        open((store_ + "/" + key + ".profile").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    return TrustedFile(fd) && ReadProfileCounts(fd, count, compiled);
  }
  // Operation::kProfile: merges the offsets that follow the request into the
  // profile of a large range of an installed source of the peer's.
  Status ReceiveProfile(int client, int source, uid_t uid, const SystemRequest& request) {
    if (!AotProfileUnitsEnabled() || !TrustedFile(source) || !request.entry ||
        request.entry > kMaxProfileBatch)
      return Status::kInvalid;
    std::vector<uint64_t> offsets(request.entry);
    iovec iov{offsets.data(), offsets.size() * sizeof(uint64_t)};
    msghdr message{};
    message.msg_iov = &iov;
    message.msg_iovlen = 1;
    pollfd ready{client, POLLIN, 0};
    // Without a control buffer, descriptors sent along are closed (MSG_CTRUNC).
    if (poll(&ready, 1, 40) <= 0 ||
        recvmsg(client, &message, MSG_DONTWAIT) != ssize_t(iov.iov_len) ||
        (message.msg_flags & (MSG_TRUNC | MSG_CTRUNC)))
      return Status::kInvalid;
    const std::string id = SourceId(source);
    auto record = sources_.find(id);
    if (record == sources_.end() || !UsableBy(record->second, uid)) return Status::kDenied;
    auto current = OpenSource(record->second.path);
    if (current < 0 || SourceId(current) != id) return Status::kMiss;
    const AotSourceRange range{request.source_offset, request.source_size};
    const auto& ranges = record->second.ranges;
    std::string key;
    for (size_t i = 0; i < ranges.size() && i < record->second.profile_keys.size(); ++i)
      if (ranges[i].offset == range.offset && ranges[i].size == range.size)
        key = record->second.profile_keys[i];
    const auto segments = ExecutableSegments(source, range);
    if (key.empty() || ExecutableBytes(segments) <= ProfileMinBytes()) return Status::kInvalid;
    auto& state = LoadProfile(key, id, range);
    if (MergeProfile(&state.profile, offsets, segments, range)) {
      state.dirty = true;
      state.changed = time(nullptr);
    }
    return Status::kAccepted;
  }
  // Once a minute: stores grown profiles and queues those due for a compile.
  void MaintainProfiles(time_t now) {
    const auto params = SystemCompileParams();
    for (auto& [key, state] : profiles_) {
      SaveProfile(key, state);
      auto source = sources_.find(state.id);
      if (!ProfileUnits(params) || source == sources_.end() ||
          !ProfileCompileDue(
              state.profile, std::max<time_t>(0, now - state.changed), ProfileMinOffsets()))
        continue;
      Queue(state.id, source->second, state.range, params, 0, Decide(source->second));
    }
  }
  // One concurrent system compiler.
  struct Slot {
    pid_t child = -1;
    bool cancelled = false;  // Asked to stop; its result is discarded.
    Job job;
    uint64_t budget = 0;  // CPU seconds granted to the child.
    time_t started = 0;
    std::string temporary;
    unique_fd output;
    unique_fd cancel;  // Write end of the worker's cancellation pipe.
    uint64_t profile_count = 0;  // Offsets of the job's profile it compiles.
  };
  size_t Running() const {
    return std::count_if(
        slots_.begin(), slots_.end(), [](const Slot& slot) { return slot.child > 0; });
  }
  bool Running(const std::string& key) const {
    return std::any_of(slots_.begin(), slots_.end(), [&](const Slot& slot) {
      return slot.child > 0 && slot.job.key == key;
    });
  }
  // The worker runs under another UID, so the broker cannot signal it: closing
  // the write end of its pipe asks it to stop within a few units.
  static void Cancel(Slot& slot) {
    if (slot.child > 0 && !slot.cancelled) {
      slot.cancel.reset();
      slot.cancelled = true;
    }
  }
  void CancelAll() {
    for (auto& slot : slots_) Cancel(slot);
  }
  // Publishes or discards a finished child. Returns whether it was cancelled.
  bool Complete(Slot& slot, pid_t result, int status) {
    const Job& job = slot.job;
    // A job stopped by pause, a policy change or clearing is not a failure.
    const bool cancelled = std::exchange(slot.cancelled, false);
    const bool compiled = result == slot.child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
    auto current = OpenSource(job.path);
    // A replaced source is not a compiler failure; its new key starts afresh.
    const bool unchanged = sources_.contains(job.id) && current >= 0 && SourceId(current) == job.id;
    if (result == slot.child && !compiled && unchanged && !cancelled)
      RecordFailure(slot, CompileFailureReason(status, job.options.entry_vaddrs.front() != 0));
    if (!cancelled) rebuild_.erase(job.key);
    bool ok = compiled && unchanged && !cancelled;
    if (ok) ok = !fsync(slot.output);
    slot.output.reset();  // fs-verity requires every writable fd to be closed.
    unique_fd readonly(open(slot.temporary.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    std::string error;
    VerityResult sealed = VerityResult::kError;
    if (ok) {
      sealed = EnableVerity(readonly, GetVerityPolicy(), &error);
      ok = sealed != VerityResult::kError;
    }
    if (ok) ok = !fchmod(readonly, 0400) && !fsync(readonly);
    // The repository and metadata are owned only by the broker. A consumer
    // cannot forge a protection marker or replace an artifact, even without verity.
    if (ok) ok = !rename(slot.temporary.c_str(), (store_ + "/" + job.key + ".aot").c_str());
    if (ok)
      ok = StoreText(store_ + "/" + job.key + ".meta",
                     job.id + (sealed == VerityResult::kEnabled ? "\n1\n" : "\n0\n"));
    if (ok) {
      unique_fd directory(open(store_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
      ok = directory >= 0 && !fsync(directory);
    }
    if (!ok) {
      unlink(slot.temporary.c_str());
      fprintf(stderr,
              "berberis-aotd: %s key=%s %s\n",
              cancelled ? "cancelled" : "compile/publication failed",
              job.key.c_str(),
              error.c_str());
    } else {
      // Also after a no-entry-points record, which a lookup job does not count.
      unlink((store_ + "/" + job.key + ".fail").c_str());
      if (auto found = profiles_.find(job.profile); found != profiles_.end()) {
        auto& profile = found->second.profile;
        profile.compiled = std::min<uint64_t>(slot.profile_count, profile.offsets.size());
        found->second.dirty = true;
        SaveProfile(job.profile, found->second);
      }
      fprintf(stderr,
              "berberis-aotd: published key=%s verity=%s\n",
              job.key.c_str(),
              sealed == VerityResult::kEnabled    ? "enabled"
              : sealed == VerityResult::kDisabled ? "off"
                                                  : "unsupported");
    }
    queued_.erase(job.key);
    slot.child = -1;
    slot.cancel.reset();
    return cancelled;
  }
  // Starts the next queued job in `slot`. Returns false when the queues are
  // empty or a resource is exhausted (the next tick tries again).
  bool StartNext(Slot& slot) {
    while (!priority_.empty() || !jobs_.empty() || !retries_.empty()) {
      auto& queue = !priority_.empty() ? priority_ : !jobs_.empty() ? jobs_ : retries_;
      Job job = std::move(queue.front());
      queue.pop_front();
      queued_.erase(job.key);
      if (!sources_.contains(job.id) || Running(job.key)) continue;
      auto source = OpenSource(job.path);
      if (source < 0 || SourceId(source) != job.id) continue;
      uint64_t bytes = job.options.source_range.size;  // 0 for a whole ELF.
      struct stat st{};
      if (!bytes && !fstat(source, &st)) bytes = st.st_size;
      // berberis.aot_profile_units: the worker reads the stored profile.
      unique_fd profile;
      uint64_t profile_count = 0;
      if (!job.profile.empty()) {
        auto found = profiles_.find(job.profile);
        if (found == profiles_.end() || !SaveProfile(job.profile, found->second)) continue;
        profile_count = found->second.profile.offsets.size();
        profile.reset(open((store_ + "/" + job.profile + ".profile").c_str(),
                           O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
        if (profile < 0) continue;
      }
      slot.job = std::move(job);
      slot.profile_count = profile_count;
      slot.budget =
          slot.job.options.params.enable_aot_function_units
              ? FunctionUnitCpuBudget(
                    ExecutableBytes(ExecutableSegments(source, slot.job.options.source_range)),
                    slot.job.failures)
              : CompileCpuBudget(bytes, slot.job.failures);
      slot.started = time(nullptr);
      slot.temporary = store_ + "/.building-XXXXXX";
      slot.output.reset(mkostemp(slot.temporary.data(), O_CLOEXEC));
      int cancel_pipe[2];
      if (slot.output < 0 || pipe2(cancel_pipe, O_CLOEXEC)) {
        if (slot.output >= 0) unlink(slot.temporary.c_str());
        slot.output.reset();
        return false;
      }
      unique_fd cancel_reader(cancel_pipe[0]);
      slot.cancel.reset(cancel_pipe[1]);
      const auto& options = slot.job.options;
      const std::string in = std::to_string(source.get()), out = std::to_string(slot.output.get());
      const std::string flags = std::to_string(OptionBits(options.params).low);
      const std::string flags_high = std::to_string(OptionBits(options.params).high);
      const std::string hwcap = std::to_string(*options.params.target_hwcap);
      const std::string offset = std::to_string(options.source_range.offset);
      const std::string size = std::to_string(options.source_range.size);
      const std::string entry = std::to_string(options.entry_vaddrs.front());
      const std::string cpu = std::to_string(slot.budget);
      const std::string cancel = std::to_string(cancel_reader.get());
      const std::string profile_arg = profile >= 0 ? std::to_string(profile.get()) : "-";
      slot.child = fork();
      if (!slot.child) {
        // Before the UID drop: the broker owns the idle group.
        JoinIdleCompilerCgroup();
        const pid_t parent = getppid();
        if (setgroups(0, nullptr) || setgid(kWorkerUid) || setuid(kWorkerUid)) _exit(1);
        __user_cap_header_struct cap_header{_LINUX_CAPABILITY_VERSION_3, 0};
        __user_cap_data_struct cap_data[2]{};
        if (prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0) ||
            syscall(SYS_capset, &cap_header, cap_data))
          _exit(1);
        if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != parent || parent == 1) _exit(1);
        // Everything else, including other slots' pipes, is close-on-exec.
        fcntl(source, F_SETFD, 0);
        fcntl(slot.output, F_SETFD, 0);
        fcntl(cancel_reader, F_SETFD, 0);
        if (profile >= 0) fcntl(profile, F_SETFD, 0);
        execl(worker_.c_str(),
              worker_.c_str(),
              "worker",
              in.c_str(),
              out.c_str(),
              flags.c_str(),
              hwcap.c_str(),
              offset.c_str(),
              size.c_str(),
              entry.c_str(),
              cpu.c_str(),
              cancel.c_str(),
              flags_high.c_str(),
              profile_arg.c_str(),
              nullptr);
        _exit(127);
      }
      if (slot.child < 0) {
        slot.output.reset();
        slot.cancel.reset();
        unlink(slot.temporary.c_str());
        return false;
      }
      return true;
    }
    return false;
  }
  unique_fd OpenArtifact(const std::string& key, const std::string& id, bool* verity) {
    unique_fd metadata(
        open((store_ + "/" + key + ".meta").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    std::string text;
    if (!TrustedFile(metadata) || !ReadText(metadata, 128, &text) ||
        (text != id + "\n0\n" && text != id + "\n1\n"))
      return {};
    unique_fd artifact(
        open((store_ + "/" + key + ".aot").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    struct stat st{};
    if (!TrustedFile(artifact) || fstat(artifact, &st) || (st.st_mode & 0222)) return {};
    *verity = text == id + "\n1\n";
    // An off policy changes NEW publications only. Never downgrade a sealed
    // artifact whose kernel integrity state is missing or cannot be measured.
    if (*verity && !MeasureVerity(artifact)) return {};
    return artifact;
  }
  void Queue(const std::string& id,
             const Source& source,
             AotSourceRange range,
             const LiteTranslateParams& params,
             uint64_t entry,
             AotDecision decision) {
    auto fd = OpenSource(source.path);
    if (fd < 0 || SourceId(fd) != id) return;
    const std::string key = FileKey(fd, params, range);
    // A requested rebuild compiles regardless of the policy (not while paused).
    const bool rebuild = rebuild_.contains(key);
    if (decision == AotDecision::kSkip && !rebuild) return;
    // berberis.aot_profile_units: a large range waits for its profile, compiles
    // it, and compiles it again when it has grown (ProfileCompileDue).
    std::string profile;
    bool refresh = false;
    if (ProfileUnits(params)) {
      const auto segments = ExecutableSegments(fd, range);
      if (ExecutableBytes(segments) > ProfileMinBytes()) {
        for (size_t i = 0; i < source.ranges.size() && i < source.profile_keys.size(); ++i)
          if (source.ranges[i].offset == range.offset && source.ranges[i].size == range.size)
            profile = source.profile_keys[i];
        if (profile.empty()) return;
        const auto& state = LoadProfile(profile, id, range);
        if (state.profile.offsets.size() < ProfileMinOffsets()) return;
        refresh = ProfileCompileDue(
            state.profile, std::max<time_t>(0, time(nullptr) - state.changed), ProfileMinOffsets());
      }
    }
    bool verity;
    if ((OpenArtifact(key, id, &verity) >= 0 && !refresh) || Running(key) ||
        priority_.size() + jobs_.size() + retries_.size() >= kMaxPendingJobs ||
        queued_.contains(key))
      return;
    unsigned failures = 0;
    CompileFailureRecord record;
    if (ReadFailure(key, id, &record)) {
      if (!CompileRetryAllowed(record, entry != 0, uint64_t(time(nullptr)))) return;
      // A lookup's entry is new information after a no-entry-points result.
      if (record.reason != kNoEntryPointsReason) failures = record.failures;
    }
    queued_.insert(key);
    Job job{id, key, source.path, {}, failures, rebuild};
    job.profile = profile;
    job.options.source_range = range;
    job.options.params = Normalize(params);
    job.options.entry_vaddrs = {entry};
    auto& queue = failures                                        ? retries_
                  : rebuild || decision == AotDecision::kPriority ? priority_
                                                                  : jobs_;
    queue.push_back(std::move(job));
  }
  // <key>.fail (FormatCompileFailure). The key covers the source file identity,
  // the compile profile and the runtime build, so a replaced source or a new
  // library starts without failures.
  bool ReadFailure(const std::string& key, const std::string& id, CompileFailureRecord* record) {
    unique_fd fd(open((store_ + "/" + key + ".fail").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    std::string text;
    return TrustedFile(fd) && ReadText(fd, 256, &text) && ParseCompileFailure(text, record) &&
           record->source_id == id;
  }
  void RecordFailure(const Slot& slot, const std::string& reason) {
    const Job& job = slot.job;
    const CompileFailureRecord record{
        job.id, std::min(job.failures + 1, kMaxRecordedFailures), uint64_t(time(nullptr)), reason};
    StoreText(store_ + "/" + job.key + ".fail", FormatCompileFailure(record));
    if (reason == kNoEntryPointsReason) {
      ALOGI("berberis-aot: %s has no static entry points; only lookups with an entry compile it",
            job.path.c_str());
      return;
    }
    ALOGW(
        "berberis-aot: compile of %s failed (%s, attempt %u, CPU budget %llu s); "
        "retry after %llu s with a larger budget",
        job.path.c_str(),
        reason.c_str(),
        record.failures,
        static_cast<unsigned long long>(slot.budget),
        static_cast<unsigned long long>(
            RetryDelaySeconds(kSystemRetrySeconds, record.failures, kSystemRetryCapSeconds)));
  }
  void GarbageCollect() {
    DIR* directory = opendir(store_.c_str());
    if (!directory) return;
    std::set<std::string> profile_keys;
    for (const auto& [id, source] : sources_)
      profile_keys.insert(source.profile_keys.begin(), source.profile_keys.end());
    std::erase_if(profiles_, [&](const auto& item) { return !profile_keys.contains(item.first); });
    while (auto* entry = readdir(directory)) {
      std::string name = entry->d_name;
      // A profile belongs to a range of a current source (Source::profile_keys).
      if (name.size() == 72 && name.ends_with(".profile")) {
        const std::string key = name.substr(0, 64);
        if (key.find_first_not_of("0123456789abcdef") == std::string::npos &&
            !profile_keys.contains(key))
          unlink((store_ + "/" + name).c_str());
        continue;
      }
      const bool failure = name.size() == 69 && name.ends_with(".fail");
      if (!((name.size() == 69 && name.ends_with(".meta")) ||
            (name.size() == 68 && name.ends_with(".aot")) || failure))
        continue;
      const std::string key = name.substr(0, 64);
      if (key.find_first_not_of("0123456789abcdef") != std::string::npos) continue;
      // An artifact belongs to the source named by its .meta; a failure record
      // names its source itself.
      const std::string owner = store_ + "/" + key + (failure ? ".fail" : ".meta");
      unique_fd fd(open(owner.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
      std::string text;
      if (!ReadText(fd, 256, &text) || !sources_.contains(text.substr(0, text.find('\n')))) {
        if (failure) {
          unlink(owner.c_str());
          continue;
        }
        unlink((store_ + "/" + key + ".aot").c_str());
        unlink((store_ + "/" + key + ".meta").c_str());
      }
    }
    closedir(directory);
  }
  void LoadPolicy() {
    unique_fd fd(open((store_ + "/policy").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    std::string text;
    if (fd < 0) return;  // Default policy: compile everything.
    if (!TrustedFile(fd) || !ReadText(fd, kMaxPolicy, &text) || !ParseAotPolicy(text, &policy_)) {
      policy_ = {};
      ALOGW("berberis-aot: ignoring an invalid compile policy; compiling all applications");
    }
  }
  bool SavePolicy(std::string* error) {
    const std::string text = FormatAotPolicy(policy_);
    if (text.size() > kMaxPolicy) {
      *error = "policy too large";
      return false;
    }
    if (!StoreText(store_ + "/policy", text)) {
      *error = "cannot write the policy";
      return false;
    }
    return true;
  }
  void LoadPackages() {
    // Readable by system; maps app ids to package names for the policy.
    unique_fd fd(open("/data/system/packages.list", O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    std::string text;
    if (fd >= 0 && ReadText(fd, kMaxManifest, &text)) packages_ = ParsePackagesList(text);
  }
  std::vector<std::string> PackagesOfUid(uid_t uid) const {
    auto found = packages_.find(uid % 100000);
    return found == packages_.end() ? std::vector<std::string>{} : found->second;
  }
  std::vector<std::string> PackagesOf(const Source& source) const {
    std::set<std::string> names;
    for (uid_t uid : source.users)
      for (auto& name : PackagesOfUid(uid)) names.insert(name);
    return {names.begin(), names.end()};
  }
  std::vector<std::string> PackagesOfId(const std::string& id) const {
    auto found = sources_.find(id);
    return found == sources_.end() ? std::vector<std::string>{} : PackagesOf(found->second);
  }
  // Guest system libraries follow `system` and come first; the other sources
  // follow their packages.
  AotDecision Decide(const Source& source) const {
    if (source.system) return policy_.system ? AotDecision::kPriority : AotDecision::kSkip;
    return DecideCompile(policy_, PackagesOf(source));
  }
  AotDecision DecideId(const std::string& id) const {
    auto found = sources_.find(id);
    return found == sources_.end() ? DecideCompile(policy_, {}) : Decide(found->second);
  }
  // A guest system library is readable by every application, and so is its
  // artifact; an installed package's sources serve only its own UIDs.
  static bool UsableBy(const Source& source, uid_t uid) {
    return source.system || source.users.contains(uid);
  }
  bool KnownPackage(const std::string& package) const {
    for (const auto& [app, names] : packages_)
      if (std::find(names.begin(), names.end(), package) != names.end()) return true;
    return false;
  }
  // The client writes one line and closes its end before sending the pipe;
  // never wait for more.
  static bool ReadControl(int fd, std::string* text) {
    if (fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK)) return false;
    char buffer[1025];
    size_t size = 0;
    for (ssize_t n; (n = read(fd, buffer + size, sizeof(buffer) - size)) > 0;) {
      size += n;
      if (size == sizeof(buffer)) return false;
    }
    text->assign(buffer, size);
    return size > 0;
  }
  static unique_fd MemoryText(const std::string& text) {
    unique_fd fd(memfd_create("berberis-aot-control", MFD_CLOEXEC));
    if (fd < 0 || !WriteAt(fd, text.data(), text.size(), 0)) return {};
    return fd;
  }
  bool Control(const ControlCommand& command, std::string* response, std::string* error) {
    const auto& verb = command.verb;
    const auto& args = command.args;
    auto done = [&](const std::string& fields) {
      *response = "{\"ok\":true" + fields + "}\n";
      return true;
    };
    if (verb == "status" && args.empty()) {
      *response = StatusJson();
      return true;
    }
    if (verb == "mode" && args.size() == 1 && (args[0] == "all" || args[0] == "selected")) {
      policy_.mode = args[0] == "all" ? AotMode::kAll : AotMode::kSelected;
      if (!SavePolicy(error)) return false;
      Requeue("policy");
      return done(",\"mode\":" + JsonString(args[0]));
    }
    if ((verb == "pause" || verb == "resume") && args.empty()) {
      policy_.paused = verb == "pause";
      if (!SavePolicy(error)) return false;
      private_.SetPaused(policy_.paused);
      if (policy_.paused)
        CancelAll();
      else
        Requeue("resumed");
      return done(std::string(",\"paused\":") + (policy_.paused ? "true" : "false"));
    }
    unsigned workers;
    if (verb == "workers" && args.size() == 1 && ParseWorkers(args[0], &workers)) {
      // Fewer workers let running compilers finish; more start at the next tick.
      policy_.workers = workers;
      if (!SavePolicy(error)) return false;
      return done(",\"workers\":" + std::to_string(workers));
    }
    if (verb == "app" && args.size() == 2 && ValidPackageName(args[0]) &&
        (args[1] == "on" || args[1] == "off" || args[1] == "default")) {
      if (args[1] == "default")
        policy_.apps.erase(args[0]);
      else
        policy_.apps[args[0]] = args[1] == "on";
      if (!SavePolicy(error)) return false;
      Requeue("policy");
      return done(",\"package\":" + JsonString(args[0]) + ",\"policy\":" + JsonString(args[1]));
    }
    if (verb == "system" && args.size() == 1 && (args[0] == "on" || args[0] == "off")) {
      policy_.system = args[0] == "on";
      if (!SavePolicy(error)) return false;
      Requeue("policy");
      return done(",\"system\":" + JsonString(args[0]));
    }
    if ((verb == "clear" || verb == "rebuild") && args.size() == 1 && args[0] == "system") {
      std::string fields =
          ClearSources([](const Source& source) { return source.system; }, verb == "rebuild");
      Requeue(verb == "rebuild" ? "rebuild" : "cleared");
      return done(",\"system\":true" + fields);
    }
    if ((verb == "clear" || verb == "rebuild") && args.size() == 1 && ValidPackageName(args[0])) {
      if (!KnownPackage(args[0])) {
        *error = "unknown package " + args[0];
        return false;
      }
      std::string fields = ClearPackage(args[0], verb == "rebuild");
      Requeue(verb == "rebuild" ? "rebuild" : "cleared");
      return done(",\"package\":" + JsonString(args[0]) + fields);
    }
    *error = "unknown command " + verb;
    return false;
  }
  // Removes the system and private artifacts and failure records of every
  // source the package uses, including sources it shares with other packages.
  std::string ClearPackage(const std::string& package, bool rebuild) {
    uint64_t shared = 0;
    std::string fields = ClearSources(
        [&](const Source& source) {
          const auto packages = PackagesOf(source);
          if (std::find(packages.begin(), packages.end(), package) == packages.end()) return false;
          shared += packages.size() > 1;
          return true;
        },
        rebuild);
    uint64_t private_bytes = 0;
    for (const auto& [app, names] : packages_)
      if (std::find(names.begin(), names.end(), package) != names.end())
        private_bytes += private_.ClearApp(app);
    return fields + ",\"shared\":" + std::to_string(shared) +
           ",\"private_bytes\":" + std::to_string(private_bytes);
  }
  // Removes the system artifacts and failure records of the sources `selected`
  // picks, and their profiles unless rebuilding (a rebuild compiles them first).
  std::string ClearSources(const std::function<bool(const Source&)>& selected, bool rebuild) {
    uint64_t bytes = 0, artifacts = 0, sources = 0, profiles = 0;
    const auto params = SystemCompileParams();
    for (const auto& [id, source] : sources_) {
      if (!selected(source)) continue;
      ++sources;
      auto fd = OpenSource(source.path);
      if (fd < 0 || SourceId(fd) != id) continue;
      for (auto range : source.ranges) {
        const std::string key = FileKey(fd, params, range);
        for (auto& slot : slots_)
          if (slot.child > 0 && slot.job.key == key) Cancel(slot);
        struct stat st{};
        if (!stat((store_ + "/" + key + ".aot").c_str(), &st)) {
          bytes += st.st_size;
          ++artifacts;
        }
        for (const char* suffix : {".aot", ".meta", ".fail"})
          unlink((store_ + "/" + key + suffix).c_str());
        if (rebuild) rebuild_[key] = id;
      }
      // Clearing also forgets what the application executed; a rebuild keeps it.
      if (!rebuild)
        for (const auto& profile : source.profile_keys) {
          if (!unlink((store_ + "/" + profile + ".profile").c_str())) ++profiles;
          profiles_.erase(profile);
        }
    }
    return ",\"sources\":" + std::to_string(sources) +
           ",\"artifacts\":" + std::to_string(artifacts) + ",\"bytes\":" + std::to_string(bytes) +
           ",\"profiles\":" + std::to_string(profiles);
  }
  std::string StatusJson() {
    struct App {
      std::set<uint32_t> uids;
      uint64_t sources = 0, jobs = 0, published = 0, bytes = 0, queued = 0, failed = 0,
               no_entry = 0, private_artifacts = 0, private_bytes = 0, profile_offsets = 0,
               profile_compiled = 0, profile_waiting = 0;
      std::vector<std::string> failures;
    };
    std::map<std::string, App> apps;
    App system;  // The guest system libraries, apart from any package.
    const auto params = SystemCompileParams();
    for (const auto& [id, source] : sources_) {
      std::vector<std::string> packages;
      if (!source.system) {
        packages = PackagesOf(source);
        if (packages.empty())
          for (uid_t uid : source.users) packages.push_back("uid:" + std::to_string(uid));
      }
      auto fd = OpenSource(source.path);
      const bool current = fd >= 0 && SourceId(fd) == id;
      std::vector<std::string> failures;
      uint64_t published = 0, bytes = 0, queued = 0, failed = 0, no_entry = 0, profile_waiting = 0;
      for (auto range : source.ranges) {
        if (!current) continue;
        const std::string key = FileKey(fd, params, range);
        CompileFailureRecord record;
        const bool failure = ReadFailure(key, id, &record);
        struct stat st{};
        if (!stat((store_ + "/" + key + ".meta").c_str(), &st) &&
            !stat((store_ + "/" + key + ".aot").c_str(), &st)) {
          ++published;
          bytes += st.st_size;
        } else if (queued_.contains(key) || Running(key)) {
          ++queued;
        } else if (!failure && ProfileUnits(params) &&
                   ExecutableBytes(ExecutableSegments(fd, range)) > ProfileMinBytes()) {
          // A large range is not queued before its profile suffices (Queue).
          ++profile_waiting;
        }
        if (failure) {
          ++(record.reason == kNoEntryPointsReason ? no_entry : failed);
          failures.push_back("{\"path\":" + JsonString(source.path) +
                             ",\"offset\":" + std::to_string(range.offset) +
                             ",\"reason\":" + JsonString(record.reason) +
                             ",\"attempts\":" + std::to_string(record.failures) + "}");
        }
      }
      uint64_t profile_offsets = 0, profile_compiled = 0;
      for (const auto& profile : source.profile_keys) {
        uint64_t count = 0, compiled = 0;
        if (current && ProfileCounts(profile, &count, &compiled)) {
          profile_offsets += count;
          profile_compiled += compiled;
        }
      }
      auto add = [&](App& app) {
        for (uid_t uid : source.users) app.uids.insert(uid);
        ++app.sources;
        app.profile_offsets += profile_offsets;
        app.profile_compiled += profile_compiled;
        app.jobs += source.ranges.size();
        app.published += published;
        app.bytes += bytes;
        app.queued += queued;
        app.failed += failed;
        app.no_entry += no_entry;
        app.profile_waiting += profile_waiting;
        for (const auto& failure : failures)
          if (app.failures.size() < 32) app.failures.push_back(failure);
      };
      if (source.system) add(system);
      for (const auto& package : packages) add(apps[package]);
    }
    for (const auto& [uid, usage] : private_.Stats()) {
      for (const auto& package : PackagesOfUid(uid)) {
        auto& app = apps[package];
        app.uids.insert(uid);
        app.private_artifacts += usage.artifacts;
        app.private_bytes += usage.bytes;
      }
    }
    for (const auto& [package, on] : policy_.apps) apps[package];  // Show every override.
    // Repository totals from the directory itself, without double counting.
    uint64_t store_bytes = 0, artifacts = 0, failure_records = 0;
    if (DIR* directory = opendir(store_.c_str())) {
      while (auto* entry = readdir(directory)) {
        const std::string name = entry->d_name;
        struct stat st{};
        if (name.size() == 68 && name.ends_with(".aot") &&
            !stat((store_ + "/" + name).c_str(), &st)) {
          ++artifacts;
          store_bytes += st.st_size;
        }
        if (name.size() == 69 && name.ends_with(".fail")) ++failure_records;
      }
      closedir(directory);
    }
    uint64_t private_total = 0;
    for (const auto& [uid, usage] : private_.Stats()) private_total += usage.bytes;
    struct statvfs space{};
    const uint64_t available =
        statvfs(store_.c_str(), &space) ? 0 : uint64_t(space.f_bavail) * space.f_frsize;

    std::string json = "{\"version\":1,\"mode\":";
    json += policy_.mode == AotMode::kAll ? "\"all\"" : "\"selected\"";
    json += std::string(",\"paused\":") + (policy_.paused ? "true" : "false");
    json += ",\"store\":{\"bytes\":" + std::to_string(store_bytes) +
            ",\"artifacts\":" + std::to_string(artifacts) +
            ",\"private_bytes\":" + std::to_string(private_total) +
            ",\"failure_records\":" + std::to_string(failure_records) +
            ",\"free\":" + std::to_string(available) + "}";
    json += ",\"queue\":{\"priority\":" + std::to_string(priority_.size()) +
            ",\"jobs\":" + std::to_string(jobs_.size()) +
            ",\"retries\":" + std::to_string(retries_.size()) + "}";
    // "active" is the first running job, kept for older clients; "running"
    // lists every concurrent compiler.
    std::string running, first_running;
    for (const auto& slot : slots_) {
      if (slot.child <= 0) continue;
      std::string packages;
      auto source = sources_.find(slot.job.id);
      const bool system_source = source != sources_.end() && source->second.system;
      if (!system_source)
        for (const auto& name : PackagesOfId(slot.job.id))
          packages += (packages.empty() ? "" : ",") + JsonString(name);
      const std::string entry =
          "{\"path\":" + JsonString(slot.job.path) +
          ",\"offset\":" + std::to_string(slot.job.options.source_range.offset) +
          ",\"packages\":[" + packages + "]" + ",\"system\":" + (system_source ? "true" : "false") +
          ",\"cpu\":" + std::to_string(CompilerCpuSeconds(slot.child)) +
          ",\"budget\":" + std::to_string(slot.budget) +
          ",\"elapsed\":" + std::to_string(uint64_t(time(nullptr) - slot.started)) +
          ",\"rebuild\":" + (slot.job.rebuild ? "true" : "false") + "}";
      running += (running.empty() ? "" : ",") + entry;
      if (first_running.empty()) first_running = entry;
    }
    json += ",\"workers\":" + std::to_string(policy_.workers);
    json += ",\"max_workers\":" + std::to_string(kMaxCompileWorkers);
    json += ",\"running\":[" + running + "]";
    json += ",\"active\":" + (first_running.empty() ? std::string("null") : first_running);
    PrivateAotRepository::Active job;
    json += ",\"private_active\":";
    if (private_.ActiveJob(&job)) {
      std::string packages;
      for (const auto& name : PackagesOfUid(job.uid))
        packages += (packages.empty() ? "" : ",") + JsonString(name);
      json += "{\"uid\":" + std::to_string(job.uid) + ",\"packages\":[" + packages + "]" +
              ",\"stage\":" + (job.compiling ? "\"compile\"" : "\"snapshot\"") +
              ",\"cpu\":" + std::to_string(CompilerCpuSeconds(job.pid)) +
              ",\"budget\":" + std::to_string(job.budget) + "}";
    } else {
      json += "null";
    }
    // The guest system libraries: shared by every application, so not in "apps".
    std::string system_failures;
    for (const auto& failure : system.failures)
      system_failures += (system_failures.empty() ? "" : ",") + failure;
    json += std::string(",\"system\":{\"policy\":") + (policy_.system ? "\"on\"" : "\"off\"") +
            ",\"sources\":" + std::to_string(system.sources) +
            ",\"jobs\":" + std::to_string(system.jobs) +
            ",\"published\":" + std::to_string(system.published) +
            ",\"bytes\":" + std::to_string(system.bytes) +
            ",\"queued\":" + std::to_string(system.queued) +
            ",\"failed\":" + std::to_string(system.failed) +
            ",\"no_entry\":" + std::to_string(system.no_entry) + ",\"failures\":[" +
            system_failures + "]}";
    json += ",\"apps\":[";
    bool first = true;
    for (const auto& [package, app] : apps) {
      std::string uids;
      for (uint32_t uid : app.uids) uids += (uids.empty() ? "" : ",") + std::to_string(uid);
      std::string failures;
      for (const auto& failure : app.failures) failures += (failures.empty() ? "" : ",") + failure;
      const bool named = ValidPackageName(package);
      json +=
          std::string(first ? "" : ",") + "{\"package\":" + JsonString(package) + ",\"uids\":[" +
          uids + "]" +
          ",\"policy\":" + JsonString(named ? AppPolicyName(policy_, package) : "default") +
          ",\"compile\":" +
          (DecideCompile(policy_, named ? std::vector{package} : std::vector<std::string>{}) !=
                   AotDecision::kSkip
               ? "true"
               : "false") +
          ",\"sources\":" + std::to_string(app.sources) + ",\"jobs\":" + std::to_string(app.jobs) +
          ",\"published\":" + std::to_string(app.published) +
          ",\"bytes\":" + std::to_string(app.bytes) + ",\"queued\":" + std::to_string(app.queued) +
          ",\"failed\":" + std::to_string(app.failed) +
          ",\"no_entry\":" + std::to_string(app.no_entry) +
          ",\"profile_offsets\":" + std::to_string(app.profile_offsets) +
          ",\"profile_compiled\":" + std::to_string(app.profile_compiled) +
          ",\"profile_waiting\":" + std::to_string(app.profile_waiting) +
          ",\"private_artifacts\":" + std::to_string(app.private_artifacts) +
          ",\"private_bytes\":" + std::to_string(app.private_bytes) + ",\"failures\":[" + failures +
          "]}";
      first = false;
    }
    return json + "]}\n";
  }

  std::string store_, worker_;
  PrivateAotRepository private_;
  std::map<std::string, Source> sources_;
  AotPolicy policy_;
  std::map<uint32_t, std::vector<std::string>> packages_;  // App id -> packages.
  // Applications set on and requested rebuilds run first; retries of failed
  // jobs never delay new work.
  std::deque<Job> priority_, jobs_, retries_;
  std::set<std::string> queued_;
  std::map<std::string, std::string> rebuild_;  // Key -> source id.
  // Policy workers decide how many of these run at once.
  std::vector<Slot> slots_ = std::vector<Slot>(kMaxCompileWorkers);
  std::map<std::string, ProfileState> profiles_;  // By profile key, loaded on use.
  time_t profile_tick_ = 0;
};

int Worker(int argc, char** argv) {
  if ((argc != 12 && argc != 13) || getuid() != kWorkerUid) return 2;
  LogSelinuxStatus("worker", true);
  // in out flags hwcap offset size entry cpu cancel flags_high [profile]: the
  // system broker adds "-" or the descriptor of a stored profile.
  uint64_t values[10];
  for (int i = 0; i < 10; ++i)
    if (!Number(argv[i + 2], &values[i])) return 2;
  if (values[0] > INT_MAX || values[1] > INT_MAX || values[7] < kMinCompileCpuSeconds ||
      values[7] > kMaxCompileCpuSeconds || values[8] > INT_MAX)
    return 2;
  // SIGXCPU at the budget identifies an exhausted budget; SIGKILL is the backstop.
  rlimit core{0, 0}, cpu{values[7], values[7] + 5};
  if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || prctl(PR_SET_DUMPABLE, 0) ||
      setrlimit(RLIMIT_CORE, &core) || setrlimit(RLIMIT_CPU, &cpu))
    return 1;
  EnterIdleScheduling();
  AotBuildOptions options;
  options.params = OptionsFromBits({values[2], values[9]});
  options.params.target_hwcap = values[3];
  options.source_range = {values[4], values[5]};
  options.entry_vaddrs = {values[6]};
  options.cancel_fd = values[8];
  options.complete_function_bytes = ProfileMinBytes();
  options.compile_threads = AotCompileThreads();
  if (argc == 13 && strcmp(argv[12], "-")) {
    uint64_t descriptor;
    Profile profile;
    if (!Number(argv[12], &descriptor) || descriptor > INT_MAX ||
        !ReadProfile(int(descriptor), &profile))
      return 2;
    close(int(descriptor));
    options.profile_offsets = std::move(profile.offsets);
  }
  AotBuildStats stats;
  std::string error;
  if (BuildMappedAot(values[0], values[1], options, &stats, &error)) return 0;
  fprintf(stderr, "berberis-aot-worker: %s\n", error.c_str());
  if (error == "cancelled") return 1;  // Requested by the broker; not worth a warning.
  // init discards the broker's stderr, which the worker inherits.
  char source[PATH_MAX] = "?";
  const std::string link = "/proc/self/fd/" + std::to_string(values[0]);
  const ssize_t length = readlink(link.c_str(), source, sizeof(source) - 1);
  if (length > 0) source[length] = 0;
  ALOGW("berberis-aot: worker failed on %s range %llu+%llu entry %#llx: %s",
        source,
        static_cast<unsigned long long>(values[4]),
        static_cast<unsigned long long>(values[5]),
        static_cast<unsigned long long>(values[6]),
        error.c_str());
  return stats.no_entry_points ? kCompilerNoEntryPointsExit : 1;
}

// ---- `berberis_aot ctl`: the client of the control operation. ----

// Sends one command line and returns the broker's JSON document.
bool ControlRequest(const std::string& line, std::string* document) {
  unique_fd socket_fd(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
  sockaddr_un address{};
  address.sun_family = AF_UNIX;
  // A process-local override reaches a private test broker, as for lookups.
  const char* path = getenv("BERBERIS_AOT_SYSTEM_SOCKET");
  if (!path || !*path) path = kSystemSocket;
  if (strlen(path) >= sizeof(address.sun_path)) {
    *document = "{\"error\":\"socket path too long\"}\n";
    return false;
  }
  strcpy(address.sun_path, path);
  int pipe_fds[2];
  if (socket_fd < 0 || connect(socket_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) ||
      pipe2(pipe_fds, O_CLOEXEC)) {
    *document = "{\"error\":\"the AOT service is not running\"}\n";
    return false;
  }
  unique_fd reader(pipe_fds[0]), writer(pipe_fds[1]);
  const bool written = write(writer, line.data(), line.size()) == ssize_t(line.size());
  writer.reset();  // EOF: the broker never waits for more.
  SystemRequest request;
  request.operation = Operation::kControl;
  pollfd ready{socket_fd, POLLIN, 0};
  SystemReply reply;
  int received = -1;
  if (!written || !SendDescriptor(socket_fd, &request, sizeof(request), reader) ||
      poll(&ready, 1, 60000) <= 0 ||
      !ReceiveDescriptor(socket_fd, &reply, sizeof(reply), &received)) {
    *document = "{\"error\":\"no reply from the AOT service\"}\n";
    return false;
  }
  unique_fd text(received);
  if (reply.magic != kSystemProtocol || text < 0) {
    *document = reply.status == Status::kDenied
                    ? "{\"error\":\"permission denied (root, system or shell only)\"}\n"
                    : "{\"error\":\"invalid reply from the AOT service\"}\n";
    return false;
  }
  document->clear();
  char buffer[65536];
  for (ssize_t n; (n = pread(text, buffer, sizeof(buffer), document->size())) > 0;)
    document->append(buffer, n);
  while (!document->empty() && document->back() == '\n') document->pop_back();
  return reply.status == Status::kAccepted;
}

// Application processes are named after their package, or "package:process".
bool ApplicationRunning(const std::string& package) {
  DIR* proc = opendir("/proc");
  if (!proc) return false;
  bool running = false;
  while (auto* entry = readdir(proc)) {
    if (!isdigit(entry->d_name[0])) continue;
    unique_fd fd(
        open(("/proc/" + std::string(entry->d_name) + "/cmdline").c_str(), O_RDONLY | O_CLOEXEC));
    char name[256];
    const ssize_t n = fd < 0 ? -1 : read(fd, name, sizeof(name) - 1);
    if (n <= 0) continue;
    name[n] = 0;
    const std::string_view process(name);
    if (process == package || process.starts_with(package + ":")) {
      running = true;
      break;
    }
  }
  closedir(proc);
  return running;
}

// Regular files below `directory`, without following symbolic links.
uint64_t TreeBytes(const std::string& directory, uint64_t* files, bool remove) {
  DIR* dir = opendir(directory.c_str());
  if (!dir) return 0;
  uint64_t bytes = 0;
  while (auto* entry = readdir(dir)) {
    const std::string name = entry->d_name;
    if (name == "." || name == "..") continue;
    const std::string path = directory + "/" + name;
    struct stat st{};
    if (lstat(path.c_str(), &st)) continue;
    if (S_ISDIR(st.st_mode)) {
      bytes += TreeBytes(path, files, remove);
      if (remove) rmdir(path.c_str());
    } else if (S_ISREG(st.st_mode) && (!remove || !unlink(path.c_str()))) {
      bytes += st.st_size;
      ++*files;
    }
  }
  closedir(dir);
  return bytes;
}

// The persistent JIT cache of each user (persistent_code_cache.cc).
std::vector<std::string> JitCacheDirectories(const std::string& package) {
  std::vector<std::string> result;
  DIR* users = opendir("/data/user");
  if (!users) return result;
  while (auto* user = readdir(users)) {
    if (!isdigit(user->d_name[0])) continue;
    const std::string path =
        "/data/user/" + std::string(user->d_name) + "/" + package + "/code_cache/berberis-la64";
    struct stat st{};
    if (!lstat(path.c_str(), &st) && S_ISDIR(st.st_mode)) result.push_back(path);
  }
  closedir(users);
  return result;
}

// {"package":{"bytes":N,"files":N},...} for every application with a cache.
std::string JitCacheStatus() {
  std::map<std::string, std::pair<uint64_t, uint64_t>> usage;
  DIR* users = opendir("/data/user");
  if (!users) return "null";
  while (auto* user = readdir(users)) {
    if (!isdigit(user->d_name[0])) continue;
    const std::string base = "/data/user/" + std::string(user->d_name);
    DIR* apps = opendir(base.c_str());
    if (!apps) continue;
    while (auto* app = readdir(apps)) {
      if (!ValidPackageName(app->d_name)) continue;
      const std::string path = base + "/" + app->d_name + "/code_cache/berberis-la64";
      uint64_t files = 0;
      const uint64_t bytes = TreeBytes(path, &files, false);
      if (!files) continue;
      usage[app->d_name].first += bytes;
      usage[app->d_name].second += files;
    }
    closedir(apps);
  }
  closedir(users);
  std::string json = "{";
  for (const auto& [package, size] : usage)
    json += (json.size() > 1 ? "," : "") + JsonString(package) +
            ":{\"bytes\":" + std::to_string(size.first) +
            ",\"files\":" + std::to_string(size.second) + "}";
  return json + "}";
}

int ControlMain(int argc, char** argv) {
  auto usage = []() {
    fprintf(stderr,
            "usage: berberis_aot ctl status\n"
            "       berberis_aot ctl mode all|selected\n"
            "       berberis_aot ctl pause|resume\n"
            "       berberis_aot ctl workers 1-4\n"
            "       berberis_aot ctl app PACKAGE on|off|default\n"
            "       berberis_aot ctl system on|off\n"
            "       berberis_aot ctl clear PACKAGE [aot|jit|all] [stop]\n"
            "       berberis_aot ctl clear system\n"
            "       berberis_aot ctl rebuild PACKAGE|system\n"
            "Prints one JSON document. Clearing the JIT cache needs root and a\n"
            "stopped application; \"stop\" force-stops it first. \"system\" names\n"
            "the guest system libraries (/system/lib64/arm64, the guest linker).\n");
    return 2;
  };
  if (argc < 3) return usage();
  std::string line;
  std::vector<std::string> words;
  for (int i = 2; i < argc; ++i) words.emplace_back(argv[i]);
  const std::string& verb = words[0];
  std::string document;
  if (verb == "status" && words.size() == 1) {
    const bool ok = ControlRequest("status\n", &document);
    if (!ok) {
      printf("%s\n", document.c_str());
      return 1;
    }
    printf("{\"aot\":%s,\"jit\":%s}\n",
           document.c_str(),
           getuid() == 0 ? JitCacheStatus().c_str() : "null");
    return 0;
  }
  if (verb == "clear" && words.size() == 2 && words[1] == "system") {
    // Only AOT artifacts: each application's JIT cache is its own.
    const bool ok = ControlRequest("clear system\n", &document);
    printf("{\"aot\":%s,\"jit\":null}\n", document.c_str());
    return ok ? 0 : 1;
  }
  if (verb == "clear" && (words.size() == 2 || words.size() == 3 || words.size() == 4)) {
    const std::string& package = words[1];
    const std::string scope = words.size() >= 3 && words[2] != "stop" ? words[2] : "all";
    const bool stop = words.back() == "stop" && words.size() >= 3;
    if (!ValidPackageName(package) || (scope != "aot" && scope != "jit" && scope != "all") ||
        (words.size() == 4 && words[3] != "stop"))
      return usage();
    std::string jit = "null";
    if (scope != "aot") {
      if (getuid() != 0) {
        printf("{\"error\":\"clearing the JIT cache needs root\"}\n");
        return 1;
      }
      if (ApplicationRunning(package)) {
        if (!stop) {
          printf("{\"error\":%s}\n",
                 JsonString(package + " is running; stop it first or pass \"stop\"").c_str());
          return 1;
        }
        const pid_t child = fork();
        if (!child) {
          execl("/system/bin/cmd", "cmd", "activity", "force-stop", package.c_str(), nullptr);
          _exit(127);
        }
        int status = 0;
        if (child < 0 || waitpid(child, &status, 0) != child || !WIFEXITED(status) ||
            WEXITSTATUS(status)) {
          printf("{\"error\":\"force-stop failed\"}\n");
          return 1;
        }
        for (int i = 0; i < 50 && ApplicationRunning(package); ++i) usleep(100000);
        if (ApplicationRunning(package)) {
          printf("{\"error\":\"the application is still running\"}\n");
          return 1;
        }
      }
      uint64_t files = 0, bytes = 0;
      for (const auto& directory : JitCacheDirectories(package))
        bytes += TreeBytes(directory, &files, true);
      jit = "{\"bytes\":" + std::to_string(bytes) + ",\"files\":" + std::to_string(files) + "}";
    }
    std::string aot = "null";
    bool ok = true;
    if (scope != "jit") {
      ok = ControlRequest("clear " + package + "\n", &document);
      aot = document;
    }
    printf("{\"aot\":%s,\"jit\":%s}\n", aot.c_str(), jit.c_str());
    return ok ? 0 : 1;
  }
  for (const auto& word : words) line += (line.empty() ? "" : " ") + word;
  ControlCommand command;
  if (!ParseControlCommand(line, &command)) return usage();
  const bool ok = ControlRequest(line + "\n", &document);
  printf("%s\n", document.c_str());
  return ok ? 0 : 1;
}
}  // namespace

int SystemMain(int argc, char** argv) {
  if (!strcmp(argv[1], "ctl")) return ControlMain(argc, argv);
  if (!strcmp(argv[1], "worker")) return Worker(argc, argv);
  if (!strcmp(argv[1], "private-snapshot")) return PrivateSnapshotMain(argc, argv);
  if (!strcmp(argv[1], "system-sync")) {
    if (argc != 3 && argc != 4) return 2;
    unique_fd manifest(open(argv[2], O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    unique_fd socket_fd(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    const char* path = argc == 4 ? argv[3] : kSystemSocket;
    if (strlen(path) >= sizeof(address.sun_path)) return 2;
    strcpy(address.sun_path, path);
    if (manifest < 0 || socket_fd < 0 ||
        connect(socket_fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)))
      return 1;
    SystemRequest request;
    request.operation = Operation::kReconcile;
    if (!SendDescriptor(socket_fd, &request, sizeof(request), manifest)) return 1;
    pollfd ready{socket_fd, POLLIN, 0};
    if (poll(&ready, 1, 30000) <= 0) return 1;
    SystemReply reply;
    int received;
    if (!ReceiveDescriptor(socket_fd, &reply, sizeof(reply), &received)) return 1;
    if (received >= 0) close(received);
    return reply.magic == kSystemProtocol && reply.status == Status::kAccepted ? 0 : 1;
  }
  if (strcmp(argv[1], "serve-system") || argc != 5 || (getuid() != kSystemUid && getuid() != 0) ||
      GetVerityPolicy() == VerityPolicy::kInvalid)
    return 2;
  // Manual root launches use the same UID/capability boundary as init.
  if (getuid() == 0) {
    if (prctl(PR_SET_KEEPCAPS, 1) || setgroups(0, nullptr) || setgid(kSystemUid) ||
        setuid(kSystemUid))
      return 1;
    __user_cap_header_struct header{_LINUX_CAPABILITY_VERSION_3, 0};
    __user_cap_data_struct capabilities[2]{};
    capabilities[0].effective = capabilities[0].permitted = (1u << CAP_SETUID) | (1u << CAP_SETGID);
    if (syscall(SYS_capset, &header, capabilities) || prctl(PR_SET_KEEPCAPS, 0)) return 1;
  }
  LogSelinuxStatus("broker", true);
  const std::string store = argv[2];
  if (mkdir(store.c_str(), 0700) && errno != EEXIST) return 1;
  struct stat st{};
  if (lstat(store.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != getuid() ||
      (st.st_mode & 0077))
    return 1;
  unique_fd lock(
      open((store + "/.service.lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0600));
  if (lock < 0 || flock(lock, LOCK_EX | LOCK_NB)) return 1;
  unique_fd server;
  const char* inherited = getenv("ANDROID_SOCKET_berberis_aot");
  if (inherited) {
    uint64_t number;
    if (!Number(inherited, &number) || number > INT_MAX) return 1;
    server.reset(number);
    fcntl(server, F_SETFD, FD_CLOEXEC);
  } else {
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    if (strlen(argv[3]) >= sizeof(address.sun_path)) return 2;
    strcpy(address.sun_path, argv[3]);
    if (!lstat(address.sun_path, &st)) {
      if (!S_ISSOCK(st.st_mode) || st.st_uid != getuid() || unlink(address.sun_path)) return 1;
    } else if (errno != ENOENT)
      return 1;
    server.reset(socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0));
    if (server < 0 || bind(server, reinterpret_cast<sockaddr*>(&address), sizeof(address)) ||
        chmod(address.sun_path, 0666))
      return 1;
  }
  if (listen(server, 32)) return 1;
  UseIdleCompilerCgroup();
  Broker broker(store, argv[4]);
  broker.Load();
  for (;;) {
    broker.Tick();
    pollfd ready{server, POLLIN, 0};
    if (poll(&ready, 1, 100) <= 0) continue;
    unique_fd client(accept4(server, nullptr, nullptr, SOCK_CLOEXEC | SOCK_NONBLOCK));
    if (client >= 0) broker.Handle(client);
  }
}
}  // namespace berberis::aot
