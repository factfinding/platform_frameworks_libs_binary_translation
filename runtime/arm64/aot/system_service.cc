// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "system_service.h"
#include "background.h"
#include "private_service.h"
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
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <map>
#include <set>
#include <sstream>

#include "berberis/base/logging.h"

namespace berberis::aot {
namespace {
using android::base::unique_fd;
constexpr uid_t kSystemUid = 1000;
constexpr uid_t kWorkerUid = 65534;
constexpr size_t kMaxManifest = 8 * 1024 * 1024;  // Control metadata, never code capacity.
constexpr size_t kMaxPendingJobs = 1024;          // Bound broker memory, not artifact size.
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
  std::set<uid_t> users;
  std::vector<AotSourceRange> ranges;
};
struct Job {
  std::string id, key, path;
  AotBuildOptions options;
  unsigned failures = 0;  // Recorded failed attempts at this key.
};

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
      }
      record.users.insert(uid);
    }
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
    queued_.clear();
    jobs_.clear();
    retries_.clear();
    auto params = SystemCompileParams();
    for (const auto& [id, source] : sources_)
      for (auto range : source.ranges) Queue(id, source, range, params, 0);
    // Sources that never failed come first; a retry never delays new work.
    std::stable_sort(retries_.begin(), retries_.end(), [](const Job& a, const Job& b) {
      return a.failures < b.failures;
    });
    fprintf(stderr,
            "berberis-aotd: reconciled sources=%zu queued=%zu retries=%zu\n",
            sources_.size(),
            jobs_.size(),
            retries_.size());
    ALOGI("berberis-aot: reconciled sources=%zu queued=%zu retries=%zu",
          sources_.size(),
          jobs_.size(),
          retries_.size());
    return true;
  }
  void Load() {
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
    if (!ReceiveDescriptor(client, &request, sizeof(request), &received)) return;
    unique_fd source(received);
    SystemReply reply;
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
    if (request.operation == Operation::kPrivateLookup) {
      if (!PrivateSourceAllowed(source, peer.uid)) return respond(Status::kDenied);
      const auto approved = SystemCompileParams();
      if (request.flags != OptionBits(approved) || request.hwcap != *approved.target_hwcap)
        return respond(Status::kMiss);
      bool verity = false;
      unique_fd artifact(private_.Lookup(source, peer.uid, request, &verity));
      return respond(artifact >= 0 ? Status::kHit : Status::kMiss, artifact, verity);
    }
    if (request.operation != Operation::kLookup || !TrustedFile(source) ||
        (request.hwcap & ~getauxval(AT_HWCAP)))
      return respond(Status::kInvalid);
    const std::string id = SourceId(source);
    auto record = sources_.find(id);
    if (record == sources_.end() || !record->second.users.contains(peer.uid))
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
    auto params = OptionsFromBits(request.flags);
    params.target_hwcap = request.hwcap;
    if (OptionBits(params) != request.flags) return respond(Status::kInvalid);
    // Applications cannot create arbitrarily many flag/HWCAP variants in the
    // shared repository. Process-local experimental profiles keep using JIT or
    // the same-UID private adapter; system policy owns the shared compile profile.
    const auto approved = SystemCompileParams();
    if (request.flags != OptionBits(approved) || request.hwcap != *approved.target_hwcap)
      return respond(Status::kMiss);
    const std::string key = FileKey(source, params, range);
    bool verity = false;
    auto artifact = OpenArtifact(key, id, &verity);
    if (artifact >= 0) return respond(Status::kHit, artifact, verity);
    Queue(id, record->second, range, params, request.entry);
    respond(Status::kMiss);
  }
  void Tick() {
    private_.Tick();
    if (child_ > 0) {
      int status;
      pid_t result = waitpid(child_, &status, WNOHANG);
      if (!result) return;
      if (result < 0 && errno == EINTR) return;
      const bool compiled = result == child_ && WIFEXITED(status) && WEXITSTATUS(status) == 0;
      auto current = OpenSource(active_.path);
      // A replaced source is not a compiler failure; its new key starts afresh.
      const bool unchanged =
          sources_.contains(active_.id) && current >= 0 && SourceId(current) == active_.id;
      if (result == child_ && !compiled && unchanged)
        RecordFailure(CompileFailureReason(status, active_.options.entry_vaddrs.front() != 0));
      bool ok = compiled && unchanged;
      if (ok) ok = !fsync(output_);
      output_.reset();  // fs-verity requires every writable fd to be closed.
      unique_fd readonly(open(temporary_.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
      std::string error;
      VerityResult sealed = VerityResult::kError;
      if (ok) {
        sealed = EnableVerity(readonly, GetVerityPolicy(), &error);
        ok = sealed != VerityResult::kError;
      }
      if (ok) ok = !fchmod(readonly, 0400) && !fsync(readonly);
      // The repository and metadata are owned only by the broker. A consumer
      // cannot forge a protection marker or replace an artifact, even without verity.
      if (ok) ok = !rename(temporary_.c_str(), (store_ + "/" + active_.key + ".aot").c_str());
      if (ok)
        ok = StoreText(store_ + "/" + active_.key + ".meta",
                       active_.id + (sealed == VerityResult::kEnabled ? "\n1\n" : "\n0\n"));
      if (ok) {
        unique_fd directory(open(store_.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
        ok = directory >= 0 && !fsync(directory);
      }
      if (!ok) {
        unlink(temporary_.c_str());
        fprintf(stderr,
                "berberis-aotd: compile/publication failed key=%s %s\n",
                active_.key.c_str(),
                error.c_str());
      } else {
        // Also after a no-entry-points record, which a lookup job does not count.
        unlink((store_ + "/" + active_.key + ".fail").c_str());
        fprintf(stderr,
                "berberis-aotd: published key=%s verity=%s\n",
                active_.key.c_str(),
                sealed == VerityResult::kEnabled    ? "enabled"
                : sealed == VerityResult::kDisabled ? "off"
                                                    : "unsupported");
      }
      queued_.erase(active_.key);
      child_ = -1;
    }
    while (!jobs_.empty() || !retries_.empty()) {
      auto& queue = jobs_.empty() ? retries_ : jobs_;
      active_ = std::move(queue.front());
      queue.pop_front();
      queued_.erase(active_.key);
      if (!sources_.contains(active_.id)) continue;
      auto source = OpenSource(active_.path);
      if (source < 0 || SourceId(source) != active_.id) continue;
      uint64_t bytes = active_.options.source_range.size;  // 0 for a whole ELF.
      struct stat st{};
      if (!bytes && !fstat(source, &st)) bytes = st.st_size;
      budget_ = CompileCpuBudget(bytes, active_.failures);
      temporary_ = store_ + "/.building-XXXXXX";
      output_.reset(mkostemp(temporary_.data(), O_CLOEXEC));
      if (output_ < 0) return;
      const std::string in = std::to_string(source.get()), out = std::to_string(output_.get());
      const std::string flags = std::to_string(OptionBits(active_.options.params));
      const std::string hwcap = std::to_string(*active_.options.params.target_hwcap);
      const std::string offset = std::to_string(active_.options.source_range.offset);
      const std::string size = std::to_string(active_.options.source_range.size);
      const std::string entry = std::to_string(active_.options.entry_vaddrs.front());
      const std::string cpu = std::to_string(budget_);
      child_ = fork();
      if (!child_) {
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
        fcntl(source, F_SETFD, 0);
        fcntl(output_, F_SETFD, 0);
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
              nullptr);
        _exit(127);
      }
      if (child_ < 0) {
        output_.reset();
        unlink(temporary_.c_str());
      }
      return;
    }
  }

 private:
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
             uint64_t entry) {
    auto fd = OpenSource(source.path);
    if (fd < 0 || SourceId(fd) != id) return;
    const std::string key = FileKey(fd, params, range);
    bool verity;
    if (OpenArtifact(key, id, &verity) >= 0 || (child_ > 0 && active_.key == key) ||
        jobs_.size() + retries_.size() >= kMaxPendingJobs || queued_.contains(key))
      return;
    unsigned failures = 0;
    CompileFailureRecord record;
    if (ReadFailure(key, id, &record)) {
      if (!CompileRetryAllowed(record, entry != 0, uint64_t(time(nullptr)))) return;
      // A lookup's entry is new information after a no-entry-points result.
      if (record.reason != kNoEntryPointsReason) failures = record.failures;
    }
    queued_.insert(key);
    Job job{id, key, source.path, {}, failures};
    job.options.source_range = range;
    job.options.params = Normalize(params);
    job.options.entry_vaddrs = {entry};
    (failures ? retries_ : jobs_).push_back(std::move(job));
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
  void RecordFailure(const std::string& reason) {
    const CompileFailureRecord record{active_.id,
                                      std::min(active_.failures + 1, kMaxRecordedFailures),
                                      uint64_t(time(nullptr)),
                                      reason};
    StoreText(store_ + "/" + active_.key + ".fail", FormatCompileFailure(record));
    if (reason == kNoEntryPointsReason) {
      ALOGI("berberis-aot: %s has no static entry points; only lookups with an entry compile it",
            active_.path.c_str());
      return;
    }
    ALOGW(
        "berberis-aot: compile of %s failed (%s, attempt %u, CPU budget %llu s); "
        "retry after %llu s with a larger budget",
        active_.path.c_str(),
        reason.c_str(),
        record.failures,
        static_cast<unsigned long long>(budget_),
        static_cast<unsigned long long>(
            RetryDelaySeconds(kSystemRetrySeconds, record.failures, kSystemRetryCapSeconds)));
  }
  void GarbageCollect() {
    DIR* directory = opendir(store_.c_str());
    if (!directory) return;
    while (auto* entry = readdir(directory)) {
      std::string name = entry->d_name;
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
  std::string store_, worker_, temporary_;
  PrivateAotRepository private_;
  std::map<std::string, Source> sources_;
  // New work runs before retries of failed jobs.
  std::deque<Job> jobs_, retries_;
  std::set<std::string> queued_;
  pid_t child_ = -1;
  Job active_;
  uint64_t budget_ = 0;  // CPU seconds granted to the active child.
  unique_fd output_;
};

int Worker(int argc, char** argv) {
  if (argc != 10 || getuid() != kWorkerUid) return 2;
  LogSelinuxStatus("worker", true);
  uint64_t values[8];
  for (int i = 0; i < 8; ++i)
    if (!Number(argv[i + 2], &values[i])) return 2;
  if (values[0] > INT_MAX || values[1] > INT_MAX || values[7] < kMinCompileCpuSeconds ||
      values[7] > kMaxCompileCpuSeconds)
    return 2;
  // SIGXCPU at the budget identifies an exhausted budget; SIGKILL is the backstop.
  rlimit core{0, 0}, cpu{values[7], values[7] + 5};
  if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || prctl(PR_SET_DUMPABLE, 0) ||
      setrlimit(RLIMIT_CORE, &core) || setrlimit(RLIMIT_CPU, &cpu))
    return 1;
  EnterIdleScheduling();
  AotBuildOptions options;
  options.params = OptionsFromBits(values[2]);
  options.params.target_hwcap = values[3];
  options.source_range = {values[4], values[5]};
  options.entry_vaddrs = {values[6]};
  AotBuildStats stats;
  std::string error;
  if (BuildMappedAot(values[0], values[1], options, &stats, &error)) return 0;
  fprintf(stderr, "berberis-aot-worker: %s\n", error.c_str());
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
}  // namespace

int SystemMain(int argc, char** argv) {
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
