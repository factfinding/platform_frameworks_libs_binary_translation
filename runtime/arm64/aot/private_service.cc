// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "private_service.h"
#include <android-base/unique_fd.h>
#include <dirent.h>
#include <fcntl.h>
#include <grp.h>
#include <linux/capability.h>
#include <openssl/sha.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <charconv>
#include <chrono>
#include <climits>
#include <deque>
#include <set>
#include "background.h"
#include "berberis/base/logging.h"
#include "profile.h"
#include "selinux.h"
#include "verity.h"

namespace berberis::aot {
using android::base::unique_fd;
namespace {
// A failed private version waits 30 s, then 2 min, 8 min, ... up to a day.
constexpr uint64_t kPrivateRetrySeconds = 30;
constexpr uint64_t kPrivateRetryCapSeconds = 24 * 3600;
bool HexKey(const std::string& s) {
  return s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos;
}
bool OwnedDirectory(const std::string& path) {
  if (mkdir(path.c_str(), 0700) && errno != EEXIST) return false;
  struct stat st{};
  return !lstat(path.c_str(), &st) && S_ISDIR(st.st_mode) && st.st_uid == getuid() &&
         !(st.st_mode & 0077);
}
bool ReadMetadata(const std::string& path, std::string* text) {
  unique_fd fd(open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
  struct stat st{};
  if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
      (st.st_mode & 0077) || st.st_size < 0 || st.st_size > 128)
    return false;
  text->resize(st.st_size);
  return ReadAt(fd, text->data(), text->size(), 0);
}
bool StoreMetadata(const std::string& path, const std::string& text) {
  std::string tmp = path + ".tmp-XXXXXX";
  unique_fd fd(mkostemp(tmp.data(), O_CLOEXEC));
  bool ok = fd >= 0 && WriteAt(fd, text.data(), text.size(), 0) && !fsync(fd) &&
            !fchmod(fd, 0600) && !rename(tmp.c_str(), path.c_str());
  if (!ok) unlink(tmp.c_str());
  return ok;
}
std::string ContentKey(const Hash& hash, const LiteTranslateParams& params) {
  auto configuration = Configuration(params, ProcessRuntimeIdentity());
  Bytes bytes(hash.begin(), hash.end());
  bytes.insert(bytes.end(), configuration.begin(), configuration.end());
  return Hex(Digest(bytes));
}
}  // namespace
bool PrivateSourceAllowed(int fd, uid_t uid) {
  const uid_t app = uid % 100000;
  struct stat st{};
  return app >= 10000 && app <= 19999 && fd >= 0 && (fcntl(fd, F_GETFL) & O_ACCMODE) == O_RDONLY &&
         !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_uid == uid && st.st_size > 0;
}
bool SnapshotPrivateSource(int source, int snapshot, int digest) {
  const std::string version = FileKey(source, LiteTranslateParams{});
  struct stat st{};
  struct statvfs space{};
  if (version.empty() || fstat(source, &st) || st.st_size <= 0 || fstatvfs(snapshot, &space) ||
      uint64_t(st.st_size) > uint64_t(space.f_bavail) * space.f_frsize ||
      uint64_t(space.f_bavail) * space.f_frsize - st.st_size < 256 * 1024 * 1024 ||
      ftruncate(snapshot, 0))
    return false;
  // This path accepts standalone ELF libraries, including APK extractions.
  // Compressed/encrypted or anonymous input stays with the existing JIT path.
  auto ranges = SourceRanges(source);
  if (ranges.size() != 1 || ranges[0].offset || ranges[0].size) return false;
  SHA256_CTX context;
  SHA256_Init(&context);
  std::array<uint8_t, 65536> bytes;
  for (uint64_t offset = 0; offset < uint64_t(st.st_size);) {
    size_t n = std::min<uint64_t>(bytes.size(), st.st_size - offset);
    if (!ReadAt(source, bytes.data(), n, offset) || !WriteAt(snapshot, bytes.data(), n, offset))
      return false;
    SHA256_Update(&context, bytes.data(), n);
    offset += n;
  }
  Hash copied{}, current{};
  SHA256_Final(copied.data(), &context);
  uint64_t count;
  // Re-read the source: a moving file must not publish a mixed-version snapshot.
  if (!FileDigest(source, &current, &count) || current != copied || count != uint64_t(st.st_size) ||
      FileKey(source, LiteTranslateParams{}) != version || fsync(snapshot))
    return false;
  return !ftruncate(digest, 0) && WriteAt(digest, copied.data(), copied.size(), 0) &&
         !fsync(digest);
}
pid_t StartIsolatedAotWorker(const std::string& worker,
                             const char* mode,
                             const std::vector<uint64_t>& args,
                             size_t descriptor_count,
                             int inherited_fd) {
  std::vector<std::string> strings{worker, mode};
  for (auto n : args) strings.push_back(std::to_string(n));
  std::vector<char*> argv;
  for (auto& s : strings) argv.push_back(s.data());
  argv.push_back(nullptr);
  const pid_t parent = getpid();
  pid_t child = fork();
  if (child) return child;
  // Before the UID drop: the broker owns the idle group.
  JoinIdleCompilerCgroup();
  if (setgroups(0, nullptr) || setgid(65534) || setuid(65534)) _exit(1);
  __user_cap_header_struct header{_LINUX_CAPABILITY_VERSION_3, 0};
  __user_cap_data_struct capabilities[2]{};
  if (prctl(PR_CAP_AMBIENT, PR_CAP_AMBIENT_CLEAR_ALL, 0, 0, 0) ||
      syscall(SYS_capset, &header, capabilities) || prctl(PR_SET_PDEATHSIG, SIGKILL) ||
      getppid() != parent)
    _exit(1);
  // App-controlled inputs must not exhaust the host through compiler memory.
  // Limit writable data, not address space: Android CFI reserves a large PROT_NONE
  // shadow. This per-job budget does not limit aggregate AOT store capacity.
  rlimit memory{2ull * 1024 * 1024 * 1024, 2ull * 1024 * 1024 * 1024};
  if (setrlimit(RLIMIT_DATA, &memory)) _exit(1);
  for (size_t i = 0; i < descriptor_count; ++i)
    if (args[i] > INT_MAX || fcntl(args[i], F_SETFD, 0)) _exit(1);
  if (inherited_fd >= 0 && fcntl(inherited_fd, F_SETFD, 0)) _exit(1);
  execv(worker.c_str(), argv.data());
  _exit(127);
}
int PrivateSnapshotMain(int argc, char** argv) {
  if (argc != 5 || getuid() != 65534) return 2;
  int fd[3];
  for (unsigned i = 0; i < 3; ++i) {
    std::string_view value(argv[i + 2]);
    auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), fd[i]);
    if (error != std::errc() || end != value.data() + value.size() || fd[i] < 0) return 2;
  }
  rlimit core{0, 0}, cpu{300, 300};
  if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || prctl(PR_SET_DUMPABLE, 0) ||
      setrlimit(RLIMIT_CORE, &core) || setrlimit(RLIMIT_CPU, &cpu))
    return 1;
  EnterIdleScheduling();
  LogSelinuxStatus("private-snapshot", true);
  return SnapshotPrivateSource(fd[0], fd[1], fd[2]) ? 0 : 1;
}

struct PrivateAotRepository::Impl {
  struct Job {
    uid_t uid;
    std::string generation, version, name, content;
    uint64_t entry;
    unique_fd source;
    LiteTranslateParams params;
  };
  std::string store, worker, snapshot_path, digest_path, output_path;
  std::map<uid_t, std::string> generations;
  std::deque<Job> queue;
  std::set<std::string> queued;
  // Failed versions, keyed by job name. Each failure lengthens the wait before
  // the next attempt and doubles that attempt's CPU budget, so an input that
  // cannot finish no longer restarts its copy and compile every 30 seconds.
  struct Failure {
    unsigned failures = 0;
    std::chrono::steady_clock::time_point next;
  };
  std::map<std::string, Failure> failed;
  Job active{};
  pid_t child = -1;
  bool compiling = false;
  uint64_t budget = 0;  // CPU seconds granted to the active compiler.
  bool paused = false;
  bool cancelled = false;  // The active child was killed on request.
  unique_fd snapshot, digest, output;
  // Write end of the compiler's cancellation pipe; the compiler runs under
  // another UID, so the broker cannot signal it.
  unique_fd cancel;
  Impl(std::string s, std::string w) : store(std::move(s)), worker(std::move(w)) {}
  std::string Directory(uid_t uid, const std::string& generation) const {
    return store + "/private-" + std::to_string(uid) + "-" + generation;
  }
  bool Current(const Job& j) {
    auto it = generations.find(j.uid);
    return it != generations.end() && it->second == j.generation &&
           PrivateSourceAllowed(j.source, j.uid) && FileKey(j.source, j.params) == j.version;
  }
  unique_fd OpenArtifact(const std::string& directory, const std::string& content, bool* verity) {
    if (!HexKey(content)) return {};
    std::string protection;
    if (!ReadMetadata(directory + "/" + content + ".meta", &protection) ||
        (protection != "0\n" && protection != "1\n"))
      return {};
    unique_fd fd(
        open((directory + "/" + content + ".aot").c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
    struct stat st{};
    if (fd < 0 || fstat(fd, &st) || !S_ISREG(st.st_mode) || st.st_uid != getuid() ||
        (st.st_mode & 0277))
      return {};
    *verity = protection == "1\n";
    if (*verity && !MeasureVerity(fd)) return {};
    return fd;
  }
  void Cleanup() {
    cancel.reset();
    snapshot.reset();
    digest.reset();
    output.reset();
    active.source.reset();
    for (auto* p : {&snapshot_path, &digest_path, &output_path}) {
      if (!p->empty()) unlink(p->c_str());
      p->clear();
    }
    queued.erase(active.name);
    child = -1;
    compiling = false;
    budget = 0;
  }
  void Finish(bool success, const std::string& reason = "unavailable") {
    if (success) {
      failed.erase(active.name);
    } else {
      if (failed.size() >= 1024) failed.clear();
      auto& failure = failed[active.name];
      failure.failures = std::min(failure.failures + 1, 64u);
      const uint64_t delay =
          RetryDelaySeconds(kPrivateRetrySeconds, failure.failures, kPrivateRetryCapSeconds);
      failure.next = std::chrono::steady_clock::now() + std::chrono::seconds(delay);
      fprintf(stderr, "berberis-aotd: private source deferred uid=%u fallback=jit\n", active.uid);
      ALOGW(
          "berberis-aot: private compile for uid %u failed (%s, attempt %u, CPU budget %llu s); "
          "retry after %llu s",
          active.uid,
          reason.c_str(),
          failure.failures,
          static_cast<unsigned long long>(budget),
          static_cast<unsigned long long>(delay));
    }
    Cleanup();
  }
  bool Alias() {
    const std::string dir = Directory(active.uid, active.generation);
    bool ok = StoreMetadata(dir + "/" + active.version + ".ref", active.content);
    unique_fd fd(open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC));
    return ok && fd >= 0 && !fsync(fd);
  }
  void Collect() {
    std::set<std::string> keep;
    for (const auto& [uid, generation] : generations) keep.insert(Directory(uid, generation));
    if (child > 0) keep.insert(Directory(active.uid, active.generation));
    DIR* root = opendir(store.c_str());
    if (!root) return;
    while (auto* e = readdir(root)) {
      std::string name(e->d_name);
      if (!name.starts_with("private-")) continue;
      std::string path = store + "/" + name;
      struct stat st{};
      if (lstat(path.c_str(), &st) || !S_ISDIR(st.st_mode) || st.st_uid != getuid() ||
          (st.st_mode & 0077))
        continue;
      DIR* d = opendir(path.c_str());
      if (!d) continue;
      while (auto* f = readdir(d)) {
        std::string n(f->d_name);
        if (n == "." || n == "..") continue;
        const bool active_directory = child > 0 && path == Directory(active.uid, active.generation);
        const bool staging = n.starts_with(".snapshot-") || n.starts_with(".digest-") ||
                             n.starts_with(".building-") || n.find(".tmp-") != std::string::npos;
        if (!keep.contains(path) || (staging && !active_directory))
          unlink((path + "/" + n).c_str());
      }
      closedir(d);
      rmdir(path.c_str());
    }
    closedir(root);
  }
  void Tick() {
    if (child > 0) {
      int status;
      pid_t result = waitpid(child, &status, WNOHANG);
      if (!result || (result < 0 && errno == EINTR)) return;
      if (std::exchange(cancelled, false)) {
        Cleanup();  // Not a failure: no backoff for the next request.
        Collect();
        return;
      }
      const bool exited = result == child && WIFEXITED(status) && !WEXITSTATUS(status);
      if (!exited || !Current(active)) {
        std::string reason = compiling ? "compile " : "snapshot ";
        reason += result != child ? "wait failed"
                  : !exited       ? DescribeCompilerStatus(status)
                                  : "source changed";
        Finish(false, reason);
        Collect();
        return;
      }
      const std::string dir = Directory(active.uid, active.generation);
      if (!compiling) {
        Hash hash{};
        if (!ReadAt(digest, hash.data(), hash.size(), 0) || fchmod(snapshot, 0400)) {
          Finish(false);
          return;
        }
        active.content = ContentKey(hash, active.params);
        bool verity;
        if (OpenArtifact(dir, active.content, &verity) >= 0) {
          Finish(Alias());
          return;
        }
        // Only the read-only immutable snapshot reaches the compiler.
        snapshot.reset();
        snapshot.reset(open(snapshot_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
        output_path = dir + "/.building-XXXXXX";
        output.reset(mkostemp(output_path.data(), O_CLOEXEC));
        struct stat st{};
        if (snapshot < 0 || output < 0 || fstat(snapshot, &st)) {
          Finish(false);
          return;
        }
        auto failure = failed.find(active.name);
        const unsigned failures = failure == failed.end() ? 0 : failure->second.failures;
        budget =
            active.params.enable_aot_function_units
                ? FunctionUnitCpuBudget(ExecutableBytes(ExecutableSegments(snapshot, {})), failures)
                : CompileCpuBudget(st.st_size, failures);
        int cancel_pipe[2];
        if (pipe2(cancel_pipe, O_CLOEXEC)) {
          Finish(false);
          return;
        }
        unique_fd cancel_reader(cancel_pipe[0]);
        cancel.reset(cancel_pipe[1]);
        child = StartIsolatedAotWorker(worker,
                                       "worker",
                                       {uint64_t(snapshot.get()),
                                        uint64_t(output.get()),
                                        OptionBits(active.params).low,
                                        *active.params.target_hwcap,
                                        0,
                                        0,
                                        active.entry,
                                        budget,
                                        uint64_t(cancel_reader.get()),
                                        OptionBits(active.params).high},
                                       2,
                                       cancel_reader.get());
        compiling = true;
        if (child < 0) Finish(false);
        return;
      }
      bool ok = !fsync(output);
      output.reset();
      unique_fd readonly(open(output_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW));
      std::string error;
      VerityResult protection = VerityResult::kError;
      if (ok && readonly >= 0) protection = EnableVerity(readonly, GetVerityPolicy(), &error);
      ok = ok && protection != VerityResult::kError && !fchmod(readonly, 0400) && !fsync(readonly);
      if (ok) ok = !rename(output_path.c_str(), (dir + "/" + active.content + ".aot").c_str());
      if (ok)
        ok = StoreMetadata(dir + "/" + active.content + ".meta",
                           protection == VerityResult::kEnabled ? "1\n" : "0\n") &&
             Alias();
      if (ok)
        fprintf(stderr,
                "berberis-aotd: private published uid=%u content=%s verity=%s\n",
                active.uid,
                active.content.c_str(),
                protection == VerityResult::kEnabled    ? "enabled"
                : protection == VerityResult::kDisabled ? "off"
                                                        : "unsupported");
      Finish(ok);
    }
    while (!queue.empty() && !paused) {
      active = std::move(queue.front());
      queue.pop_front();
      if (!Current(active)) {
        Finish(false);
        continue;
      }
      const std::string dir = Directory(active.uid, active.generation);
      if (!OwnedDirectory(dir)) {
        Finish(false);
        continue;
      }
      snapshot_path = dir + "/.snapshot-XXXXXX";
      digest_path = dir + "/.digest-XXXXXX";
      snapshot.reset(mkostemp(snapshot_path.data(), O_CLOEXEC));
      digest.reset(mkostemp(digest_path.data(), O_CLOEXEC));
      if (snapshot < 0 || digest < 0) {
        Finish(false);
        continue;
      }
      child = StartIsolatedAotWorker(
          worker,
          "private-snapshot",
          {uint64_t(active.source.get()), uint64_t(snapshot.get()), uint64_t(digest.get())},
          3);
      if (child < 0) Finish(false);
      return;
    }
  }
};
PrivateAotRepository::PrivateAotRepository(std::string store, std::string worker)
    : impl_(std::make_unique<Impl>(std::move(store), std::move(worker))) {}
PrivateAotRepository::~PrivateAotRepository() = default;
void PrivateAotRepository::Reconcile(const std::map<uid_t, std::string>& generations) {
  impl_->generations = generations;
  impl_->Collect();
}
void PrivateAotRepository::Tick() {
  impl_->Tick();
}
void PrivateAotRepository::SetPaused(bool paused) {
  auto& p = *impl_;
  p.paused = paused;
  if (paused && p.child > 0 && !p.cancelled) {
    // A compiler stops at once; a snapshot copy finishes and is discarded.
    p.cancel.reset();
    p.cancelled = true;
  }
}
uint64_t PrivateAotRepository::ClearApp(uint32_t app_id) {
  auto& p = *impl_;
  auto owned = [app_id](uid_t uid) { return uid % 100000 == app_id; };
  if (p.child > 0 && owned(p.active.uid) && !p.cancelled) {
    p.cancel.reset();
    p.cancelled = true;
  }
  std::erase_if(p.queue, [&](const auto& job) {
    if (!owned(job.uid)) return false;
    p.queued.erase(job.name);
    return true;
  });
  uint64_t bytes = 0;
  DIR* root = opendir(p.store.c_str());
  if (!root) return 0;
  while (auto* e = readdir(root)) {
    const std::string name(e->d_name);
    uint64_t uid;
    const size_t dash = name.find('-', 8);
    if (!name.starts_with("private-") || dash == std::string::npos) continue;
    auto [end, error] = std::from_chars(name.data() + 8, name.data() + dash, uid);
    if (error != std::errc() || end != name.data() + dash || uid > UINT32_MAX || !owned(uid))
      continue;
    const std::string path = p.store + "/" + name;
    std::erase_if(p.failed, [&](const auto& entry) { return entry.first.starts_with(path + "/"); });
    DIR* d = opendir(path.c_str());
    if (!d) continue;
    while (auto* f = readdir(d)) {
      const std::string file = path + "/" + f->d_name;
      struct stat st{};
      if (!lstat(file.c_str(), &st) && S_ISREG(st.st_mode) && !unlink(file.c_str()))
        bytes += st.st_size;
    }
    closedir(d);
    rmdir(path.c_str());
  }
  closedir(root);
  return bytes;
}
std::map<uid_t, PrivateAotRepository::Usage> PrivateAotRepository::Stats() const {
  std::map<uid_t, Usage> usage;
  DIR* root = opendir(impl_->store.c_str());
  if (!root) return usage;
  while (auto* e = readdir(root)) {
    const std::string name(e->d_name);
    uint64_t uid;
    const size_t dash = name.find('-', 8);
    if (!name.starts_with("private-") || dash == std::string::npos) continue;
    auto [end, error] = std::from_chars(name.data() + 8, name.data() + dash, uid);
    if (error != std::errc() || end != name.data() + dash || uid > UINT32_MAX) continue;
    const std::string path = impl_->store + "/" + name;
    DIR* d = opendir(path.c_str());
    if (!d) continue;
    while (auto* f = readdir(d)) {
      const std::string file(f->d_name);
      struct stat st{};
      if (file.size() != 68 || !file.ends_with(".aot") || !HexKey(file.substr(0, 64)) ||
          lstat((path + "/" + file).c_str(), &st) || !S_ISREG(st.st_mode))
        continue;
      ++usage[uid].artifacts;
      usage[uid].bytes += st.st_size;
    }
    closedir(d);
  }
  closedir(root);
  return usage;
}
bool PrivateAotRepository::ActiveJob(Active* active) const {
  const auto& p = *impl_;
  if (p.child <= 0) return false;
  *active = {p.active.uid, p.compiling, p.child, p.budget};
  return true;
}
int PrivateAotRepository::Lookup(int source,
                                 uid_t uid,
                                 const SystemRequest& r,
                                 bool* verity,
                                 bool compile) {
  auto& p = *impl_;
  auto generation = p.generations.find(uid);
  if (!PrivateSourceAllowed(source, uid) || generation == p.generations.end() || r.source_offset ||
      r.source_size)
    return -1;
  auto params = OptionsFromBits(r.Options());
  params.target_hwcap = r.hwcap;
  const std::string version = FileKey(source, params);
  const std::string directory = p.Directory(uid, generation->second);
  const std::string name = directory + "/" + version;
  std::string content;
  if (ReadMetadata(name + ".ref", &content)) {
    auto artifact = p.OpenArtifact(directory, content, verity);
    if (artifact >= 0) return artifact.release();
  }
  if (!compile) return -1;
  auto failure = p.failed.find(name);
  if (failure != p.failed.end() && failure->second.next > std::chrono::steady_clock::now())
    return -1;
  if (p.queued.contains(name) || p.queue.size() >= 64 ||
      std::count_if(
          p.queue.begin(), p.queue.end(), [uid](const auto& j) { return j.uid == uid; }) >= 4)
    return -1;
  unique_fd fd(fcntl(source, F_DUPFD_CLOEXEC, 0));
  if (fd < 0) return -1;
  p.queued.insert(name);
  p.queue.push_back({uid, generation->second, version, name, {}, r.entry, std::move(fd), params});
  return -1;
}
}  // namespace berberis::aot
