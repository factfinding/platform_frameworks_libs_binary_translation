// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0

#include "berberis/runtime_primitives/persistent_code_cache.h"

#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <openssl/sha.h>
#include <sys/auxv.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <list>
#include <map>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "berberis/assembler/machine_code.h"
#include "berberis/base/checks.h"
#include "berberis/base/config.h"
#include "berberis/base/config_globals.h"
#include "berberis/base/forever_alloc.h"
#include "berberis/base/gettid.h"
#include "berberis/base/scoped_errno.h"
#include "berberis/base/scoped_fd.h"
#include "berberis/base/tracing.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_codegen_options.h"
#include "berberis/lite_translator/lite_translate_region.h"
#include "berberis/lite_translator/shared_fp_helper.h"
#include "berberis/lite_translator/unified_native.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/mapped_aot.h"
#include "berberis/runtime_primitives/source_identity.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "persistent_cache_order.h"
#include "runtime_image_identity.h"
#include "translator.h"

namespace berberis {
namespace {
using Bytes = std::vector<uint8_t>;
// Quiesce cache-owned descriptors around both libc fork and the raw guest
// clone path. Otherwise a child can retain the parent's flock indefinitely.
// Never destroyed: threads can still translate while exit() runs destructors.
std::mutex& g_cache_io_mutex = *NewForever<std::mutex>();
std::once_flag g_cache_fork_handlers;
bool g_cache_fork_handlers_registered = false;
std::atomic<PersistentCodeCache*> g_runtime_cache{nullptr};
struct RuntimeCacheState {
  pid_t pid;
  std::atomic<PersistentCodeCache*> cache{nullptr};
};
std::atomic<RuntimeCacheState*> g_runtime_state{nullptr};

void RegisterForkHandlers() {
  std::call_once(g_cache_fork_handlers, [] {
    g_cache_fork_handlers_registered = pthread_atfork(
                                           PreparePersistentCodeCacheForFork,
                                           [] { FinishPersistentCodeCacheFork(false); },
                                           [] { FinishPersistentCodeCacheFork(true); }) == 0;
  });
}

// Zygote can fork before any guest code reaches the persistent cache. Register
// the shared cache/AOT hooks when the runtime is loaded so that the first child
// receives its own AOT pid and cannot inherit a locked cache mutex. Keep the
// lazy calls below idempotent, and keep the explicit raw guest clone hooks.
__attribute__((constructor)) void RegisterRuntimeForkHandlers() {
  RegisterForkHandlers();
}

constexpr size_t kMaxSource = 1024;
constexpr size_t kMaxCode = 64 * 1024;
constexpr size_t kMaxRecord = 96 * 1024;
constexpr size_t kShardCount = 64;
// Corruption bounds of one shard file, not a quota: with disk_bytes == 0
// (the runtime default) shards grow up to these, 16 GiB in all.
constexpr size_t kMaxShardBytes = 256 * 1024 * 1024;
constexpr size_t kMaxShardEntries = 65536;
constexpr size_t kShardHeaderBytes = 88;
// Fixed catalog metadata indexes all entries without decompressing machine code.
constexpr size_t kCatalogEntryBytes = 272;
constexpr size_t kMaxIndexRecords = 131072;
constexpr size_t kMaxModuleInstallBytes = 16 * 1024 * 1024;
constexpr size_t kMaxHistory = 16384;
// Minimum Bloom filter per shard (256 KiB in all). Each shard's filter grows
// to keep at least 16 bits per record (see BloomWordsFor).
constexpr size_t kBloomWords = 512;
constexpr size_t kMaxReadIndexBytes = 64 * 1024 * 1024;
constexpr size_t kMaxQueueBytes = 2 * 1024 * 1024;
constexpr uint64_t kFormat = 0x33434a3436414c42;  // BLA64JC3, little endian.
constexpr uint64_t kShardFormat = 0x3348533436414c42;
constexpr uint64_t kHistoryFormat = 0x3250483436414c42;

void U64(Bytes& out, uint64_t value) {
  for (unsigned i = 0; i < 8; ++i) out.push_back(value >> (i * 8));
}
void Blob(Bytes& out, const void* data, size_t size) {
  U64(out, size);
  const auto* p = static_cast<const uint8_t*>(data);
  if (size) out.insert(out.end(), p, p + size);
}
std::string Digest(const Bytes& bytes) {
  std::string result(SHA256_DIGEST_LENGTH, '\0');
  SHA256(bytes.data(), bytes.size(), reinterpret_cast<uint8_t*>(result.data()));
  return result;
}
struct Reader {
  const Bytes& bytes;
  size_t pos = 0;
  bool ok = true;
  uint64_t Number() {
    if (pos > bytes.size() || bytes.size() - pos < 8) {
      ok = false;
      return 0;
    }
    uint64_t n = 0;
    for (unsigned i = 0; i < 8; ++i) n |= uint64_t{bytes[pos++]} << (8 * i);
    return n;
  }
  Bytes Data(size_t limit) {
    uint64_t n = Number();
    if (!ok || n > limit || n > bytes.size() - pos) {
      ok = false;
      return {};
    }
    Bytes out(bytes.begin() + pos, bytes.begin() + pos + n);
    pos += n;
    return out;
  }
};
bool ReadGuest(GuestAddr pc, Bytes& bytes) {
  iovec local{bytes.data(), bytes.size()}, remote{reinterpret_cast<void*>(pc), bytes.size()};
  return syscall(__NR_process_vm_readv, GetpidSyscall(), &local, 1, &remote, 1, 0) ==
         static_cast<long>(bytes.size());
}
uint64_t Epoch() {
  return TranslationCache::GetInstance()->invalidation_epoch();
}

// The exact ELF build ID covers codegen, ThreadState, helper/data layout and
// build-time switches. Runtime ISA/page/config choices are included separately.
using HostIdentity = RuntimeImageIdentity;

struct MappingProof {
  GuestAddr begin = 0, end = 0;
  uint64_t file_offset = 0, epoch = 0;
  Bytes identity_prefix;
};

// Recheck the mapping, underlying file identity and exact source bytes. A
// decrypted MAP_PRIVATE page is excluded even if it later becomes read-only.
bool FileIdentity(GuestAddr pc,
                  const Bytes& source,
                  Bytes& identity,
                  MappingProof* proof = nullptr,
                  const HotProfileRecord* batch_capture = nullptr) {
  HotProfileRecord single;
  if (!batch_capture && !CaptureHotProfileRecord(pc, source.size(), &single)) return false;
  const auto& captured = batch_capture ? *batch_capture : single;
  if (captured.path.empty() || captured.bytes != source) return false;
  int fd = open(captured.path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  if (fd < 0) return false;
  struct stat before{}, after{};
  Bytes file_bytes(source.size());
  bool ok = fstat(fd, &before) == 0 && S_ISREG(before.st_mode) &&
            MappedFileMatches(fd, before, captured.mapping_device, captured.mapping_inode) &&
            captured.file_offset <= static_cast<uint64_t>(before.st_size) &&
            source.size() <= static_cast<uint64_t>(before.st_size) - captured.file_offset &&
            pread(fd, file_bytes.data(), file_bytes.size(), captured.file_offset) ==
                static_cast<ssize_t>(file_bytes.size()) &&
            file_bytes == source && fstat(fd, &after) == 0 && before.st_ino == after.st_ino &&
            before.st_size == after.st_size && before.st_mtim.tv_sec == after.st_mtim.tv_sec &&
            before.st_mtim.tv_nsec == after.st_mtim.tv_nsec &&
            before.st_ctim.tv_sec == after.st_ctim.tv_sec &&
            before.st_ctim.tv_nsec == after.st_ctim.tv_nsec;
  const uint64_t device = ok ? PersistentDevice(fd, before) : 0;
  close(fd);
  if (!ok) return false;
  Blob(identity, captured.path.data(), captured.path.size());
  for (uint64_t n : {device,
                     uint64_t(before.st_ino),
                     uint64_t(before.st_size),
                     uint64_t(before.st_mtim.tv_sec),
                     uint64_t(before.st_mtim.tv_nsec),
                     uint64_t(before.st_ctim.tv_sec),
                     uint64_t(before.st_ctim.tv_nsec),
                     captured.file_offset})
    U64(identity, n);
  if (proof) {
    proof->begin = captured.mapping_start;
    proof->end = captured.mapping_end;
    proof->file_offset = captured.file_offset - (pc - captured.mapping_start);
    proof->identity_prefix.assign(identity.begin(), identity.end() - 8);
  }
  return true;
}

struct Record {
  std::string key, configuration;
  Bytes source, identity, code;
  size_t guest_size = 0;
  std::vector<CodeReference> refs;
  std::vector<std::pair<uint32_t, uint32_t>> recovery;
  std::vector<MachineCode::EntryPoint> entries;
};

bool ValidEntries(const Record& r) {
  if (r.entries.size() > 16) return false;
  uint32_t host_end = 0;
  for (size_t i = 0; i < r.entries.size(); ++i) {
    const auto& e = r.entries[i];
    if ((e.guest_offset | e.guest_size | e.host_offset | e.host_size) % 4 || !e.guest_size ||
        !e.host_size || e.guest_offset >= r.guest_size ||
        e.guest_size > r.guest_size - e.guest_offset || e.host_offset != host_end ||
        e.host_offset >= r.code.size() || e.host_size > r.code.size() - e.host_offset)
      return false;
    if (i == 0 && e.guest_offset != 0) return false;
    for (size_t j = 0; j < i; ++j) {
      const auto& other = r.entries[j];
      if (e.guest_offset < other.guest_offset + other.guest_size &&
          other.guest_offset < e.guest_offset + e.guest_size)
        return false;
    }
    host_end = e.host_offset + e.host_size;
  }
  return r.entries.empty() || host_end == r.code.size();
}

// Recognize all four Li instructions, including consistent destination/source
// registers. Reject overlapping patches and never interpret arbitrary metadata
// as a pointer or an instruction stream with a different size.
bool PatchLi(Bytes& code, uint32_t offset, uint64_t value) {
  if (offset % 4 || offset > code.size() || code.size() - offset < 16) return false;
  uint32_t w[4];
  memcpy(w, code.data() + offset, 16);
  uint32_t rd = w[0] & 31;
  if (!rd || (w[0] & 0xfe000000) != 0x14000000 ||
      (w[1] & 0xffc003ff) != (0x03800000 | rd << 5 | rd) ||
      (w[2] & 0xfe00001f) != (0x16000000 | rd) ||
      (w[3] & 0xffc003ff) != (0x03000000 | rd << 5 | rd))
    return false;
  w[0] = 0x14000000 | ((value >> 12) & 0xfffff) << 5 | rd;
  w[1] = 0x03800000 | (value & 0xfff) << 10 | rd << 5 | rd;
  w[2] = 0x16000000 | ((value >> 32) & 0xfffff) << 5 | rd;
  w[3] = 0x03000000 | (value >> 52) << 10 | rd << 5 | rd;
  memcpy(code.data() + offset, w, 16);
  return true;
}

Bytes Encode(const Record& r) {
  Bytes out;
  U64(out, kFormat);
  Blob(out, r.key.data(), r.key.size());
  Blob(out, r.source.data(), r.source.size());
  Blob(out, r.identity.data(), r.identity.size());
  Blob(out, r.code.data(), r.code.size());
  U64(out, r.guest_size);
  U64(out, r.refs.size());
  for (auto ref : r.refs) {
    U64(out, ref.offset);
    U64(out, static_cast<uint32_t>(ref.kind));
    U64(out, ref.value);
  }
  U64(out, r.recovery.size());
  for (auto [pc, target] : r.recovery) {
    U64(out, pc);
    U64(out, target);
  }
  U64(out, r.entries.size());
  for (const auto& entry : r.entries) {
    U64(out, entry.guest_offset);
    U64(out, entry.guest_size);
    U64(out, entry.host_offset);
    U64(out, entry.host_size);
  }
  auto checksum = Digest(out);
  out.insert(out.end(), checksum.begin(), checksum.end());
  return out;
}
bool Decode(const Bytes& data, Record& out) {
  if (data.size() < 64 || data.size() > kMaxRecord) return false;
  Bytes payload(data.begin(), data.end() - SHA256_DIGEST_LENGTH);
  if (memcmp(Digest(payload).data(), data.data() + payload.size(), SHA256_DIGEST_LENGTH))
    return false;
  Reader r{payload};
  if (r.Number() != kFormat) return false;
  auto key = r.Data(SHA256_DIGEST_LENGTH);
  out.key.assign(key.begin(), key.end());
  out.source = r.Data(kMaxSource);
  out.identity = r.Data(8192);
  out.code = r.Data(kMaxCode);
  out.guest_size = r.Number();
  if (!r.ok || out.key.size() != SHA256_DIGEST_LENGTH || out.source.empty() ||
      out.source.size() % 4 || out.code.empty() || out.code.size() % 4 || !out.guest_size ||
      out.guest_size % 4 || out.guest_size > out.source.size())
    return false;
  auto count = r.Number();
  if (count > out.code.size() / 16) return false;
  out.refs.reserve(count);
  uint64_t previous_end = 0;
  for (size_t i = 0; i < count; ++i) {
    uint64_t offset = r.Number(), kind = r.Number(), value = r.Number();
    if (!r.ok || offset < previous_end || offset > UINT32_MAX ||
        kind > static_cast<uint32_t>(CodeReferenceKind::kSharedFpHelper) ||
        !PatchLi(out.code, offset, 0))
      return false;
    if ((kind == static_cast<uint32_t>(CodeReferenceKind::kCounter) ||
         kind == static_cast<uint32_t>(CodeReferenceKind::kDispatchTable)) &&
        value)
      return false;
    if (kind == static_cast<uint32_t>(CodeReferenceKind::kSharedFpHelper) &&
        !IsValidSharedFpHelperKey(value))
      return false;
    out.refs.push_back(
        {static_cast<uint32_t>(offset), static_cast<CodeReferenceKind>(kind), value});
    previous_end = offset + 16;
  }
  count = r.Number();
  if (count > out.code.size() / 4) return false;
  out.recovery.reserve(count);
  for (size_t i = 0; i < count; ++i) {
    uint64_t pc = r.Number(), target = r.Number();
    // Bit 0 marks a data-driven recovery tail (berberis.data_recovery); its
    // link and table are validated below, once the entries are known.
    const uint64_t tail = target & ~uint64_t{1};
    if (!r.ok || pc % 4 || tail % 4 || pc >= out.code.size() || tail >= out.code.size())
      return false;
    out.recovery.emplace_back(pc, target);
  }
  count = r.Number();
  if (!r.ok || count > 16) return false;
  for (size_t i = 0; i < count; ++i) {
    uint64_t guest_offset = r.Number(), guest_size = r.Number();
    uint64_t host_offset = r.Number(), host_size = r.Number();
    if (!r.ok || (guest_offset | guest_size | host_offset | host_size) > UINT32_MAX) return false;
    out.entries.push_back({static_cast<uint32_t>(guest_offset),
                           static_cast<uint32_t>(guest_size),
                           static_cast<uint32_t>(host_offset),
                           static_cast<uint32_t>(host_size)});
  }
  if (!r.ok || r.pos != payload.size() || !ValidEntries(out)) return false;
  // The signal handler reads the link and table of each tail unchecked. Each
  // entry of a region bundle is its own code object: its links and tables are
  // relative to the entry's start, which the handler finds from the link
  // (LookupRecoveryAtTail). Checking them against the whole bundle rejected
  // every bundle with a tail outside its first entry: 42% of bilibili's
  // records could never be read, so each start compiled and wrote them again.
  for (auto [pc, target] : out.recovery) {
    if (!(target & 1)) continue;
    const uint32_t tail = target & ~uint32_t{1};
    uint32_t begin = 0, size = out.code.size();
    for (const auto& e : out.entries) {
      if (tail >= e.host_offset && tail - e.host_offset < e.host_size) {
        begin = e.host_offset;
        size = e.host_size;
        break;
      }
    }
    if (!ValidDataRecoveryTail(std::span(out.code).subspan(begin, size), tail - begin))
      return false;
  }
  return true;
}

bool SafeFile(int fd, bool directory = false) {
  struct stat st{};
  return fd >= 0 && !fstat(fd, &st) && st.st_uid == getuid() && !(st.st_mode & 0077) &&
         (directory ? S_ISDIR(st.st_mode) : S_ISREG(st.st_mode) && st.st_nlink == 1);
}
unsigned ShardFor(const std::string& key) {
  return static_cast<unsigned char>(key[0]) % kShardCount;
}
std::string ShardName(unsigned shard) {
  char name[32];
  snprintf(name, sizeof(name), "v3-%02x.bin", shard);
  return name;
}
bool ReadAt(int fd, void* data, size_t size, size_t offset) {
  auto* bytes = static_cast<uint8_t*>(data);
  while (size) {
    ssize_t n = pread(fd, bytes, size, offset);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    bytes += n;
    size -= n;
    offset += n;
  }
  return true;
}
bool WriteAll(int fd, const Bytes& bytes) {
  size_t offset = 0;
  while (offset < bytes.size()) {
    ssize_t n = write(fd, bytes.data() + offset, bytes.size() - offset);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    offset += n;
  }
  return true;
}

struct DiskEntry {
  std::string key;
  size_t offset = 0, packed_size = 0, raw_size = 0;
  std::string module = std::string(32, '\0'), configuration = std::string(32, '\0');
  uint64_t file_offset = 0, source_size = 0, entry_count = 0;
  std::array<uint64_t, 16> entries{};
};
// A bounded compact index: module/configuration strings are shared per group.
struct IndexEntry {
  std::string key;
  uint64_t file_offset;
  uint16_t source_size;
  uint8_t entry_count;
  std::array<uint16_t, 16> entries{};
};
using Catalog = std::vector<DiskEntry>;

struct RecordLocation {
  std::array<unsigned char, SHA256_DIGEST_LENGTH> key;
  uint32_t offset, packed_size, raw_size;
  // The record's mapping identity: the leading bytes of its module digest and
  // its file offset. Only skip_unchanged reads them; a load still compares the
  // whole identity.
  uint64_t module, file_offset;
};
const RecordLocation* FindLocation(const std::vector<RecordLocation>& entries,
                                   const std::string& key) {
  auto found =
      std::lower_bound(entries.begin(), entries.end(), key, [](const auto& a, const auto& b) {
        return memcmp(a.key.data(), b.data(), a.key.size()) < 0;
      });
  if (found == entries.end() || memcmp(found->key.data(), key.data(), found->key.size()))
    return nullptr;
  return &*found;
}
uint64_t ModulePrefix(const std::string& module) {
  uint64_t prefix = 0;
  memcpy(&prefix, module.data(), std::min(module.size(), sizeof(prefix)));
  return prefix;
}
// Reopen on every batch so rename/compaction selects the current inode. The
// fingerprint also invalidates in-place append, truncation and modification.
// Record checksums and source/relocation validation still run on every load.
bool SameCatalogFile(const struct stat& a, const struct stat& b) {
  return a.st_dev == b.st_dev && a.st_ino == b.st_ino && a.st_size == b.st_size &&
         a.st_mtim.tv_sec == b.st_mtim.tv_sec && a.st_mtim.tv_nsec == b.st_mtim.tv_nsec &&
         a.st_ctim.tv_sec == b.st_ctim.tv_sec && a.st_ctim.tv_nsec == b.st_ctim.tv_nsec;
}

// A bounded, checksummed catalog permits reading one compressed record without
// pulling the rest of a shard into memory. Descriptors pin the inode throughout
// a read/rewrite; another process's atomic rename cannot invalidate its
// offsets.
Catalog ReadCatalogSegment(int fd,
                           unsigned shard,
                           const std::string& space,
                           size_t base,
                           size_t available,
                           size_t* committed) {
  if (available < kShardHeaderBytes) return {};
  Bytes header(kShardHeaderBytes);
  if (!ReadAt(fd, header.data(), header.size(), base)) return {};
  Reader r{header};
  if (r.Number() != kShardFormat) return {};
  uint64_t count = r.Number(), size = r.Number();
  if (count > kMaxShardEntries || size > available || size < kShardHeaderBytes ||
      count * kCatalogEntryBytes > size - kShardHeaderBytes ||
      memcmp(header.data() + 24, space.data(), SHA256_DIGEST_LENGTH))
    return {};
  Bytes table(count * kCatalogEntryBytes);
  if (!ReadAt(fd, table.data(), table.size(), base + header.size())) return {};
  Bytes checked(header.begin(), header.begin() + 56);
  checked.insert(checked.end(), table.begin(), table.end());
  if (memcmp(Digest(checked).data(), header.data() + 56, SHA256_DIGEST_LENGTH)) return {};
  Catalog result;
  result.reserve(count);
  Reader entries{table};
  size_t next_offset = header.size() + table.size();
  std::unordered_set<std::string> keys;
  for (uint64_t i = 0; i < count; ++i) {
    std::string key(reinterpret_cast<const char*>(table.data() + entries.pos),
                    SHA256_DIGEST_LENGTH);
    entries.pos += SHA256_DIGEST_LENGTH;
    uint64_t offset = entries.Number(), packed_size = entries.Number(), raw_size = entries.Number();
    if (!entries.ok || ShardFor(key) != shard || !keys.insert(key).second ||
        offset != next_offset || raw_size < 64 || raw_size > kMaxRecord || !packed_size ||
        packed_size > raw_size || packed_size > size - next_offset)
      return {};
    DiskEntry entry{std::move(key),
                    next_offset,
                    static_cast<size_t>(packed_size),
                    static_cast<size_t>(raw_size)};
    entry.module.assign(reinterpret_cast<const char*>(table.data() + entries.pos), 32);
    entries.pos += 32;
    entry.configuration.assign(reinterpret_cast<const char*>(table.data() + entries.pos), 32);
    entries.pos += 32;
    entry.file_offset = entries.Number();
    entry.source_size = entries.Number();
    entry.entry_count = entries.Number();
    if (!entry.source_size || entry.source_size > kMaxSource || entry.source_size % 4 ||
        entry.file_offset > UINT64_MAX - entry.source_size || entry.entry_count > 16)
      return {};
    for (size_t j = 0; j < 16; ++j) {
      entry.entries[j] = entries.Number();
      if (j < entry.entry_count) {
        if (entry.entries[j] >= entry.source_size || entry.entries[j] % 4 ||
            (j == 0 && entry.entries[j] != 0))
          return {};
        for (size_t k = 0; k < j; ++k)
          if (entry.entries[k] == entry.entries[j]) return {};
      } else if (entry.entries[j])
        return {};
    }
    if (!entries.ok) return {};
    result.push_back(std::move(entry));
    next_offset += packed_size;
  }
  if (next_offset != size) return {};
  for (auto& entry : result) entry.offset += base;
  *committed = size;
  return result;
}
// Each append is a complete, checksummed v3 segment. Readers snapshot the file
// length and only admit whole segments; a crash leaves at most an ignored tail.
// Payload descriptors pin an inode, while compaction publishes a new inode.
Catalog ReadCatalog(int fd,
                    unsigned shard,
                    const std::string& space,
                    size_t* committed = nullptr,
                    size_t* segments = nullptr) {
  if (committed) *committed = 0;
  if (segments) *segments = 0;
  struct stat st{};
  if (!SafeFile(fd) || fstat(fd, &st) || st.st_size < 0 ||
      static_cast<uint64_t>(st.st_size) > kMaxShardBytes)
    return {};
  Catalog entries;
  std::unordered_map<std::string, DiskEntry> latest;
  std::vector<std::string> order;
  size_t offset = 0, count = 0;
  while (offset < static_cast<size_t>(st.st_size) && count < 64) {
    size_t bytes = 0;
    auto segment = ReadCatalogSegment(fd, shard, space, offset, st.st_size - offset, &bytes);
    if (!bytes) break;
    for (auto& entry : segment) {
      std::string key = entry.key;
      order.push_back(key);
      latest.insert_or_assign(std::move(key), std::move(entry));
    }
    if (latest.size() > kMaxShardEntries) return {};
    offset += bytes;
    ++count;
  }
  // Keep last occurrence ordering, so quota eviction still removes oldest data.
  std::unordered_set<std::string> seen;
  for (auto it = order.rbegin(); it != order.rend(); ++it)
    if (seen.insert(*it).second) entries.push_back(std::move(latest.at(*it)));
  std::reverse(entries.begin(), entries.end());
  if (committed) *committed = offset;
  if (segments) *segments = count;
  return entries;
}

Bytes CatalogHeader(const Catalog& entries, const std::string& space) {
  Bytes table;
  for (const auto& entry : entries) {
    table.insert(table.end(), entry.key.begin(), entry.key.end());
    U64(table, entry.offset);
    U64(table, entry.packed_size);
    U64(table, entry.raw_size);
    table.insert(table.end(), entry.module.begin(), entry.module.end());
    table.insert(table.end(), entry.configuration.begin(), entry.configuration.end());
    U64(table, entry.file_offset);
    U64(table, entry.source_size);
    U64(table, entry.entry_count);
    for (auto offset : entry.entries) U64(table, offset);
  }
  Bytes header;
  U64(header, kShardFormat);
  U64(header, entries.size());
  U64(header,
      entries.empty() ? kShardHeaderBytes : entries.back().offset + entries.back().packed_size);
  header.insert(header.end(), space.begin(), space.end());
  Bytes checked = header;
  checked.insert(checked.end(), table.begin(), table.end());
  auto digest = Digest(checked);
  header.insert(header.end(), digest.begin(), digest.end());
  header.insert(header.end(), table.begin(), table.end());
  return header;
}
Bytes Pack(const Bytes& raw) {
  Bytes compressed(compressBound(raw.size()));
  uLongf size = compressed.size();
  if (compress2(compressed.data(), &size, raw.data(), raw.size(), Z_BEST_SPEED) != Z_OK ||
      size + 16 >= raw.size())
    return raw;
  compressed.resize(size);
  return compressed;
}
std::shared_ptr<const Record> ReadRecord(int fd, const DiskEntry& entry) {
  Bytes packed(entry.packed_size);
  if (!ReadAt(fd, packed.data(), packed.size(), entry.offset)) return {};
  Bytes raw;
  if (entry.packed_size == entry.raw_size) {
    raw = std::move(packed);
  } else {
    raw.resize(entry.raw_size);
    uLongf size = raw.size();
    uLong source_size = packed.size();
    if (uncompress2(raw.data(), &size, packed.data(), &source_size) != Z_OK ||
        size != entry.raw_size || source_size != packed.size())
      return {};
  }
  auto record = std::make_shared<Record>();
  if (!Decode(raw, *record) || record->key != entry.key) return {};
  return record;
}
size_t RecordCharge(const Record& r) {
  // Include vector capacity, key storage, shared ownership and both index
  // nodes. This is a conservative allocation budget, not a process RSS
  // measurement.
  return sizeof(Record) + 384 + r.key.capacity() + r.source.capacity() + r.identity.capacity() +
         r.code.capacity() + r.refs.capacity() * sizeof(CodeReference) +
         r.recovery.capacity() * sizeof(r.recovery[0]) +
         r.entries.capacity() * sizeof(MachineCode::EntryPoint);
}

struct History {
  std::list<std::string> keys;  // Oldest first.
  std::unordered_map<std::string, std::list<std::string>::iterator> index;
  void Observe(const std::string& key) {
    // First-use order, independent of whether machine-code admission succeeds.
    if (keys.size() < kMaxHistory && !index.contains(key)) {
      keys.push_back(key);
      index.emplace(key, std::prev(keys.end()));
    }
  }
  void Touch(const std::string& key) {
    auto found = index.find(key);
    if (found != index.end()) {
      keys.splice(keys.end(), keys, found->second);
      return;
    }
    if (keys.size() == kMaxHistory) {
      index.erase(keys.front());
      keys.pop_front();
    }
    keys.push_back(key);
    index.emplace(key, std::prev(keys.end()));
  }
};
std::vector<std::string> ReadHistory(int dir,
                                     const std::string& space,
                                     const char* name = "v2-history.bin") {
  int fd = openat(dir, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
  ScopedFd close(fd);
  struct stat st{};
  if (!SafeFile(fd) || fstat(fd, &st) || st.st_size < 80 ||
      static_cast<uint64_t>(st.st_size) > 80 + kMaxHistory * SHA256_DIGEST_LENGTH)
    return {};
  Bytes bytes(st.st_size);
  if (!ReadAt(fd, bytes.data(), bytes.size(), 0)) return {};
  Reader r{bytes};
  if (r.Number() != kHistoryFormat) return {};
  uint64_t count = r.Number();
  if (count > kMaxHistory || bytes.size() != 80 + count * SHA256_DIGEST_LENGTH ||
      memcmp(bytes.data() + 16, space.data(), SHA256_DIGEST_LENGTH))
    return {};
  Bytes payload(bytes.begin(), bytes.end() - SHA256_DIGEST_LENGTH);
  if (memcmp(Digest(payload).data(), bytes.data() + payload.size(), SHA256_DIGEST_LENGTH))
    return {};
  std::vector<std::string> result;
  result.reserve(count);
  for (size_t i = 0; i < count; ++i)
    result.emplace_back(reinterpret_cast<const char*>(bytes.data() + 48 + i * SHA256_DIGEST_LENGTH),
                        SHA256_DIGEST_LENGTH);
  return result;
}
Bytes EncodeHistory(const History& history, const std::string& space) {
  Bytes bytes;
  U64(bytes, kHistoryFormat);
  U64(bytes, history.keys.size());
  bytes.insert(bytes.end(), space.begin(), space.end());
  for (const auto& key : history.keys) bytes.insert(bytes.end(), key.begin(), key.end());
  auto digest = Digest(bytes);
  bytes.insert(bytes.end(), digest.begin(), digest.end());
  return bytes;
}
PersistentCodeCacheOptions NormalizeOptions(PersistentCodeCacheOptions options) {
  if (options.disk_bytes)  // Zero: no quota.
    options.disk_bytes =
        std::clamp(options.disk_bytes, size_t{2 * 1024 * 1024}, kShardCount * kMaxShardBytes);
  options.memory_bytes = std::min(options.memory_bytes, size_t{64 * 1024 * 1024});
  options.install_bytes = std::min(options.install_bytes, size_t{128 * 1024 * 1024});
  options.demand_wait_ms = std::min(options.demand_wait_ms, uint32_t{50});
  options.write_delay_ms = std::min(options.write_delay_ms, uint32_t{5000});
  options.read_index_bytes = std::min(options.read_index_bytes, size_t{8 * 1024 * 1024});
  return options;
}
// `zero` admits "0" (no quota) as a value.
size_t ConfigMiB(const char* env,
                 const char* property,
                 size_t fallback,
                 size_t maximum,
                 bool zero = false) {
  ConfigStr value(env, property);
  if (!value.get() || !value.get()[0]) return fallback;
  size_t n = 0;
  for (const char* p = value.get(); *p; ++p) {
    if (*p < '0' || *p > '9' || n > maximum) return fallback;
    n = n * 10 + (*p - '0');
  }
  return (n || zero) && n <= maximum ? n * 1024 * 1024 : fallback;
}
}  // namespace

struct PersistentCodeCache::Impl {
  explicit Impl(PersistentCodeCache* cache, std::string path, PersistentCodeCacheOptions requested)
      : owner(cache),
        directory(std::move(path)),
        pid(GetpidSyscall()),
        options(NormalizeOptions(requested)),
        shard_bytes(options.disk_bytes
                        ? (options.disk_bytes - (2 * (80 + kMaxHistory * SHA256_DIGEST_LENGTH))) /
                              kShardCount
                        : kMaxShardBytes),
        space(Digest(host.build_id)) {
    RegisterForkHandlers();
    if (g_cache_fork_handlers_registered && !host.build_id.empty()) {
      started = StartWorker();
    }
  }
  bool StartWorker() {
    return pthread_create(
               &worker,
               nullptr,
               [](void* opaque) -> void* {
                 static_cast<Impl*>(opaque)->Run();
                 return nullptr;
               },
               this) == 0;
  }
  ~Impl() {
    if (!started || pid != GetpidSyscall()) return;
    {
      std::lock_guard lock(mutex);
      stop = true;
    }
    wake.notify_all();
    if (!joined) pthread_join(worker, nullptr);
  }
  struct Job {
    GuestAddr pc;
    Record record;
    size_t bytes;
  };
  struct Resident {
    std::shared_ptr<const Record> record;
    size_t bytes;
    uint64_t tick;
  };
  struct WarmEntry {
    std::string key;
    size_t raw_size;
    uint64_t rank;
  };
  struct ModuleCatalog {
    std::unordered_map<std::string, uint64_t> startup_rank;
    std::unordered_map<std::string, std::vector<IndexEntry>> entry_index;
    size_t record_count = 0;
  };
  struct ModuleWork {
    MappingProof mapping;
    LiteTranslateParams params;
    std::string group;
    std::vector<size_t> order;
    size_t cursor = 0, allocated = 0;
    std::shared_ptr<const ModuleCatalog> catalog;
    bool ordered = false;
  };
  PersistentCodeCache* const owner;
  const std::string directory;
  const pid_t pid;
  const PersistentCodeCacheOptions options;
  const size_t shard_bytes;
  HostIdentity host;
  const std::string space;
  pthread_t worker{};
  std::atomic<bool> started{false};
  std::mutex lifecycle_mutex;
  bool joined = false;
  std::mutex mutex;
  std::condition_variable wake;
  bool stop = false, ready = false, busy = false, exited = false, flush_requested = false;
  std::deque<Job> jobs;
  std::chrono::steady_clock::time_point write_deadline =
      std::chrono::steady_clock::time_point::max();  // mutex held.
  size_t queue_bytes = 0, resident_bytes = 0;
  std::unordered_map<std::string, Resident> resident;
  std::map<uint64_t, std::string> recency;
  uint64_t clock = kMaxHistory + 1024;
  // Per-shard Bloom filters (power-of-two words) and the records added since
  // each was sized; mutex held.
  std::array<std::vector<uint64_t>, kShardCount> bloom;
  std::array<size_t, kShardCount> bloom_count{};
  // Read-index budget raised by scale_read_index after the startup scan;
  // g_cache_io_mutex held, like the read indexes.
  size_t read_index_limit = 0;
  std::deque<std::string> reads;
  std::unordered_set<std::string> pending_reads;
  LiteTranslateParams runtime_params;
  size_t runtime_window = 0;
  std::deque<std::pair<GuestAddr, size_t>> mapping_requests;
  History touches, startup_touches;
  std::unordered_set<std::string> startup_seen;
  std::shared_ptr<const ModuleCatalog> catalog;
  size_t index_records = 0;
  std::deque<ModuleWork> modules;
  std::map<GuestAddr, std::pair<std::string, uint64_t>> observed_modules;
  std::map<GuestAddr, uint64_t> excluded_pages;
  std::map<GuestAddr, MappingProof> mappings;
  std::atomic<uint64_t> hits{0}, misses{0}, queued{0}, written{0}, rejected{0}, dropped{0};
  std::atomic<uint64_t> read_requests{0}, disk_hits{0}, prewarmed{0}, evicted{0};
  std::atomic<uint64_t> raw_bytes{0}, packed_bytes{0};
  std::atomic<uint64_t> alias_hits{0}, pending_waits{0}, wait_timeouts{0}, absent{0}, contended{0};
  std::atomic<uint64_t> preinstalled_records{0}, preinstalled_entries{0}, preinstalled_bytes{0};
  std::atomic<uint64_t> mapping_scans{0}, shard_rewrites{0}, shard_write_bytes{0}, shard_appends{0};
  struct ReadIndex {
    struct stat identity{};
    std::vector<RecordLocation> entries;
    uint64_t tick = 0;
    bool valid = false;
  };
  // Only the worker accesses these. No descriptor survives the I/O guard or
  // fork; statistics are atomic because foreground diagnostics read them.
  std::array<ReadIndex, kShardCount> read_indexes;
  uint64_t read_index_clock = 0;
  std::atomic<uint64_t> read_catalog_parses{0}, read_catalog_reuses{0}, read_index_bytes{0};
  // Keys whose disk record failed to read here. skip_unchanged writes them
  // again, so that a damaged payload is replaced by the next compilation.
  // Bounded; worker-only, under g_cache_io_mutex.
  std::unordered_set<std::string> unreadable;
  std::atomic<uint64_t> unchanged_records{0};

  uint64_t foreground_lock_wait_ns = 0, foreground_lock_hold_ns = 0;
  uint64_t foreground_order_ns = 0, background_order_ns = 0, foreground_order_count = 0;
  uint64_t preinstall_requests = 0, background_order_count = 0, stale_preinstall_requests = 0;
  uint64_t SchedulingClock() const {
    if (!options.measure_scheduling) return 0;
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }

  int OpenDirectory() {
    if (mkdir(directory.c_str(), 0700) && errno != EEXIST) return -1;
    int fd = open(directory.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW);
    if (!SafeFile(fd, true)) {
      if (fd >= 0) close(fd);
      return -1;
    }
    return fd;
  }
  int OpenLock(int dir) {
    int fd = openat(dir, "lock", O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK, 0600);
    if (!SafeFile(fd) || flock(fd, LOCK_EX | LOCK_NB)) {
      if (fd >= 0) close(fd);
      return -1;
    }
    return fd;
  }
  // At least 16 bits per record (3 probes: under 0.5% false positives).
  static size_t BloomWordsFor(size_t records) {
    size_t words = kBloomWords;
    while (words * 64 < records * 16) words *= 2;
    return words;
  }
  static std::array<size_t, 3> BloomBits(const std::string& key, size_t words) {
    std::array<size_t, 3> bits;
    for (unsigned i = 0; i < bits.size(); ++i) {
      uint32_t n;
      memcpy(&n, key.data() + 2 + i * 4, 4);
      bits[i] = n & (words * 64 - 1);
    }
    return bits;
  }
  void AddBloom(const std::string& key) {  // mutex held.
    const unsigned shard = ShardFor(key);
    auto& words = bloom[shard];
    if (words.empty()) words.assign(kBloomWords, 0);
    for (size_t bit : BloomBits(key, words.size())) words[bit / 64] |= uint64_t{1} << (bit % 64);
    ++bloom_count[shard];
  }
  // Rebuild one shard's filter for `keys`, with room to double; mutex held.
  template <typename Keys>
  void ResetBloom(unsigned shard, const Keys& keys, size_t count) {
    bloom[shard].assign(BloomWordsFor(2 * count), 0);
    bloom_count[shard] = 0;
    for (const auto& key : keys) AddBloom(key);
  }
  bool BloomOverloaded(unsigned shard) const {  // mutex held.
    return bloom_count[shard] * 16 > bloom[shard].size() * 64;
  }
  bool MaybeOnDisk(const std::string& key) const {  // mutex held.
    if (!ready) return true;
    const auto& words = bloom[ShardFor(key)];
    if (words.empty()) return false;
    for (size_t bit : BloomBits(key, words.size()))
      if (!(words[bit / 64] & (uint64_t{1} << (bit % 64)))) return false;
    return true;
  }
  bool Publish(std::shared_ptr<const Record> record,
               uint64_t rank = 0,
               bool replace = false,
               bool allow_eviction = true) {
    size_t bytes = RecordCharge(*record);
    if (bytes > options.memory_bytes) return false;
    std::lock_guard lock(mutex);
    auto old = resident.find(record->key);
    if (old != resident.end()) {
      if (!replace) return false;
      // The code key intentionally excludes file identity. Recompilation after
      // a backing-file change must replace a resident record with stale proof.
      resident_bytes -= old->second.bytes;
      recency.erase(old->second.tick);
      resident.erase(old);
    }
    // Compiled code is already installed in this process. Persist it for the
    // next run, but do not let its decoded copy displace prewarmed/demand code.
    if (!allow_eviction && resident_bytes + bytes > options.memory_bytes) return false;
    while (resident_bytes + bytes > options.memory_bytes) {
      auto oldest = recency.begin();
      // Startup I/O may race a real demand hit. Historical entries must not
      // displace code already requested by this process.
      if (rank && oldest->first > rank) return false;
      auto found = resident.find(oldest->second);
      resident_bytes -= found->second.bytes;
      resident.erase(found);
      recency.erase(oldest);
      ++evicted;
    }
    uint64_t tick = rank ? rank : ++clock;
    recency.emplace(tick, record->key);
    resident_bytes += bytes;
    std::string key = record->key;
    resident.emplace(std::move(key), Resident{std::move(record), bytes, tick});
    return true;
  }
  void QueueRead(const std::string& key) {  // mutex held; never waits for I/O.
    if (!stop && options.memory_bytes && MaybeOnDisk(key) && pending_reads.size() < 128 &&
        pending_reads.insert(key).second) {
      reads.push_back(key);
      ++read_requests;
      wake.notify_one();
    }
  }
  void Touch(const std::string& key) {  // mutex held.
    if (stop) return;
    touches.Touch(key);
    auto found = resident.find(key);
    if (found != resident.end()) {
      recency.erase(found->second.tick);
      found->second.tick = ++clock;
      recency.emplace(found->second.tick, key);
    }
  }
  bool ResolveMapping(const PersistentCodeTicket& ticket, MappingProof& proof) {
    const GuestAddr page = ticket.pc & ~GuestAddr{4095};
    {
      std::lock_guard lock(mutex);
      auto excluded = excluded_pages.find(page);
      if (excluded != excluded_pages.end() && excluded->second == ticket.epoch) return false;
      auto it = mappings.upper_bound(ticket.pc);
      if (it != mappings.begin()) {
        const auto& candidate = (--it)->second;
        if (candidate.epoch == ticket.epoch && ticket.pc < candidate.end &&
            ticket.source.size() <= candidate.end - ticket.pc) {
          proof = candidate;
          return true;
        }
      }
    }
    Bytes identity;
    if (!FileIdentity(ticket.pc, ticket.source, identity, &proof)) {
      std::lock_guard lock(mutex);
      if (excluded_pages.size() >= 256) excluded_pages.clear();
      excluded_pages[page] = ticket.epoch;
      return false;
    }
    proof.epoch = ticket.epoch;
    if (Epoch() != ticket.epoch) return false;
    std::lock_guard lock(mutex);
    if (mappings.size() >= 256) mappings.clear();
    mappings[proof.begin] = proof;
    return true;
  }
  // Bounded foreground work: pin an immutable catalog and enqueue a request.
  // No candidate walk, rank lookup or order-vector allocation under this lock.
  void QueueModule(const MappingProof& mapping,
                   const LiteTranslateParams& params,
                   const std::string& group,
                   const std::shared_ptr<const ModuleCatalog>& expected = {}) {
    if (!options.prewarm || !options.install_ahead || params.enable_self_profiling || stop ||
        !ready || !catalog || (expected && catalog != expected) || mapping.epoch != Epoch() ||
        modules.size() >= 8 || preinstalled_bytes >= options.install_bytes)
      return;
    auto previous = observed_modules.find(mapping.begin);
    if (previous != observed_modules.end() && previous->second.first == group &&
        previous->second.second == mapping.epoch)
      return;
    if (!catalog->entry_index.contains(group)) return;
    ModuleWork work{mapping, params, group, {}, 0, 0, catalog, false};
    work.params.metrics = nullptr;
    work.params.counter_location = nullptr;
    if (observed_modules.size() >= 256) observed_modules.clear();
    observed_modules[mapping.begin] = {group, mapping.epoch};
    modules.push_back(std::move(work));
    ++preinstall_requests;
    wake.notify_one();
  }
  void DiscardModule(const ModuleWork& work) {  // mutex held.
    ++stale_preinstall_requests;
    // A file can change without a guest mapping notification. Retire only the
    // proof this request used, so the next demand discovers its new identity
    // instead of repeatedly sorting the old catalog. Preserve newer proofs.
    auto mapping = mappings.find(work.mapping.begin);
    if (mapping != mappings.end() && mapping->second.epoch == work.mapping.epoch &&
        mapping->second.identity_prefix == work.mapping.identity_prefix)
      mappings.erase(mapping);
    auto it = observed_modules.find(work.mapping.begin);
    if (it != observed_modules.end() && it->second.first == work.group &&
        it->second.second == work.mapping.epoch)
      observed_modules.erase(it);  // Do not erase a newer request at the same address.
  }
  bool OrderModule(ModuleWork& work) {
    {
      std::lock_guard lock(mutex);
      if (stop || catalog != work.catalog || work.mapping.epoch != Epoch()) {
        DiscardModule(work);
        return false;
      }
    }
    const auto& entries = work.catalog->entry_index.at(work.group);
    const auto& ranks = work.catalog->startup_rank;
    for (size_t i = 0; i < entries.size(); ++i) {
      const auto& e = entries[i];
      if (e.file_offset >= work.mapping.file_offset &&
          e.file_offset - work.mapping.file_offset < work.mapping.end - work.mapping.begin &&
          e.source_size <=
              work.mapping.end - work.mapping.begin - (e.file_offset - work.mapping.file_offset))
        work.order.push_back(i);
    }
    const auto order_start = SchedulingClock();
    if (ranks.empty()) {
      if (work.order.size() > kMaxHistory) work.order.resize(kMaxHistory);
    } else {
      OrderPersistentCacheEntries(work.order, kMaxHistory, [&](size_t i) {
        auto r = ranks.find(entries[i].key);
        return r == ranks.end() ? uint64_t{kMaxHistory} : r->second;
      });
    }
    const auto order_time = SchedulingClock() - order_start;
    if (options.preinstall_sorted_for_testing)
      options.preinstall_sorted_for_testing(options.preinstall_test_context);
    // A snapshot is a scheduling hint, never authorization to publish code.
    // Reopen an actual selected source after sorting. Each installed record
    // still gets its full source/key/identity and final publication epoch checks.
    bool valid = work.mapping.epoch == Epoch();
    if (valid && !work.order.empty()) {
      const auto& anchor = entries[work.order.front()];
      const auto pc = work.mapping.begin + anchor.file_offset - work.mapping.file_offset;
      auto params = work.params;
      params.end_pc = pc + anchor.source_size;
      auto ticket = owner->Prepare(pc, params);
      MappingProof proof;
      Bytes identity;
      valid = ticket && ticket.epoch == work.mapping.epoch && ticket.key == anchor.key &&
              GuestMapShadow::GetInstance()->IsExecutable(pc, anchor.source_size) &&
              FileIdentity(pc, ticket.source, identity, &proof) &&
              proof.begin == work.mapping.begin && proof.end == work.mapping.end &&
              proof.file_offset == work.mapping.file_offset &&
              proof.identity_prefix == work.mapping.identity_prefix &&
              Digest(proof.identity_prefix) + ticket.configuration == work.group;
    }
    std::lock_guard lock(mutex);
    ++background_order_count;
    if (options.measure_scheduling) background_order_ns += order_time;
    if (!valid || stop || catalog != work.catalog || work.mapping.epoch != Epoch()) {
      DiscardModule(work);
      return false;
    }
    work.ordered = true;
    return !work.order.empty();
  }
  void ObserveMappedModules() {
    std::deque<std::pair<GuestAddr, size_t>> requests;
    LiteTranslateParams params;
    {
      std::lock_guard lock(mutex);
      if (stop) return;
      requests.swap(mapping_requests);
      params = runtime_params;
    }
    for (auto [pc, size] : requests) {
      if (!GuestMapShadow::GetInstance()->IsExecutable(pc, size)) continue;
      params.end_pc = pc + size;
      auto ticket = owner->Prepare(pc, params);
      MappingProof proof;
      if (!ticket || !ResolveMapping(ticket, proof)) continue;
      auto group = Digest(proof.identity_prefix) + ticket.configuration;
      std::lock_guard lock(mutex);
      QueueModule(proof, params, group);
    }
  }
  void InstallModuleSlice() {
    ModuleWork work;
    {
      std::lock_guard lock(mutex);
      if (stop || modules.empty()) return;
      work = std::move(modules.front());
      modules.pop_front();
    }
    if (!work.ordered && !OrderModule(work)) return;
    const auto until = std::chrono::steady_clock::now() + std::chrono::milliseconds(2);
    auto* translations = TranslationCache::GetInstance();
    unsigned processed = 0;
    while (work.cursor < work.order.size() && processed++ < 16 &&
           std::chrono::steady_clock::now() < until && work.mapping.epoch == Epoch() &&
           work.allocated < kMaxModuleInstallBytes && preinstalled_bytes < options.install_bytes) {
      {
        std::lock_guard lock(mutex);
        if (stop || catalog != work.catalog || work.mapping.epoch != Epoch()) {
          DiscardModule(work);
          return;
        }
      }
      const auto& indexed_entries = work.catalog->entry_index.at(work.group);
      const IndexEntry& indexed = indexed_entries[work.order[work.cursor++]];
      GuestAddr pc = work.mapping.begin + indexed.file_offset - work.mapping.file_offset;
      bool needed = false;
      {
        // Host libc forks only hold this cache guard. Do not let them inherit
        // a TranslationCache mutex temporarily owned by the preload worker.
        std::lock_guard io(g_cache_io_mutex);
        for (size_t i = 0; i < indexed.entry_count; ++i)
          needed |= translations->NeedsCachedRegion(pc + indexed.entries[i]);
      }
      if (!needed || !GuestMapShadow::GetInstance()->IsExecutable(pc, indexed.source_size))
        continue;
      auto params = work.params;
      params.end_pc = pc + indexed.source_size;
      auto ticket = owner->Prepare(pc, params);
      if (!ticket || ticket.epoch != work.mapping.epoch || ticket.key != indexed.key) continue;
      // The worker consumes one record at a time; no large decoded staging pool
      // and no waiting for work that only this same worker can complete.
      bool resident_record;
      {
        std::lock_guard lock(mutex);
        resident_record = resident.contains(ticket.key);
      }
      if (!resident_record) ReadBatch({ticket.key}, true);
      MachineCode code;
      size_t coverage = 0;
      // Relocation may allocate dispatch tables too. Protect all such shared
      // locks, not only final code-pool installation, against host libc fork.
      // Lock order matches guest clone: cache I/O guard, then TranslationCache.
      std::lock_guard io(g_cache_io_mutex);
      if (!owner->Load(ticket, params, &code, &coverage)) continue;
      size_t bytes = code.install_size();
      if (bytes > kMaxModuleInstallBytes - work.allocated ||
          bytes > options.install_bytes - preinstalled_bytes.load())
        break;
      if (ticket.epoch != Epoch()) break;
      auto piece = InstallTranslated(&code, pc, coverage, "preloaded_la64");
      work.allocated += bytes;
      preinstalled_bytes += bytes;  // Includes allocations lost to publication races.
      if (piece.code == kNullHostCodeAddr) continue;
      std::vector<TranslationCache::AdditionalRegion> entries;
      if (code.entry_points().empty()) {
        entries.push_back({pc, static_cast<uint32_t>(coverage), piece});
      } else {
        for (const auto& e : code.entry_points())
          entries.push_back(
              {pc + e.guest_offset, e.guest_size, {piece.code + e.host_offset, e.host_size}});
      }
      size_t count = translations->PublishCachedRegions(ticket.epoch, entries);
      if (count) {
        auto records = ++preinstalled_records;
        preinstalled_entries += count;
        if (options.diagnostics && (records & (records - 1)) == 0) {
          TRACE_AND_ALOGD("berberis-la64: persistent-preinstall #%lu entries=%lu bytes=%lu",
                          static_cast<unsigned long>(records),
                          static_cast<unsigned long>(preinstalled_entries.load()),
                          static_cast<unsigned long>(preinstalled_bytes.load()));
        }
      }
    }
    std::lock_guard lock(mutex);
    if (!stop && catalog == work.catalog && work.cursor < work.order.size() &&
        work.mapping.epoch == Epoch() && work.allocated < kMaxModuleInstallBytes &&
        preinstalled_bytes < options.install_bytes)
      modules.push_back(std::move(work));
  }
  bool FinishReplacement(int dir, int fd, const std::string& name, bool ok) {
    if (ok) ok = fdatasync(fd) == 0;
    if (ok) ok = renameat(dir, "pending", dir, name.c_str()) == 0;
    if (ok)
      fsync(dir);
    else
      unlinkat(dir, "pending", 0);
    return ok;
  }
  // Caller holds g_cache_io_mutex. All old payloads are copied in bounded
  // chunks; increasing disk quota never requires a whole-shard allocation.
  bool Persist(int dir, unsigned shard, const std::vector<Record>& batch) {
    int lock_fd = OpenLock(dir);
    ScopedFd close_lock(lock_fd);
    if (lock_fd < 0) return false;
    int old_fd =
        openat(dir, ShardName(shard).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    ScopedFd close_old(old_fd);
    size_t committed = 0, segments = 0;
    auto old = ReadCatalog(old_fd, shard, space, &committed, &segments);
    struct Item {
      DiskEntry entry;
      size_t old_offset;
      Bytes packed;
      std::shared_ptr<const Record> record;
    };
    std::deque<Item> items;
    size_t total = kShardHeaderBytes;
    for (auto& entry : old) {
      if (std::any_of(
              batch.begin(), batch.end(), [&](const Record& r) { return r.key == entry.key; }))
        continue;
      total += kCatalogEntryBytes + entry.packed_size;
      items.push_back({entry, entry.offset, {}, {}});
    }
    std::unordered_set<std::string> added;
    // Prefer the final producer's record when simultaneous regions share a key.
    std::vector<const Record*> unique;
    for (auto it = batch.rbegin(); it != batch.rend(); ++it) {
      if (added.insert(it->key).second) unique.push_back(&*it);
    }
    for (auto next = unique.rbegin(); next != unique.rend(); ++next) {
      const Record* it = *next;
      Bytes raw = Encode(*it);
      if (raw.size() > kMaxRecord) {
        ++dropped;
        continue;
      }
      Bytes packed = Pack(raw);
      if (packed.size() + kCatalogEntryBytes + kShardHeaderBytes > shard_bytes) {
        ++dropped;
        continue;
      }
      raw_bytes += raw.size();
      packed_bytes += packed.size();
      total += kCatalogEntryBytes + packed.size();
      DiskEntry entry{it->key, 0, packed.size(), raw.size()};
      entry.source_size = it->source.size();
      if (it->identity.size() < 8 || it->configuration.size() != 32) {
        total -= kCatalogEntryBytes + packed.size();
        ++rejected;
        continue;
      }
      Bytes prefix(it->identity.begin(), it->identity.end() - 8);
      entry.module = Digest(prefix);
      Reader identity{it->identity, it->identity.size() - 8};
      entry.file_offset = identity.Number();
      entry.configuration = it->configuration;
      // Self-profiling records carry a counter owned by their foreground entry;
      // do not expose them for module-wide speculative installation.
      bool counters = std::any_of(it->refs.begin(), it->refs.end(), [](const auto& r) {
        return r.kind == CodeReferenceKind::kCounter;
      });
      if (!counters) {
        entry.entry_count = std::max(size_t{1}, it->entries.size());
        for (size_t j = 0; j < it->entries.size(); ++j)
          entry.entries[j] = it->entries[j].guest_offset;
      }
      items.push_back({std::move(entry), 0, std::move(packed), std::make_shared<Record>(*it)});
    }
    size_t delta_bytes = kShardHeaderBytes;
    size_t delta_count = 0;
    for (const auto& item : items)
      if (item.record) {
        delta_bytes += kCatalogEntryBytes + item.entry.packed_size;
        ++delta_count;
      }
    if (!batch.empty() && !delta_count) return true;
    const bool appending = committed && !batch.empty() && segments < 64 &&
                           committed + delta_bytes <= shard_bytes &&
                           items.size() <= kMaxShardEntries;
    if (appending) {
      // Old payloads stay in place; only this batch's records are written.
      std::erase_if(items, [](const auto& item) { return !item.record; });
      total = delta_bytes;
    } else {
      // Leave append runway after compaction instead of immediately filling the
      // shard and forcing the next tiny update to rewrite the entire file.
      const size_t largest =
          items.empty() ? 0 : kCatalogEntryBytes + items.back().entry.packed_size;
      const size_t target =
          std::min(shard_bytes, std::max(shard_bytes * 3 / 4, kShardHeaderBytes + largest));
      while (total > target || items.size() > kMaxShardEntries) {
        total -= kCatalogEntryBytes + items.front().entry.packed_size;
        items.pop_front();
      }
    }
    Catalog entries;
    size_t offset = kShardHeaderBytes + items.size() * kCatalogEntryBytes;
    for (auto& item : items) {
      item.entry.offset = offset;
      offset += item.entry.packed_size;
      entries.push_back(item.entry);
    }
    if (!appending) unlinkat(dir, "pending", 0);
    int fd =
        appending
            ? openat(dir,
                     ShardName(shard).c_str(),
                     O_WRONLY | O_APPEND | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK)
            : openat(dir, "pending", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    ScopedFd close_new(fd);
    bool ok = fd >= 0 && SafeFile(fd);
    bool validated_append = false;
    if (appending && ok) {
      struct stat previous{}, current{};
      ok = !fstat(old_fd, &previous) && !fstat(fd, &current) && previous.st_dev == current.st_dev &&
           previous.st_ino == current.st_ino;
      validated_append = ok;
      ok = ok && !ftruncate(fd, committed);  // Recover an incomplete final segment.
    }
    ok = ok && WriteAll(fd, CatalogHeader(entries, space));
    Bytes buffer;
    // Bound scratch space independently of the shard quota. Keep small packed
    // records in one write buffer, and read adjacent old payloads as one extent.
    constexpr size_t kIoBytes = 64 * 1024;
    auto flush_buffer = [&] {
      if (ok && !buffer.empty()) ok = WriteAll(fd, buffer);
      buffer.clear();
    };
    auto append = [&](const Bytes& bytes) {
      size_t pos = 0;
      while (ok && pos < bytes.size()) {
        size_t count = std::min(kIoBytes - buffer.size(), bytes.size() - pos);
        buffer.insert(buffer.end(), bytes.begin() + pos, bytes.begin() + pos + count);
        pos += count;
        if (buffer.size() == kIoBytes) flush_buffer();
      }
    };
    for (size_t i = 0; i < items.size(); ++i) {
      const auto& item = items[i];
      if (!ok) break;
      if (!options.buffered_shard_io && item.record) {
        ok = WriteAll(fd, item.packed);
      } else if (!options.buffered_shard_io) {
        size_t copied = 0;
        while (ok && copied < item.entry.packed_size) {
          buffer.resize(std::min(size_t{64 * 1024}, item.entry.packed_size - copied));
          ok = ReadAt(old_fd, buffer.data(), buffer.size(), item.old_offset + copied) &&
               WriteAll(fd, buffer);
          copied += buffer.size();
        }
      } else if (item.record) {
        append(item.packed);
      } else {
        size_t count = item.entry.packed_size;
        while (i + 1 < items.size() && !items[i + 1].record &&
               items[i + 1].old_offset == item.old_offset + count) {
          count += items[++i].entry.packed_size;
        }
        size_t copied = 0;
        while (ok && copied < count) {
          size_t pos = buffer.size();
          size_t n = std::min(kIoBytes - pos, count - copied);
          buffer.resize(pos + n);
          ok = ReadAt(old_fd, buffer.data() + pos, n, item.old_offset + copied);
          copied += n;
          if (buffer.size() == kIoBytes) flush_buffer();
        }
      }
    }
    if (options.buffered_shard_io) flush_buffer();
    if (appending) {
      ok = ok && fdatasync(fd) == 0;
      if (!ok && validated_append) ftruncate(fd, committed);
    } else {
      ok = FinishReplacement(dir, fd, ShardName(shard), ok);
    }
    if (ok) {
      if (appending)
        ++shard_appends;
      else
        ++shard_rewrites;
      shard_write_bytes += offset;
      for (const auto& item : items) {
        if (!item.record) continue;
        Publish(item.record, 0, true, false);
        std::lock_guard guard(mutex);
        AddBloom(item.entry.key);
        // Store only receives hot-tier regions. Seed startup history even if
        // this process never needs to load its own newly compiled machine code.
        touches.Touch(item.entry.key);
        ++written;
      }
      // A growing shard resizes its filter from every key it now holds: the
      // surviving old entries (an append keeps them all) and this batch. Only
      // this worker adds keys, so they are gathered outside the lock.
      bool overloaded;
      {
        std::lock_guard guard(mutex);
        overloaded = BloomOverloaded(shard);
      }
      if (overloaded) {
        std::vector<std::string> keys;
        keys.reserve(old.size() + items.size());
        if (appending)
          for (const auto& entry : old) keys.push_back(entry.key);
        for (const auto& item : items) keys.push_back(item.entry.key);
        std::lock_guard guard(mutex);
        ResetBloom(shard, keys, keys.size());
      }
    }
    return ok;
  }
  void FlushHistory(int dir) {
    History observed;
    {
      std::lock_guard lock(mutex);
      std::swap(observed, touches);
    }
    if (observed.keys.empty()) return;
    int lock_fd = OpenLock(dir);
    ScopedFd close_lock(lock_fd);
    if (lock_fd < 0) {
      ++dropped;
      return;
    }
    History merged;
    for (const auto& key : ReadHistory(dir, space)) merged.Touch(key);
    for (const auto& key : observed.keys) merged.Touch(key);
    unlinkat(dir, "pending", 0);
    int fd = openat(dir, "pending", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    ScopedFd close_new(fd);
    if (!FinishReplacement(
            dir, fd, "v2-history.bin", fd >= 0 && WriteAll(fd, EncodeHistory(merged, space))))
      ++dropped;
  }
  void FlushStartup(int dir) {
    History observed;
    {
      std::lock_guard lock(mutex);
      std::swap(observed, startup_touches);
    }
    if (observed.keys.empty()) return;
    int lock_fd = OpenLock(dir);
    ScopedFd close_lock(lock_fd);
    if (lock_fd < 0) {
      ++dropped;
      return;
    }
    History merged;
    for (const auto& key : ReadHistory(dir, space, "v3-startup.bin")) merged.Observe(key);
    for (const auto& key : observed.keys) merged.Observe(key);
    unlinkat(dir, "pending", 0);
    int fd = openat(dir, "pending", O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    ScopedFd close_new(fd);
    if (!FinishReplacement(
            dir, fd, "v3-startup.bin", fd >= 0 && WriteAll(fd, EncodeHistory(merged, space))))
      ++dropped;
  }
  void DropReadIndex(unsigned shard) {
    auto& index = read_indexes[shard];
    read_index_bytes -= index.entries.capacity() * sizeof(RecordLocation);
    index = {};
  }
  const std::vector<RecordLocation>& ReadLocations(int fd,
                                                   unsigned shard,
                                                   std::vector<RecordLocation>& scratch) {
    auto& index = read_indexes[shard];
    struct stat before{}, after{};
    if (!SafeFile(fd) || fstat(fd, &before) || before.st_size < 0 ||
        static_cast<uint64_t>(before.st_size) > kMaxShardBytes) {
      DropReadIndex(shard);
      return scratch;
    }
    if (index.valid && SameCatalogFile(before, index.identity)) {
      index.tick = ++read_index_clock;
      ++read_catalog_reuses;
      return index.entries;
    }
    DropReadIndex(shard);
    ++read_catalog_parses;
    auto catalog = ReadCatalog(fd, shard, space);
    // Do not cache an observation that spans a concurrent writer's update.
    if (fstat(fd, &after) || !SameCatalogFile(before, after)) return scratch;
    scratch.reserve(catalog.size());
    for (const auto& entry : catalog) {
      RecordLocation location{};
      memcpy(location.key.data(), entry.key.data(), location.key.size());
      location.offset = entry.offset;
      location.packed_size = entry.packed_size;
      location.raw_size = entry.raw_size;
      location.module = ModulePrefix(entry.module);
      location.file_offset = entry.file_offset;
      scratch.push_back(location);
    }
    std::sort(
        scratch.begin(), scratch.end(), [](const auto& a, const auto& b) { return a.key < b.key; });
    size_t charge = scratch.capacity() * sizeof(RecordLocation);
    const size_t limit = std::max(options.read_index_bytes, read_index_limit);
    if (!options.read_index_bytes || charge > limit) return scratch;
    while (read_index_bytes + charge > limit) {
      unsigned oldest = kShardCount;
      for (unsigned i = 0; i < kShardCount; ++i)
        if (!read_indexes[i].entries.empty() &&
            (oldest == kShardCount || read_indexes[i].tick < read_indexes[oldest].tick))
          oldest = i;
      CHECK_LT(oldest, kShardCount);
      DropReadIndex(oldest);
    }
    index.identity = after;
    index.entries = std::move(scratch);
    index.tick = ++read_index_clock;
    index.valid = true;
    read_index_bytes += charge;
    return index.entries;
  }
  void ReadBatch(const std::deque<std::string>& requested,
                 bool warming = false,
                 const std::unordered_map<std::string, uint64_t>* ranks = nullptr) {
    std::array<std::vector<std::string>, kShardCount> groups;
    for (const auto& key : requested) groups[ShardFor(key)].push_back(key);
    for (unsigned shard = 0; shard < kShardCount; ++shard) {
      if (groups[shard].empty()) continue;
      std::lock_guard io(g_cache_io_mutex);
      int dir = OpenDirectory();
      ScopedFd close_dir(dir);
      if (dir < 0) continue;
      int fd =
          openat(dir, ShardName(shard).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
      ScopedFd close_file(fd);
      std::vector<RecordLocation> scratch;
      const auto& entries = ReadLocations(fd, shard, scratch);
      for (const auto& key : groups[shard]) {
        const auto* found = FindLocation(entries, key);
        if (!found) continue;
        auto record = ReadRecord(fd, {key, found->offset, found->packed_size, found->raw_size});
        if (!record) {
          ++rejected;
          if (unreadable.size() < 4096) unreadable.insert(key);
          continue;
        }
        if (Publish(std::move(record), ranks ? ranks->at(key) : 0)) {
          ++disk_hits;
          if (warming) ++prewarmed;
        }
      }
    }
    if (!warming) {
      std::lock_guard lock(mutex);
      for (const auto& key : requested) pending_reads.erase(key);
    }
    wake.notify_all();
  }
  // No record of another runtime build is ever read: every shard and history
  // header names the build ID it was written for (`space`). Remove such files
  // at startup instead of keeping them until this build writes a record into
  // each shard, so a deploy frees the old cache of every app that starts.
  // Called with the directory lock held, which every writer takes; a file of
  // unknown format is left to the rewrite that replaces it.
  void RemoveForeignFiles(int dir) {
    size_t removed = 0, bytes = 0;
    auto remove_foreign = [&](const std::string& name, uint64_t format, size_t space_offset) {
      int fd = openat(dir, name.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
      ScopedFd close_file(fd);
      struct stat st{};
      uint8_t header[24 + SHA256_DIGEST_LENGTH];
      const size_t length = space_offset + SHA256_DIGEST_LENGTH;
      if (!SafeFile(fd) || fstat(fd, &st) || st.st_size < static_cast<off_t>(length) ||
          !ReadAt(fd, header, length, 0))
        return;
      uint64_t found;
      memcpy(&found, header, sizeof(found));
      if (found != format || !memcmp(header + space_offset, space.data(), SHA256_DIGEST_LENGTH))
        return;
      if (!unlinkat(dir, name.c_str(), 0)) {
        ++removed;
        bytes += st.st_size;
      }
    };
    for (unsigned shard = 0; shard < kShardCount; ++shard)
      remove_foreign(ShardName(shard), kShardFormat, 24);
    remove_foreign("v2-history.bin", kHistoryFormat, 16);
    remove_foreign("v3-startup.bin", kHistoryFormat, 16);
    if (removed)
      TRACE_AND_ALOGD(
          "berberis-la64: persistent-cache removed %zu files of another runtime build "
          "(%zu bytes)",
          removed,
          bytes);
  }
  void ScanAndWarm() {
    for (unsigned shard = 0; shard < kShardCount; ++shard) DropReadIndex(shard);
    auto next_catalog = std::make_shared<ModuleCatalog>();
    std::shared_ptr<const ModuleCatalog> retired;
    {
      std::lock_guard lock(mutex);
      retired = std::move(catalog);
      index_records = 0;

      modules.clear();
      observed_modules.clear();
    }
    retired.reset();  // Potentially large destruction stays outside the foreground lock.
    uint64_t warm_base;
    {
      std::lock_guard lock(mutex);
      warm_base = clock;
      clock += kMaxHistory + 1024;
    }
    std::unordered_map<std::string, uint64_t> ranks;
    {
      std::lock_guard io(g_cache_io_mutex);
      int dir = OpenDirectory();
      ScopedFd close_dir(dir);
      if (dir >= 0) {
        auto startup = ReadHistory(dir, space, "v3-startup.bin");
        for (size_t i = 0; i < startup.size(); ++i) next_catalog->startup_rank[startup[i]] = i;
        auto history = ReadHistory(dir, space);
        for (size_t i = 0; i < history.size(); ++i) ranks[history[i]] = i + 1;
        // The changed translator identity cannot reuse v1 records. Remove only
        // this cache's private, regular legacy shard files, never app data.
        int lock_fd = OpenLock(dir);
        ScopedFd close_lock(lock_fd);
        if (lock_fd >= 0) {
          for (unsigned shard = 0; shard < kShardCount; ++shard) {
            char name[32];
            snprintf(name, sizeof(name), "v1-%02x.bin", shard);
            int fd = openat(dir, name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
            ScopedFd close_file(fd);
            if (SafeFile(fd)) unlinkat(dir, name, 0);
          }
          RemoveForeignFiles(dir);
        }
      }
    }
    std::vector<WarmEntry> candidates;
    size_t disk_records = 0;
    for (unsigned shard = 0; shard < kShardCount; ++shard) {
      std::lock_guard io(g_cache_io_mutex);
      int dir = OpenDirectory();
      ScopedFd close_dir(dir);
      if (dir < 0) continue;
      struct stat st{};
      if (!fstatat(dir, ShardName(shard).c_str(), &st, AT_SYMLINK_NOFOLLOW) &&
          S_ISREG(st.st_mode) && st.st_size > static_cast<off_t>(shard_bytes))
        Persist(dir, shard, {});  // Apply a reduced quota at next process start.
      int fd =
          openat(dir, ShardName(shard).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
      ScopedFd close_file(fd);
      auto entries = ReadCatalog(fd, shard, space);
      {
        std::vector<std::string> keys;
        keys.reserve(entries.size());
        for (const auto& entry : entries) keys.push_back(entry.key);
        disk_records += entries.size();
        std::lock_guard lock(mutex);
        ResetBloom(shard, keys, keys.size());
      }
      {
        for (const auto& entry : entries) {
          if (!entry.entry_count || next_catalog->record_count >= kMaxIndexRecords) continue;
          IndexEntry indexed{entry.key,
                             entry.file_offset,
                             static_cast<uint16_t>(entry.source_size),
                             static_cast<uint8_t>(entry.entry_count)};
          for (size_t j = 0; j < entry.entry_count; ++j) indexed.entries[j] = entry.entries[j];
          next_catalog->entry_index[entry.module + entry.configuration].push_back(
              std::move(indexed));
          ++next_catalog->record_count;
        }
      }
      if (!options.prewarm || !options.memory_bytes) continue;
      for (size_t i = 0; i < entries.size(); ++i) {
        const auto& entry = entries[i];
        auto rank = ranks.find(entry.key);
        if (rank != ranks.end())
          candidates.push_back({entry.key, entry.raw_size, rank->second});
        else if (ranks.empty() && i + 4 >= entries.size())
          candidates.push_back({entry.key, entry.raw_size, shard * 4 + i + 4 - entries.size() + 1});
      }
    }
    {
      for (auto& [group, entries] : next_catalog->entry_index) {
        std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
          return a.file_offset < b.file_offset;
        });
      }
    }
    std::sort(candidates.begin(), candidates.end(), [](const WarmEntry& a, const WarmEntry& b) {
      return a.rank > b.rank;
    });
    std::deque<std::string> selected;
    std::unordered_map<std::string, uint64_t> selected_ranks;
    size_t budget = options.memory_bytes;
    for (const auto& entry : candidates) {
      // Source metadata can expand into vector capacity and index nodes.
      size_t estimate = entry.raw_size + sizeof(Record) + 384;
      if (estimate > budget) continue;
      budget -= estimate;
      selected.push_back(entry.key);
      selected_ranks.emplace(entry.key, warm_base + entry.rank);
    }
    if (options.scale_read_index) {
      std::lock_guard io(g_cache_io_mutex);
      read_index_limit =
          std::min(kMaxReadIndexBytes, disk_records * sizeof(RecordLocation) * 5 / 4);
    }
    ReadBatch(selected, true, &selected_ranks);
    {
      std::lock_guard lock(mutex);
      index_records = next_catalog->record_count;
      catalog = std::move(next_catalog);  // Immutable for all readers from here onward.
    }
  }
  void PersistJobs(std::deque<Job>& batch) {
    if (batch.empty()) return;
    std::map<unsigned, std::vector<Record>> by_shard;
    {
      // No descriptor may survive a concurrent fork. This bounded batch uses
      // fresh mapping observations; no VMA/path/permission hint outlives it.
      std::lock_guard io(g_cache_io_mutex);
      if (options.batch_mapping_validation) {
        std::vector<HotProfileCapture> before, after;
        before.reserve(batch.size());
        for (const auto& job : batch) before.push_back({job.pc, job.record.source.size(), {}});
        after = before;
        ++mapping_scans;
        CaptureHotProfileRecords(before);
        std::vector<bool> valid(batch.size());
        for (size_t i = 0; i < batch.size(); ++i) {
          auto& job = batch[i];
          valid[i] = FileIdentity(
              job.pc, job.record.source, job.record.identity, nullptr, &before[i].record);
        }
        // Recheck permissions, identity of the mapping and source bytes after
        // file I/O, so batching cannot turn a stale VMA into authority to persist.
        ++mapping_scans;
        CaptureHotProfileRecords(after);
        for (size_t i = 0; i < batch.size(); ++i) {
          const auto& a = before[i].record;
          const auto& b = after[i].record;
          if (valid[i] && !b.path.empty() && a.path == b.path && a.file_offset == b.file_offset &&
              a.mapping_start == b.mapping_start && a.mapping_end == b.mapping_end &&
              a.mapping_device == b.mapping_device && a.mapping_inode == b.mapping_inode &&
              a.bytes == b.bytes) {
            auto& record = batch[i].record;
            by_shard[ShardFor(record.key)].push_back(std::move(record));
          } else {
            ++rejected;
          }
        }
      } else {
        for (auto& job : batch) {
          ++mapping_scans;
          if (FileIdentity(job.pc, job.record.source, job.record.identity))
            by_shard[ShardFor(job.record.key)].push_back(std::move(job.record));
          else
            ++rejected;
        }
      }
    }
    for (auto& [shard, records] : by_shard) {
      if (options.write_delay_ms) {
        // A coalesced batch can span many shards. Do not make a demand miss
        // wait for all their durable replacements before reaching ReadBatch.
        std::deque<std::string> requested;
        {
          std::lock_guard lock(mutex);
          requested.swap(reads);
        }
        ReadBatch(requested);
      }
      std::lock_guard io(g_cache_io_mutex);
      int dir = OpenDirectory();
      ScopedFd close_dir(dir);
      if (dir >= 0 && options.skip_unchanged) DropUnchanged(dir, shard, records);
      if (records.empty()) continue;
      if (dir < 0 || !Persist(dir, shard, records)) dropped += records.size();
    }
  }
  // A demand miss does not wait for a disk read with install_ahead, so a warm
  // start compiles again much code whose record is still being read. The key
  // covers the source and every codegen input, and module digest plus file
  // offset cover the mapping identity: a shard entry with all three already
  // loads like the new record. Writing it would append a segment, change the
  // shard file and make every process sharing the cache reparse that shard's
  // catalog for its next read (bilibili: 2,416 such records and 5,282 catalog
  // parses in one warm start). Such records stay resident and in the history,
  // like written ones. g_cache_io_mutex held.
  void DropUnchanged(int dir, unsigned shard, std::vector<Record>& records) {
    int fd =
        openat(dir, ShardName(shard).c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    ScopedFd close_file(fd);
    if (fd < 0) return;
    std::vector<RecordLocation> scratch;
    const auto& entries = ReadLocations(fd, shard, scratch);
    std::erase_if(records, [&](Record& record) {
      if (record.identity.size() < 8 || unreadable.contains(record.key)) return false;
      const auto* found = FindLocation(entries, record.key);
      if (!found) return false;
      Reader identity{record.identity, record.identity.size() - 8};
      if (found->file_offset != identity.Number()) return false;
      Bytes prefix(record.identity.begin(), record.identity.end() - 8);
      if (found->module != ModulePrefix(Digest(prefix))) return false;
      auto kept = std::make_shared<const Record>(std::move(record));
      Publish(kept, 0, true, false);
      std::lock_guard guard(mutex);
      touches.Touch(kept->key);
      ++unchanged_records;
      return true;
    });
  }
  void Run() {
    pthread_setname_np(pthread_self(), "berberis-cache");
    setpriority(PRIO_PROCESS, 0, 10);
    ScanAndWarm();
    {
      std::lock_guard lock(mutex);
      ready = true;
    }
    wake.notify_all();
    auto flush_at = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (true) {
      std::deque<Job> batch;
      std::deque<std::string> requested;
      bool flush;
      {
        std::unique_lock lock(mutex);
        auto pressure = [&] { return jobs.size() >= 96 || queue_bytes >= kMaxQueueBytes * 3 / 4; };
        while (!stop && !flush_requested && reads.empty() && modules.empty() &&
               mapping_requests.empty() && !pressure() &&
               std::chrono::steady_clock::now() < std::min(flush_at, write_deadline)) {
          // Recompute the deadline when a producer queues the first job. A
          // predicate wait on the old deadline would postpone that write.
          wake.wait_until(lock, std::min(flush_at, write_deadline));
        }
        if (!options.write_delay_ms && !stop && !flush_requested && reads.empty() &&
            !jobs.empty()) {
          wake.wait_for(lock, std::chrono::milliseconds(20), [&] {
            return stop || flush_requested || !reads.empty() || jobs.size() >= 32;
          });
        }
        flush = stop || flush_requested || std::chrono::steady_clock::now() >= flush_at;
        if (flush || pressure() || std::chrono::steady_clock::now() >= write_deadline) {
          batch.swap(jobs);
          queue_bytes = 0;
          write_deadline = std::chrono::steady_clock::time_point::max();
        }
        requested.swap(reads);
        busy = true;
      }
      // Demand reads take precedence over compression and disk writes.
      ReadBatch(requested);
      ObserveMappedModules();
      InstallModuleSlice();
      PersistJobs(batch);
      if (flush) {
        std::lock_guard io(g_cache_io_mutex);
        int dir = OpenDirectory();
        ScopedFd close_dir(dir);
        FlushHistory(dir);
        FlushStartup(dir);
        flush_at = std::chrono::steady_clock::now() + std::chrono::seconds(30);
      }
      bool done;
      {
        std::lock_guard lock(mutex);
        busy = false;
        if (flush) flush_requested = !touches.keys.empty() || !startup_touches.keys.empty();
        done = stop && jobs.empty() && reads.empty() && touches.keys.empty() &&
               startup_touches.keys.empty();
        if (done) exited = true;
      }
      wake.notify_all();
      if (done) break;
    }
  }
  void Resume() {
    std::unique_lock lifecycle(lifecycle_mutex, std::try_to_lock);
    if (!lifecycle.owns_lock()) return;
    std::unique_lock lock(mutex, std::try_to_lock);
    if (!lock.owns_lock() || !stop || !exited || !started) return;
    if (!joined) pthread_join(worker, nullptr);
    joined = false;
    stop = false;
    ready = false;
    exited = false;
    started = StartWorker();
  }
};

PersistentCodeCache::PersistentCodeCache(std::string directory, PersistentCodeCacheOptions options)
    : impl_(std::make_unique<Impl>(this, std::move(directory), options)) {}
PersistentCodeCache::~PersistentCodeCache() {
  // A copied C++ mutex/thread object must never be destroyed in a fork child.
  if (impl_->pid != GetpidSyscall()) (void)impl_.release();
}

PersistentCodeTicket PersistentCodeCache::Prepare(GuestAddr pc, const LiteTranslateParams& params) {
  ScopedErrno preserve_errno;
  PersistentCodeTicket ticket;
  if (!impl_->started || impl_->pid != GetpidSyscall() || pc % 4 || params.end_pc <= pc ||
      params.end_pc - pc > kMaxSource || (params.end_pc - pc) % 4)
    return ticket;
  impl_->Resume();
  ticket.pc = pc;
  ticket.epoch = Epoch();
  ticket.source.resize(params.end_pc - pc);
  if (!ReadGuest(pc, ticket.source)) return {};
  // The current integer IR never folds ADR/ADRP: those remain Lite barriers.
  // Their addresses (and BL/BLR return PCs) use explicit LiGuest relocations.
  // Regression tests enforce the barrier/provenance contract before extending
  // IR.
  Bytes key = impl_->host.build_id;
  U64(key, kFormat);
  U64(key, getauxval(AT_HWCAP));
  U64(key, getauxval(AT_HWCAP2));
  U64(key, getpagesize());
  U64(key, config::kGuestPageSize);
  U64(key, sizeof(ThreadState));
  for (auto option : kLiteCodegenOptions) key.push_back(params.*option);
  for (auto option : kLiteCodegenOptions2) key.push_back(params.*option);
  U64(key, params.counter_threshold);
  if (params.enable_self_profiling) {
    auto callback = reinterpret_cast<uintptr_t>(params.counter_threshold_callback);
    if (!impl_->host.Contains(callback)) return {};
    U64(key, callback - impl_->host.anchor);
  }
  ticket.configuration = Digest(key);
  U64(key, pc & 4095);
  Blob(key, ticket.source.data(), ticket.source.size());
  ticket.key = Digest(key);
  if (Epoch() != ticket.epoch) return {};
  return ticket;
}

bool PersistentCodeCache::Load(const PersistentCodeTicket& ticket,
                               const LiteTranslateParams& params,
                               MachineCode* code,
                               size_t* guest_size) {
  return LoadWithStatus(ticket, params, code, guest_size) == PersistentCodeLoadResult::kHit;
}

PersistentCodeLoadResult PersistentCodeCache::LoadWithStatus(const PersistentCodeTicket& ticket,
                                                             const LiteTranslateParams& params,
                                                             MachineCode* code,
                                                             size_t* guest_size,
                                                             uint32_t wait_ms) {
  ScopedErrno preserve_errno;
  if (!ticket || impl_->pid != GetpidSyscall() || code->install_size() || ticket.epoch != Epoch())
    return PersistentCodeLoadResult::kInvalid;
  std::shared_ptr<const Record> record;
  {
    std::unique_lock lock(impl_->mutex, std::try_to_lock);
    if (!lock.owns_lock()) {
      ++impl_->contended;
      ++impl_->misses;
      return PersistentCodeLoadResult::kContended;
    }
    auto find = [&] {
      auto it = impl_->resident.find(ticket.key);
      if (it != impl_->resident.end()) record = it->second.record;
      return bool(record);
    };
    if (!find()) {
      impl_->QueueRead(ticket.key);
      if (wait_ms && (impl_->pending_reads.contains(ticket.key) || !impl_->ready)) {
        ++impl_->pending_waits;
        impl_->wake.wait_for(lock, std::chrono::milliseconds(std::min(wait_ms, 50u)), [&] {
          return find() || impl_->stop ||
                 (impl_->ready && !impl_->pending_reads.contains(ticket.key));
        });
      }
      if (!find()) {
        ++impl_->misses;
        if (impl_->pending_reads.contains(ticket.key) || !impl_->ready) {
          if (wait_ms) ++impl_->wait_timeouts;
          return PersistentCodeLoadResult::kPending;
        }
        ++impl_->absent;
        return PersistentCodeLoadResult::kMissing;
      }
    }
  }
  if (record->source != ticket.source) {
    ++impl_->rejected;
    return PersistentCodeLoadResult::kInvalid;
  }
  Bytes identity;
  {
    std::unique_lock lock(impl_->mutex, std::try_to_lock);
    if (lock.owns_lock()) {
      auto it = impl_->mappings.upper_bound(ticket.pc);
      if (it != impl_->mappings.begin()) {
        const auto& proof = (--it)->second;
        if (proof.epoch == ticket.epoch && ticket.pc < proof.end &&
            ticket.source.size() <= proof.end - ticket.pc) {
          identity = proof.identity_prefix;
          U64(identity, proof.file_offset + ticket.pc - proof.begin);
        }
      }
    }
  }
  // Mapping identity is shared across regions in the same immutable mapping.
  // Every lookup still copies and compares all analyzed instructions. mmap,
  // mprotect, munmap and guest I-cache invalidation expire these proofs.
  if (identity.empty() || identity != record->identity) {
    MappingProof proof;
    identity.clear();
    // This foreground descriptor is read-only and owns no flock. It must not
    // compete with the worker's potentially slow shard write/fsync lock.
    if (!FileIdentity(ticket.pc, ticket.source, identity, &proof)) {
      ++impl_->rejected;
      return PersistentCodeLoadResult::kInvalid;
    }
    proof.epoch = ticket.epoch;
    std::unique_lock lock(impl_->mutex, std::try_to_lock);
    if (lock.owns_lock() && ticket.epoch == Epoch()) {
      if (impl_->mappings.size() >= 256) impl_->mappings.clear();
      impl_->mappings[proof.begin] = std::move(proof);
    }
  }
  if (identity != record->identity || ticket.epoch != Epoch()) {
    ++impl_->rejected;
    return PersistentCodeLoadResult::kInvalid;
  }
  Bytes rebound = record->code;
  for (auto ref : record->refs) {
    uint64_t address;
    switch (ref.kind) {
      case CodeReferenceKind::kGuestPc:
        address = ticket.pc + ref.value;
        break;
      case CodeReferenceKind::kHostAddress:
        address = impl_->host.anchor + ref.value;
        if (!impl_->host.Contains(address)) {
          ++impl_->rejected;
          return PersistentCodeLoadResult::kInvalid;
        }
        break;
      case CodeReferenceKind::kSharedFpHelper:
        address = ResolveSharedFpHelper(ref.value);
        if (!address) return PersistentCodeLoadResult::kInvalid;
        break;
      case CodeReferenceKind::kDispatchSlot:
        address = reinterpret_cast<uintptr_t>(
            TranslationCache::GetInstance()->GetHostCodePtr(ticket.pc + ref.value));
        break;
      case CodeReferenceKind::kDispatchTable:
        address = reinterpret_cast<uintptr_t>(TranslationCache::GetInstance()->main_table_ptr());
        break;
      case CodeReferenceKind::kCounter:
        if (!params.enable_self_profiling || !params.counter_location)
          return PersistentCodeLoadResult::kInvalid;
        address = reinterpret_cast<uintptr_t>(params.counter_location);
        break;
      default:
        return PersistentCodeLoadResult::kInvalid;
    }
    if (!PatchLi(rebound, ref.offset, address)) {
      ++impl_->rejected;
      return PersistentCodeLoadResult::kInvalid;
    }
    // Every recorded slot reference is a direct exit; installation checks the
    // words before it shortens one (berberis.short_dispatch).
    if (ref.kind == CodeReferenceKind::kDispatchSlot)
      code->AddDispatchSlotLoad(ref.offset, address);
  }
  if (ticket.epoch != Epoch()) return PersistentCodeLoadResult::kInvalid;
  if (params.enable_self_profiling) {
    if (!params.counter_location) return PersistentCodeLoadResult::kInvalid;
    *params.counter_location = 0;
  }
  code->AddSequence(rebound.data(), rebound.size());
  for (auto [pc, target] : record->recovery) {
    if (target & 1) EnableDataRecovery();
    code->AddRelocation(0, RelocationType::RelocRecoveryPoint, pc, target);
  }
  for (const auto& entry : record->entries) code->AddEntryPoint(entry);
  *guest_size = record->guest_size;
  {
    std::unique_lock lock(impl_->mutex, std::try_to_lock);
    if (lock.owns_lock()) impl_->Touch(ticket.key);
  }
  ++impl_->hits;
  return PersistentCodeLoadResult::kHit;
}

PersistentCodeLoadResult PersistentCodeCache::LoadForExecution(GuestAddr pc,
                                                               const LiteTranslateParams& params,
                                                               MachineCode* code,
                                                               size_t* guest_size,
                                                               PersistentCodeTicket* root) {
  *root = Prepare(pc, params);
  if (!*root) return PersistentCodeLoadResult::kInvalid;
  std::shared_ptr<const Impl::ModuleCatalog> snapshot;
  // Speculative work must not turn a demand miss into a wait behind the sorter.
  // Already resident, validated entries remain usable; other misses go to JIT.
  const auto demand_wait_ms = impl_->options.install_ahead ? 0 : impl_->options.demand_wait_ms;
  {
    const auto wait_start = impl_->SchedulingClock();
    std::unique_lock lock(impl_->mutex);
    if (impl_->options.measure_scheduling)
      impl_->foreground_lock_wait_ns += impl_->SchedulingClock() - wait_start;
    if (!impl_->ready && demand_wait_ms) {
      impl_->wake.wait_for(lock, std::chrono::milliseconds(demand_wait_ms), [&] {
        return impl_->ready || impl_->stop;
      });
    }
    if (impl_->ready) snapshot = impl_->catalog;
  }
  MappingProof mapping;
  if (snapshot && snapshot->record_count && impl_->ResolveMapping(*root, mapping)) {
    std::string group = Digest(mapping.identity_prefix) + root->configuration;
    uint64_t offset = mapping.file_offset + pc - mapping.begin;
    std::vector<IndexEntry> candidates;
    auto found = snapshot->entry_index.find(group);
    if (found != snapshot->entry_index.end()) {
      const auto& entries = found->second;
      auto it = std::lower_bound(entries.begin(),
                                 entries.end(),
                                 offset > kMaxSource ? offset - kMaxSource : 0,
                                 [](const auto& e, uint64_t n) { return e.file_offset < n; });
      for (; it != entries.end() && it->file_offset <= offset; ++it) {
        for (size_t j = 0; j < it->entry_count; ++j) {
          if (offset - it->file_offset == it->entries[j]) {
            candidates.push_back(*it);
            break;
          }
        }
      }
    }
    {
      const auto wait_start = impl_->SchedulingClock();
      std::lock_guard lock(impl_->mutex);
      const auto hold_start = impl_->SchedulingClock();
      if (impl_->options.measure_scheduling)
        impl_->foreground_lock_wait_ns += hold_start - wait_start;
      impl_->QueueModule(mapping, params, group, snapshot);
      if (impl_->options.measure_scheduling)
        impl_->foreground_lock_hold_ns += impl_->SchedulingClock() - hold_start;
    }
    // Prefer an exact root, otherwise the nearest owning region. Validate the
    // *whole* original window and recompute its key before trusting the index.
    for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) {
      if (it->file_offset < mapping.file_offset) continue;
      GuestAddr origin = mapping.begin + it->file_offset - mapping.file_offset;
      if (origin >= mapping.end || it->source_size > mapping.end - origin) continue;
      if (!GuestMapShadow::GetInstance()->IsExecutable(origin, it->source_size)) continue;
      auto rooted_params = params;
      rooted_params.end_pc = origin + it->source_size;
      auto ticket = Prepare(origin, rooted_params);
      if (ticket && ticket.epoch == mapping.epoch && ticket.key == it->key) {
        *root = std::move(ticket);
        break;
      }
    }
  }
  {
    std::lock_guard lock(impl_->mutex);
    if (!impl_->stop && impl_->startup_seen.size() < kMaxHistory &&
        impl_->startup_seen.insert(root->key).second)
      impl_->startup_touches.Observe(root->key);
  }
  auto result = LoadWithStatus(*root, params, code, guest_size, demand_wait_ms);
  if (result == PersistentCodeLoadResult::kHit && root->pc != pc) {
    bool found = false;
    for (const auto& entry : code->entry_points()) found |= root->pc + entry.guest_offset == pc;
    // Catalog metadata is a hint, not authority to create an arbitrary entry.
    if (!found) return PersistentCodeLoadResult::kInvalid;
    ++impl_->alias_hits;
  }
  return result;
}

void PersistentCodeCache::ConfigureRuntime(const LiteTranslateParams& params,
                                           size_t source_window) {
  if (impl_->pid != GetpidSyscall() || params.enable_self_profiling) return;
  std::lock_guard lock(impl_->mutex);
  impl_->runtime_params = params;
  impl_->runtime_params.metrics = nullptr;
  impl_->runtime_params.counter_location = nullptr;
  impl_->runtime_window = std::min(source_window, kMaxSource) & ~size_t{3};
}

void PersistentCodeCache::ObserveExecutableMapping(GuestAddr start, size_t size) {
  ScopedErrno preserve_errno;
  if (impl_->pid != GetpidSyscall() || start % 4 || size < 4 || start > UINT64_MAX - size) return;
  std::unique_lock lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock() || !impl_->runtime_window || impl_->stop || !impl_->options.prewarm ||
      !impl_->options.install_ahead || impl_->mapping_requests.size() >= 64)
    return;
  impl_->mapping_requests.emplace_back(start, std::min(size, impl_->runtime_window) & ~size_t{3});
  impl_->wake.notify_one();
}

void NotifyPersistentExecutableMapping(GuestAddr start, size_t size) {
  // Do not initialize a disabled/zygote cache before NativeBridge supplies the
  // app directory. PID checks also exclude CLONE_VM process children.
  if (auto* cache = g_runtime_cache.load(std::memory_order_acquire))
    cache->ObserveExecutableMapping(start, size);
}

void PersistentCodeCache::Store(const PersistentCodeTicket& ticket,
                                const MachineCode& code,
                                size_t guest_size) {
  ScopedErrno preserve_errno;
  if (!ticket || !impl_->started || impl_->pid != GetpidSyscall() || ticket.epoch != Epoch() ||
      !code.recording_code_references() || !guest_size || guest_size > ticket.source.size() ||
      guest_size % 4 || !code.install_size() || code.install_size() > kMaxCode)
    return;
  Bytes current(ticket.source.size());
  if (!ReadGuest(ticket.pc, current) || current != ticket.source || ticket.epoch != Epoch()) return;
  Record record;
  record.key = ticket.key;
  record.configuration = ticket.configuration;
  record.source = ticket.source;
  record.guest_size = guest_size;
  record.code.assign(code.AddrAs<uint8_t>(0), code.AddrAs<uint8_t>(0) + code.install_size());
  record.entries = code.entry_points();
  if (!ValidEntries(record)) {
    ++impl_->rejected;
    return;
  }
  record.refs = code.code_references();
  for (auto& ref : record.refs) {
    if (ref.kind == CodeReferenceKind::kHostAddress) {
      if (!impl_->host.Contains(ref.value)) {
        ++impl_->rejected;
        return;
      }
      ref.value -= impl_->host.anchor;
    }
    if (ref.kind == CodeReferenceKind::kSharedFpHelper && !IsValidSharedFpHelperKey(ref.value)) {
      ++impl_->rejected;
      return;
    }
    // No process addresses reach disk, even as unused immediate bits.
    if (!PatchLi(record.code, ref.offset, 0)) {
      ++impl_->rejected;
      return;
    }
  }
  for (const auto& rel : code.relocations()) {
    if (rel.type != RelocationType::RelocRecoveryPoint || rel.pc >= code.install_size() ||
        rel.data < 0 || static_cast<uintptr_t>(rel.data) >= code.install_size()) {
      ++impl_->rejected;
      return;
    }
    record.recovery.emplace_back(rel.pc, rel.data);
  }
  size_t bytes = record.source.size() + record.code.size() + record.refs.size() * 24 +
                 record.recovery.size() * 16 + record.entries.size() * 32 + 8192;
  std::unique_lock lock(impl_->mutex, std::try_to_lock);
  if (!lock.owns_lock() || impl_->stop || impl_->queue_bytes + bytes > kMaxQueueBytes ||
      impl_->jobs.size() >= 128) {
    ++impl_->dropped;
    return;
  }
  if (impl_->jobs.empty())
    impl_->write_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(impl_->options.write_delay_ms);
  impl_->jobs.push_back({ticket.pc, std::move(record), bytes});
  impl_->queue_bytes += bytes;
  ++impl_->queued;
  impl_->wake.notify_one();
}
PersistentCodeStats PersistentCodeCache::stats() const {
  if (impl_->pid != GetpidSyscall()) return {};
  std::lock_guard lock(impl_->mutex);
  return {impl_->hits.load(),
          impl_->misses.load(),
          impl_->queued.load(),
          impl_->written.load(),
          impl_->rejected.load(),
          impl_->dropped.load(),
          impl_->read_requests.load(),
          impl_->disk_hits.load(),
          impl_->prewarmed.load(),
          impl_->evicted.load(),
          impl_->resident_bytes,
          impl_->resident.size(),
          impl_->raw_bytes.load(),
          impl_->packed_bytes.load(),
          impl_->alias_hits.load(),
          impl_->pending_waits.load(),
          impl_->wait_timeouts.load(),
          impl_->absent.load(),
          impl_->contended.load(),
          impl_->preinstalled_records.load(),
          impl_->preinstalled_entries.load(),
          impl_->preinstalled_bytes.load(),
          impl_->index_records,
          impl_->mapping_scans.load(),
          impl_->shard_rewrites.load(),
          impl_->shard_write_bytes.load(),
          impl_->shard_appends.load(),
          impl_->foreground_lock_wait_ns,
          impl_->foreground_lock_hold_ns,
          impl_->foreground_order_ns,
          impl_->background_order_ns,
          impl_->foreground_order_count,
          impl_->preinstall_requests,
          impl_->background_order_count,
          impl_->stale_preinstall_requests,
          impl_->read_catalog_parses.load(),
          impl_->read_catalog_reuses.load(),
          impl_->read_index_bytes.load(),
          impl_->unchanged_records.load()};
}
void PersistentCodeCache::WaitForIdle() {
  if (!impl_->started || impl_->pid != GetpidSyscall()) return;
  std::unique_lock lock(impl_->mutex);
  if (impl_->stop && impl_->exited) return;
  impl_->flush_requested = true;
  impl_->wake.notify_one();
  impl_->wake.wait(lock, [&] {
    return impl_->ready && impl_->jobs.empty() && impl_->reads.empty() && !impl_->busy &&
           !impl_->flush_requested && impl_->touches.keys.empty() &&
           impl_->startup_touches.keys.empty() &&
           (impl_->stop || (impl_->modules.empty() && impl_->mapping_requests.empty())) &&
           (!impl_->stop || impl_->exited);
  });
}

void PersistentCodeCache::RequestStop() {
  if (impl_->pid != GetpidSyscall() || !impl_->started) return;
  {
    std::lock_guard lock(impl_->mutex);
    impl_->stop = true;
  }
  impl_->wake.notify_all();
}
void PersistentCodeCache::StopAndJoin() {
  if (impl_->pid != GetpidSyscall() || !impl_->started) return;
  std::lock_guard lifecycle(impl_->lifecycle_mutex);
  RequestStop();
  if (!impl_->joined) {
    pthread_join(impl_->worker, nullptr);
    impl_->joined = true;
  }
}
void PreparePersistentCodeCacheForFork() {
  // First: a compiling gear-up worker may still need the locks taken below.
  PrepareBackgroundGearUpForFork();
  g_cache_io_mutex.lock();
  PrepareMappedAotForFork();
  PrepareCodeSourcesForFork();
}
void FinishPersistentCodeCacheFork(bool child) {
  FinishCodeSourcesFork(child);
  FinishMappedAotFork(child);
  if (child) {
    // Only a real address-space copy loses its workers. A CLONE_VM child must
    // never reset these shared globals or change the parent's cache ownership.
    // Inherited locks/thread objects are abandoned without destructing them.
    g_runtime_state.store(nullptr, std::memory_order_release);
    g_runtime_cache.store(nullptr, std::memory_order_release);
  }
  g_cache_io_mutex.unlock();
  FinishBackgroundGearUpFork(child);
}
void StopPersistentCodeCacheForGuestExit() {
  // A worker exiting after the final guest thread would both keep the process
  // alive and replace its SYS_exit status with pthread's zero exit status.
  StopBackgroundGearUpForGuestExit();
  if (auto* cache = g_runtime_cache.load(std::memory_order_acquire)) cache->StopAndJoin();
}

PersistentCodeCache* GetPersistentCodeCache() {
  const pid_t pid = GetpidSyscall();
  RuntimeCacheState* old = g_runtime_state.load(std::memory_order_acquire);
  if (old) {
    // One owner per address space. Process children sharing the VM bypass this
    // optional cache; replacing the slot would strand a live parent worker.
    return old->pid == pid ? old->cache.load(std::memory_order_acquire) : nullptr;
  }
  // No worker thread or open shards in a zygote. Nothing is published, so each
  // fork child chooses its own cache.
  if (InZygoteProcess()) return nullptr;
  // Register even for a disabled cache, before publishing state. A later real
  // fork must be able to choose its own configuration and start a fresh worker.
  RegisterForkHandlers();
  if (!g_cache_fork_handlers_registered) return nullptr;
  auto* fresh = new RuntimeCacheState{pid};
  if (!g_runtime_state.compare_exchange_strong(old, fresh, std::memory_order_acq_rel)) {
    delete fresh;
    return GetPersistentCodeCache();
  }
  ConfigStr enabled("BERBERIS_CODE_CACHE", "berberis.code_cache");
  ConfigStr override_dir("BERBERIS_CODE_CACHE_DIR", "berberis.code_cache_dir");
  std::string directory;
  if (enabled.get() && !strcmp(enabled.get(), "1")) {
    if (override_dir.get() && override_dir.get()[0] == '/')
      directory = override_dir.get();
    else if (const char* app = GetAppPrivateDir())
      directory = std::string(app) + "/code_cache/berberis-la64";
  }
  PersistentCodeCacheOptions options;
  const char* profiling = GetProfilingConfig();
  const char* package = GetAppPackageName();
  options.diagnostics =
      profiling && (!strcmp(profiling, "1") || ProfilingConfigSelects(profiling, package));
  // No disk quota unless berberis.code_cache_disk_mb sets one; 0 also means
  // none. Users clear caches through berberis_aot ctl or waydroid-desktop.
  options.disk_bytes =
      ConfigMiB("BERBERIS_CODE_CACHE_DISK_MB", "berberis.code_cache_disk_mb", 0, 16384, true);
  options.scale_read_index = true;
  options.memory_bytes = ConfigMiB(
      "BERBERIS_CODE_CACHE_MEMORY_MB", "berberis.code_cache_memory_mb", options.memory_bytes, 64);
  ConfigStr prewarm("BERBERIS_CODE_CACHE_PREWARM", "berberis.code_cache_prewarm");
  options.prewarm = !prewarm.get() || strcmp(prewarm.get(), "0");
  ConfigStr install_ahead("BERBERIS_CODE_CACHE_INSTALL_AHEAD", "berberis.code_cache_install_ahead");
  options.install_ahead = install_ahead.get() && strcmp(install_ahead.get(), "1") == 0;
  ConfigStr skip_unchanged("BERBERIS_CODE_CACHE_SKIP_UNCHANGED",
                           "berberis.code_cache_skip_unchanged");
  options.skip_unchanged = !skip_unchanged.get() || strcmp(skip_unchanged.get(), "0");
  auto* cache = directory.empty() ? nullptr : new PersistentCodeCache(directory, options);
  fresh->cache.store(cache, std::memory_order_release);
  g_runtime_cache.store(cache, std::memory_order_release);
  return cache;
}
}  // namespace berberis
