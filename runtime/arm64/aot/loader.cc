// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <set>

#include "berberis/base/config_globals.h"
#include "berberis/guest_os_primitives/guest_map_shadow.h"
#include "berberis/lite_translator/shared_fp_helper.h"
#include "berberis/lite_translator/unified_native.h"
#include "berberis/runtime_primitives/code_pool.h"
#include "berberis/runtime_primitives/hot_profile.h"
#include "berberis/runtime_primitives/source_identity.h"
#include "berberis/runtime_primitives/translation_cache.h"
#include "format.h"
#include "selinux.h"

namespace berberis {
using namespace aot;
namespace {
bool RejectionCacheEnabled() {
  ConfigStr config("BERBERIS_AOT_REJECTION_CACHE", "berberis.aot_rejection_cache");
  return config.get() && !strcmp(config.get(), "1");
}
}  // namespace
struct MappedAotImage::Impl {
  int fd = -1, source_fd = -1;
  const uint8_t* index = nullptr;
  size_t file_size = 0;
  Header header{};
  AotSourceRange source_range;
  const RuntimeIdentity& identity = ProcessRuntimeIdentity();
  const Unit* units = nullptr;
  const Chunk* chunks = nullptr;
  const Entry* entries = nullptr;  // Version 2 only.
  std::map<uint64_t, uint8_t*> maps;
  std::set<uint64_t> bound;
  // A unit's last whole-source check holds while the guest code is neither
  // changed nor remapped (the TranslationCache invalidation epoch) and the
  // source file keeps its size and times (an in-place write).
  struct Verified {
    uint64_t epoch;
    off_t size;
    timespec mtime, ctime;
  };
  std::map<uint64_t, Verified> verified;
  // berberis.aot_rejection_cache: a failed check holds the same way. A unit
  // whose live bytes differ from the file (code that an app restores or
  // patches in memory) then misses at its other entries without copying and
  // comparing the unit again, which every lookup did with the AOT mutex held.
  bool rejection_cache = false;
  std::map<uint64_t, Verified> rejected;
  std::optional<uint64_t> bias;
  uint64_t mapped_bytes = 0;
  std::mutex mutex;
  ~Impl() {
    if (index) munmap(const_cast<uint8_t*>(index), file_size);
    if (fd >= 0) close(fd);
    if (source_fd >= 0) close(source_fd);
    // Code and binding mappings remain alive: CodePool recovery and active
    // generated frames can outlive the directory entry and this index object.
  }
};
MappedAotImage::MappedAotImage(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MappedAotImage::~MappedAotImage() = default;
uint64_t MappedAotImage::mapped_code_bytes() const {
  std::lock_guard lock(impl_->mutex);
  return impl_->mapped_bytes;
}

std::unique_ptr<MappedAotImage> MappedAotImage::Open(int artifact_fd,
                                                     int source_fd,
                                                     const LiteTranslateParams& params,
                                                     std::string* error,
                                                     AotSourceRange source_range) {
  auto fail = [&](const char* why) -> std::unique_ptr<MappedAotImage> {
    *error = why;
    return {};
  };
  auto p = std::make_unique<Impl>();
  p->source_range = source_range;
  p->rejection_cache = RejectionCacheEnabled();
  struct stat st{};
  if (getpagesize() != kPage || fstat(artifact_fd, &st) || !S_ISREG(st.st_mode) ||
      st.st_size < static_cast<int64_t>(sizeof(Header)))
    return fail("invalid artifact file");
  p->fd = fcntl(artifact_fd, F_DUPFD_CLOEXEC, 0);
  p->source_fd = fcntl(source_fd, F_DUPFD_CLOEXEC, 0);
  if (p->fd < 0 || p->source_fd < 0) return fail("descriptor duplication failed");
  p->file_size = st.st_size;
  if (!ReadAt(p->fd, &p->header, sizeof(Header), 0)) return fail("truncated artifact header");
  const auto& h = p->header;
  const bool v2 = h.magic == kMagic2;
  // The configuration check below ties the version to the codegen switch.
  if ((h.magic != kMagic && !v2) || (!v2 && h.entries) || (v2 && h.entries < h.units) ||
      h.file_bytes != p->file_size || !h.units || !h.chunks || h.index_offset % 8 ||
      h.index_offset < kPage || h.units > p->file_size / sizeof(Unit) ||
      h.chunks > p->file_size / sizeof(Chunk) || h.entries > p->file_size / sizeof(Entry) ||
      !Range(h.index_offset, h.units * sizeof(Unit), p->file_size) ||
      h.chunks_offset != h.index_offset + h.units * sizeof(Unit) ||
      !Range(h.chunks_offset, h.chunks * sizeof(Chunk), p->file_size) ||
      !Range(h.chunks_offset + h.chunks * sizeof(Chunk), h.entries * sizeof(Entry), p->file_size) ||
      h.chunks_offset + h.chunks * sizeof(Chunk) + h.entries * sizeof(Entry) != p->file_size)
    return fail("invalid artifact index layout");
  if (v2 != params.enable_aot_function_units) return fail("incompatible artifact version");
  if (p->identity.build_id.empty() || Configuration(params, p->identity) != h.config_hash)
    return fail("incompatible runtime/configuration");
  Hash source_hash{};
  uint64_t source_size = 0;
  if (!FileDigest(source_fd, &source_hash, &source_size, source_range))
    return fail("source digest failed");
  if (source_size != h.source_bytes || source_hash != h.source_hash)
    return fail("source identity mismatch");
  void* mapped = mmap(nullptr, p->file_size, PROT_READ, MAP_PRIVATE, p->fd, 0);
  if (mapped == MAP_FAILED) {
    LogAotAccessFailure(AotAccessOperation::kIndexMap, errno);
    return fail("index mapping failed");
  }
  p->index = static_cast<const uint8_t*>(mapped);
  if (Digest(std::span(p->index + h.index_offset, p->file_size - h.index_offset)) != h.index_hash)
    return fail("index checksum mismatch");
  p->units = reinterpret_cast<const Unit*>(p->index + h.index_offset);
  p->chunks = reinterpret_cast<const Chunk*>(p->index + h.chunks_offset);
  if (v2)
    p->entries =
        reinterpret_cast<const Entry*>(p->index + h.chunks_offset + h.chunks * sizeof(Chunk));
  const uint64_t max_source = v2 ? kMaxUnitSourceBytes : 1024;
  for (uint64_t i = 0; i < h.chunks; ++i) {
    const auto& c = p->chunks[i];
    if (c.reserved || !c.code_bytes || c.code_bytes % kPage || c.binding_bytes % kPage ||
        c.file_offset < kPage || c.file_offset % kPage ||
        c.code_bytes + c.binding_bytes >= (1ull << 30) || c.code_bytes >= (1ull << 30) ||
        c.binding_bytes >= (1ull << 30) || !Range(c.file_offset, c.code_bytes, h.index_offset))
      return fail("invalid code window");
  }
  for (uint64_t i = 0; i < h.units; ++i) {
    const auto& u = p->units[i];
    if (u.reserved || u.chunk >= h.chunks || (i && p->units[i - 1].file_offset >= u.file_offset) ||
        !u.source_size || u.source_size > max_source || !u.guest_size ||
        u.guest_size > u.source_size || !u.code_size ||
        (u.file_offset | u.vaddr | u.code_offset | u.code_size | u.source_size | u.guest_size) %
            4 ||
        (u.file_offset & 4095) != (u.vaddr & 4095) || u.refs_offset % 8 || u.recovery_offset % 4 ||
        u.binding_offset % 8 || !Range(u.file_offset, u.source_size, source_size) ||
        !Range(u.source_offset, u.source_size, h.index_offset) ||
        !Range(u.refs_offset, uint64_t(u.refs) * sizeof(Reference), h.index_offset) ||
        !Range(u.recovery_offset, uint64_t(u.recovery) * sizeof(Recovery), h.index_offset))
      return fail("invalid translation unit");
    const auto& c = p->chunks[u.chunk];
    if (!Range(u.code_offset, u.code_size, c.code_bytes) ||
        !Range(u.binding_offset, uint64_t(u.refs) * 8, c.binding_bytes))
      return fail("translation unit exceeds window");
  }
  // Version 2 entries: strictly ascending, each inside its unit's source and
  // code, and every unit entered at its first instruction.
  std::vector<bool> started(v2 ? h.units : 0);
  for (uint64_t i = 0; i < h.entries; ++i) {
    const auto& e = p->entries[i];
    if ((i && p->entries[i - 1].file_offset >= e.file_offset) || e.unit >= h.units)
      return fail("invalid entry table");
    const auto& u = p->units[e.unit];
    if (e.file_offset < u.file_offset || e.file_offset - u.file_offset >= u.source_size ||
        (e.file_offset - u.file_offset) % 4 || e.host_offset % 4 || e.host_offset >= u.code_size ||
        ((e.file_offset == u.file_offset) != (e.host_offset == 0)))
      return fail("invalid entry");
    if (e.file_offset == u.file_offset) started[e.unit] = true;
  }
  if (std::find(started.begin(), started.end(), false) != started.end())
    return fail("unit without its first entry");
  return std::unique_ptr<MappedAotImage>(new MappedAotImage(std::move(p)));
}

namespace {
thread_local const char* g_lookup_failure = "";
bool LookupFails(const char* why) {
  g_lookup_failure = why;
  return false;
}
std::atomic<uint64_t> g_source_checks{0}, g_source_check_bytes{0};
}  // namespace

const char* MappedAotImage::LastLookupFailure() {
  return g_lookup_failure;
}

MappedAotImage::SourceCheckStats MappedAotImage::GetSourceCheckStats() {
  return {g_source_checks.load(std::memory_order_relaxed),
          g_source_check_bytes.load(std::memory_order_relaxed)};
}

bool MappedAotImage::Lookup(uint64_t file_offset,
                            GuestAddr pc,
                            HostCodePiece* code,
                            size_t* coverage,
                            std::pair<GuestAddr, GuestAddr>* unit_range) {
  auto& p = *impl_;
  if (file_offset < p.source_range.offset) return LookupFails("before the source range");
  const uint64_t relative_offset = file_offset - p.source_range.offset;
  std::lock_guard lock(p.mutex);
  // Version 2 looks up the entry, then validates, binds and maps its whole
  // unit as for a version 1 unit at the unit's first instruction.
  const Unit* it = nullptr;
  uint64_t delta = 0;  // Guest bytes from the unit start to the entry.
  uint32_t host = 0;   // Host offset of the entry.
  if (p.entries) {
    auto e = std::lower_bound(
        p.entries,
        p.entries + p.header.entries,
        relative_offset,
        [](const Entry& entry, uint64_t offset) { return entry.file_offset < offset; });
    if (e == p.entries + p.header.entries || e->file_offset != relative_offset)
      return LookupFails("not an entry");
    it = p.units + e->unit;
    delta = e->file_offset - it->file_offset;
    host = e->host_offset;
  } else {
    it = std::lower_bound(
        p.units, p.units + p.header.units, relative_offset, [](const Unit& u, uint64_t offset) {
          return u.file_offset < offset;
        });
    if (it == p.units + p.header.units || it->file_offset != relative_offset)
      return LookupFails("not an entry");
  }
  const auto& u = *it;
  if (pc < delta) return LookupFails("entry before its unit");
  pc -= delta;
  file_offset -= delta;
  if ((pc & 4095) != (u.vaddr & 4095) || pc > UINT64_MAX - u.source_size)
    return LookupFails("page offset");
  const uint64_t bias = pc - u.vaddr;
  if (p.bias && *p.bias != bias) return LookupFails("load bias");
  auto [executable, available] =
      GuestMapShadow::GetInstance()->GetExecutableRegionSize(pc, u.source_size);
  if (!executable || available < u.source_size) return LookupFails("unit not executable");
  const uint64_t number = it - p.units;
  // The whole unit's live, file and artifact bytes agree. A function-level
  // unit has up to kMaxUnitSourceBytes and each of its entries looks it up,
  // so the check is kept while nothing it read can have changed.
  const uint64_t epoch = TranslationCache::GetInstance()->invalidation_epoch();
  struct stat source_stat{};
  if (fstat(p.source_fd, &source_stat)) return LookupFails("source fstat");
  auto same = [&](const timespec& a, const timespec& b) {
    return a.tv_sec == b.tv_sec && a.tv_nsec == b.tv_nsec;
  };
  auto holds = [&](const Impl::Verified& v) {
    return v.epoch == epoch && v.size == source_stat.st_size &&
           same(v.mtime, source_stat.st_mtim) && same(v.ctime, source_stat.st_ctim);
  };
  if (auto v = p.verified.find(number); v == p.verified.end() || !holds(v->second)) {
    if (auto r = p.rejected.find(number); r != p.rejected.end() && holds(r->second))
      return LookupFails("source bytes (known)");
    HotProfileRecord captured;
    if (!CaptureCodeSourceRecord(pc, u.source_size, &captured, kMaxUnitSourceBytes) ||
        captured.file_offset != file_offset ||
        !MappedFileMatches(
            p.source_fd, source_stat, captured.mapping_device, captured.mapping_inode))
      return LookupFails("source capture");
    g_source_checks.fetch_add(1, std::memory_order_relaxed);
    g_source_check_bytes.fetch_add(u.source_size, std::memory_order_relaxed);
    Bytes backing(u.source_size);
    if (!ReadAt(p.source_fd, backing.data(), backing.size(), file_offset))
      return LookupFails("source bytes");
    // A write within the timestamp granularity may keep the modification
    // time: a file modified in the last two seconds is checked every time.
    timespec now{};
    clock_gettime(CLOCK_REALTIME, &now);
    const bool keep = now.tv_sec - source_stat.st_mtim.tv_sec >= 2;
    const Impl::Verified check{
        epoch, source_stat.st_size, source_stat.st_mtim, source_stat.st_ctim};
    if (captured.bytes != backing ||
        memcmp(backing.data(), p.index + u.source_offset, backing.size())) {
      if (keep && p.rejection_cache) p.rejected[number] = check;
      return LookupFails("source bytes");
    }
    p.rejected.erase(number);
    if (keep) p.verified[number] = check;
  }
  const auto& c = p.chunks[u.chunk];
  // The artifact is immutable once open: its code is hashed when first bound.
  const auto bytes = std::span(p.index + c.file_offset + u.code_offset, u.code_size);
  if (!p.bound.contains(number) && Digest(bytes) != u.code_hash) return LookupFails("code hash");
  auto refs = std::span(reinterpret_cast<const Reference*>(p.index + u.refs_offset), u.refs);
  auto recovery =
      std::span(reinterpret_cast<const Recovery*>(p.index + u.recovery_offset), u.recovery);
  std::vector<uint64_t> values;
  for (const auto& r : refs) {
    if ((r.code_offset & 3) || !Range(r.code_offset, kBindingCodeBytes, u.code_size))
      return LookupFails("reference offset");
    uint64_t value = 0;
    switch (static_cast<CodeReferenceKind>(r.kind)) {
      case CodeReferenceKind::kGuestPc:
        value = pc + r.value;
        break;
      case CodeReferenceKind::kHostAddress:
        value = p.identity.anchor + r.value;
        if (!p.identity.Contains(value)) return LookupFails("host address");
        break;
      case CodeReferenceKind::kSharedFpHelper:
        value = ResolveSharedFpHelper(r.value);
        if (!value) return LookupFails("shared FP helper");
        break;
      case CodeReferenceKind::kDispatchSlot:
        value = reinterpret_cast<uintptr_t>(
            TranslationCache::GetInstance()->GetHostCodePtr(pc + r.value));
        break;
      case CodeReferenceKind::kDispatchTable:
        if (r.value) return LookupFails("dispatch table");
        value = reinterpret_cast<uintptr_t>(TranslationCache::GetInstance()->main_table_ptr());
        break;
      default:
        return LookupFails("reference kind");
    }
    values.push_back(value);
  }
  // Bit 0 of a target marks a data-driven recovery tail (berberis.data_recovery).
  bool data_recovery = false;
  for (auto r : recovery) {
    const uint32_t target = r.target & ~1u;
    if ((r.fault | target) % 4 || r.fault >= u.code_size || target >= u.code_size)
      return LookupFails("recovery record");
    data_recovery |= r.target & 1;
  }
  if (!p.maps.contains(u.chunk)) {
    const uint64_t size = c.code_bytes + c.binding_bytes;
    void* reservation = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (reservation == MAP_FAILED) return LookupFails("code reservation");
    auto* base = static_cast<uint8_t*>(reservation);
    if (mmap(base,
             c.code_bytes,
             PROT_READ | PROT_EXEC,
             MAP_PRIVATE | MAP_FIXED,
             p.fd,
             c.file_offset) == MAP_FAILED ||
        (c.binding_bytes && mmap(base + c.code_bytes,
                                 c.binding_bytes,
                                 PROT_READ | PROT_WRITE,
                                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED,
                                 -1,
                                 0) == MAP_FAILED)) {
      const int failure = errno;
      munmap(base, size);
      LogAotAccessFailure(AotAccessOperation::kCodeMap, failure);
      return LookupFails("code map");
    }
    // MAP_FIXED only replaces our own PROT_NONE reservation, never another VMA.
    p.maps.emplace(u.chunk, base);
    p.mapped_bytes += c.code_bytes;
  }
  auto* base = p.maps.at(u.chunk);
  if (!p.bound.contains(number)) {
    if (data_recovery) {
      // The signal handler reads the link and table of each tail unchecked.
      const std::span code(base + u.code_offset, u.code_size);
      uint32_t checked = 0;
      for (auto r : recovery) {
        if (!(r.target & 1) || r.target == checked) continue;
        if (!ValidDataRecoveryTail(code, r.target & ~1u)) return LookupFails("recovery tail");
        checked = r.target;
      }
      EnableDataRecovery();
    }
    memcpy(base + c.code_bytes + u.binding_offset, values.data(), values.size() * 8);
    auto* pool = GetDefaultCodePoolInstance();
    for (auto r : recovery)
      pool->RegisterExternalRecovery(reinterpret_cast<uintptr_t>(base + u.code_offset + r.fault),
                                     reinterpret_cast<uintptr_t>(base + u.code_offset + r.target));
    __builtin___clear_cache(reinterpret_cast<char*>(base + u.code_offset),
                            reinterpret_cast<char*>(base + u.code_offset + u.code_size));
    p.bound.insert(number);
    p.bias = bias;
  }
  *code = {AsHostCodeAddr(base + u.code_offset + host), u.code_size - host};
  *coverage = u.source_size - delta;
  if (unit_range) *unit_range = {pc, pc + u.source_size};
  return true;
}
}  // namespace berberis
