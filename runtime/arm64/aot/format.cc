// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "format.h"

#include <elf.h>
#include <link.h>
#include <openssl/sha.h>
#include <sys/auxv.h>
#include <sys/stat.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include "berberis/base/config.h"
#include "berberis/base/forever_alloc.h"
#include "berberis/guest_state/guest_state.h"
#include "berberis/lite_translator/lite_codegen_options.h"
#include "berberis/runtime_primitives/source_identity.h"

namespace berberis::aot {
Hash Digest(std::span<const uint8_t> bytes) {
  Hash hash{};
  SHA256(bytes.data(), bytes.size(), hash.data());
  return hash;
}
std::string Hex(const Hash& hash) {
  const char* digits = "0123456789abcdef";
  std::string out;
  for (auto c : hash) {
    out += digits[c >> 4];
    out += digits[c & 15];
  }
  return out;
}
bool ReadAt(int fd, void* data, size_t size, uint64_t off) {
  auto* p = static_cast<uint8_t*>(data);
  if (off > INT64_MAX || size > INT64_MAX - off) return false;
  while (size) {
    ssize_t n = pread(fd, p, size, off);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    p += n;
    size -= n;
    off += n;
  }
  return true;
}
bool WriteAt(int fd, const void* data, size_t size, uint64_t off) {
  auto* p = static_cast<const uint8_t*>(data);
  if (off > INT64_MAX || size > INT64_MAX - off) return false;
  while (size) {
    ssize_t n = pwrite(fd, p, size, off);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    p += n;
    size -= n;
    off += n;
  }
  return true;
}
bool ReadFile(int fd, Bytes* bytes, std::string* error, AotSourceRange range) {
  struct stat before{}, after{};
  if (fstat(fd, &before) || !S_ISREG(before.st_mode) || before.st_size < 0 ||
      static_cast<uint64_t>(before.st_size) > bytes->max_size()) {
    *error = "invalid source file";
    return false;
  }
  if (range.offset > uint64_t(before.st_size)) return false;
  const uint64_t count = range.size ? range.size : before.st_size - range.offset;
  if (!Range(range.offset, count, before.st_size) || count > bytes->max_size()) return false;
  bytes->resize(count);
  if (!ReadAt(fd, bytes->data(), bytes->size(), range.offset) || fstat(fd, &after) ||
      before.st_size != after.st_size || before.st_mtim.tv_sec != after.st_mtim.tv_sec ||
      before.st_mtim.tv_nsec != after.st_mtim.tv_nsec ||
      before.st_ctim.tv_sec != after.st_ctim.tv_sec ||
      before.st_ctim.tv_nsec != after.st_ctim.tv_nsec) {
    *error = "source changed while reading";
    return false;
  }
  return true;
}
bool FileDigest(int fd, Hash* digest, uint64_t* size, AotSourceRange range) {
  struct stat before{}, after{};
  if (fstat(fd, &before) || !S_ISREG(before.st_mode) || before.st_size < 0) return false;
  if (range.offset > uint64_t(before.st_size)) return false;
  const uint64_t length = range.size ? range.size : before.st_size - range.offset;
  if (!Range(range.offset, length, before.st_size)) return false;
  SHA256_CTX context;
  SHA256_Init(&context);
  std::array<uint8_t, 65536> buffer;
  for (uint64_t offset = 0; offset < length;) {
    size_t count = std::min<uint64_t>(buffer.size(), length - offset);
    if (!ReadAt(fd, buffer.data(), count, range.offset + offset)) return false;
    SHA256_Update(&context, buffer.data(), count);
    offset += count;
  }
  if (fstat(fd, &after) || before.st_size != after.st_size ||
      before.st_mtim.tv_sec != after.st_mtim.tv_sec ||
      before.st_mtim.tv_nsec != after.st_mtim.tv_nsec ||
      before.st_ctim.tv_sec != after.st_ctim.tv_sec ||
      before.st_ctim.tv_nsec != after.st_ctim.tv_nsec)
    return false;
  SHA256_Final(digest->data(), &context);
  *size = length;
  return true;
}
LiteTranslateParams Normalize(LiteTranslateParams p) {
  p.source.reset();
  p.symbolic_references = false;
  p.target_hwcap = p.target_hwcap.value_or(getauxval(AT_HWCAP));
  p.metrics = nullptr;
  p.counter_location = nullptr;
  p.enable_self_profiling = false;
  // Version 1 uses one independently callable region per unit. Its complete
  // analysis window is also its invalidation coverage, including unread exits.
  p.enable_region_bundles = false;
  return p;
}
OptionWords OptionBits(const LiteTranslateParams& p) {
  OptionWords bits;
  for (size_t i = 0; i < kLiteCodegenOptions.size(); ++i)
    bits.low |= uint64_t{p.*kLiteCodegenOptions[i]} << i;
  for (size_t i = 0; i < kLiteCodegenOptions2.size(); ++i)
    bits.high |= uint64_t{p.*kLiteCodegenOptions2[i]} << i;
  return bits;
}
LiteTranslateParams OptionsFromBits(OptionWords bits) {
  LiteTranslateParams p;
  for (size_t i = 0; i < kLiteCodegenOptions.size(); ++i)
    p.*kLiteCodegenOptions[i] = (bits.low >> i) & 1;
  for (size_t i = 0; i < kLiteCodegenOptions2.size(); ++i)
    p.*kLiteCodegenOptions2[i] = (bits.high >> i) & 1;
  return Normalize(p);
}
Hash Configuration(const LiteTranslateParams& params, const RuntimeIdentity& identity) {
  auto p = Normalize(params);
  Bytes bytes = identity.build_id;
  for (uint64_t value : {kMagic,
                         *p.target_hwcap,
                         uint64_t(getpagesize()),
                         uint64_t(config::kGuestPageSize),
                         uint64_t(sizeof(ThreadState)),
                         OptionBits(p).low,
                         OptionBits(p).high}) {
    for (unsigned i = 0; i < 8; ++i) bytes.push_back(value >> (i * 8));
  }
  return Digest(bytes);
}
bool PatchBinding(std::span<uint8_t> code, uint32_t offset, uint64_t slot) {
  if ((offset & 3) || !Range(offset, kBindingCodeBytes, code.size()) || (slot & 7) ||
      slot >= (1ull << 30))
    return false;
  uint32_t words[2];
  memcpy(words, code.data() + offset, sizeof(words));
  uint32_t rd = words[0] & 31;
  // Only the canonical zero-displacement placeholder is a patch site.
  // Register matching and exact width prevent touching adjacent instructions.
  if (!rd || words[0] != (0x1a000000u | rd) || words[1] != (0x28c00000u | (rd << 5) | rd))
    return false;
  int64_t lo = static_cast<int64_t>(slot << 52) >> 52;
  int64_t hi =
      (static_cast<int64_t>(slot) - lo - static_cast<int64_t>(offset & ~uint32_t{4095})) >> 12;
  if (hi < -(1 << 19) || hi >= (1 << 19)) return false;
  words[0] = 0x1a000000 | ((uint32_t(hi) & 0xfffff) << 5) | rd;
  words[1] = 0x28c00000 | ((uint32_t(lo) & 0xfff) << 10) | (rd << 5) | rd;
  memcpy(code.data() + offset, words, sizeof(words));
  return true;
}
}  // namespace berberis::aot

namespace berberis::aot {
const RuntimeIdentity& ProcessRuntimeIdentity() {
  static const RuntimeIdentity identity;
  return identity;
}
namespace {
// FileKey() is a pure function of the file's fstat identity, the range and
// the normalized parameters. The consumer asks for it on every translation
// in a file-backed module, so the digests are remembered per process. The
// digest takes PersistentDevice(): an overlayfs pseudo device changes with
// every mount, so keys of files on overlayfs leave it out.
// Never destroyed: threads can still translate while exit() runs destructors.
std::mutex& g_file_keys_mutex = *NewForever<std::mutex>();
auto& g_file_keys = *NewForever<std::map<std::array<uint64_t, 12>, std::string>>();
constexpr size_t kMaxRememberedFileKeys = 4096;
}  // namespace
std::string FileKey(int fd, const LiteTranslateParams& params, AotSourceRange range) {
  struct stat st{};
  if (fstat(fd, &st) || !S_ISREG(st.st_mode)) return {};
  const auto normalized = Normalize(params);
  const std::array<uint64_t, 9> file{uint64_t(st.st_dev),
                                     uint64_t(st.st_ino),
                                     uint64_t(st.st_size),
                                     uint64_t(st.st_mtim.tv_sec),
                                     uint64_t(st.st_mtim.tv_nsec),
                                     uint64_t(st.st_ctim.tv_sec),
                                     uint64_t(st.st_ctim.tv_nsec),
                                     range.offset,
                                     range.size};
  std::array<uint64_t, 12> memo{};
  std::copy(file.begin(), file.end(), memo.begin());
  memo[9] = OptionBits(normalized).low;
  memo[10] = OptionBits(normalized).high;
  memo[11] = *normalized.target_hwcap;
  {
    std::lock_guard lock(g_file_keys_mutex);
    if (auto it = g_file_keys.find(memo); it != g_file_keys.end()) return it->second;
  }
  auto config = Configuration(normalized, ProcessRuntimeIdentity());
  Bytes bytes(config.begin(), config.end());
  auto persistent = file;
  persistent[0] = PersistentDevice(fd, st);
  for (uint64_t value : persistent)
    for (unsigned i = 0; i < 8; ++i) bytes.push_back(value >> (i * 8));
  std::string key = Hex(Digest(bytes));
  std::lock_guard lock(g_file_keys_mutex);
  if (g_file_keys.size() >= kMaxRememberedFileKeys) g_file_keys.clear();
  g_file_keys.emplace(memo, key);
  return key;
}
std::vector<ExecutableSegment> ExecutableSegments(int fd, AotSourceRange range) {
  Elf64_Ehdr h;
  if (!ReadAt(fd, &h, sizeof(h), range.offset) || memcmp(h.e_ident, ELFMAG, SELFMAG) ||
      h.e_ident[EI_CLASS] != ELFCLASS64 || h.e_ident[EI_DATA] != ELFDATA2LSB ||
      h.e_machine != EM_AARCH64 || h.e_phentsize != sizeof(Elf64_Phdr))
    return {};
  std::vector<ExecutableSegment> segments;
  for (unsigned i = 0; i < h.e_phnum; ++i) {
    Elf64_Phdr p;
    if (h.e_phoff > INT64_MAX - uint64_t(i + 1) * sizeof(p) ||
        !ReadAt(fd, &p, sizeof(p), range.offset + h.e_phoff + i * sizeof(p)))
      return {};
    if (p.p_type == PT_LOAD && (p.p_flags & PF_X) && p.p_vaddr <= UINT64_MAX - p.p_filesz)
      segments.push_back({p.p_offset, p.p_filesz, p.p_vaddr});
  }
  return segments;
}
std::optional<uint64_t> ElfAddress(std::span<const ExecutableSegment> segments,
                                   uint64_t file_offset,
                                   AotSourceRange range) {
  if (file_offset < range.offset) return {};
  file_offset -= range.offset;
  for (const auto& s : segments)
    if (file_offset >= s.offset && file_offset - s.offset < s.size)
      return s.vaddr + file_offset - s.offset;
  return {};
}
std::optional<uint64_t> ElfAddress(int fd, uint64_t file_offset, AotSourceRange range) {
  if (file_offset < range.offset) return {};
  file_offset -= range.offset;
  Elf64_Ehdr h;
  if (!ReadAt(fd, &h, sizeof(h), range.offset) || memcmp(h.e_ident, ELFMAG, SELFMAG) ||
      h.e_ident[EI_CLASS] != ELFCLASS64 || h.e_ident[EI_DATA] != ELFDATA2LSB ||
      h.e_machine != EM_AARCH64 || h.e_phentsize != sizeof(Elf64_Phdr))
    return {};
  for (unsigned i = 0; i < h.e_phnum; ++i) {
    Elf64_Phdr p;
    if (h.e_phoff > INT64_MAX - uint64_t(i + 1) * sizeof(p) ||
        !ReadAt(fd, &p, sizeof(p), range.offset + h.e_phoff + i * sizeof(p)))
      return {};
    if (p.p_type == PT_LOAD && (p.p_flags & PF_X) && file_offset >= p.p_offset &&
        file_offset - p.p_offset < p.p_filesz && p.p_vaddr <= UINT64_MAX - p.p_filesz)
      return p.p_vaddr + file_offset - p.p_offset;
  }
  return {};
}
}  // namespace berberis::aot
