// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#ifndef BERBERIS_RUNTIME_ARM64_AOT_FORMAT_H_
#define BERBERIS_RUNTIME_ARM64_AOT_FORMAT_H_

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "../runtime_image_identity.h"
#include "berberis/runtime_primitives/mapped_aot.h"

namespace berberis::aot {
using Bytes = std::vector<uint8_t>;
using Hash = std::array<uint8_t, 32>;
constexpr uint64_t kMagic = 0x31544f413436414c;  // LA64AOT1, little endian.
// Version 2 (LiteTranslateParams::enable_aot_function_units): function-level
// units of up to kMaxUnitSourceBytes with several entries, and an entry table.
constexpr uint64_t kMagic2 = 0x32544f413436414c;  // LA64AOT2.
constexpr uint64_t kMaxUnitSourceBytes = 128 * 1024;
constexpr uint64_t kPage = 4096;
constexpr uint64_t Align(uint64_t n, uint64_t a = kPage) {
  return (n + a - 1) & ~(a - 1);
}
inline bool Range(uint64_t off, uint64_t size, uint64_t total) {
  return off <= total && size <= total - off;
}
// On-disk structures contain only fixed-width integers; all offsets/counts that
// span the artifact are 64 bit. Reserved fields must remain zero.
struct Header {
  uint64_t magic = kMagic, file_bytes = 0, index_offset = 0, units = 0;
  // `entries`: zero in version 1; in version 2 the Entry table follows the
  // chunks and ends the file.
  uint64_t chunks_offset = 0, chunks = 0, source_bytes = 0, entries = 0;
  Hash source_hash{}, config_hash{}, index_hash{};
};
struct Chunk {
  uint64_t file_offset, code_bytes, binding_bytes, reserved = 0;
};
struct Unit {
  uint64_t file_offset, vaddr, source_offset, refs_offset, recovery_offset, chunk;
  uint32_t source_size, guest_size, code_offset, code_size;
  uint32_t binding_offset, refs, recovery, reserved = 0;
  Hash code_hash;
};
struct Reference {
  uint32_t code_offset, kind;
  uint64_t value;
};
struct Recovery {
  uint32_t fault, target;
};
// Version 2: every entry of every unit, sorted by file offset. Each unit's
// first instruction is an entry with host offset 0.
struct Entry {
  uint64_t file_offset;
  uint32_t unit, host_offset;
};
static_assert(sizeof(Header) == 160 && sizeof(Chunk) == 32 && sizeof(Unit) == 112);
static_assert(sizeof(Reference) == 16 && sizeof(Recovery) == 8 && sizeof(Entry) == 16);

using RuntimeIdentity = RuntimeImageIdentity;
// The loaded runtime image does not change within a process; computing its
// identity walks every loaded module, so it is done once.
const RuntimeIdentity& ProcessRuntimeIdentity();
Hash Digest(std::span<const uint8_t> bytes);
std::string Hex(const Hash& hash);
bool ReadFile(int fd, Bytes* bytes, std::string* error, AotSourceRange range = {});
bool FileDigest(int fd, Hash* digest, uint64_t* size, AotSourceRange range = {});
bool WriteAt(int fd, const void* data, size_t size, uint64_t offset);
bool ReadAt(int fd, void* data, size_t size, uint64_t offset);
std::string FileKey(int fd, const LiteTranslateParams& params, AotSourceRange range = {});
std::optional<uint64_t> ElfAddress(int fd, uint64_t file_offset, AotSourceRange range = {});
// Executable PT_LOAD segments of the AArch64 ELF at `range`, in program header
// order; empty when the file is no such ELF or a header cannot be read.
struct ExecutableSegment {
  uint64_t offset, size, vaddr;
};
std::vector<ExecutableSegment> ExecutableSegments(int fd, AotSourceRange range = {});
// ElfAddress() over segments read by ExecutableSegments() for the same range.
std::optional<uint64_t> ElfAddress(std::span<const ExecutableSegment> segments,
                                   uint64_t file_offset,
                                   AotSourceRange range = {});
std::vector<AotSourceRange> SourceRanges(int fd);
LiteTranslateParams SystemCompileParams();
LiteTranslateParams Normalize(LiteTranslateParams params);
// Codegen switches: kLiteCodegenOptions in `low`, kLiteCodegenOptions2 in
// `high`. Every request, worker argument and key carries both words.
struct OptionWords {
  uint64_t low = 0, high = 0;
  bool operator==(const OptionWords&) const = default;
};
OptionWords OptionBits(const LiteTranslateParams& params);
LiteTranslateParams OptionsFromBits(OptionWords bits);
Hash Configuration(const LiteTranslateParams& params, const RuntimeIdentity& identity);
// Finalize a recorded two-instruction PC-relative binding load.
inline constexpr uint32_t kBindingCodeBytes = 8;
bool PatchBinding(std::span<uint8_t> code, uint32_t offset, uint64_t slot);

// The service accepts only same-uid peers and descriptor-passed regular files.
// No client-controlled output path is used. Requests carry no process pointers.
struct Request {
  uint64_t magic = kMagic, flags, hwcap, entry, source_offset = 0, source_size = 0;
  uint64_t flags_high = 0;  // OptionWords::high.
  OptionWords Options() const { return {flags, flags_high}; }
};
bool RequestCompilation(const std::string& directory,
                        int source_fd,
                        uint64_t entry,
                        const LiteTranslateParams& params,
                        AotSourceRange range = {});
}  // namespace berberis::aot
#endif
