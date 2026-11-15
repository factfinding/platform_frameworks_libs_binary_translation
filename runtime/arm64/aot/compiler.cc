// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <elf.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <set>

#include "berberis/lite_translator/shared_fp_helper.h"
#include "format.h"

namespace berberis {
namespace {
using namespace aot;
constexpr uint32_t kAarch64Relative = 1027;  // R_AARCH64_RELATIVE
// Bounds for loader tables read from untrusted input.
constexpr uint64_t kMaxDynamicRoots = 1 << 22;
struct ElfInput {
  const Bytes& bytes;
  std::vector<Elf64_Phdr> executable, loads;
  std::set<uint64_t> pending;
  // File bytes [vaddr, vaddr + size) of any PT_LOAD segment.
  template <typename T>
  bool Read(uint64_t vaddr, T* value) const {
    for (const auto& s : loads) {
      if (vaddr < s.p_vaddr || vaddr - s.p_vaddr > s.p_filesz ||
          sizeof(T) > s.p_filesz - (vaddr - s.p_vaddr))
        continue;
      memcpy(value, bytes.data() + s.p_offset + (vaddr - s.p_vaddr), sizeof(T));
      return true;
    }
    return false;
  }
  // Number of .dynsym entries, from DT_HASH or DT_GNU_HASH.
  uint64_t DynamicSymbolCount(uint64_t hash, uint64_t gnu_hash) const {
    if (hash) {
      uint32_t nchain;  // Follows nbucket; equals the symbol count.
      return Read(hash + 4, &nchain) ? nchain : 0;
    }
    uint32_t header[4];  // nbuckets, symoffset, bloom words, bloom shift
    if (!gnu_hash || !Read(gnu_hash, &header)) return 0;
    const uint64_t buckets = header[0], first = header[1], bloom = header[2];
    if (!buckets || buckets > kMaxDynamicRoots || bloom > kMaxDynamicRoots) return 0;
    const uint64_t bucket_table = gnu_hash + 16 + bloom * 8;
    const uint64_t chain_table = bucket_table + buckets * 4;
    uint64_t last = 0;
    for (uint64_t i = 0; i < buckets; ++i) {
      uint32_t bucket;
      if (!Read(bucket_table + i * 4, &bucket)) return 0;
      last = std::max<uint64_t>(last, bucket);
    }
    if (last < first) return first;
    // The highest bucket's chain ends at the last symbol (low bit set).
    for (uint32_t chain; last - first < kMaxDynamicRoots; ++last) {
      if (!Read(chain_table + (last - first) * 4, &chain)) return 0;
      if (chain & 1) return last + 1;
    }
    return 0;
  }
  // Section headers are optional: stripped and packed libraries keep only the
  // loader's view. Seed the roots it names: DT_INIT/DT_FINI, the init and fini
  // arrays (in-place values, or the addends of their R_AARCH64_RELATIVE
  // relocations) and the exported functions. Malformed tables are ignored;
  // Seed() accepts only aligned addresses inside executable segments.
  void SeedDynamic(uint64_t offset, uint64_t size) {
    std::map<int64_t, uint64_t> tags;
    for (uint64_t at = 0; at + sizeof(Elf64_Dyn) <= size; at += sizeof(Elf64_Dyn)) {
      Elf64_Dyn d;
      memcpy(&d, bytes.data() + offset + at, sizeof(d));
      if (d.d_tag == DT_NULL) break;
      tags.emplace(d.d_tag, d.d_un.d_val);
    }
    auto tag = [&](int64_t t) { return tags.contains(t) ? tags[t] : 0; };
    for (int64_t t : {DT_INIT, DT_FINI})
      if (tag(t)) Seed(tag(t));
    std::vector<std::pair<uint64_t, uint64_t>> arrays;
    for (auto [array, array_size] : {std::pair{DT_PREINIT_ARRAY, DT_PREINIT_ARRAYSZ},
                                     std::pair{DT_INIT_ARRAY, DT_INIT_ARRAYSZ},
                                     std::pair{DT_FINI_ARRAY, DT_FINI_ARRAYSZ}}) {
      const uint64_t start = tag(array), bytes_size = tag(array_size);
      if (!start || bytes_size / 8 > kMaxDynamicRoots) continue;
      arrays.emplace_back(start, bytes_size);
      for (uint64_t i = 0; i < bytes_size / 8; ++i) {
        uint64_t value;
        if (Read(start + i * 8, &value) && value) Seed(value);
      }
    }
    const uint64_t rela = tag(DT_RELA), rela_size = tag(DT_RELASZ);
    if (rela && tag(DT_RELAENT) == sizeof(Elf64_Rela) &&
        rela_size / sizeof(Elf64_Rela) <= kMaxDynamicRoots && !arrays.empty()) {
      for (uint64_t i = 0; i < rela_size / sizeof(Elf64_Rela); ++i) {
        Elf64_Rela r;
        if (!Read(rela + i * sizeof(r), &r)) break;
        if (ELF64_R_TYPE(r.r_info) != kAarch64Relative) continue;
        for (auto [start, array_size] : arrays)
          if (r.r_offset >= start && r.r_offset - start < array_size) Seed(r.r_addend);
      }
    }
    const uint64_t symtab = tag(DT_SYMTAB);
    const uint64_t count = DynamicSymbolCount(tag(DT_HASH), tag(DT_GNU_HASH));
    if (!symtab || (tag(DT_SYMENT) && tag(DT_SYMENT) != sizeof(Elf64_Sym)) ||
        count > kMaxDynamicRoots)
      return;
    for (uint64_t i = 1; i < count; ++i) {
      Elf64_Sym sym;
      if (!Read(symtab + i * sizeof(sym), &sym)) break;
      if (ELF64_ST_TYPE(sym.st_info) == STT_FUNC && sym.st_shndx != SHN_UNDEF) Seed(sym.st_value);
    }
  }
  bool Locate(uint64_t pc, uint64_t* offset, uint64_t* remaining) const {
    for (const auto& s : executable) {
      if (pc >= s.p_vaddr && pc - s.p_vaddr < s.p_filesz) {
        *offset = s.p_offset + pc - s.p_vaddr;
        *remaining = s.p_filesz - (pc - s.p_vaddr);
        return true;
      }
    }
    return false;
  }
  void Seed(uint64_t pc) {
    uint64_t offset, remaining;
    if (!(pc & 3) && Locate(pc, &offset, &remaining) && remaining >= 4) pending.insert(pc);
  }
  bool Parse() {
    Elf64_Ehdr h;
    if (bytes.size() < sizeof(h)) return false;
    memcpy(&h, bytes.data(), sizeof(h));
    if (memcmp(h.e_ident, ELFMAG, SELFMAG) || h.e_ident[EI_CLASS] != ELFCLASS64 ||
        h.e_ident[EI_DATA] != ELFDATA2LSB || h.e_machine != EM_AARCH64 ||
        (h.e_type != ET_DYN && h.e_type != ET_EXEC) || h.e_phentsize != sizeof(Elf64_Phdr) ||
        !Range(h.e_phoff, uint64_t(h.e_phnum) * sizeof(Elf64_Phdr), bytes.size()))
      return false;
    std::optional<Elf64_Phdr> dynamic;
    for (unsigned i = 0; i < h.e_phnum; ++i) {
      Elf64_Phdr p;
      memcpy(&p, bytes.data() + h.e_phoff + i * sizeof(p), sizeof(p));
      if (p.p_type == PT_DYNAMIC && Range(p.p_offset, p.p_filesz, bytes.size())) dynamic = p;
      if (p.p_type != PT_LOAD) continue;
      if (p.p_filesz > p.p_memsz || !Range(p.p_offset, p.p_filesz, bytes.size()) ||
          p.p_vaddr > UINT64_MAX - p.p_memsz || (p.p_vaddr % 4096 != p.p_offset % 4096))
        return false;
      loads.push_back(p);
      if (p.p_flags & PF_X) executable.push_back(p);
    }
    if (executable.empty()) return false;
    if (h.e_entry) Seed(h.e_entry);
    if (dynamic) SeedDynamic(dynamic->p_offset, dynamic->p_filesz);
    if (!h.e_shnum) return true;  // Stripped images can supply explicit roots.
    if (h.e_shentsize != sizeof(Elf64_Shdr) ||
        !Range(h.e_shoff, uint64_t(h.e_shnum) * sizeof(Elf64_Shdr), bytes.size()))
      return false;
    for (unsigned i = 0; i < h.e_shnum; ++i) {
      Elf64_Shdr s;
      memcpy(&s, bytes.data() + h.e_shoff + i * sizeof(s), sizeof(s));
      if (s.sh_type != SHT_DYNSYM && s.sh_type != SHT_SYMTAB) continue;
      if (s.sh_entsize != sizeof(Elf64_Sym) || s.sh_size % sizeof(Elf64_Sym) ||
          !Range(s.sh_offset, s.sh_size, bytes.size()))
        return false;
      for (uint64_t j = 0; j < s.sh_size; j += sizeof(Elf64_Sym)) {
        Elf64_Sym sym;
        memcpy(&sym, bytes.data() + s.sh_offset + j, sizeof(sym));
        if (ELF64_ST_TYPE(sym.st_info) == STT_FUNC && sym.st_shndx != SHN_UNDEF) Seed(sym.st_value);
      }
    }
    return true;
  }
  void Successors(uint64_t pc, uint64_t stop) {
    for (uint64_t at = pc; at < stop; at += 4) {
      uint64_t offset, remaining;
      if (!Locate(at, &offset, &remaining) || remaining < 4) return;
      uint32_t word;
      memcpy(&word, bytes.data() + offset, 4);
      auto target = [&](unsigned bits, unsigned shift) {
        int64_t delta = static_cast<int32_t>(word << (32 - bits - shift)) >> (32 - bits);
        Seed(at + delta * 4);
      };
      if ((word & 0x7c000000) == 0x14000000) {
        target(26, 0);
        if (word >> 31) Seed(at + 4);
      } else if ((word & 0x7e000000) == 0x34000000 || (word & 0xff000010) == 0x54000000) {
        target(19, 5);
        Seed(at + 4);
      } else if ((word & 0x7e000000) == 0x36000000) {
        target(14, 5);
        Seed(at + 4);
      } else if ((word & 0xfffffc1f) == 0xd63f0000)
        Seed(at + 4);
      if (at + 4 == stop && (word & 0x7c000000) != 0x14000000 &&
          (word & 0xfffffc1f) != 0xd61f0000 && (word & 0xfffffc1f) != 0xd65f0000)
        Seed(stop);
    }
  }
};
struct PendingUnit {
  Unit unit{};
  Bytes source;
  std::vector<Reference> refs;
  std::vector<Recovery> recovery;
};
}  // namespace

bool BuildMappedAot(int source_fd,
                    int output_fd,
                    const AotBuildOptions& options,
                    AotBuildStats* stats,
                    std::string* error) {
  using namespace aot;
  *stats = {};
  auto fail = [&](const char* why) {
    *error = why;
    return false;
  };
  if (getpagesize() != kPage || !options.region_bytes || options.region_bytes % 4 ||
      options.region_bytes > 1024 || options.chunk_bytes < 65536 ||
      options.chunk_bytes > 256 * 1024 * 1024)
    return fail("invalid AOT target/window configuration");
  RuntimeIdentity identity;
  if (identity.build_id.empty()) return fail("runtime image has no build ID");
  Bytes input;
  if (!ReadFile(source_fd, &input, error, options.source_range)) return false;
  ElfInput elf{input, {}, {}};
  if (!elf.Parse()) return fail("invalid ARM64 ELF input");
  // 0 means "no entry" to the brokers; in a library it is the ELF header, which
  // an executable first segment would otherwise turn into a bogus root.
  for (uint64_t pc : options.entry_vaddrs)
    if (pc) elf.Seed(pc);
  auto params = Normalize(options.params);
  FpHelperSharingContext fp_sharing;
  params.fp_helper_sharing_context = &fp_sharing;
  Header header;
  header.source_hash = Digest(input);
  header.source_bytes = input.size();
  header.config_hash = Configuration(params, identity);
  // An incomplete staging file deliberately has no valid magic/header.
  if (ftruncate(output_fd, 0) || ftruncate(output_fd, kPage))
    return fail("cannot initialize staging file");
  uint64_t cursor = kPage;
  std::vector<Unit> units;
  std::vector<Chunk> chunks;
  std::vector<PendingUnit> pending;
  Bytes code;
  uint64_t bindings = 0;
  auto append = [&](const void* data, size_t size) {
    if (!WriteAt(output_fd, data, size, cursor)) return false;
    cursor += size;
    return true;
  };
  auto flush = [&]() {
    if (pending.empty()) return true;
    const uint64_t code_size = Align(code.size());
    code.resize(code_size, 0);
    for (auto& p : pending) {
      for (size_t i = 0; i < p.refs.size(); ++i) {
        if (!PatchBinding(code,
                          p.unit.code_offset + p.refs[i].code_offset,
                          code_size + p.unit.binding_offset + i * 8))
          return false;
      }
      p.unit.code_hash = Digest(std::span(code).subspan(p.unit.code_offset, p.unit.code_size));
    }
    cursor = Align(cursor);
    chunks.push_back({cursor, code_size, Align(bindings), 0});
    if (!append(code.data(), code.size())) return false;
    for (auto& p : pending) {
      p.unit.source_offset = cursor;
      if (!append(p.source.data(), p.source.size())) return false;
      cursor = Align(cursor, 8);
      p.unit.refs_offset = cursor;
      if (!append(p.refs.data(), p.refs.size() * sizeof(Reference))) return false;
      p.unit.recovery_offset = cursor;
      if (!append(p.recovery.data(), p.recovery.size() * sizeof(Recovery))) return false;
      units.push_back(p.unit);
    }
    code.clear();
    pending.clear();
    bindings = 0;
    return true;
  };
  std::set<uint64_t> visited;
  uint64_t polled = 0;
  while (!elf.pending.empty()) {
    // A unit takes about a millisecond; checking every 16 bounds the delay.
    if (options.cancel_fd >= 0 && ++polled % 16 == 0) {
      pollfd cancel{options.cancel_fd, POLLIN, 0};
      if (poll(&cancel, 1, 0) > 0) return fail("cancelled");
    }
    uint64_t pc = *elf.pending.begin();
    elf.pending.erase(elf.pending.begin());
    if (!visited.insert(pc).second) continue;
    uint64_t offset, remaining;
    if (!elf.Locate(pc, &offset, &remaining)) continue;
    uint32_t window = std::min<uint64_t>(remaining & ~uint64_t{3}, options.region_bytes);
    if (!window) continue;
    auto local = params;
    local.source = GuestCodeView{pc, std::span(input).subspan(offset, window)};
    local.end_pc = pc + window;
    local.symbolic_references = true;
    auto machine = std::make_unique<MachineCode>();
    machine->RecordCodeReferences(true);
    auto [ok, stop] = TryLiteTranslateRegion(pc, machine.get(), local);
    if (!ok && stop > pc) {
      local.end_pc = stop;
      machine = std::make_unique<MachineCode>();
      machine->RecordCodeReferences(true);
      std::tie(ok, stop) = TryLiteTranslateRegion(pc, machine.get(), local);
    }
    if (!ok || stop <= pc || !machine->install_size()) {
      ++stats->rejected;
      continue;
    }
    // Store the complete snapshot consulted by analysis, not just the executed
    // prefix. Load and invalidation must cover every byte affecting codegen.
    PendingUnit p;
    p.unit.file_offset = offset;
    p.unit.vaddr = pc;
    p.unit.source_size = window;
    p.unit.guest_size = stop - pc;
    p.unit.code_size = machine->install_size();
    p.source.assign(input.begin() + offset, input.begin() + offset + window);
    bool valid = p.unit.code_size <= options.chunk_bytes;
    for (const auto& ref : machine->code_references()) {
      Reference r{ref.offset, static_cast<uint32_t>(ref.kind), ref.value};
      if (ref.kind == CodeReferenceKind::kHostAddress) {
        if (!identity.Contains(ref.value)) valid = false;
        r.value -= identity.anchor;
      }
      if (ref.kind == CodeReferenceKind::kCounter) valid = false;
      if (ref.kind == CodeReferenceKind::kSharedFpHelper && !IsValidSharedFpHelperKey(ref.value))
        valid = false;
      p.refs.push_back(r);
    }
    for (const auto& rel : machine->relocations()) {
      if (rel.type != RelocationType::RelocRecoveryPoint || rel.pc >= p.unit.code_size ||
          rel.data < 0 || static_cast<uint64_t>(rel.data) >= p.unit.code_size)
        valid = false;
      p.recovery.push_back({rel.pc, static_cast<uint32_t>(rel.data)});
    }
    if (!valid) {
      ++stats->rejected;
      continue;
    }
    if (Align(code.size(), 64) + p.unit.code_size > options.chunk_bytes ||
        bindings + p.refs.size() * 8 > 256 * 1024 * 1024) {
      if (!flush()) return fail("chunk emission failed");
    }
    p.unit.chunk = chunks.size();
    p.unit.code_offset = Align(code.size(), 64);
    p.unit.binding_offset = bindings;
    p.unit.refs = p.refs.size();
    p.unit.recovery = p.recovery.size();
    code.resize(p.unit.code_offset);
    code.insert(
        code.end(), machine->AddrAs<uint8_t>(0), machine->AddrAs<uint8_t>(0) + p.unit.code_size);
    bindings += p.refs.size() * 8;
    stats->code_bytes += p.unit.code_size;
    ++stats->units;
    pending.push_back(std::move(p));
    elf.Successors(pc, stop);
  }
  if (!flush()) return fail("final chunk emission failed");
  if (units.empty()) {
    // Deterministic for this input and configuration, e.g. a Dart AOT snapshot
    // that exports only data symbols. Only an explicit entry can change it.
    stats->no_entry_points = true;
    return fail("no supported ELF entry points; supply an entry virtual address");
  }
  std::sort(units.begin(), units.end(), [](const Unit& a, const Unit& b) {
    return a.file_offset < b.file_offset;
  });
  for (size_t i = 1; i < units.size(); ++i)
    if (units[i - 1].file_offset == units[i].file_offset)
      return fail("ambiguous ELF executable aliases");
  cursor = Align(cursor, 8);
  header.index_offset = cursor;
  header.units = units.size();
  Bytes index(reinterpret_cast<uint8_t*>(units.data()),
              reinterpret_cast<uint8_t*>(units.data()) + units.size() * sizeof(Unit));
  header.chunks_offset = cursor + index.size();
  header.chunks = chunks.size();
  index.insert(index.end(),
               reinterpret_cast<uint8_t*>(chunks.data()),
               reinterpret_cast<uint8_t*>(chunks.data()) + chunks.size() * sizeof(Chunk));
  header.index_hash = Digest(index);
  if (!append(index.data(), index.size())) return fail("index write failed");
  header.file_bytes = cursor;
  if (ftruncate(output_fd, cursor) || !WriteAt(output_fd, &header, sizeof(header), 0) ||
      fsync(output_fd))
    return fail("artifact commit failed");
  stats->chunks = chunks.size();
  stats->file_bytes = cursor;
  return true;
}
}  // namespace berberis
