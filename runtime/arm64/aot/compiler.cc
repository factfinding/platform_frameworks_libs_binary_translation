// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include <elf.h>
#include <poll.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <optional>
#include <set>
#include <thread>

#include "berberis/lite_translator/shared_fp_helper.h"
#include "format.h"
#include "function_units.h"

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
  std::optional<Elf64_Phdr> eh_frame_hdr;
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
  // The address of range-relative file `offset` in an executable segment.
  std::optional<uint64_t> Address(uint64_t offset) const {
    for (const auto& s : executable)
      if (offset >= s.p_offset && offset - s.p_offset < s.p_filesz)
        return s.p_vaddr + (offset - s.p_offset);
    return {};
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
      if (p.p_type == PT_GNU_EH_FRAME && Range(p.p_offset, p.p_filesz, bytes.size()))
        eh_frame_hdr = p;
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
  // Functions from the .eh_frame_hdr search table (one per function with
  // unwind information; stripping keeps it), sorted and inside executable
  // segments, with the end of each from its FDE's pc_range (0 when the FDE
  // cannot be read). Only the common table encoding is read: a datarel|sdata4
  // table with a udata4 count. Anything else yields no functions.
  struct FunctionTable {
    std::vector<uint64_t> starts, ends;
  };
  FunctionTable Functions() const {
    FunctionTable table;
    if (!eh_frame_hdr || eh_frame_hdr->p_filesz < 12) return table;
    const uint8_t* h = bytes.data() + eh_frame_hdr->p_offset;
    const uint8_t version = h[0], pointer = h[1], count_encoding = h[2], encoding = h[3];
    if (version != 1 || count_encoding != 0x03 || encoding != 0x3b) return table;
    const uint64_t pointer_bytes = (pointer & 0x0f) == 0x03 || (pointer & 0x0f) == 0x0b ? 4 : 8;
    if (pointer == 0xff || eh_frame_hdr->p_filesz < 4 + pointer_bytes + 4) return table;
    uint32_t count;
    memcpy(&count, h + 4 + pointer_bytes, 4);
    const uint64_t at = 4 + pointer_bytes + 4;
    if (count > (eh_frame_hdr->p_filesz - at) / 8) return table;
    std::vector<std::pair<uint64_t, uint64_t>> found;
    std::map<uint64_t, std::optional<uint8_t>> cies;  // CIE -> FDE pointer encoding
    for (uint64_t i = 0; i < count; ++i) {
      int32_t initial, fde;
      memcpy(&initial, h + at + i * 8, 4);
      memcpy(&fde, h + at + i * 8 + 4, 4);
      const uint64_t pc = eh_frame_hdr->p_vaddr + int64_t{initial};
      uint64_t offset, remaining;
      if (!(pc & 3) && Locate(pc, &offset, &remaining))
        found.push_back({pc, FunctionEnd(pc, eh_frame_hdr->p_vaddr + int64_t{fde}, &cies)});
    }
    std::sort(found.begin(), found.end());
    for (const auto& [start, end] : found) {
      if (!table.starts.empty() && table.starts.back() == start) {
        table.ends.back() = std::max(table.ends.back(), end);
        continue;
      }
      table.starts.push_back(start);
      table.ends.push_back(end);
    }
    return table;
  }
  // Bytes of a DWARF EH pointer of `encoding` (DW_EH_PE_*), 0 if variable.
  static unsigned PointerBytes(uint8_t encoding) {
    switch (encoding & 0x0f) {
      case 0x00:  // absptr
      case 0x04:  // udata8
      case 0x0c:  // sdata8
        return 8;
      case 0x02:  // udata2
      case 0x0a:  // sdata2
        return 2;
      case 0x03:  // udata4
      case 0x0b:  // sdata4
        return 4;
    }
    return 0;
  }
  // The FDE pointer encoding of the CIE at `cie`: its augmentation's 'R', or
  // absptr without augmentation data.
  std::optional<uint8_t> FdeEncoding(uint64_t cie) const {
    uint32_t length, id;
    if (!Read(cie, &length) || length < 8 || length == 0xffffffff || !Read(cie + 4, &id) || id)
      return std::nullopt;
    const uint64_t end = cie + 4 + length;
    uint64_t at = cie + 8;
    auto byte = [&](uint8_t* value) { return at < end && Read(at++, value); };
    auto leb = [&]() {
      for (uint8_t b, n = 0; n < 10 && byte(&b); ++n)
        if (!(b & 0x80)) return true;
      return false;
    };
    uint8_t cie_version;
    if (!byte(&cie_version) || (cie_version != 1 && cie_version != 3)) return std::nullopt;
    char augmentation[8];
    unsigned size = 0;
    for (uint8_t c;;) {
      if (!byte(&c)) return std::nullopt;
      if (!c) break;
      if (size == sizeof(augmentation)) return std::nullopt;
      augmentation[size++] = c;
    }
    uint8_t ignored;
    if (!leb() || !leb() || !(cie_version == 1 ? byte(&ignored) : leb())) return std::nullopt;
    if (!size) return 0x00;
    if (augmentation[0] != 'z' || !leb()) return std::nullopt;
    for (unsigned k = 1; k < size; ++k) {
      uint8_t e;
      switch (augmentation[k]) {
        case 'R':
          return byte(&e) ? std::optional<uint8_t>(e) : std::nullopt;
        case 'L':
          if (!byte(&e)) return std::nullopt;
          break;
        case 'P':
          if (!byte(&e) || !PointerBytes(e) || (e & 0x70) == 0x50) return std::nullopt;
          at += PointerBytes(e);
          break;
        case 'S':
        case 'B':
          break;
        default:
          return std::nullopt;
      }
    }
    return 0x00;
  }
  // End of the function at `pc` from the pc_range of its FDE at `fde`, or 0.
  uint64_t FunctionEnd(uint64_t pc,
                       uint64_t fde,
                       std::map<uint64_t, std::optional<uint8_t>>* cies) const {
    uint32_t length, cie_pointer;
    if (!Read(fde, &length) || length < 8 || length == 0xffffffff || !Read(fde + 4, &cie_pointer) ||
        !cie_pointer || cie_pointer > fde + 4)
      return 0;
    auto [cie, fresh] = cies->try_emplace(fde + 4 - cie_pointer);
    if (fresh) cie->second = FdeEncoding(cie->first);
    const unsigned size = cie->second ? PointerBytes(*cie->second) : 0;
    // pc_begin, then pc_range in the same format without application.
    if (!size || 4 + 2 * size > length) return 0;
    uint64_t range = 0;
    const uint64_t field = fde + 8 + size;
    bool ok = false;
    if (size == 2) {
      uint16_t v;
      ok = Read(field, &v);
      range = v;
    } else if (size == 4) {
      uint32_t v;
      ok = Read(field, &v);
      range = v;
    } else {
      ok = Read(field, &range);
    }
    // At most a unit's 128 KiB times a generous factor: larger is corrupt.
    return ok && range && range % 4 == 0 && range <= (uint64_t{1} << 26) ? pc + range : 0;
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
  // Version 2: (guest offset, host offset) of each entry, the first at 0.
  std::vector<std::pair<uint32_t, uint32_t>> entries;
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
  const bool function_units = params.enable_aot_function_units;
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
  // Version 2 entries, by unit file offset (units never share one).
  std::map<uint64_t, std::vector<std::pair<uint32_t, uint32_t>>> unit_entries;
  // Appends the compiled unit at `pc` (file `offset`, `window` source bytes,
  // executed up to `stop`). Returns false only for an emission failure.
  auto add_unit = [&](uint64_t pc,
                      uint64_t offset,
                      uint32_t window,
                      uint64_t stop,
                      MachineCode* machine) -> bool {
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
      return true;
    }
    if (function_units) {
      if (machine->entry_points().empty()) p.entries.push_back({0, 0});
      for (const auto& e : machine->entry_points())
        p.entries.push_back({e.guest_offset, e.host_offset});
      unit_entries[offset] = p.entries;
    }
    if (Align(code.size(), 64) + p.unit.code_size > options.chunk_bytes ||
        bindings + p.refs.size() * 8 > 256 * 1024 * 1024) {
      if (!flush()) return false;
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
    stats->guest_bytes += p.unit.guest_size;
    ++stats->units;
    pending.push_back(std::move(p));
    return true;
  };
  std::set<uint64_t> visited;
  uint64_t polled = 0;
  auto cancelled = [&](bool now = false) {
    // A unit takes about a millisecond; checking every 16 bounds the delay.
    if (options.cancel_fd < 0 || (!now && ++polled % 16)) return false;
    pollfd cancel{options.cancel_fd, POLLIN, 0};
    return poll(&cancel, 1, 0) > 0;
  };
  if (!function_units) {
    while (!elf.pending.empty()) {
      if (cancelled()) return fail("cancelled");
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
      if (!add_unit(pc, offset, window, stop, machine.get())) return fail("chunk emission failed");
      elf.Successors(pc, stop);
    }
  } else {
    // Version 2: each root's whole function, bounded by the .eh_frame_hdr
    // function starts (without them, by region_bytes), compiled as
    // function-level units; its branch and call targets become new roots.
    // A larger range with a profile compiles just the functions that contain
    // its offsets (and explicit entries), without following their successors.
    const auto functions = elf.Functions();
    uint64_t executable_bytes = 0;
    for (const auto& s : elf.executable) executable_bytes += s.p_filesz;
    const bool complete = executable_bytes <= options.complete_function_bytes;
    const bool profiled = !complete && !options.profile_offsets.empty();
    if (complete)
      for (uint64_t f : functions.starts) elf.Seed(f);
    if (profiled) {
      elf.pending.clear();
      for (uint64_t pc : options.entry_vaddrs)
        if (pc) elf.Seed(pc);
      for (uint64_t offset : options.profile_offsets)
        if (offset >= options.source_range.offset)
          if (auto pc = elf.Address(offset - options.source_range.offset)) elf.Seed(*pc);
    }
    // Plan every function window first. A window depends only on the function
    // table, the windows planned before it and their statically decoded
    // successors, never on compiled code, so this is the sequential order.
    struct Window {
      uint64_t start, end, offset;
    };
    std::vector<Window> windows;
    std::map<uint64_t, uint64_t> compiled;  // Function windows planned: start -> end.
    auto inside = [&](uint64_t pc) {
      auto it = compiled.upper_bound(pc);
      return it != compiled.begin() && pc < std::prev(it)->second;
    };
    while (!elf.pending.empty()) {
      if (cancelled()) return fail("cancelled");
      uint64_t pc = *elf.pending.begin();
      elf.pending.erase(elf.pending.begin());
      if (inside(pc)) continue;
      uint64_t start = pc, end = 0, limit = 0;
      const auto& starts = functions.starts;
      auto next = std::upper_bound(starts.begin(), starts.end(), pc);
      if (next != starts.begin()) {
        const size_t i = std::prev(next) - starts.begin();
        // Code past the end of a function's FDE (PLT stubs, code without
        // unwind information) is not part of it: merged into its window, a
        // PLT stub entered for every library call imported and wrote back
        // all of the function's registers.
        if (!functions.ends[i] || pc < functions.ends[i]) {
          start = starts[i];
          limit = functions.ends[i];
        }
      }
      if (inside(start)) start = pc;  // A function piece not reached before.
      uint64_t offset, remaining;
      if (!elf.Locate(start, &offset, &remaining)) continue;
      if (next != starts.end())
        end = std::min<uint64_t>(*next, start + (remaining & ~uint64_t{3}));
      else
        end = start + std::min<uint64_t>(remaining & ~uint64_t{3}, options.region_bytes);
      if (limit) end = std::min(end, limit);
      // Never into a window planned before.
      if (auto later = compiled.upper_bound(start); later != compiled.end())
        end = std::min(end, later->first);
      if (end <= start) continue;
      compiled[start] = end;
      windows.push_back({start, end, offset});
      if (!profiled) elf.Successors(start, end);
    }
    // Compile the windows in batches on compile_threads threads and append the
    // units in window order. Which FP helpers are shared depends on the order
    // units are compiled in, so every window of a batch starts from the plan of
    // the batches before it, and their additions join the plan in window order
    // afterwards: the artifact depends on the batch size, not the thread count.
    constexpr size_t kBatch = 64;
    const size_t threads = std::clamp(options.compile_threads, 1u, 64u);
    struct Compiled {
      FpHelperSharingContext sharing;
      std::vector<FunctionUnit> units;
    };
    for (size_t first = 0; first < windows.size(); first += kBatch) {
      if (cancelled(true)) return fail("cancelled");
      const size_t count = std::min(kBatch, windows.size() - first);
      std::vector<Compiled> batch(count);
      std::atomic<size_t> next{0};
      auto work = [&] {
        for (;;) {
          const size_t i = next.fetch_add(1, std::memory_order_relaxed);
          if (i >= count) return;
          const auto& w = windows[first + i];
          batch[i].sharing = fp_sharing;
          auto local = params;
          local.fp_helper_sharing_context = &batch[i].sharing;
          local.source =
              GuestCodeView{w.start, std::span(input).subspan(w.offset, w.end - w.start)};
          local.symbolic_references = true;
          local.diagnostics = options.diagnostics;
          FunctionUnitStats unit_stats;
          batch[i].units = CompileFunctionUnits(w.start, w.end, local, &unit_stats);
        }
      };
      std::vector<std::thread> helpers;
      for (size_t t = 1; t < std::min(threads, count); ++t) helpers.emplace_back(work);
      work();
      for (auto& helper : helpers) helper.join();
      const size_t planned = fp_sharing.entries.size();
      for (size_t i = 0; i < count; ++i) {
        const auto& w = windows[first + i];
        for (size_t e = planned; e < batch[i].sharing.entries.size(); ++e) {
          const auto& entry = batch[i].sharing.entries[e];
          if (fp_sharing.entries.size() < kFpPlanningEntries &&
              std::none_of(fp_sharing.entries.begin(),
                           fp_sharing.entries.end(),
                           [&](const auto& known) { return known.key == entry.key; }))
            fp_sharing.entries.push_back(entry);
        }
        if (batch[i].units.empty()) ++stats->rejected;
        for (auto& u : batch[i].units) {
          if (!u.code->install_size()) continue;
          const uint64_t kept = stats->units;
          if (!add_unit(
                  u.start, w.offset + (u.start - w.start), u.end - u.start, u.end, u.code.get()))
            return fail("chunk emission failed");
          if (u.diagnostics && stats->units > kept) options.diagnostics->Add(*u.diagnostics);
        }
      }
    }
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
  std::vector<Entry> entries;
  if (function_units) {
    for (uint32_t i = 0; i < units.size(); ++i)
      for (auto [guest, host] : unit_entries.at(units[i].file_offset))
        entries.push_back({units[i].file_offset + guest, i, host});
    for (size_t i = 1; i < entries.size(); ++i)
      if (entries[i - 1].file_offset >= entries[i].file_offset)
        return fail("overlapping function units");
    header.magic = kMagic2;
    header.entries = entries.size();
  }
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
  index.insert(index.end(),
               reinterpret_cast<uint8_t*>(entries.data()),
               reinterpret_cast<uint8_t*>(entries.data()) + entries.size() * sizeof(Entry));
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
