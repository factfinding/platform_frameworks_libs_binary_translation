// Copyright (C) 2026 The Android Open Source Project
// SPDX-License-Identifier: Apache-2.0
#include "berberis/optimizing_translator/recovery_table.h"

#include <algorithm>
#include <cstring>

namespace berberis::opt {
namespace {
constexpr unsigned kHeaderBytes = 16;
constexpr unsigned kIndexEntryBytes = 8;
constexpr uint8_t kOwnHome = 0, kOtherHome = 1, kGpr = 2, kVector = 3, kSpill = 4, kConstant = 5,
                  kFlags = 6, kVectorLow = 7;

uint32_t Load32(const uint8_t* p) noexcept {
  uint32_t value;
  memcpy(&value, p, 4);
  return value;
}
uint64_t Load64(const uint8_t* p) noexcept {
  uint64_t value;
  memcpy(&value, p, 8);
  return value;
}

ValueLocation OwnHome(unsigned slot) {
  return {LocationKind::kHome, SlotType(slot), slot, {}};
}

bool SameLocation(const ValueLocation& a, const ValueLocation& b) {
  // A constant's index means nothing; the table does not keep it. A kFlags
  // location is all in its encoding. A vector register's `constant` is its
  // number of valid low bits (VectorLocationValue).
  if (a.kind != b.kind) return false;
  if (a.kind == LocationKind::kConstant || a.kind == LocationKind::kFlags)
    return a.constant == b.constant;
  return a.index == b.index && (a.kind != LocationKind::kVector || a.constant == b.constant);
}

class Writer {
 public:
  explicit Writer(std::vector<uint8_t>* out) : out_(out) {}
  void U8(uint8_t value) { out_->push_back(value); }
  void U32(uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) U8(value >> (8 * i));
  }
  void U64(uint64_t value) {
    for (unsigned i = 0; i < 8; ++i) U8(value >> (8 * i));
  }
  void Varint(uint64_t value) {
    for (; value >= 0x80; value >>= 7) U8(0x80 | (value & 0x7f));
    U8(value);
  }
  void Zigzag(int64_t value) { Varint((uint64_t(value) << 1) ^ uint64_t(value >> 63)); }
  // An operand of a kFlags location: an I64 value outside the slot list.
  void Operand(const ValueLocation& loc) {
    if (loc.kind == LocationKind::kHome) {
      U8(kOtherHome << 5);
      U8(loc.index);
    } else {
      Location(kStateSlots, loc);
    }
  }
  void Location(unsigned slot, const ValueLocation& loc) {
    switch (loc.kind) {
      case LocationKind::kHome:
        if (loc.index == slot) {
          U8(kOwnHome << 5);
        } else {
          U8(kOtherHome << 5);
          U8(loc.index);
        }
        break;
      case LocationKind::kGpr:
        U8(kGpr << 5 | loc.index);
        break;
      case LocationKind::kVector:
        if (loc.constant.low) {
          U8(kVectorLow << 5 | loc.index);
          U8(loc.constant.low);
        } else {
          U8(kVector << 5 | loc.index);
        }
        break;
      case LocationKind::kSpill:
        U8(kSpill << 5);
        Varint(loc.index);
        break;
      case LocationKind::kConstant:
        U8(kConstant << 5);
        U64(loc.constant.low);
        if (loc.type == Type::kV128) U64(loc.constant.high);
        break;
      case LocationKind::kFlags: {
        // Validated by the caller. Payload: operation, wide, result_form
        // and tagged as in the location's encoding; then a, b unless
        // logical, and the tag if tagged.
        FlagsOperands flags;
        DecodeFlagsLocation(loc, &flags);
        U8(kFlags << 5 | (loc.constant.high & 31));
        Operand(flags.a);
        if (flags.recipe.op != FlagsOp::kLogical) Operand(flags.b);
        if (flags.tagged) Operand(flags.tag);
        break;
      }
    }
  }

 private:
  std::vector<uint8_t>* out_;
};

class Reader {
 public:
  Reader(const uint8_t* begin, const uint8_t* end) : p_(begin), end_(end) {}
  bool ok() const { return ok_; }
  uint8_t U8() noexcept {
    if (p_ == end_) {
      ok_ = false;
      return 0;
    }
    return *p_++;
  }
  uint64_t U64() noexcept {
    if (end_ - p_ < 8) {
      ok_ = false;
      return 0;
    }
    const uint64_t value = Load64(p_);
    p_ += 8;
    return value;
  }
  uint64_t Varint() noexcept {
    uint64_t value = 0;
    for (unsigned shift = 0; shift < 64; shift += 7) {
      const uint8_t byte = U8();
      value |= uint64_t(byte & 0x7f) << shift;
      if (!(byte & 0x80)) return value;
    }
    ok_ = false;
    return 0;
  }
  uint64_t Zigzag() noexcept {
    const uint64_t value = Varint();
    return (value >> 1) ^ (0 - (value & 1));
  }
  // An operand of a kFlags location (Writer::Operand): any I64 location
  // except an own home and kFlags.
  bool Operand(uint32_t spill_bytes, ValueLocation* loc) noexcept {
    const uint8_t code = Peek() >> 5;
    if (code == kOwnHome || code == kFlags) return false;
    if (code != kOtherHome) return Location(kStateSlots, spill_bytes, loc);
    U8();
    const unsigned index = U8();
    *loc = {LocationKind::kHome, Type::kI64, index, {}};
    return ok_ && index < kStateSlots && SlotType(index) == Type::kI64;
  }
  // Decodes and validates a location for `slot`, as ValidateRecovery would.
  // kStateSlots stands for a kFlags operand: an I64 value without a home.
  bool Location(unsigned slot, uint32_t spill_bytes, ValueLocation* loc) noexcept {
    const Type type = slot == kStateSlots ? Type::kI64 : SlotType(slot);
    const uint8_t byte = U8();
    const unsigned payload = byte & 31;
    *loc = {LocationKind::kHome, type, slot, {}};
    switch (byte >> 5) {
      case kOwnHome:
        return ok_ && !payload && slot < kStateSlots;
      case kOtherHome: {
        if (payload) return false;
        const unsigned index = U8();
        loc->index = index;
        return ok_ && index < kStateSlots && SlotType(index) == type;
      }
      case kGpr:
        loc->kind = LocationKind::kGpr;
        loc->index = payload;
        return ok_ && type == Type::kI64;
      case kVector:
        loc->kind = LocationKind::kVector;
        loc->index = payload;
        return ok_;
      case kVectorLow: {
        const unsigned bits = U8();
        loc->kind = LocationKind::kVector;
        loc->index = payload;
        loc->constant.low = bits;
        return ok_ && type == Type::kV128 && (bits == 32 || bits == 64);
      }
      case kSpill: {
        if (payload) return false;
        const uint64_t offset = Varint();
        const unsigned bytes = type == Type::kV128 ? 16 : 8;
        loc->kind = LocationKind::kSpill;
        loc->index = static_cast<uint32_t>(offset);
        return ok_ && offset <= spill_bytes && bytes <= spill_bytes - offset;
      }
      case kConstant:
        if (payload) return false;
        loc->kind = LocationKind::kConstant;
        loc->index = 0;
        loc->constant.low = U64();
        if (type == Type::kV128) loc->constant.high = U64();
        return ok_;
      case kFlags: {
        if (slot != kNzcvSlot) return false;
        FlagsOperands flags;
        flags.recipe = {static_cast<FlagsOp>(payload & 3), bool(payload & 4), bool(payload & 8)};
        flags.tagged = payload & 16;
        if ((payload & 3) > 2 || !Operand(spill_bytes, &flags.a)) return false;
        if (flags.recipe.op != FlagsOp::kLogical && !Operand(spill_bytes, &flags.b)) return false;
        if (flags.tagged && !Operand(spill_bytes, &flags.tag)) return false;
        const auto encoded = FlagsLocation(flags);
        if (!encoded) return false;
        *loc = *encoded;
        return ok_;
      }
    }
    return false;
  }
  uint8_t Peek() noexcept {
    if (p_ == end_) {
      ok_ = false;
      return 0;
    }
    return *p_;
  }

 private:
  const uint8_t* p_;
  const uint8_t* end_;
  bool ok_ = true;
};

bool HeaderValid(std::span<const uint8_t> table,
                 uint32_t* records,
                 uint32_t* checkpoints) noexcept {
  if (table.size() < kHeaderBytes || Load32(table.data()) != kRecoveryTableMagic) return false;
  *records = Load32(table.data() + 4);
  *checkpoints = Load32(table.data() + 8);
  return *checkpoints == (uint64_t(*records) + kRecoveryCheckpoint - 1) / kRecoveryCheckpoint &&
         *checkpoints <= (table.size() - kHeaderBytes) / kIndexEntryBytes;
}
}  // namespace

bool EncodeRecoveryTable(std::span<const RecoveryTableEntry> entries,
                         RecoveryLayout layout,
                         std::vector<uint8_t>* out) {
  if (entries.size() > UINT32_MAX / 2) return false;
  std::vector<uint8_t> stream, index;
  Writer s(&stream), x(&index);
  std::array<ValueLocation, kStateSlots> previous;
  for (size_t i = 0; i < entries.size(); ++i) {
    const auto& e = entries[i];
    RecoveryRecord check;
    check.code_version = 1;
    check.host_begin = e.host_offset;
    check.host_end = e.host_offset + 4;
    check.guest_pc = static_cast<uint64_t>(e.guest_offset);
    check.slots = e.slots;
    if (e.host_offset > UINT32_MAX - 4 || (i && e.host_offset <= entries[i - 1].host_offset) ||
        !ValidateRecovery(check, layout) || stream.size() > UINT32_MAX)
      return false;
    if (i % kRecoveryCheckpoint == 0) {
      x.U32(e.host_offset);
      x.U32(static_cast<uint32_t>(stream.size()));
      for (unsigned slot = 0; slot < kStateSlots; ++slot) previous[slot] = OwnHome(slot);
      s.Varint(e.host_offset);
      s.Zigzag(e.guest_offset);
    } else {
      s.Varint(e.host_offset - entries[i - 1].host_offset);
      s.Zigzag(e.guest_offset - entries[i - 1].guest_offset);
    }
    unsigned changed = 0;
    for (unsigned slot = 0; slot < kStateSlots; ++slot)
      changed += !SameLocation(previous[slot], e.slots[slot]);
    s.Varint(changed);
    for (unsigned slot = 0; slot < kStateSlots; ++slot) {
      if (SameLocation(previous[slot], e.slots[slot])) continue;
      s.U8(slot);
      s.Location(slot, e.slots[slot]);
    }
    previous = e.slots;
  }
  Writer w(out);
  w.U32(kRecoveryTableMagic);
  w.U32(static_cast<uint32_t>(entries.size()));
  w.U32(static_cast<uint32_t>(index.size() / kIndexEntryBytes));
  w.U32(layout.spill_bytes);
  out->insert(out->end(), index.begin(), index.end());
  out->insert(out->end(), stream.begin(), stream.end());
  return true;
}

bool DecodeRecoveryTable(std::span<const uint8_t> table,
                         uint32_t host_offset,
                         RecoveryTableEntry* out) noexcept {
  uint32_t records, checkpoints;
  if (!HeaderValid(table, &records, &checkpoints) || !checkpoints) return false;
  const uint32_t spill_bytes = Load32(table.data() + 12);
  const uint8_t* index = table.data() + kHeaderBytes;
  const uint8_t* stream = index + size_t(checkpoints) * kIndexEntryBytes;
  const uint8_t* end = table.data() + table.size();
  // The last checkpoint at or before the offset.
  uint32_t lo = 0, hi = checkpoints;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo) / 2;
    if (Load32(index + size_t(mid) * kIndexEntryBytes) <= host_offset)
      lo = mid + 1;
    else
      hi = mid;
  }
  if (!lo) return false;
  const uint32_t checkpoint = lo - 1;
  const uint32_t stream_offset = Load32(index + size_t(checkpoint) * kIndexEntryBytes + 4);
  if (stream_offset > size_t(end - stream)) return false;
  Reader r(stream + stream_offset, end);
  for (unsigned slot = 0; slot < kStateSlots; ++slot) out->slots[slot] = OwnHome(slot);
  const uint32_t first = checkpoint * kRecoveryCheckpoint;
  const uint32_t last = std::min<uint64_t>(records, uint64_t(first) + kRecoveryCheckpoint);
  uint64_t host = 0, guest = 0;
  for (uint32_t i = first; i < last; ++i) {
    if (i == first) {
      host = r.Varint();
      guest = r.Zigzag();
    } else {
      const uint64_t step = r.Varint();
      if (!step) return false;
      host += step;
      guest += r.Zigzag();
    }
    const uint64_t changed = r.Varint();
    if (!r.ok() || host > UINT32_MAX || changed > kStateSlots) return false;
    for (uint64_t k = 0; k < changed; ++k) {
      const unsigned slot = r.U8();
      if (!r.ok() || slot >= kStateSlots || !r.Location(slot, spill_bytes, &out->slots[slot]))
        return false;
    }
    if (host == host_offset) {
      out->host_offset = host_offset;
      out->guest_offset = static_cast<int64_t>(guest);
      return guest % 4 == 0;
    }
    if (host > host_offset) return false;
  }
  return false;
}

bool ValidateRecoveryTail(std::span<const uint8_t> code, uint32_t tail_offset) noexcept {
  if (tail_offset % 4 || tail_offset < kRecoveryLinkBytes || tail_offset > code.size())
    return false;
  const uint8_t* link = code.data() + tail_offset - kRecoveryLinkBytes;
  const uint32_t table_offset = Load32(link), table_bytes = Load32(link + 4);
  if (Load32(link + 8) != tail_offset) return false;
  const uint32_t limit = tail_offset - kRecoveryLinkBytes;
  if (table_offset > limit || table_bytes > limit - table_offset) return false;
  uint32_t records, checkpoints;
  return HeaderValid(code.subspan(table_offset, table_bytes), &records, &checkpoints);
}

bool LookupRecoveryAtTail(uintptr_t tail, uintptr_t fault, RecoveryTableEntry* out) noexcept {
  if (tail < kRecoveryLinkBytes) return false;
  const auto* link = reinterpret_cast<const uint8_t*>(tail - kRecoveryLinkBytes);
  const uint32_t table_offset = Load32(link), table_bytes = Load32(link + 4),
                 tail_offset = Load32(link + 8);
  if (tail_offset < kRecoveryLinkBytes || tail < tail_offset) return false;
  const uintptr_t start = tail - tail_offset;
  const uint32_t limit = tail_offset - kRecoveryLinkBytes;
  if (fault < start || fault - start >= tail_offset || table_offset > limit ||
      table_bytes > limit - table_offset)
    return false;
  return DecodeRecoveryTable(
      std::span(reinterpret_cast<const uint8_t*>(start + table_offset), table_bytes),
      static_cast<uint32_t>(fault - start),
      out);
}
}  // namespace berberis::opt
