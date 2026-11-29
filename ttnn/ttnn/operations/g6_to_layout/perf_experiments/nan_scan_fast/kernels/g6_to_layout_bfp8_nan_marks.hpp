// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_block_walk.hpp"

// NaN rendering of a bfloat8_b input (packer_untilize, sharded_in_place).
//
// The host decodes a bfp8 datum to NaN exactly when its group exponent is 0xFF, its 7-bit mantissa
// (hidden bit explicit) has bit 6 set, and a lower mantissa bit is set; its float32 -> bfloat16 cast
// then renders every such NaN as 0xFFFF, whatever the sign and payload. The unpack -> SrcA ->
// pack-untilize path turns those datums into +-inf, and no compute routing emits 0xFFFF. So the
// reader marks the NaN datums of each TILE-ROW on cb_nan_marks, and the writer stores 0xFFFF over
// them in the untilized row stage before (or, if the marks come late, after) that tile-row's rows
// leave L1. Every other datum (inf, zeros, flushed values of a 0xFF group) is already bit-exact
// through the packer.
//
// Page of cb_nan_marks (one per live tile-row), mirrored by the host (NAN_MARKS_ROW_HEADER_BYTES,
// NAN_LIST_ENTRIES_PER_TILE, NAN_MARK_RECORD_BYTES in the program descriptor):
//   word 0       count: NaN datums listed (0: the tile-row holds none), or NAN_LIST_OVERFLOW
//   word 1       rows: bit r set iff row r of the tile-row holds a NaN datum
//   bytes 16..   list: up to NAN_LIST_ENTRIES_PER_TILE * block_cols_tiles uint16 byte offsets of the
//                NaN datums in the tile-row's row stage (the writer stores 0xFFFF at each)
//   then         block_cols_tiles NanMarks records (tile column j -> record j): the fallback when the
//                list overflows. Each record's group bitmap is written for every scanned tile, its
//                datum masks only for its NaN groups.
//
// Scan cost model (Blackhole NCRISC, measured with stage zones on c29s): an L1 word load issues every
// ~3 cycles and its first use waits ~10; the RISC's L1 data cache (off by default) streams slower than
// uncached loads (4 x 16-B lines), so it stays off.

namespace g6_to_layout {

// bfp8 tile: 64 exponent bytes (face-major, one per 16-datum face row), then 1024 datum bytes.
constexpr uint32_t BFP8_GROUPS_PER_TILE = 4 * FACE_HW;
constexpr uint32_t BFP8_GROUP_DATUMS = FACE_HW;
constexpr uint32_t BFP8_EXPONENT_BYTES = BFP8_GROUPS_PER_TILE;
constexpr uint16_t HOST_NAN_BITS = 0xFFFF;
// Mirrored by the host (program descriptor).
constexpr uint32_t NAN_MARKS_ROW_HEADER_BYTES = 32;
// Header words. HDR_COUNT / HDR_ROWS: published with the page. Shared scan (NSF_STEAL), written while the
// tile-row is being scanned, each tagged with the tile-row's sequence number (1, 2, ... in the high half):
// HDR_RC: the reader claimed tiles [0, rc); HDR_WC: the writer claimed tiles [wc, cols); HDR_TILES: address
// of the tile-row's first tile. HDR_BUSY (ring slot 0 only): the writer is scanning a tile.
// (NSF_SPLIT, first tile-row only: HDR_RC / HDR_WC untagged, HDR_DONE.)
constexpr uint32_t HDR_COUNT = 0, HDR_ROWS = 1, HDR_RC = 2, HDR_WC = 3, HDR_DONE = 4, HDR_TILES = 4, HDR_BUSY = 5;
constexpr uint32_t SEQ_SHIFT = 16, CLAIM_MASK = 0xFFFF;
FORCE_INLINE uint32_t tile_row_seq(uint32_t n) { return n % 0xFFFFu + 1; }  // never 0 (= no tile-row)
constexpr uint32_t NAN_LIST_ENTRIES_PER_TILE = 16;
constexpr uint32_t NAN_LIST_OVERFLOW = 0xFFFFFFFFu;
constexpr uint32_t NAN_LIST_CAP = NAN_LIST_ENTRIES_PER_TILE * Geometry::block_cols_tiles;
// A list entry is a 16-bit offset into one tile-row's stage.
constexpr bool NAN_LIST_ON = Geometry::stage_tile_row_bytes <= 0x10000;

struct NanMarks {
    uint32_t groups[2];                     // bit g: group g of the tile holds a NaN datum
    uint16_t datums[BFP8_GROUPS_PER_TILE];  // bit 4 * b + k: datum 4 * k + b of the group is NaN
};
static_assert(sizeof(NanMarks) == 8 + 2 * BFP8_GROUPS_PER_TILE, "record size is mirrored by the host");

using NanMarksPtr = volatile tt_l1_ptr NanMarks*;

FORCE_INLINE uint32_t page_list(uint32_t marks_page) { return marks_page + NAN_MARKS_ROW_HEADER_BYTES; }
FORCE_INLINE NanMarksPtr row_records(uint32_t marks_page) {
    return reinterpret_cast<NanMarksPtr>(page_list(marks_page) + 2 * NAN_LIST_CAP);
}

// Zbb orc.b: each byte becomes 0xFF if it is nonzero, else 0x00.
FORCE_INLINE uint32_t orc_b(uint32_t w) {
    uint32_t r;
    asm("orc.b %0, %1" : "=r"(r) : "r"(w));
    return r;
}

// Bit 6 of each byte of `word` that decodes to NaN in a 0xFF group: bit 6 (hidden bit) set and a lower
// bit set (the add carries into bit 6 exactly when bits 0-5 are nonzero; no carry leaves the byte).
FORCE_INLINE uint32_t nan_datum_bits(uint32_t word) {
    return word & ((word & 0x3F3F3F3Fu) + 0x3F3F3F3Fu) & 0x40404040u;
}

// Datum index of record mask bit p (bit 4 * b + k <-> datum 4 * k + b).
FORCE_INLINE uint32_t mask_bit_datum(uint32_t p) { return 4 * (p & 3) + (p >> 2); }

// Stage byte offset (within its tile-row) of group `group` of tile column `j`; row of that group.
FORCE_INLINE uint32_t group_row(uint32_t group) { return ((group / FACE_HW) >> 1) * FACE_HW + group % FACE_HW; }
FORCE_INLINE uint32_t group_stage_offset(uint32_t j, uint32_t group) {
    return j * TILE_ROW_BYTES + group_row(group) * Geometry::stage_row_bytes + ((group / FACE_HW) & 1) * FACE_ROW_BYTES;
}

// What one scanner (the reader, or the writer for its share) gathers for one tile-row: the list of NaN
// stage offsets (until it would overflow) and the rows mask.
struct MarksOut {
    uint32_t page;
    uint32_t list;   // address of the next entry
    uint32_t limit;  // end of the list area
    uint32_t rows = 0;
    bool overflow = false;

    FORCE_INLINE void init(uint32_t marks_page, uint32_t list_addr, uint32_t list_entries) {
        page = marks_page;
        list = list_addr;
        limit = list_addr + 2 * list_entries;
        rows = 0;
        overflow = !NAN_LIST_ON;
    }
    FORCE_INLINE uint32_t count(uint32_t list_addr) const { return (list - list_addr) / 2; }
};

// NSF_DCACHE: the RISC's L1 data cache (4 x 16-B lines, write-through, off by default) is on only inside a
// tile's scan, where every load is of the tile itself (16-B line fills: 4x fewer L1 transactions); it is
// invalidated when switched on, and nothing polled is loaded while it is on.
FORCE_INLINE void tile_cache_on() {
#if defined(NSF_DCACHE)
    asm volatile("" ::: "memory");
    set_l1_data_cache<true>();
    invalidate_l1_cache();
    asm volatile("" ::: "memory");
#endif
}
FORCE_INLINE void tile_cache_off() {
#if defined(NSF_DCACHE)
    asm volatile("" ::: "memory");
    set_l1_data_cache<false>();
    asm volatile("" ::: "memory");
#endif
}

// Fast scan of one bfp8 tile (tile column j of its tile-row). Plain loads: the caller has fenced since the
// tile landed. Per quad of exponent words (16 groups = face q): one test for a 0xFF byte; a quad holding
// one builds its 0xFF-group bitmap (bit 8 * b + k <-> group 16 * q + 4 * k + b) and walks it. A 0xFF
// group whose 16 datums all have bits 0-5 clear (inf, zeros, flushed values) holds no NaN; any other gets
// the exact SWAR test (kept behind the filter).
// records = false: each NaN datum's stage offset goes to the list (face q, group gq of the face: row
// 16 * (q >> 1) + gq, columns 16 * (q & 1) + datum), and the row to the rows mask; nothing else is
// stored. records = true (list overflow fallback): the tile's record (group bitmap + datum masks).
template <bool records>
FORCE_INLINE void scan_tile_body(uint32_t tile_addr, uint32_t j, NanMarksPtr rec, MarksOut& out) {
    const auto exps = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile_addr);
    const auto datums = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile_addr + BFP8_EXPONENT_BYTES);
    uint32_t groups[2] = {0, 0};
    const uint32_t tile_offset = j * TILE_ROW_BYTES;
#pragma GCC unroll 4
    for (uint32_t q = 0; q < 4; ++q) {
        // Byte 0x00 where the exponent is 0xFF.
        const uint32_t o0 = orc_b(~exps[4 * q + 0]);
        const uint32_t o1 = orc_b(~exps[4 * q + 1]);
        const uint32_t o2 = orc_b(~exps[4 * q + 2]);
        const uint32_t o3 = orc_b(~exps[4 * q + 3]);
        if (__builtin_expect((o0 & o1 & o2 & o3) == 0xFFFFFFFFu, 1)) {
            continue;
        }
        // Bit 8 * b + k set iff exponent byte b of word k is 0xFF.
        uint32_t ff =
            ~((o0 & 0x01010101u) | (o1 & 0x02020202u) | (o2 & 0x04040404u) | (o3 & 0x08080808u)) & 0x0F0F0F0Fu;
#if defined(NSF_ABL_EXP_ONLY)
        asm volatile("" : "+r"(ff));
        continue;
#endif
        uint32_t half = 0;
        do {
            const uint32_t p = __builtin_ctz(ff);
            ff &= ff - 1;
            const uint32_t gq = 4 * (p & 7) + (p >> 3);  // group within the face
            const tt_l1_ptr uint32_t* d = datums + 4 * (16 * q + gq);
            uint32_t w0 = d[0], w1 = d[1], w2 = d[2], w3 = d[3];
            if (__builtin_expect(((w0 | w1 | w2 | w3) & 0x3F3F3F3Fu) == 0, 1)) {
                continue;
            }
            // Keep the exact test behind the filter (the compiler would otherwise hoist it).
            asm volatile("" : "+r"(w0), "+r"(w1), "+r"(w2), "+r"(w3));
#if defined(NSF_ABL_NO_NAN)
            continue;
#endif
            // Bit 8 * b + k: datum 4 * k + b of the group is NaN.
            uint32_t m = (nan_datum_bits(w0) >> 6) | (nan_datum_bits(w1) >> 5) | (nan_datum_bits(w2) >> 4) |
                         (nan_datum_bits(w3) >> 3);
            if (m == 0) {
                continue;
            }
            if constexpr (records) {
                // Fold bytes 1 and 3 onto bits 4-7 / 20-23, then the upper half onto 8-15: bit 4 * b + k.
                const uint32_t x = (m | (m >> 4)) & 0x00FF00FFu;
                rec->datums[16 * q + gq] = (x | (x >> 8)) & 0xFFFFu;
                half |= 1u << gq;
            } else {
                const uint32_t row = FACE_HW * (q >> 1) + gq;
                out.rows |= 1u << row;
                const uint32_t base = tile_offset + row * Geometry::stage_row_bytes + (q & 1) * FACE_ROW_BYTES;
                if (out.list + 2 * __builtin_popcount(m) > out.limit) {
                    out.overflow = true;
                }
                if (!out.overflow) {
                    uint32_t entry = out.list;
                    do {
                        const uint32_t pb = __builtin_ctz(m);
                        m &= m - 1;
                        const uint32_t c = 4 * (pb & 7) + (pb >> 3);
                        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(entry) = base + c * DATUM_BYTES;
                        entry += 2;
                    } while (m != 0);
                    out.list = entry;
                }
            }
        } while (ff != 0);
        if constexpr (records) {
            groups[q >> 1] |= half << (16 * (q & 1));
        }
    }
    if constexpr (records) {
        rec->groups[0] = groups[0];
        rec->groups[1] = groups[1];
    }
}

// One NaN group (face q, group gq of the face, datum words w0..w3 with some low bits set): exact test,
// then the list / rows (or the record).
template <bool records>
FORCE_INLINE void nan_group(
    uint32_t q,
    uint32_t gq,
    uint32_t w0,
    uint32_t w1,
    uint32_t w2,
    uint32_t w3,
    uint32_t tile_offset,
    NanMarksPtr rec,
    MarksOut& out,
    uint32_t& half) {
    uint32_t m =
        (nan_datum_bits(w0) >> 6) | (nan_datum_bits(w1) >> 5) | (nan_datum_bits(w2) >> 4) | (nan_datum_bits(w3) >> 3);
    if (m == 0) {
        return;
    }
    if constexpr (records) {
        const uint32_t x = (m | (m >> 4)) & 0x00FF00FFu;
        rec->datums[16 * q + gq] = (x | (x >> 8)) & 0xFFFFu;
        half |= 1u << gq;
    } else {
        const uint32_t row = FACE_HW * (q >> 1) + gq;
        out.rows |= 1u << row;
        const uint32_t base = tile_offset + row * Geometry::stage_row_bytes + (q & 1) * FACE_ROW_BYTES;
        if (out.list + 2 * __builtin_popcount(m) > out.limit) {
            out.overflow = true;
        }
        if (!out.overflow) {
            uint32_t entry = out.list;
            do {
                const uint32_t pb = __builtin_ctz(m);
                m &= m - 1;
                *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(entry) =
                    base + (4 * (pb & 7) + (pb >> 3)) * DATUM_BYTES;
                entry += 2;
            } while (m != 0);
            out.list = entry;
        }
    }
}

// The 0xFF groups of face q (bitmap ff, bit 8 * b + k <-> group 4 * k + b), the next group's words loaded
// before the current one is tested.
template <bool records>
FORCE_INLINE void face_groups(
    uint32_t q,
    uint32_t ff,
    const tt_l1_ptr uint32_t* face_datums,
    uint32_t tile_offset,
    NanMarksPtr rec,
    MarksOut& out,
    uint32_t& half) {
    uint32_t p = __builtin_ctz(ff);
    ff &= ff - 1;
    uint32_t gq = 4 * (p & 7) + (p >> 3);
    const tt_l1_ptr uint32_t* d = face_datums + 4 * gq;
    uint32_t w0 = d[0], w1 = d[1], w2 = d[2], w3 = d[3];
    while (true) {
        const bool more = ff != 0;
        uint32_t gn = 0, n0 = 0, n1 = 0, n2 = 0, n3 = 0;
        if (more) {
            const uint32_t pn = __builtin_ctz(ff);
            ff &= ff - 1;
            gn = 4 * (pn & 7) + (pn >> 3);
            const tt_l1_ptr uint32_t* dn = face_datums + 4 * gn;
            n0 = dn[0];
            n1 = dn[1];
            n2 = dn[2];
            n3 = dn[3];
        }
        if (__builtin_expect(((w0 | w1 | w2 | w3) & 0x3F3F3F3Fu) != 0, 0)) {
            asm volatile("" : "+r"(w0), "+r"(w1), "+r"(w2), "+r"(w3));
            nan_group<records>(q, gq, w0, w1, w2, w3, tile_offset, rec, out, half);
        }
        if (!more) {
            break;
        }
        gq = gn;
        w0 = n0;
        w1 = n1;
        w2 = n2;
        w3 = n3;
    }
}

// Scan v6: exponent words two quads at a time (8 loads in flight), group words prefetched.
template <bool records>
FORCE_INLINE void scan_tile_body6(uint32_t tile_addr, uint32_t j, NanMarksPtr rec, MarksOut& out) {
    const auto exps = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile_addr);
    const auto datums = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile_addr + BFP8_EXPONENT_BYTES);
    uint32_t groups[2] = {0, 0};
    const uint32_t tile_offset = j * TILE_ROW_BYTES;
#pragma GCC unroll 2
    for (uint32_t h = 0; h < 2; ++h) {
        const uint32_t e0 = exps[8 * h + 0], e1 = exps[8 * h + 1], e2 = exps[8 * h + 2], e3 = exps[8 * h + 3];
        const uint32_t e4 = exps[8 * h + 4], e5 = exps[8 * h + 5], e6 = exps[8 * h + 6], e7 = exps[8 * h + 7];
        const uint32_t o0 = orc_b(~e0), o1 = orc_b(~e1), o2 = orc_b(~e2), o3 = orc_b(~e3);
        const uint32_t o4 = orc_b(~e4), o5 = orc_b(~e5), o6 = orc_b(~e6), o7 = orc_b(~e7);
        const uint32_t a = o0 & o1 & o2 & o3;
        const uint32_t b = o4 & o5 & o6 & o7;
        if (__builtin_expect((a & b) == 0xFFFFFFFFu, 1)) {
            continue;
        }
        uint32_t half = 0;
        if (a != 0xFFFFFFFFu) {
            const uint32_t ff =
                ~((o0 & 0x01010101u) | (o1 & 0x02020202u) | (o2 & 0x04040404u) | (o3 & 0x08080808u)) & 0x0F0F0F0Fu;
            face_groups<records>(2 * h, ff, datums + 4 * 16 * (2 * h), tile_offset, rec, out, half);
        }
        if (b != 0xFFFFFFFFu) {
            uint32_t half1 = 0;
            const uint32_t ff =
                ~((o4 & 0x01010101u) | (o5 & 0x02020202u) | (o6 & 0x04040404u) | (o7 & 0x08080808u)) & 0x0F0F0F0Fu;
            face_groups<records>(2 * h + 1, ff, datums + 4 * 16 * (2 * h + 1), tile_offset, rec, out, half1);
            half |= half1 << 16;
        }
        if constexpr (records) {
            groups[h] = half;
        }
    }
    if constexpr (records) {
        rec->groups[0] = groups[0];
        rec->groups[1] = groups[1];
    }
}

template <bool records>
#if defined(NSF_SCAN_NOINLINE)
__attribute__((noinline)) void scan_tile(uint32_t tile_addr, uint32_t j, NanMarksPtr rec, MarksOut& out) {
#else
FORCE_INLINE void scan_tile(uint32_t tile_addr, uint32_t j, NanMarksPtr rec, MarksOut& out) {
#endif
    tile_cache_on();
#if defined(NSF_SCAN6)
    scan_tile_body6<records>(tile_addr, j, rec, out);
#else
    scan_tile_body<records>(tile_addr, j, rec, out);
#endif
    tile_cache_off();
}

struct NoPoll {
    FORCE_INLINE void operator()() const {}
};

// Tiles [first, last) of one tile-row (tile j at row_tiles + j * tile_bytes) into `out` (list mode, then,
// if the list overflowed, the same tiles again into their records); `poll` runs after each tile.
template <typename Poll = NoPoll>
FORCE_INLINE void scan_tiles(
    uint32_t row_tiles, uint32_t first, uint32_t last, uint32_t tile_bytes, MarksOut& out, Poll poll = Poll{}) {
    asm volatile("" ::: "memory");
    NanMarksPtr records = row_records(out.page);
    uint32_t tile = row_tiles + first * tile_bytes;
    for (uint32_t j = first; j < last; ++j) {
        scan_tile<false>(tile, j, records + j, out);
        tile += tile_bytes;
        poll();
    }
    if (out.overflow && out.rows != 0) {
        tile = row_tiles + first * tile_bytes;
        for (uint32_t j = first; j < last; ++j) {
            scan_tile<true>(tile, j, records + j, out);
            tile += tile_bytes;
        }
    }
}

// Reader side: publishes `out` in its page header (after the list and records are in place).
FORCE_INLINE void publish_marks(const MarksOut& out) {
    auto header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out.page);
    header[HDR_ROWS] = out.rows;
    header[HDR_COUNT] = out.rows == 0 ? 0 : (out.overflow ? NAN_LIST_OVERFLOW : out.count(page_list(out.page)));
}

FORCE_INLINE volatile tt_l1_ptr uint32_t* header_of(uint32_t page) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
}

// Split scan of tile-row 0 (NSF_SPLIT). Tile t is scanned by the reader if it claimed it, else by the
// writer: the reader claims t only after reading wc > t (and then always scans it); the writer stores
// wc = t, fences, and scans t unless it reads rc > t. A tile neither claims is impossible: the reader stops
// at r only on reading wc <= r, i.e. after the writer stored wc = t for every t >= r, and each such store
// was followed (after the fence) by a read of rc <= t (the reader never claimed t) -> the writer scanned it.
// Both may scan one tile (identical results).
// Shared scan of one tile-row (NSF_STEAL). Tile t is scanned by the reader if it claimed it, else by the
// writer: the reader claims t only after reading wc > t (and then always scans it); the writer stores
// wc = t, fences, and scans t unless it reads rc > t. A tile neither claims is impossible: the reader stops
// at r only on reading wc <= r, i.e. after the writer stored wc = t for every t >= r, each store followed
// (after the fence) by a read of rc <= t (the reader never claimed t), so the writer scanned it. Both may
// scan one tile (identical results). Returns the reader's tiles [0, r).
template <typename Poll = NoPoll>
FORCE_INLINE uint32_t reader_shared_scan(
    uint32_t row_tiles, uint32_t cols, uint32_t tile_bytes, MarksOut& out, uint32_t seq, Poll poll = Poll{}) {
    auto header = header_of(out.page);
    const uint32_t tag = seq << SEQ_SHIFT;
    header[HDR_TILES] = row_tiles;
    header[HDR_WC] = tag | CLAIM_MASK;
    header[HDR_RC] = tag;  // open: the writer may claim from here on
    asm volatile("" ::: "memory");
    NanMarksPtr records = row_records(out.page);
    uint32_t tile = row_tiles;
    uint32_t r = 0;
    for (; r < cols; ++r) {
        if ((header[HDR_WC] & CLAIM_MASK) <= r) {
            break;
        }
        header[HDR_RC] = tag | (r + 1);
        scan_tile<false>(tile, r, records + r, out);
        tile += tile_bytes;
        poll();
    }
    if (out.overflow && out.rows != 0) {
        tile = row_tiles;
        for (uint32_t j = 0; j < r; ++j) {
            scan_tile<true>(tile, j, records + j, out);
            tile += tile_bytes;
        }
    }
    return r;
}

template <typename Poll = NoPoll>
FORCE_INLINE uint32_t reader_claim_scan(
    uint32_t row_tiles, uint32_t cols, uint32_t tile_bytes, MarksOut& out, uint32_t page0, Poll poll = Poll{}) {
    auto header = header_of(page0);
    asm volatile("" ::: "memory");
    NanMarksPtr records = row_records(out.page);
    uint32_t tile = row_tiles;
    uint32_t r = 0;
    for (; r < cols; ++r) {
        if (header[HDR_WC] <= r) {
            break;
        }
        header[HDR_RC] = r + 1;
        scan_tile<false>(tile, r, records + r, out);
        tile += tile_bytes;
        poll();
    }
    if (out.overflow && out.rows != 0) {
        tile = row_tiles;
        for (uint32_t j = 0; j < r; ++j) {
            scan_tile<true>(tile, j, records + j, out);
            tile += tile_bytes;
        }
    }
    return r;
}

// Writer side: stores the host's NaN over every marked datum of tiles [first, last) of a tile-row from
// their records.
FORCE_INLINE void patch_from_records(uint32_t marks_page, uint32_t first, uint32_t last, uint32_t tile_row_stage) {
    NanMarksPtr records = row_records(marks_page);
    for (uint32_t j = first; j < last; ++j) {
        NanMarksPtr marks = records + j;
        for (uint32_t half = 0; half < 2; ++half) {
            uint32_t groups = marks->groups[half];
            while (groups != 0) {
                const uint32_t group = 32 * half + __builtin_ctz(groups);
                groups &= groups - 1;
                const uint32_t row_addr = tile_row_stage + group_stage_offset(j, group);
                uint32_t datums = marks->datums[group];
                while (datums != 0) {
                    const uint32_t c = mask_bit_datum(__builtin_ctz(datums));
                    datums &= datums - 1;
                    *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(row_addr + c * DATUM_BYTES) = HOST_NAN_BITS;
                }
            }
        }
    }
}

// Writer side: stores 0xFFFF at each of `count` listed stage offsets.
FORCE_INLINE void patch_from_list(uint32_t list_addr, uint32_t count, uint32_t tile_row_stage) {
    auto list = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list_addr);
    for (uint32_t k = 0; k < count; ++k) {
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_row_stage + list[k]) = HOST_NAN_BITS;
    }
}

// Writer side: patches the tile-row whose page header says count != 0 (tiles [first, last) of the
// records on overflow); returns the rows mask.
FORCE_INLINE uint32_t patch_tile_row(uint32_t marks_page, uint32_t first, uint32_t last, uint32_t tile_row_stage) {
    auto header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(marks_page);
    const uint32_t count = header[0];
    if (count == NAN_LIST_OVERFLOW) {
        patch_from_records(marks_page, first, last, tile_row_stage);
    } else {
        patch_from_list(page_list(marks_page), count, tile_row_stage);
    }
    return header[1];
}

}  // namespace g6_to_layout
