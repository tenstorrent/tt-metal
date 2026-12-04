// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// nan_scan_trisc: no dataflow API here, so the untilize compute (TRISC_0) can scan its share of the tiles.
#include "internal/risc_attribs.h"
#include "g6_to_layout_block_walk.hpp"

// NaN rendering of a bfloat8_b input (packer_untilize, sharded_in_place).
//
// The host decodes a bfp8 datum to NaN exactly when its group exponent is 0xFF, its 7-bit mantissa
// (hidden bit explicit) has bit 6 set, and a lower mantissa bit is set; its float32 -> bfloat16 cast
// then renders every such NaN as 0xFFFF, whatever the sign and payload. The unpack -> SrcA ->
// pack-untilize path turns those datums into +-inf, and no compute routing emits 0xFFFF. So the
// reader marks the NaN datums of each TILE-ROW on cb_nan_marks, and the writer stores 0xFFFF over
// them in the untilized row stage and writes the rows holding one again (g6_to_layout_staged_writer.cpp).
// Every other datum (inf, zeros, flushed values of a 0xFF group) is already bit-exact through the packer.
//
// Page of cb_nan_marks (one per live tile-row), mirrored by the host (NAN_MARKS_ROW_HEADER_BYTES,
// NAN_LIST_ENTRIES_PER_TILE, NAN_MARK_RECORD_BYTES in the program descriptor):
//   word 0       count: NaN datums listed (0: the tile-row holds none), or NAN_LIST_OVERFLOW
//   word 1       rows: bit r set iff row r of the tile-row holds a NaN datum
//   bytes 16..   list: up to NAN_LIST_ENTRIES_PER_TILE * block_cols_tiles uint16 byte offsets of the NaN
//                datums in the tile-row's row stage (the writer stores 0xFFFF at each)
//   then         block_cols_tiles NanMarks records (tile column j -> record j), written only when the list
//                overflows (a second pass over the tile-row), and then read instead of the list.
//
// Scan cost model (Blackhole NCRISC, measured with stage zones on c29s): an L1 word load issues every ~3
// cycles and its first use waits ~10; the hot scan is ~400 cycles per tile there (64 exponent bytes, then
// 16 datum bytes per 0xFF group). The RISC's L1 data cache (off by default, 4 x 16-B lines) streams slower
// than uncached loads, so it stays off. The text layout of the kernel moves its time by several percent
// (an out-of-line copy of the overflow pass slowed the reader by ~180 ns on c29s): keep the scan inline and
// its MarksOut in registers (never pass it by reference out of line).

namespace g6_to_layout {

// bfp8 tile: 64 exponent bytes (face-major, one per 16-datum face row), then 1024 datum bytes.
constexpr uint32_t BFP8_GROUPS_PER_TILE = 4 * FACE_HW;
constexpr uint32_t BFP8_GROUP_DATUMS = FACE_HW;
constexpr uint32_t BFP8_EXPONENT_BYTES = BFP8_GROUPS_PER_TILE;
constexpr uint16_t HOST_NAN_BITS = 0xFFFF;
// Mirrored by the host (program descriptor).
constexpr uint32_t NAN_MARKS_ROW_HEADER_BYTES = 16;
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

FORCE_INLINE volatile tt_l1_ptr uint32_t* header_of(uint32_t page) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
}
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

// Row (within its tile-row) and stage byte offset of group `group` of tile column `j`.
FORCE_INLINE uint32_t group_row(uint32_t group) { return ((group / FACE_HW) >> 1) * FACE_HW + group % FACE_HW; }
FORCE_INLINE uint32_t group_stage_offset(uint32_t j, uint32_t group) {
    return j * TILE_ROW_BYTES + group_row(group) * Geometry::stage_row_bytes + ((group / FACE_HW) & 1) * FACE_ROW_BYTES;
}

// What the reader gathers for one tile-row: the list of NaN stage offsets (until it would overflow) and
// the rows mask.
struct MarksOut {
    uint32_t page;
    uint32_t list;   // address of the next entry
    uint32_t limit;  // end of the list area
    uint32_t rows = 0;
    bool overflow = false;

    FORCE_INLINE void init(uint32_t marks_page) {
        page = marks_page;
        list = page_list(marks_page);
        limit = list + 2 * NAN_LIST_CAP;
        rows = 0;
        overflow = !NAN_LIST_ON;
    }
    FORCE_INLINE uint32_t count() const { return (list - page_list(page)) / 2; }
};

// Scan of one bfp8 tile (tile column j of its tile-row). Plain loads: the caller has fenced since the tile
// landed. Per quad of exponent words (16 groups = face q): one test for a 0xFF byte; a quad holding one
// builds its 0xFF-group bitmap (bit 8 * b + k <-> group 16 * q + 4 * k + b) and walks it. A 0xFF group
// whose 16 datums all have bits 0-5 clear (inf, zeros, flushed values) holds no NaN; any other gets the
// exact SWAR test (kept behind that filter).
// records = false: each NaN datum's stage offset goes to the list (face q, group gq of the face: row
// 16 * (q >> 1) + gq, columns 16 * (q & 1) + datum) and its row to the rows mask; nothing else is
// stored. records = true (list overflow pass): the tile's record (group bitmap + datum masks).
template <bool records>
FORCE_INLINE void scan_tile(uint32_t tile_addr, uint32_t j, NanMarksPtr rec, MarksOut& out) {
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

struct NoPoll {
    FORCE_INLINE void operator()() const {}
};

// Reader side: the `cols` tiles of one tile-row (tile j at row_tiles + j * tile_bytes) onto the page of
// `out` (list, then, if it overflowed, the same tiles again into their records) and the page header.
// `poll` runs after each tile.
template <typename Poll = NoPoll>
FORCE_INLINE void mark_tile_row_nans(uint32_t row_tiles, uint32_t cols, uint32_t tile_bytes, MarksOut& out, Poll poll) {
    asm volatile("" ::: "memory");
    NanMarksPtr records = row_records(out.page);
    uint32_t tile = row_tiles;
    for (uint32_t j = 0; j < cols; ++j) {
        scan_tile<false>(tile, j, records + j, out);
        tile += tile_bytes;
        poll();
    }
    if (out.overflow && out.rows != 0) {
        tile = row_tiles;
        for (uint32_t j = 0; j < cols; ++j) {
            scan_tile<true>(tile, j, records + j, out);
            tile += tile_bytes;
        }
    }
    auto header = header_of(out.page);
    header[1] = out.rows;
    header[0] = out.rows == 0 ? 0 : (out.overflow ? NAN_LIST_OVERFLOW : out.count());
}

// nan_scan_trisc: the TRISC share of a tile-row, tiles j in [j0, j1) (tile j at row_tiles + j * tile_bytes) onto
// its own page of cb_nan_marks_t (record of tile j at records + j - j0), then the page header.
FORCE_INLINE void mark_tile_row_nans_range(
    uint32_t row_tiles, uint32_t j0, uint32_t j1, uint32_t tile_bytes, MarksOut& out) {
    asm volatile("" ::: "memory");
    NanMarksPtr records = row_records(out.page) - j0;
    uint32_t tile = row_tiles + j0 * tile_bytes;
    for (uint32_t j = j0; j < j1; ++j) {
        scan_tile<false>(tile, j, records + j, out);
        tile += tile_bytes;
    }
    if (out.overflow && out.rows != 0) {
        tile = row_tiles + j0 * tile_bytes;
        for (uint32_t j = j0; j < j1; ++j) {
            scan_tile<true>(tile, j, records + j, out);
            tile += tile_bytes;
        }
    }
    auto header = header_of(out.page);
    header[1] = out.rows;
    header[0] = out.rows == 0 ? 0 : (out.overflow ? NAN_LIST_OVERFLOW : out.count());
}

// nan_scan_trisc mode 4: the reader folds TRISC_0's page of a tile-row (its columns [s, cols), list of absolute
// stage offsets) into its own page, so the writer reads one page per tile-row as before. Called with the
// reader's list end, rows and overflow of columns [0, s) by value (the hot scan keeps its MarksOut in
// registers). Any overflow (either side, or the joined list past the cap) rescans every column of the
// tile-row into records here: the tiles of the core's last block are never refilled.
inline __attribute__((noinline)) void merge_trisc_marks(
    uint32_t page,
    uint32_t list_end,
    uint32_t rows,
    bool overflow,
    uint32_t trisc_page,
    uint32_t row_tiles,
    uint32_t cols,
    uint32_t tile_bytes) {
    auto th = header_of(trisc_page);
    const uint32_t tcount = th[0];
    rows |= th[1];
    auto header = header_of(page);
    if (rows == 0) {
        header[1] = 0;
        header[0] = 0;
        return;
    }
    const uint32_t count = (list_end - page_list(page)) / 2;
    if (!overflow && tcount != NAN_LIST_OVERFLOW && count + tcount <= NAN_LIST_CAP) {
        auto src = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(page_list(trisc_page));
        auto dst = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(list_end);
        for (uint32_t k = 0; k < tcount; ++k) {
            dst[k] = src[k];
        }
        header[1] = rows;
        header[0] = count + tcount;
        return;
    }
    MarksOut o;
    o.init(page);
    NanMarksPtr records = row_records(page);
    uint32_t tile = row_tiles;
    for (uint32_t j = 0; j < cols; ++j) {
        scan_tile<true>(tile, j, records + j, o);
        tile += tile_bytes;
    }
    header[1] = rows;
    header[0] = NAN_LIST_OVERFLOW;
}

// Writer side: stores the host's NaN over every marked datum of a tile-row whose page header says
// count != 0 (the first `cols` records on overflow); returns the rows mask.
FORCE_INLINE uint32_t patch_tile_row(uint32_t marks_page, uint32_t cols, uint32_t tile_row_stage) {
    auto header = header_of(marks_page);
    const uint32_t count = header[0];
    if (count == NAN_LIST_OVERFLOW) {
        NanMarksPtr records = row_records(marks_page);
        for (uint32_t j = 0; j < cols; ++j) {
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
    } else {
        auto list = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(page_list(marks_page));
        for (uint32_t k = 0; k < count; ++k) {
            *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(tile_row_stage + list[k]) = HOST_NAN_BITS;
        }
    }
    return header[1];
}

}  // namespace g6_to_layout
