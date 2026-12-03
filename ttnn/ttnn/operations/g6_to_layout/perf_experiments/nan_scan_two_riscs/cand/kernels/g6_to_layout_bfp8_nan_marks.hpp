// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "g6_to_layout_block_walk.hpp"

// NaN rendering of a bfloat8_b input (packer_untilize, sharded_in_place), scanned by both data-movement
// RISCs (perf experiment nan_scan_two_riscs).
//
// The host decodes a bfp8 datum to NaN exactly when its group exponent is 0xFF, its 7-bit mantissa
// (hidden bit explicit) has bit 6 set, and a lower mantissa bit is set; its float32 -> bfloat16 cast
// then renders every such NaN as 0xFFFF, whatever the sign and payload. The unpack -> SrcA ->
// pack-untilize path turns those datums into +-inf, and no compute routing emits 0xFFFF. So the NaN
// datums of each tile-row are found by RISC loads on the bfp8 tiles and the writer stores 0xFFFF over
// them in the untilized row stage. Every other datum (inf, zeros, flushed values of a 0xFF group) is
// already bit-exact through the packer.
//
// Scan (SWAR): per tile, 16 exponent words, an exact per-byte 0xFF test
// (((x & 0x7F7F7F7F) + 0x01010101) & x & 0x80808080); per 0xFF group, one exact rejection
// ((d0 | d1 | d2 | d3) & 0x3F3F3F3F == 0: a NaN datum has a nonzero low 6 bits, while in a 0xFF group a finite
// datum is flushed to its sign bit and an inf is 0x40 / 0xC0), then the exact per-byte NaN test
// (((d & 0x7F7F7F7F) + 0x3F3F3F3F) & 0x80808080: bit 7 iff the low 7 bits >= 0x41). Carry-free per byte.
//
// Placement. A clean tile-row (no 0xFF exponent: one OR-reduce over its exponent words, the former fast path)
// costs NCRISC one record page with count 0, as before. A tile-row with a 0xFF group is shared:
//   interleaved (R3): NCRISC pushes a TOKEN page (a help request) before the tile-row's record page. BRISC,
//     which is otherwise only waiting for the untilize, finds the token at the front of cb_nan_marks and claims
//     tiles from the back while NCRISC claims from the front (claim words in the token, Dekker-style: claim
//     store, fence, then read the other side's claim). NCRISC always scans a tile it claimed; BRISC gives a
//     claimed tile back only when it then reads NCRISC's claim past it. So [0, n) U [m, cols) covers the
//     tile-row (a tile may be scanned twice, never missed). BRISC claims while the tile-row's untilize is
//     running and again after its rows are issued (they drain meanwhile).
//   sharded (R4): NCRISC scans alone (NAN_R4_SHARE: BRISC scans the back half of the core's first tile-row).
// Writer protocol (default): the marks never gate a write: rows go out, then a tile-row holding a NaN gets a
// write barrier, the patch, a fence and a rewrite of its live rows holding one. NAN_PBW: patch before write.
//
// Pages of cb_nan_marks (NCRISC -> BRISC; page size mirrored by the host, header NAN_MARKS_ROW_HEADER_BYTES):
//   token  : word 0 = NAN_TOKEN_TAG, 1 = the tile-row's tile 0 address, 2 = NCRISC's claim n (it scans every
//            tile < n), 3 = BRISC's claim m (it scans every tile >= m), 4 = per-tile 0xFF mask (bit j: tile j).
//            BRISC pops it as soon as it is done reading the tile-row's tiles (the reader's slot-reuse guard).
//   record : word 0 = NaN entries of NCRISC's tiles (NAN_LIST_OVERFLOW: more than the page holds, BRISC
//            rescans them), 1 = the tile-row's tile 0 address, 2 = NCRISC's tiles [0, word 2), entries from
//            byte 16: (stage row << 16) | stage column byte of each NaN datum.
//
// Knobs (experiment): NAN_PBW (patch before write), NAN_NO_DCACHE (scan without the data cache),
// NAN_NO_READAHEAD (the reader scans block b before issuing block b + 1's reads), NAN_NO_HELP (BRISC never
// scans on R3: the single-RISC reference with the same scan).

namespace g6_to_layout {

constexpr uint32_t BFP8_GROUPS_PER_TILE = 4 * FACE_HW;
constexpr uint32_t BFP8_GROUP_DATUMS = FACE_HW;
constexpr uint32_t BFP8_EXPONENT_BYTES = BFP8_GROUPS_PER_TILE;
constexpr uint32_t BFP8_TILE_BYTES = BFP8_EXPONENT_BYTES + TILE_HW * TILE_HW;
constexpr uint16_t HOST_NAN_BITS = 0xFFFF;
// Mirrored by the host (NAN_MARKS_ROW_HEADER_BYTES in the program descriptor).
constexpr uint32_t NAN_MARKS_ROW_HEADER_BYTES = 16;
constexpr uint32_t NAN_LIST_OVERFLOW = 0xFFFFFFFFu;
constexpr uint32_t NAN_TOKEN_TAG = 0xFFFFFFFEu;
// BRISC's own list (local data); a share with more NaN datums is rescanned at patch time.
constexpr uint32_t BRISC_NAN_LIST_CAP = 64;
// A token's per-tile mask is one word: tile-rows wider than this are not shared.
constexpr uint32_t MAX_SHARED_COLS = 32;

// BRISC helps on interleaved tile-rows of 2 .. MAX_SHARED_COLS tiles; a one-column regime (c43) compiles the
// help path out on both RISCs.
#if defined(NAN_NO_HELP)
constexpr bool NAN_HELP = false;
#else
constexpr bool NAN_HELP = Geometry::block_cols_tiles >= 2;
#endif

// R4 (sharded): BRISC scans the back half of the core's first tile-row only with NAN_R4_SHARE. Off by default:
// on a sharded input the untilize starts at once and BRISC is the bottleneck stage, so its share delayed the
// first writes (c48 2,979 -> 3,268 ns, c37 4,610 -> 4,749); NCRISC, idle otherwise, scans alone.
#if defined(NAN_R4_SHARE)
constexpr bool R4_SHARE = true;
#else
constexpr bool R4_SHARE = false;
#endif

namespace token {
constexpr uint32_t TAG = 0, TILES = 1, NC_CLAIM = 2, BR_CLAIM = 3, FF_MASK = 4;
}
namespace record {
constexpr uint32_t COUNT = 0, TILES = 1, NC_END = 2;
}

// Hardware fence plus compiler barrier: loads after it see stores / NoC writes completed before it.
FORCE_INLINE void l1_fence() { asm volatile("fence" ::: "memory"); }

// The scan runs with this RISC's L1 data cache on (Blackhole CSR 0x7c0 bit 3 clear; tt-metal keeps it off by
// default). The cache does not snoop NoC writes or the other RISC's stores, so it is invalidated (fence) when
// turned on and turned off (fence, bit 3 set) right after the scan's own loads; claims, CB and NoC steps run
// with it off. Measured: -5 % on c29s (5,289 -> 5,039 ns with the former placement).
FORCE_INLINE void scan_cache_on() {
#if !defined(NAN_NO_DCACHE)
    asm volatile(
        "li t1, 0x8\n"
        "csrrc zero, 0x7c0, t1\n"
        "fence\n" ::
            : "t1", "memory");
#endif
}
FORCE_INLINE void scan_cache_off() {
#if !defined(NAN_NO_DCACHE)
    asm volatile(
        "fence\n"
        "li t1, 0x8\n"
        "csrrs zero, 0x7c0, t1\n"
        "fence\n" ::
            : "t1", "memory");
#endif
}

// Nonzero iff some exponent byte of tiles [0, cols) of a tile-row is 0xFF (any width).
FORCE_INLINE uint32_t tiles_any_ff(uint32_t tiles, uint32_t cols) {
    uint32_t acc = 0;
    uint32_t tile = tiles;
    for (uint32_t j = 0; j < cols; ++j) {
        const auto e = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile);
#pragma GCC unroll 16
        for (uint32_t w = 0; w < BFP8_EXPONENT_BYTES / 4; ++w) {
            const uint32_t x = e[w];
            acc |= ((x & 0x7F7F7F7Fu) + 0x01010101u) & x;
        }
        tile += BFP8_TILE_BYTES;
    }
    return acc & 0x80808080u;
}

// Per-tile 0xFF mask of tiles [0, cols) of a tile-row, cols <= MAX_SHARED_COLS (bit j: tile j has a 0xFF exponent): one
// OR-reduce per tile over its 16 exponent words (independent non-volatile loads, no branch inside a tile).
FORCE_INLINE uint32_t tiles_ff_mask(uint32_t tiles, uint32_t cols) {
    uint32_t mask = 0;
    uint32_t tile = tiles;
    for (uint32_t j = 0; j < cols; ++j) {
        const auto e = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile);
        uint32_t acc = 0;
#pragma GCC unroll 16
        for (uint32_t w = 0; w < BFP8_EXPONENT_BYTES / 4; ++w) {
            const uint32_t x = e[w];
            acc |= ((x & 0x7F7F7F7Fu) + 0x01010101u) & x;
        }
        mask |= ((acc & 0x80808080u) != 0 ? 1u : 0u) << j;
        tile += BFP8_TILE_BYTES;
    }
    return mask;
}

// Rare path: emit the NaN datums of one datum word (v: bit 7 of each NaN byte; col: stage column of byte 0).
template <typename Emit>
FORCE_INLINE bool emit_word_nans(uint32_t v, uint32_t row, uint32_t col, Emit& emit) {
    while (v != 0) {
        const uint32_t low = v & (0u - v);
        v ^= low;
        const uint32_t b = (low > 0x80u) + (low > 0x8000u) + (low > 0x800000u);
        if (!emit(row, col + b * DATUM_BYTES)) {
            return false;
        }
    }
    return true;
}

// The 0xFF groups of one exponent word w (ff: bit 7 of byte b set iff group 4w + b has exponent 0xFF).
template <typename Emit>
FORCE_INLINE bool scan_ff_word(uint32_t tile, uint32_t j, uint32_t w, uint32_t ff, Emit& emit) {
    for (uint32_t b = 0; b < 4; ++b) {
        if ((ff & (0x80u << (8 * b))) == 0) {
            continue;
        }
        const uint32_t g = 4 * w + b;
        const auto d = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile + BFP8_EXPONENT_BYTES + g * BFP8_GROUP_DATUMS);
        if (((d[0] | d[1] | d[2] | d[3]) & 0x3F3F3F3Fu) == 0) {
            continue;
        }
        const uint32_t face = g >> 4;
        const uint32_t row = ((face >> 1) << 4) | (g & 15);
        const uint32_t col = j * TILE_ROW_BYTES + (face & 1) * FACE_ROW_BYTES;
        for (uint32_t k = 0; k < 4; ++k) {
            const uint32_t v = ((d[k] & 0x7F7F7F7Fu) + 0x3F3F3F3Fu) & 0x80808080u;
            if (v != 0 && !emit_word_nans(v, row, col + 4 * k * DATUM_BYTES, emit)) {
                return false;
            }
        }
    }
    return true;
}

// emit(stage row, stage column byte) for every NaN datum of tiles [j0, j1) of the tile-row whose tile 0 is at
// `tiles`; false as soon as emit refuses one.
template <typename Emit>
FORCE_INLINE bool scan_tile_row_nans(uint32_t tiles, uint32_t j0, uint32_t j1, Emit& emit) {
    uint32_t tile = tiles + j0 * BFP8_TILE_BYTES;
    for (uint32_t j = j0; j < j1; ++j, tile += BFP8_TILE_BYTES) {
        const auto e = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile);
        for (uint32_t q = 0; q < 4; ++q) {
            const uint32_t x0 = e[4 * q + 0], x1 = e[4 * q + 1], x2 = e[4 * q + 2], x3 = e[4 * q + 3];
            const uint32_t f0 = ((x0 & 0x7F7F7F7Fu) + 0x01010101u) & x0 & 0x80808080u;
            const uint32_t f1 = ((x1 & 0x7F7F7F7Fu) + 0x01010101u) & x1 & 0x80808080u;
            const uint32_t f2 = ((x2 & 0x7F7F7F7Fu) + 0x01010101u) & x2 & 0x80808080u;
            const uint32_t f3 = ((x3 & 0x7F7F7F7Fu) + 0x01010101u) & x3 & 0x80808080u;
            if ((f0 | f1 | f2 | f3) == 0) {
                continue;
            }
            if (f0 && !scan_ff_word(tile, j, 4 * q + 0, f0, emit)) {
                return false;
            }
            if (f1 && !scan_ff_word(tile, j, 4 * q + 1, f1, emit)) {
                return false;
            }
            if (f2 && !scan_ff_word(tile, j, 4 * q + 2, f2, emit)) {
                return false;
            }
            if (f3 && !scan_ff_word(tile, j, 4 * q + 3, f3, emit)) {
                return false;
            }
        }
    }
    return true;
}

// NCRISC's list (on its record page in L1).
struct NanList {
    volatile tt_l1_ptr uint32_t* entries;
    uint32_t cap;
    uint32_t count = 0;
    FORCE_INLINE bool operator()(uint32_t row, uint32_t col) {
        if (count == cap) {
            return false;
        }
        entries[count++] = (row << 16) | col;
        return true;
    }
};

// BRISC's list (local data).
struct LocalNanList {
    uint32_t* entries;
    uint32_t count = 0;
    FORCE_INLINE bool operator()(uint32_t row, uint32_t col) {
        if (count == BRISC_NAN_LIST_CAP) {
            return false;
        }
        entries[count++] = (row << 16) | col;
        return true;
    }
};

// Stores the host's NaN straight into the stage of one tile-row (fallback of an overflowed list).
struct NanPatch {
    uint32_t stage;
    uint32_t rows = 0;
    FORCE_INLINE bool operator()(uint32_t row, uint32_t col) {
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage + row * Geometry::stage_row_bytes + col) = HOST_NAN_BITS;
        rows |= 1u << row;
        return true;
    }
};

template <typename Ptr>
FORCE_INLINE uint32_t apply_nan_list(Ptr entries, uint32_t count, uint32_t stage) {
    uint32_t rows = 0;
    for (uint32_t n = 0; n < count; ++n) {
        const uint32_t e = entries[n];
        const uint32_t row = e >> 16;
        *reinterpret_cast<volatile tt_l1_ptr uint16_t*>(stage + row * Geometry::stage_row_bytes + (e & 0xFFFF)) =
            HOST_NAN_BITS;
        rows |= 1u << row;
    }
    return rows;
}

// Out-of-line scan body: the per-block loops of both kernels stay small (the RISC fetches instructions through
// a small cache; scan code inlined around the writer's row loop cost ~16 % on c43).
template <typename List>
inline __attribute__((noinline)) bool scan_tiles(uint32_t row_tiles, uint32_t j0, uint32_t j1, List& list) {
    scan_cache_on();
    const bool fits = scan_tile_row_nans(row_tiles, j0, j1, list);
    scan_cache_off();
    return fits;
}

// Writer: stores the host's NaN over a tile-row's NaN datums in its stage from NCRISC's record page (rescanning
// its tiles when its list overflowed) and BRISC's list (tiles [br_lo, br_hi)); returns the rows touched.
// (A record of a clean NCRISC share holds only its count; TILES / NC_END are read only on an overflow.)
template <bool out_of_line>
inline __attribute__((always_inline)) uint32_t patch_tile_row_marks_body(
    uint32_t page,
    const uint32_t* br_entries,
    uint32_t br_count,
    bool br_fits,
    uint32_t br_tiles,
    uint32_t br_lo,
    uint32_t br_hi,
    uint32_t tile_row_stage) {
    const auto header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
    const uint32_t nc_count = header[record::COUNT];
    uint32_t rows = 0;
    if (nc_count == NAN_LIST_OVERFLOW) {
        NanPatch patch{tile_row_stage};
        scan_tile_row_nans(header[record::TILES], 0, header[record::NC_END], patch);
        rows |= patch.rows;
    } else {
        rows |= apply_nan_list(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page + NAN_MARKS_ROW_HEADER_BYTES),
            nc_count,
            tile_row_stage);
    }
    if (!br_fits) {
        NanPatch patch{tile_row_stage};
        scan_tile_row_nans(br_tiles, br_lo, br_hi, patch);
        rows |= patch.rows;
    } else {
        rows |= apply_nan_list(br_entries, br_count, tile_row_stage);
    }
    // Drain the patch stores before the NoC reads the stage.
    l1_fence();
    return rows;
}
inline __attribute__((noinline, cold)) uint32_t patch_tile_row_marks(
    uint32_t page,
    const uint32_t* br_entries,
    uint32_t br_count,
    bool br_fits,
    uint32_t br_tiles,
    uint32_t br_lo,
    uint32_t br_hi,
    uint32_t tile_row_stage) {
    return patch_tile_row_marks_body<true>(page, br_entries, br_count, br_fits, br_tiles, br_lo, br_hi, tile_row_stage);
}

// Writer (BRISC) side of one tile-row's shared scan: its share [br_lo, br_hi), its list (br_count entries;
// br_fits false: overflowed, rescanned at patch time) and the token page while BRISC holds it.
struct BriscShare {
    uint32_t tok = 0;
    uint32_t row_tiles = 0;
    uint32_t ff = 0;
    uint32_t br_lo = 0;
    uint32_t br_hi = 0;
    uint32_t br_count = 0;
    bool br_fits = true;
    LocalNanList list;

    FORCE_INLINE void reset() {
        tok = 0;
        br_lo = br_hi = 0;
        br_count = 0;
        br_fits = true;
        list.count = 0;
    }
    FORCE_INLINE void take(uint32_t page, uint32_t cols) {
        const auto t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
        tok = page;
        row_tiles = t[token::TILES];
        ff = t[token::FF_MASK];
        br_lo = br_hi = cols;
    }
    // One claim from the back; false once BRISC met NCRISC.
    FORCE_INLINE bool claim() {
        if (br_lo == 0) {
            return false;
        }
        auto t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tok);
        const uint32_t j = br_lo - 1;
        if (t[token::NC_CLAIM] > j) {
            return false;
        }
        t[token::BR_CLAIM] = j;
        l1_fence();
        if (t[token::NC_CLAIM] > j) {
            return false;  // NCRISC claimed it too: it scans it
        }
        br_lo = j;
        // After an overflow the claims go on unscanned ([br_lo, br_hi) is rescanned at patch time).
        if (br_fits && ((ff >> j) & 1) != 0) {
            br_fits = scan_tiles(row_tiles, j, j + 1, list);
            br_count = list.count;
        }
        return true;
    }
    __attribute__((noinline)) void claim_all() {
        while (claim()) {
        }
    }
    // Claims until BRISC meets NCRISC or `cb` holds `pages` pages (the tile-row's untilize landed).
    __attribute__((noinline)) void claim_until(uint32_t cb, uint32_t pages) {
        while (!cb_pages_available_at_front(cb, pages) && claim()) {
        }
    }
};

}  // namespace g6_to_layout
