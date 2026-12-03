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
// them in the untilized row stage before (or after, NAN_WPR) that tile-row's rows leave L1.
//
// Placement: the scan of a tile-row is split between NCRISC (tiles [0, h)) and BRISC (tiles [h, cols))
// on the tile-rows `brisc_shares` names (default: the core's first tile-row, where BRISC would only wait
// for the first untilize); NCRISC scans every other tile-row whole. BRISC keeps its share's NaN list in
// its local memory; NCRISC hands its share's list to BRISC on one cb_nan_marks page per tile-row.
//
// Scan (SWAR, no per-byte loop): per tile, 16 exponent words, an exact per-byte 0xFF test
// (((x & 0x7F7F7F7F) + 0x01010101) & x & 0x80808080); per 0xFF group, its 4 datum words, an exact
// per-byte NaN test (((d & 0x7F7F7F7F) + 0x3F3F3F3F) & 0x80808080: bit 7 iff the low 7 bits >= 0x41,
// i.e. bit 6 and a lower bit set). Both tests are carry-free per byte. Only a group holding a NaN
// datum takes a per-datum path.
//
// Page of cb_nan_marks (NCRISC -> BRISC):
//   token page (interleaved, a block BRISC shares): word 1 = the block's tile-row 0 tile address. Pushed
//     right after the block's read barrier; BRISC scans its share from it, and pops it with the block's
//     record pages only when it is done with the block's tiles (the reader's slot-reuse guard).
//   record page (one per live tile-row): word 0 = NaN entries of NCRISC's share (NAN_LIST_OVERFLOW: more
//     than the page holds; BRISC rescans that share from the tiles), word 1 = the tile-row's tile address,
//     entries from byte 16: (stage row << 16) | stage column byte of each NaN datum.

// Recommended configuration (the default): dynamic split + read-ahead + data cache on during the scan,
// write / barrier / patch / rewrite (marks never gate a write). Knobs that select the other measured options:
//   NAN_STATIC        static split (NCRISC tiles [0, cols/2), BRISC the rest) on the tile-rows brisc_shares names
//     NAN_SPLIT_NONE / NAN_SPLIT_ALL / NAN_SPLIT_FIRST_BLOCK / NAN_BRISC_WHOLE: which tile-rows / how much
//   NAN_NO_READAHEAD  the reader scans block b before issuing block b + 1's reads
//   NAN_NO_DCACHE     the scan runs with the data cache off (tt-metal's default)
//   NAN_PBW           patch the stage before a tile-row's first write (its rows wait for the marks)
#if !defined(NAN_STATIC) && !defined(NAN_DYNAMIC)
#define NAN_DYNAMIC
#endif
#if !defined(NAN_NO_READAHEAD) && !defined(NAN_READAHEAD)
#define NAN_READAHEAD
#endif
#if !defined(NAN_NO_DCACHE) && !defined(NAN_DCACHE)
#define NAN_DCACHE
#endif
#if !defined(NAN_PBW) && !defined(NAN_WPR)
#define NAN_WPR
#endif

namespace g6_to_layout {

constexpr uint32_t BFP8_GROUPS_PER_TILE = 4 * FACE_HW;
constexpr uint32_t BFP8_GROUP_DATUMS = FACE_HW;
constexpr uint32_t BFP8_EXPONENT_BYTES = BFP8_GROUPS_PER_TILE;
constexpr uint32_t BFP8_TILE_BYTES = BFP8_EXPONENT_BYTES + TILE_HW * TILE_HW;
constexpr uint16_t HOST_NAN_BITS = 0xFFFF;
// Mirrored by the host (NAN_MARKS_ROW_HEADER_BYTES in the program descriptor).
constexpr uint32_t NAN_MARKS_ROW_HEADER_BYTES = 16;
constexpr uint32_t NAN_LIST_OVERFLOW = 0xFFFFFFFFu;
// BRISC's own share list (local memory); a share with more NaN datums is rescanned after the untilize.
constexpr uint32_t BRISC_NAN_LIST_CAP = 64;

// Placement policy (compile-time knobs of the experiment).
FORCE_INLINE bool brisc_shares(uint32_t block_index, uint32_t tile_row) {
#if defined(NAN_SPLIT_NONE)
    return false;
#elif defined(NAN_SPLIT_ALL)
    return true;
#elif defined(NAN_SPLIT_FIRST_BLOCK)
    return block_index == 0;
#else
    return block_index == 0 && tile_row == 0;
#endif
}
FORCE_INLINE bool brisc_shares_block(uint32_t block_index) {
#if defined(NAN_SPLIT_NONE)
    return false;
#elif defined(NAN_SPLIT_ALL)
    return true;
#else
    return block_index == 0;
#endif
}
// NAN_DYNAMIC (interleaved blocks): every block has a token page and each tile-row's tiles are claimed
// from both ends, NCRISC from the front, BRISC from the back, until the two meet; the claims are two words
// of the token page per tile-row (Dekker-style: a claim store, a fence, then the other side's claim is read):
//   word 2 + 2i: NCRISC's claim n (it scans every tile < n), word 3 + 2i: BRISC's claim m (it scans every
//   tile >= m, except the one tile it gives back when NCRISC claimed it concurrently, see brisc_claim).
// NCRISC always scans a tile it claimed; BRISC skips a tile it claimed only when it then reads NCRISC's claim
// past it (NCRISC scans it). So [0, n_end) U [m_end, cols) covers the tile-row; a tile may be scanned twice
// (patched twice), never missed.
#if defined(NAN_DYNAMIC)
constexpr bool NAN_DYNAMIC_SPLIT = true;
#else
constexpr bool NAN_DYNAMIC_SPLIT = false;
#endif
constexpr uint32_t TOKEN_CLAIMS_WORD = 2;
FORCE_INLINE bool dynamic_split(uint32_t marks_page_bytes) {
    return NAN_DYNAMIC_SPLIT && TOKEN_CLAIMS_WORD + 2 * Geometry::block_rows_tiles <= marks_page_bytes / 4;
}
// Interleaved: blocks with a token page. A one-column block is NCRISC's alone (nothing to split, and a token
// page per block would halve how far the reader runs ahead of the writer).
FORCE_INLINE bool token_block(uint32_t block_index, uint32_t marks_page_bytes, uint32_t cols) {
    return (dynamic_split(marks_page_bytes) && cols >= 2) || brisc_shares_block(block_index);
}

// Fast path (the former reader's): one OR-reduce of the exact-enough 0xFF test over every exponent word of
// tiles [j0, j1) (independent non-volatile loads, no branch); zero: no 0xFF group, so no NaN datum.
FORCE_INLINE uint32_t tiles_have_ff(uint32_t tiles, uint32_t j0, uint32_t j1) {
    uint32_t acc = 0;
    uint32_t tile = tiles + j0 * BFP8_TILE_BYTES;
    for (uint32_t j = j0; j < j1; ++j) {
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

// Tiles of a shared tile-row NCRISC scans (the first h); BRISC scans the rest.
FORCE_INLINE uint32_t nc_share_tiles(uint32_t cols) {
#if defined(NAN_BRISC_WHOLE)
    return 0;
#else
    return cols / 2;
#endif
}

// Hardware fence plus compiler barrier: loads after it see stores/NoC writes completed before it.
FORCE_INLINE void l1_fence() { asm volatile("fence" ::: "memory"); }

// NAN_DCACHE: the scan runs with this RISC's L1 data cache on (Blackhole CSR 0x7c0 bit 3 clear; tt-metal keeps
// it off by default). The cache does not snoop NoC writes, so it is invalidated (fence) when turned on and
// turned off (fence, bit 3 set) before any CB / NoC step: only the scan's own loads and list stores see it.
// An uncached RISC load from L1 costs ~20 cycles; a cache line holds several of the scan's words.
FORCE_INLINE void scan_cache_on() {
#if defined(NAN_DCACHE)
    asm volatile(
        "li t1, 0x8\n"
        "csrrc zero, 0x7c0, t1\n"
        "fence\n" ::
            : "t1", "memory");
#endif
}
FORCE_INLINE void scan_cache_off() {
#if defined(NAN_DCACHE)
    asm volatile(
        "fence\n"
        "li t1, 0x8\n"
        "csrrs zero, 0x7c0, t1\n"
        "fence\n" ::
            : "t1", "memory");
#endif
}

#if defined(NAN_COMPACT)
#define NAN_SCAN_INLINE __attribute__((noinline))
#else
#define NAN_SCAN_INLINE FORCE_INLINE
#endif

// Rare path: emit every NaN datum of group g (v: the per-byte NaN mask of its datum word k).
template <typename Emit>
FORCE_INLINE bool emit_word_nans(uint32_t v, uint32_t row, uint32_t col, Emit& emit) {
    // col: stage column byte of the word's datum 0; one bit 7 per NaN byte.
    while (v != 0) {
        const uint32_t low = v & (0u - v);  // lowest NaN byte's bit 7
        v ^= low;
        // byte index 0..3 of bit 7, 15, 23, 31.
        const uint32_t b = (low > 0x80u) + (low > 0x8000u) + (low > 0x800000u);
        if (!emit(row, col + b * DATUM_BYTES)) {
            return false;
        }
    }
    return true;
}

// The 0xFF groups of one exponent word w (ff: bit 7 of byte b set iff group 4w + b has exponent 0xFF).
template <typename Emit>
NAN_SCAN_INLINE bool scan_ff_word(uint32_t tile, uint32_t j, uint32_t w, uint32_t ff, Emit& emit) {
    for (uint32_t b = 0; b < 4; ++b) {
        if ((ff & (0x80u << (8 * b))) == 0) {
            continue;
        }
        const uint32_t g = 4 * w + b;
        const auto d = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile + BFP8_EXPONENT_BYTES + g * BFP8_GROUP_DATUMS);
#if !defined(NAN_NO_PRETEST)
        // Exact rejection: a NaN datum has a nonzero low 6 bits; in a 0xFF group every finite datum is
        // flushed to its sign bit and an inf is 0x40 / 0xC0, so most groups end here.
        if (((d[0] | d[1] | d[2] | d[3]) & 0x3F3F3F3Fu) == 0) {
            continue;
        }
#endif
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

// emit(stage row, stage column byte) for every NaN datum of tiles [j0, j1) of the tile-row whose tile 0
// is at `tiles`; false as soon as emit refuses one.
template <typename Emit>
NAN_SCAN_INLINE bool scan_tile_row_nans(uint32_t tiles, uint32_t j0, uint32_t j1, Emit& emit) {
    uint32_t tile = tiles + j0 * BFP8_TILE_BYTES;
    for (uint32_t j = j0; j < j1; ++j, tile += BFP8_TILE_BYTES) {
        const auto e = reinterpret_cast<const tt_l1_ptr uint32_t*>(tile);
#if defined(NAN_UNROLL)
#pragma GCC unroll 4
#endif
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

// Local-memory list (BRISC's own share).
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

// Applies `count` list entries to the stage of one tile-row; returns the rows touched (bit r: row r).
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

// Out-of-line scan / patch bodies: the reader's and writer's per-block loops stay small (the RISC fetches
// instructions through a small cache; inlined scan code around the writer's row loop costs ~16 % on c43).
inline __attribute__((noinline)) bool scan_tiles_listed(uint32_t row_tiles, uint32_t j0, uint32_t j1, NanList& list) {
    scan_cache_on();
    const bool fits = scan_tile_row_nans(row_tiles, j0, j1, list);
    scan_cache_off();
    return fits;
}
inline __attribute__((noinline)) bool scan_tiles_local(
    uint32_t row_tiles, uint32_t j0, uint32_t j1, LocalNanList& list) {
    scan_cache_on();
    const bool fits = scan_tile_row_nans(row_tiles, j0, j1, list);
    scan_cache_off();
    return fits;
}
// Writer: stores the host's NaN over tile-row i's NaN datums in its stage, from NCRISC's record page (its
// tiles [0, page[2]); rescanned when its list overflowed) and BRISC's list (tiles [br_lo, cols)); returns the
// rows touched (bit r: row r).
inline __attribute__((noinline)) uint32_t patch_tile_row_marks(
    uint32_t page,
    const uint32_t* br_entries,
    uint32_t br_count,
    bool br_fits,
    uint32_t br_lo,
    uint32_t cols,
    uint32_t tile_row_stage) {
    const auto header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page);
    const uint32_t nc_count = header[0];
    const uint32_t row_tiles = header[1];
    uint32_t rows = 0;
    if (nc_count == NAN_LIST_OVERFLOW) {
        NanPatch patch{tile_row_stage};
        scan_tile_row_nans(row_tiles, 0, header[2], patch);
        rows |= patch.rows;
    } else {
        rows |= apply_nan_list(
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page + NAN_MARKS_ROW_HEADER_BYTES),
            nc_count,
            tile_row_stage);
    }
    if (!br_fits) {
        NanPatch patch{tile_row_stage};
        scan_tile_row_nans(row_tiles, br_lo, cols, patch);
        rows |= patch.rows;
    } else {
        rows |= apply_nan_list(br_entries, br_count, tile_row_stage);
    }
    // Drain the patch stores before the NoC reads the stage.
    l1_fence();
    return rows;
}

// Address of the n-th page from the front of a CB the caller has waited on (wraps at the ring end).
FORCE_INLINE uint32_t cb_front_page(uint32_t cb, uint32_t n) {
    const auto& i = get_local_cb_interface(cb);
    uint32_t a = i.fifo_rd_ptr + n * i.fifo_page_size;
    if (a >= i.fifo_limit) {
        a -= i.fifo_size;
    }
    return a;
}

}  // namespace g6_to_layout
