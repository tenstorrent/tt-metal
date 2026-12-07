// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_triu tile classifier, shared by reader and writer so both classify every tile of a
// core's cyclic list identically (push count == wait count by construction; slots are
// list positions, so push/pop are always the nominal block_tiles).
//
//   keep(i, j) = (j - i >= d)
//   delta      = 32*tc - 32*tr - d            (int32)
//   keep  tile : delta >= 31                  (every element kept)
//   zero  tile : delta <= -32                 (every element zeroed)
//   edge  tile : otherwise; in-tile row r zeroes its first z(r) = clamp(r - delta, 0, 32) elements
//
// The cursor walks a core's list t = first + m * stride without divisions: (tr, tc) of t is
// advanced by (stride / Wt, stride % Wt) with one carry, and tr wraps at Ht so a batched
// (folded-leading-dim) flat index gives every matrix the same mask.

#pragma once

#include <stdint.h>

#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"

namespace g6_triu {

constexpr uint32_t TILE_DIM = 32;

enum class TileClass : uint8_t { Keep, Edge, Zero };

struct TileCursor {
    uint32_t t;   // flat output tile index (= interleaved page id)
    uint32_t tr;  // tile row within its matrix
    uint32_t tc;  // tile column

    FORCE_INLINE int32_t delta(int32_t d) const {
        return static_cast<int32_t>(TILE_DIM * tc) - static_cast<int32_t>(TILE_DIM * tr) - d;
    }
};

FORCE_INLINE TileClass classify(int32_t delta) {
    if (delta >= static_cast<int32_t>(TILE_DIM) - 1) {
        return TileClass::Keep;
    }
    if (delta <= -static_cast<int32_t>(TILE_DIM)) {
        return TileClass::Zero;
    }
    return TileClass::Edge;
}

template <uint32_t Wt, uint32_t Ht, uint32_t stride>
FORCE_INLINE TileCursor make_cursor(uint32_t first_tile) {
    const uint32_t row = first_tile / Wt;
    return TileCursor{first_tile, row % Ht, first_tile - row * Wt};
}

template <uint32_t Wt, uint32_t Ht, uint32_t stride>
FORCE_INLINE void advance(TileCursor& c) {
    constexpr uint32_t row_step = stride / Wt;
    constexpr uint32_t col_step = stride % Wt;
    c.t += stride;
    c.tc += col_step;
    c.tr += row_step;
    if (c.tc >= Wt) {
        c.tc -= Wt;
        c.tr += 1;
    }
    while (c.tr >= Ht) {
        c.tr -= Ht;
    }
}

// R3 bank-staggered walk. A core visits its list positions m = rot, rot+1, ..., core_tiles-1, 0, ..., rot-1
// (rot is a per-core runtime arg computed once on the host, 0 = the plain R2 order). With a contiguous
// assignment whose per-core run divides the DRAM bank count (c1: 4 tiles, 8 banks) every core would otherwise
// open its walk on the same couple of banks; rotating each core's start spreads the grid's concurrent
// requests over all banks. Both kernels walk with the same Walk, so their ownership counters still agree.
struct Walk : TileCursor {
    uint32_t to_wrap;  // steps left before the walk jumps back to list position 0
    uint32_t first;    // flat tile index of list position 0
};

template <uint32_t Wt, uint32_t Ht, uint32_t stride>
FORCE_INLINE Walk make_walk(uint32_t first_tile, uint32_t rot, uint32_t core_tiles) {
    return Walk{make_cursor<Wt, Ht, stride>(first_tile + rot * stride), core_tiles - rot, first_tile};
}

template <uint32_t Wt, uint32_t Ht, uint32_t stride>
FORCE_INLINE void advance(Walk& w) {
    if (--w.to_wrap == 0) {
        static_cast<TileCursor&>(w) = make_cursor<Wt, Ht, stride>(w.first);
        w.to_wrap = 0xFFFFFFFFu;  // at most one wrap per walk
    } else {
        advance<Wt, Ht, stride>(static_cast<TileCursor&>(w));
    }
}

// R2 cross-RISC write ownership. Within each class stream (zero tiles, keep/edge tiles) of a core's
// list, the i-th tile of that class is written by the reader iff reader_owns<num, den>(i); both kernels walk
// the same list in the same order and keep the same per-class counters, so they agree on every owner.
// num/den spreads the reader's share evenly (Bresenham): num = 0 -> writer writes all (Phase 0 / R1 path),
// num = den -> reader writes all.
template <uint32_t num, uint32_t den>
FORCE_INLINE bool reader_owns(uint32_t i) {
    static_assert(den > 0 && num <= den, "reader share must be num/den with 0 <= num <= den");
    if constexpr (num == 0) {
        return false;
    } else if constexpr (num == den) {
        return true;
    } else {
        return ((i + 1) * num) / den != (i * num) / den;
    }
}

// Edge-mask placement (host knob EDGE_MASK_RISC): Reader = the reader clears every edge tile after its read
// barrier, before the push; Owner = the RISC that writes an edge tile clears it just before writing it;
// Split = every edge tile is cut in two: the reader clears in-tile rows [0, 16) (faces 0-1, the first half
// page) and writes that half on NoC0, the writer clears rows [16, 32) (faces 2-3) and writes the second half
// on NoC1. The halves are disjoint in L1 and in DRAM, so the two RISCs need no extra hand-off. Edge tiles do
// not take part in the keep/edge write share under Split (they are always halved).
enum class EdgeMask : uint32_t { Reader = 0, Owner = 1, Split = 2 };

// Does tile class `cls` advance the keep/edge write-share counter? (Split edge tiles are halved, not owned.)
template <EdgeMask edge_mask>
FORCE_INLINE bool in_nz_share(TileClass cls) {
    if constexpr (edge_mask == EdgeMask::Split) {
        return cls == TileClass::Keep;
    } else {
        return cls != TileClass::Zero;
    }
}

constexpr uint32_t FACE_DIM = 16;

// R4 element formats. A 32x32 tile page = data_offset bytes of shared exponents (block-float formats:
// bfloat8_b / bfloat4_b carry one exponent byte per face row, 64 B) followed by 4 faces of 16x16 elements of
// elem_bits each (32: float32 / int32 / uint32, 16: bfloat16, 8: bfloat8_b mantissa+sign, 4: bfloat4_b).
// An element is zeroed by clearing its data bits: for block-float formats a zero sign+mantissa is +0.0 whatever
// the shared exponent, so kept elements are never touched (bit copy) for every format.
template <uint32_t ElemBits, uint32_t DataOffset>
struct TileFmt {
    static_assert(ElemBits == 4 || ElemBits == 8 || ElemBits == 16 || ElemBits == 32, "unsupported element width");
    static constexpr uint32_t elem_bits = ElemBits;
    static constexpr uint32_t data_offset = DataOffset;
    static constexpr uint32_t face_row_bytes = FACE_DIM * ElemBits / 8;
    static constexpr uint32_t face_bytes = FACE_DIM * face_row_bytes;
    static constexpr uint32_t page_bytes = DataOffset + 4 * face_bytes;
    static constexpr bool block_float = DataOffset != 0;
};

// Zero the first z (<= 16) elements of one face row at row_base.
template <typename Fmt>
FORCE_INLINE void zero_face_row_prefix(uint32_t row_base, uint32_t z) {
    if constexpr (Fmt::elem_bits == 4) {
        dataflow_kernel_lib::fill_l1_range<1>(row_base, z / 2, 0);
        if (z & 1) {
            // element 2k sits in the low nibble of byte k
            volatile uint8_t* b = reinterpret_cast<volatile uint8_t*>(row_base + z / 2);
            *b = *b & 0xF0;
        }
    } else {
        constexpr uint32_t eb = Fmt::elem_bits / 8;
        dataflow_kernel_lib::fill_l1_range<eb>(row_base, z * eb, 0);
    }
}

// Zero the first z(r) = clamp(r - delta, 0, 32) elements of every row r in [r_begin, r_end) of one tile.
// Faces: 0 = rows 0-15 / cols 0-15, 1 = rows 0-15 / cols 16-31, 2 = rows 16-31 / cols 0-15, 3 = rows 16-31 / cols
// 16-31.
template <typename Fmt, uint32_t r_begin = 0, uint32_t r_end = TILE_DIM>
FORCE_INLINE void mask_edge_tile(uint32_t tile_addr, int32_t delta) {
    for (uint32_t r = r_begin; r < r_end; ++r) {
        int32_t z = static_cast<int32_t>(r) - delta;
        if (z <= 0) {
            continue;
        }
        const uint32_t zu = z >= static_cast<int32_t>(TILE_DIM) ? TILE_DIM : static_cast<uint32_t>(z);
        const uint32_t row_face = r < FACE_DIM ? 0 : 2;
        const uint32_t row_base =
            tile_addr + Fmt::data_offset + row_face * Fmt::face_bytes + (r % FACE_DIM) * Fmt::face_row_bytes;
        zero_face_row_prefix<Fmt>(row_base, zu < FACE_DIM ? zu : FACE_DIM);
        if (zu > FACE_DIM) {
            zero_face_row_prefix<Fmt>(row_base + Fmt::face_bytes, zu - FACE_DIM);
        }
    }
}

// R4 row-split mask (stock's int32 wrap of i + diagonal, see g6_triu.py): zero every element of in-tile rows
// [0, nrows), keep the rest.
template <typename Fmt>
FORCE_INLINE void mask_rows_tile(uint32_t tile_addr, uint32_t nrows) {
    for (uint32_t r = 0; r < nrows; ++r) {
        const uint32_t row_face = r < FACE_DIM ? 0 : 2;
        const uint32_t row_base =
            tile_addr + Fmt::data_offset + row_face * Fmt::face_bytes + (r % FACE_DIM) * Fmt::face_row_bytes;
        zero_face_row_prefix<Fmt>(row_base, FACE_DIM);
        zero_face_row_prefix<Fmt>(row_base + Fmt::face_bytes, FACE_DIM);
    }
}

// Split edge store (EdgeMask::Split): one RISC's half of an edge tile = face row `fr` (0: in-tile rows 0-15,
// faces 0-1, the reader's; 1: rows 16-31, faces 2-3, the writer's). Per face: fully zero -> its bytes come
// from the core-local zero page (no RISC-V stores); fully kept -> written as read; otherwise its zeroed row
// prefixes are cleared with RISC-V stores first. Same-source neighbours coalesce into one half-page write.
//   element (r, c) zeroed  <=>  c - r + delta < 0
FORCE_INLINE bool face_all_zero(uint32_t fr, uint32_t fc, int32_t delta) {
    return static_cast<int32_t>(FACE_DIM * fc + FACE_DIM - 1) - static_cast<int32_t>(FACE_DIM * fr) + delta < 0;
}

template <typename Fmt>
FORCE_INLINE void mask_face(uint32_t tile_addr, uint32_t fr, uint32_t fc, int32_t delta) {
    const uint32_t face_base = tile_addr + Fmt::data_offset + (2 * fr + fc) * Fmt::face_bytes;
    for (uint32_t rr = 0; rr < FACE_DIM; ++rr) {
        // zeroed cols of this face row: clamp(r - delta - 16*fc, 0, 16)
        const int32_t z = static_cast<int32_t>(FACE_DIM * fr + rr) - delta - static_cast<int32_t>(FACE_DIM * fc);
        if (z <= 0) {
            continue;
        }
        const uint32_t zu = z >= static_cast<int32_t>(FACE_DIM) ? FACE_DIM : static_cast<uint32_t>(z);
        zero_face_row_prefix<Fmt>(face_base + rr * Fmt::face_row_bytes, zu);
    }
}

// Split halves are contiguous byte ranges only without an exponent section: the host never selects Split for a
// block-float format (g6_triu_program_descriptor.compute_plan).
template <typename Fmt, uint32_t fr, typename Accessor>
FORCE_INLINE void store_edge_half(
    uint32_t slot, int32_t delta, uint32_t zero_page_addr, const Accessor& out, uint32_t page_id) {
    if constexpr (!Fmt::block_float) {  // never instantiated for block-float plans (host)
        constexpr uint32_t face_bytes = Fmt::face_bytes;
        constexpr uint32_t half_off = fr * 2 * face_bytes;
        const bool z0 = face_all_zero(fr, 0, delta);
        const bool z1 = face_all_zero(fr, 1, delta);
        if (!z0) {
            mask_face<Fmt>(slot, fr, 0, delta);
        }
        if (!z1) {
            mask_face<Fmt>(slot, fr, 1, delta);
        }
        if (z0 == z1) {
            const uint32_t src = z0 ? zero_page_addr : slot + half_off;
            noc_async_write(src, out.get_noc_addr(page_id, half_off), 2 * face_bytes);
        } else {
            noc_async_write(z0 ? zero_page_addr : slot + half_off, out.get_noc_addr(page_id, half_off), face_bytes);
            noc_async_write(
                z1 ? zero_page_addr : slot + half_off + face_bytes,
                out.get_noc_addr(page_id, half_off + face_bytes),
                face_bytes);
        }
    }
}

// R4 row-split classification (only compiled into the plan variant the host selects for stock's int32 wrap):
// rows with global in-matrix index >= split are kept whole, rows below are zeroed whole (the diagonal itself
// zeroes everything in that regime). Returns a delta that classify() maps to Keep / Zero / Edge; an Edge tile
// zeroes its first rows_zeroed(tr, split) rows.
FORCE_INLINE int32_t row_split_delta(uint32_t tr, uint32_t split) {
    const uint32_t r0 = TILE_DIM * tr;
    if (r0 >= split) {
        return static_cast<int32_t>(TILE_DIM) - 1;  // Keep
    }
    if (r0 + TILE_DIM <= split) {
        return -static_cast<int32_t>(TILE_DIM);  // Zero
    }
    return 0;  // Edge
}

FORCE_INLINE uint32_t rows_zeroed(uint32_t tr, uint32_t split) { return split - TILE_DIM * tr; }

// R4 tile delta of a cursor: the diagonal classifier, or the row-split one in the wrap regime.
template <bool row_split>
FORCE_INLINE int32_t tile_delta(const TileCursor& c, int32_t d, uint32_t split) {
    if constexpr (row_split) {
        return row_split_delta(c.tr, split);
    } else {
        return c.delta(d);
    }
}

// Mask one edge tile in place (whole tile), for either classifier.
template <typename Fmt, bool row_split>
FORCE_INLINE void mask_tile(uint32_t addr, const TileCursor& c, int32_t delta, uint32_t split) {
    if constexpr (row_split) {
        mask_rows_tile<Fmt>(addr, rows_zeroed(c.tr, split));
    } else {
        mask_edge_tile<Fmt>(addr, delta);
    }
}

// R4 ROW_MAJOR input, tilized by the reader (the output is always TILE, as stock returns).
//   Tile: the input is tiled, one page read per tile.
//   Direct: every 16-element face-row segment is read straight into its face position (source and destination
//           offsets agree modulo the NoC read alignment: 4-byte elements, or an L1-resident input).
//   Staged: the block's slots are grouped into row runs (consecutive tiles of one tile row); each of the 32 rows
//           of a run's nonzero tiles is ONE read into a row-major staging area, then copy_rm_tile moves each
//           tile into face order with RISC-V word copies (no per-segment NoC transaction).
// A row of the matrix spans in_pages_per_row pages of in_page_bytes (one page when interleaved, the shard width
// when width/block sharded); reads are split at page boundaries (shard widths are tile multiples).
//   Compute: the block's cb_rm_rows pages form ONE row-major block block_tiles tiles wide (row r at
//           r * block_tiles * 32 elements, slot s at column s * 32); each row of a run of consecutive nonzero
//           tiles is one read; the reader masks it in row-major form and the compute kernel tilizes the block
//           (tilize helper, block width block_tiles).
enum class RmMode : uint32_t { Tile = 0, Direct = 1, Staged = 2, Compute = 3 };

template <typename Fmt, RmMode mode, uint32_t in_page_bytes, uint32_t pages_per_row, uint32_t Wt, typename Accessor>
FORCE_INLINE void read_tile_rm(const Accessor& in, const TileCursor& c, uint32_t slot) {
    constexpr uint32_t frb = Fmt::face_row_bytes;
    const uint32_t row0 = (c.t / Wt) * TILE_DIM;  // global (batch-folded) row of the tile's first row
    const uint32_t col_bytes = c.tc * 2 * frb;
    const uint32_t page_col = col_bytes / in_page_bytes;
    const uint32_t off = col_bytes - page_col * in_page_bytes;
    for (uint32_t r = 0; r < TILE_DIM; ++r) {
        const uint32_t page = (row0 + r) * pages_per_row + page_col;
        const uint32_t dst = slot + (r / FACE_DIM) * 2 * Fmt::face_bytes + (r % FACE_DIM) * frb;
        noc_async_read(in.get_noc_addr(page, off), dst, frb);
        noc_async_read(in.get_noc_addr(page, off + frb), dst + Fmt::face_bytes, frb);
    }
}

// Compute: mask one edge tile inside the row-major block (tile base = its column, rows row_stride apart):
// row r keeps its elements from z(r) on.
template <typename Fmt, bool row_split>
FORCE_INLINE void mask_rm_tile(uint32_t base, uint32_t row_stride, const TileCursor& c, int32_t delta, uint32_t split) {
    constexpr uint32_t eb = Fmt::elem_bits / 8;
    for (uint32_t r = 0; r < TILE_DIM; ++r) {
        uint32_t z;
        if constexpr (row_split) {
            z = r < rows_zeroed(c.tr, split) ? TILE_DIM : 0;
        } else {
            const int32_t zz = static_cast<int32_t>(r) - delta;
            z = zz <= 0 ? 0 : (zz >= static_cast<int32_t>(TILE_DIM) ? TILE_DIM : static_cast<uint32_t>(zz));
        }
        if (z) {
            dataflow_kernel_lib::fill_l1_range<eb>(base + r * row_stride, z * eb, 0);
        }
    }
}

// Visit the block's n slots (walk from c) as row runs: maximal groups of consecutive slots holding consecutive
// tiles of one tile row. f(s0, g, c0): first slot, run length, cursor of the first slot.
template <uint32_t Wt, uint32_t Ht, uint32_t stride, typename F>
FORCE_INLINE void for_each_row_run(Walk c, uint32_t n, F&& f) {
    uint32_t s0 = 0;
    Walk c0 = c;
    for (uint32_t s = 1; s <= n; ++s) {
        const uint32_t prev_t = c.t;
        const uint32_t prev_tc = c.tc;
        advance<Wt, Ht, stride>(c);
        if (s == n || c.t != prev_t + 1 || c.tc != prev_tc + 1) {
            f(s0, s - s0, c0);
            s0 = s;
            c0 = c;
        }
    }
}

// Nonzero tiles of a run: [i0, i1) (i0 >= i1 when the run is all zero).
template <uint32_t Wt, uint32_t Ht, uint32_t stride, bool row_split>
FORCE_INLINE void run_nonzero_range(Walk c, uint32_t g, int32_t d, uint32_t split, uint32_t& i0, uint32_t& i1) {
    i0 = g;
    i1 = 0;
    for (uint32_t i = 0; i < g; ++i) {
        if (classify(tile_delta<row_split>(c, d, split)) != TileClass::Zero) {
            if (i0 == g) {
                i0 = i;
            }
            i1 = i + 1;
        }
        advance<Wt, Ht, stride>(c);
    }
}

// Staged: issue the row reads of the block's nonzero tiles into the staging area (run s0 at stage + s0 * page,
// row stride g * tile_row_bytes).
template <
    typename Fmt,
    bool row_split,
    uint32_t in_page_bytes,
    uint32_t pages_per_row,
    uint32_t Wt,
    uint32_t Ht,
    uint32_t stride,
    typename Accessor>
FORCE_INLINE void stage_block_rm(const Accessor& in, Walk c, uint32_t n, int32_t d, uint32_t split, uint32_t stage) {
    constexpr uint32_t trb = 2 * Fmt::face_row_bytes;  // one tile row (32 elements)
    for_each_row_run<Wt, Ht, stride>(c, n, [&](uint32_t s0, uint32_t g, const Walk& c0) {
        uint32_t i0, i1;
        run_nonzero_range<Wt, Ht, stride, row_split>(c0, g, d, split, i0, i1);
        if (i0 >= i1) {
            return;
        }
        const uint32_t row_stride = g * trb;
        const uint32_t row0 = (c0.t / Wt) * TILE_DIM;
        const uint32_t dst0 = stage + s0 * Fmt::page_bytes;
        for (uint32_t r = 0; r < TILE_DIM; ++r) {
            const uint32_t page_base = (row0 + r) * pages_per_row;
            uint32_t i = i0;
            while (i < i1) {
                const uint32_t col = (c0.tc + i) * trb;
                const uint32_t pc = col / in_page_bytes;
                const uint32_t off = col - pc * in_page_bytes;
                uint32_t cnt = (in_page_bytes - off) / trb;
                cnt = cnt < (i1 - i) ? cnt : (i1 - i);
                noc_async_read(in.get_noc_addr(page_base + pc, off), dst0 + r * row_stride + i * trb, cnt * trb);
                i += cnt;
            }
        }
    });
}

// Compute: the rows of the block's nonzero tiles into the row-major block at block_addr (row stride
// row_stride = block_tiles * tile_row_bytes, slot s at column s): one read per row per run, split at pages.
template <
    typename Fmt,
    bool row_split,
    uint32_t in_page_bytes,
    uint32_t pages_per_row,
    uint32_t Wt,
    uint32_t Ht,
    uint32_t stride,
    typename Accessor>
FORCE_INLINE void read_block_rm_rows(
    const Accessor& in, Walk c, uint32_t n, int32_t d, uint32_t split, uint32_t block_addr, uint32_t row_stride) {
    constexpr uint32_t trb = 2 * Fmt::face_row_bytes;
    for_each_row_run<Wt, Ht, stride>(c, n, [&](uint32_t s0, uint32_t g, const Walk& c0) {
        uint32_t i0, i1;
        run_nonzero_range<Wt, Ht, stride, row_split>(c0, g, d, split, i0, i1);
        if (i0 >= i1) {
            return;
        }
        const uint32_t row0 = (c0.t / Wt) * TILE_DIM;
        const uint32_t dst0 = block_addr + s0 * trb;
        for (uint32_t r = 0; r < TILE_DIM; ++r) {
            const uint32_t page_base = (row0 + r) * pages_per_row;
            uint32_t i = i0;
            while (i < i1) {
                const uint32_t col = (c0.tc + i) * trb;
                const uint32_t pc = col / in_page_bytes;
                const uint32_t off = col - pc * in_page_bytes;
                uint32_t cnt = (in_page_bytes - off) / trb;
                cnt = cnt < (i1 - i) ? cnt : (i1 - i);
                noc_async_read(in.get_noc_addr(page_base + pc, off), dst0 + r * row_stride + i * trb, cnt * trb);
                i += cnt;
            }
        }
    });
}

// One tile from row-major staging (row stride row_stride) into face order at slot, by RISC-V word copies.
template <typename Fmt>
FORCE_INLINE void copy_rm_tile(uint32_t src, uint32_t row_stride, uint32_t slot) {
    constexpr uint32_t words = Fmt::face_row_bytes / 4;
    constexpr uint32_t face_words = Fmt::face_bytes / 4;
    for (uint32_t r = 0; r < TILE_DIM; ++r) {
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(src + r * row_stride);
        uint32_t* d0 = reinterpret_cast<uint32_t*>(
            slot + (r / FACE_DIM) * 2 * Fmt::face_bytes + (r % FACE_DIM) * Fmt::face_row_bytes);
        uint32_t* d1 = d0 + face_words;
#pragma GCC unroll 16
        for (uint32_t w = 0; w < words; ++w) {
            d0[w] = sp[w];
        }
#pragma GCC unroll 16
        for (uint32_t w = 0; w < words; ++w) {
            d1[w] = sp[words + w];
        }
    }
}

// Staged: after the staging reads landed, tilize every nonzero tile of the block into its CB slot.
template <typename Fmt, bool row_split, uint32_t Wt, uint32_t Ht, uint32_t stride>
FORCE_INLINE void unstage_block_rm(Walk c, uint32_t n, int32_t d, uint32_t split, uint32_t stage, uint32_t block_addr) {
    constexpr uint32_t trb = 2 * Fmt::face_row_bytes;
    for_each_row_run<Wt, Ht, stride>(c, n, [&](uint32_t s0, uint32_t g, const Walk& c0) {
        uint32_t i0, i1;
        run_nonzero_range<Wt, Ht, stride, row_split>(c0, g, d, split, i0, i1);
        const uint32_t row_stride = g * trb;
        const uint32_t src0 = stage + s0 * Fmt::page_bytes;
        for (uint32_t i = i0; i < i1; ++i) {
            copy_rm_tile<Fmt>(src0 + i * trb, row_stride, block_addr + (s0 + i) * Fmt::page_bytes);
        }
    });
}

}  // namespace g6_triu
