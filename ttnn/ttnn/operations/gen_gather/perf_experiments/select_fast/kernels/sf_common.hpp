// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// perf_experiments/select_fast: copy of kernels/gen_gather_generic_common.hpp plus the select variants
// (bottom of the file). Raw L1 load/store select by design: no kernel_lib helper does a data-dependent
// element select.
// gen_gather generic path (Refinement 4): every call form the last-dim TILE regimes
// (window_lookup / row_group_stream) do not cover — any rank and dim, TILE or ROW_MAJOR, unaligned
// shapes, an index smaller than the input on the other dims, DRAM or L1, interleaved or sharded.
//
// Work unit = one output page piece: a whole tile (TILE) or a chunk of up to `unit_elems` elements of
// one row (ROW_MAJOR). The output and the index share the shape, so they share the unit's page id.
// Each element (b, h, w) of the output reads x at (b', h', w') with exactly one coordinate replaced by
// its clamped index value i:
//   dim_case W (last dim):    (b,  h,  i)
//   dim_case H (second last): (b,  i,  w)
//   dim_case B (batch dim d): (b + i*stride_d, h, w)
// The unit index decomposes (mixed radix, host-chosen digit order) into the output page/row id and the
// source base; the x pages the unit can select from are base + t * step, t < slab_count.
// Two modes (host-chosen per call):
//   slab   ("slab_select"):    those pages (the "slab") are loaded once and stay resident while
//                              consecutive units share them (digit order puts the gathered coordinate
//                              fastest); the writer selects every element from L1.
//   window ("element_window"): the slab does not fit L1: one aligned `win`-byte read per element.
// Raw dataflow by design: no kernel_lib helper performs a data-dependent element select.
#pragma once

#include <cstdint>
#include <type_traits>

#include "api/alignment.h"

namespace g6g {

constexpr uint32_t DIM_W = 0;
constexpr uint32_t DIM_H = 1;
constexpr uint32_t DIM_B = 2;
constexpr uint32_t MAX_DIGITS = 8;
constexpr uint32_t INVALID_OFF = 0xFFFF;  // padded TILE position: no read, the writer stores 0
constexpr uint32_t ALIGN = 64;            // CB page start / same-low-bits alignment
constexpr uint32_t IDX_DATA = ALIGN;      // index page: [0, 64) header (data shift a), data from +64

constexpr uint32_t tiled = get_compile_time_arg_val(0);
constexpr uint32_t dim_case = get_compile_time_arg_val(1);
constexpr uint32_t elem_bytes = get_compile_time_arg_val(2);
constexpr uint32_t idx_bytes = get_compile_time_arg_val(3);
constexpr uint32_t win = get_compile_time_arg_val(4);         // x read alignment (DRAM 64 / L1 16)
constexpr uint32_t unit_elems = get_compile_time_arg_val(5);  // TILE 1024; ROW_MAJOR chunk CH
constexpr uint32_t cb_idx = get_compile_time_arg_val(6);
constexpr uint32_t cb_win = get_compile_time_arg_val(7);
constexpr uint32_t cb_out = get_compile_time_arg_val(8);
constexpr uint32_t x_rm_split = get_compile_time_arg_val(9);    // RM: an x row spans > 1 page
constexpr uint32_t io_rm_split = get_compile_time_arg_val(10);  // RM: an idx/out row spans > 1 page
constexpr uint32_t slab_mode = get_compile_time_arg_val(11);
constexpr uint32_t cb_slab = get_compile_time_arg_val(12);
constexpr uint32_t num_ct_args = 13;

static_assert(elem_bytes == 2 || elem_bytes == 4, "gen_gather: element size 2 or 4");
static_assert(idx_bytes == 2 || idx_bytes == 4, "gen_gather: index element size 2 or 4");
using elem_t = std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>;
using idx_t = std::conditional_t<idx_bytes == 2, uint16_t, uint32_t>;
constexpr uint32_t TILE_BYTES = 1024 * elem_bytes;

// Common runtime args (one copy, all cores).
struct Geometry {
    uint32_t x_addr, idx_addr, out_addr;
    uint32_t nd;                       // unit digits
    uint32_t H_o;                      // output rows per batch (logical)
    uint32_t K_o;                      // output last-dim extent (logical)
    uint32_t Hu_i;                     // TILE: input tile rows; RM: input rows per batch
    uint32_t Wt_i;                     // TILE: input tile columns; RM: 1
    uint32_t D;                        // extent of x along dim (clamp bound)
    uint32_t mul_b;                    // DIM_B: input pages (TILE) / rows (RM) per step of the gathered coordinate
    uint32_t x_page_bytes, x_ppr;      // RM
    uint32_t idx_page_bytes, idx_ppr;  // RM
    uint32_t out_page_bytes, out_ppr;  // RM
    uint32_t x_acc_page, idx_acc_page, out_acc_page;  // aligned page sizes for the accessors
    uint32_t pos_hu, pos_ku;     // digit positions of the tile row / row and of the tile column / chunk
    uint32_t slab_count;         // slab mode: x pages (TILE) / row pieces (RM H, B) of one slab
    uint32_t slab_stride;        // slab mode, RM H/B: bytes between row pieces
    uint32_t W_i;                // x last-dim extent (logical)
    uint32_t ext[MAX_DIGITS];    // digit extents, slowest first
    uint32_t m_out[MAX_DIGITS];  // digit -> output page (TILE) / output row (RM)
    uint32_t m_src[MAX_DIGITS];  // digit -> source base page (TILE) / row (RM)
};
constexpr uint32_t NUM_GEOMETRY_ARGS = 24 + 3 * MAX_DIGITS;
static_assert(sizeof(Geometry) == NUM_GEOMETRY_ARGS * 4, "gen_gather: geometry layout");

FORCE_INLINE Geometry load_geometry() {
    Geometry g;
    uint32_t* dst = reinterpret_cast<uint32_t*>(&g);
    for (uint32_t k = 0; k < NUM_GEOMETRY_ARGS; ++k) {
        dst[k] = get_common_arg_val<uint32_t>(k);
    }
    return g;
}

struct Unit {
    uint32_t out_id;  // TILE: output (= index) page; RM: output row
    uint32_t src;     // source base page / row
    uint32_t hu;      // TILE: tile row; RM: row h
    uint32_t ku;      // TILE: tile column; RM: chunk
};

FORCE_INLINE Unit decompose(const Geometry& g, uint32_t u) {
    Unit un{0, 0, 0, 0};
    for (uint32_t k = g.nd; k-- > 0;) {
        const uint32_t v = u % g.ext[k];
        u /= g.ext[k];
        un.out_id += v * g.m_out[k];
        un.src += v * g.m_src[k];
        if (k == g.pos_hu) {
            un.hu = v;
        }
        if (k == g.pos_ku) {
            un.ku = v;
        }
    }
    return un;
}

// Source page (TILE) / row (RM) step per gathered unit (TILE W/H: per 32 of the index).
FORCE_INLINE uint32_t src_step(const Geometry& g) {
    if constexpr (dim_case == DIM_W) {
        return 1;
    } else if constexpr (dim_case == DIM_H) {
        return tiled ? g.Wt_i : 1;
    } else {
        return g.mul_b;
    }
}

// Slab identity: units sharing it read the same resident x pages.
FORCE_INLINE bool same_slab(const Unit& a, const Unit& b) {
    if constexpr (!tiled && dim_case != DIM_W) {
        return a.src == b.src && a.ku == b.ku;  // a row-piece strip is per chunk
    } else {
        return a.src == b.src;
    }
}

// CB pages carry ALIGN bytes of slack: every kernel addresses a page from its ALIGN-rounded start.
FORCE_INLINE uint32_t page_base(uint32_t l1) { return align_power_of_2(l1, ALIGN); }

FORCE_INLINE uint32_t face_off(uint32_t row, uint32_t col) {
    return (((row >> 4) << 1) + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

FORCE_INLINE uint32_t clamp(uint32_t i, uint32_t max_i) { return i < max_i ? i : max_i; }

// ROW_MAJOR (page, byte offset) of element byte `byte` of row `row` (pages split a row when sharded).
template <uint32_t split>
FORCE_INLINE void rm_page(
    uint32_t row, uint32_t byte, uint32_t ppr, uint32_t page_bytes, uint32_t& page, uint32_t& off) {
    if constexpr (split) {
        page = row * ppr + byte / page_bytes;
        off = byte % page_bytes;
    } else {
        page = row;
        off = byte;
    }
}

// Elements of ROW_MAJOR chunk `ku` of a row.
FORCE_INLINE uint32_t rm_chunk_elems(const Geometry& g, uint32_t ku) {
    const uint32_t w0 = ku * unit_elems;
    const uint32_t rem = g.K_o - w0;
    return rem < unit_elems ? rem : unit_elems;
}

// ---------------------------------------------------------------------------------------------------
// select_fast: the slab-mode select variants.
//   SELECT_VARIANT 0: the op's loop verbatim (volatile stage store, one element per iteration).
//   SELECT_VARIANT 1: batched: 8 (RM) / 16 (TILE row) index loads, then the slab loads, then the
//                     stores; non-volatile stage pointer (one compiler fence before the NoC write).
//   SELECT_VARIANT 3: 1 with 16-element RM batches.
//   SELECT_VARIANT 2: 1 + two 16-bit elements packed into one 32-bit staging store (bf16/uint16).
// A range [j0, j1) of the unit's elements is selected so the reader and writer can split a unit
// (TILE: j0, j1 multiples of 256 = face boundaries).
// ---------------------------------------------------------------------------------------------------
#ifndef SELECT_VARIANT
#define SELECT_VARIANT 1
#endif
typedef uint32_t __attribute__((may_alias)) u32a_t;
typedef elem_t __attribute__((may_alias)) elema_t;

struct SelCtx {
    uint32_t stage;   // staging byte address of element 0 (stage_l1 + a_out)
    uint32_t idx;     // byte address of index element 0 (idx_page + IDX_DATA + a)
    uint32_t slab;    // slab byte address
    uint32_t cm;      // clamp max (D - 1)
    uint32_t n;       // unit elements (RM)
    uint32_t hu, ku;  // unit tile row / column (TILE), chunk (RM)
};

// Element offset (in elements) inside the slab for TILE forms (row, col: output position; i clamped).
FORCE_INLINE uint32_t tile_off(uint32_t i, uint32_t rbase, uint32_t col, uint32_t j) {
    if constexpr (dim_case == DIM_W) {
        return ((i >> 5) << 10) + rbase + ((i & 16) << 4) + (i & 15);
    } else if constexpr (dim_case == DIM_H) {
        return ((i >> 5) << 10) + face_off(i & 31, col);
    } else {
        return (i << 10) + j;
    }
}

// RM source byte of element j (i clamped): DIM_W slab[i]; DIM_H/B strip + i*stride + j*e.
FORCE_INLINE uint32_t rm_src(const SelCtx& c, uint32_t strip, uint32_t stride, uint32_t i, uint32_t j) {
    if constexpr (dim_case == DIM_W) {
        return c.slab + i * elem_bytes;
    } else {
        return strip + i * stride + j * elem_bytes;
    }
}

template <uint32_t B>
FORCE_INLINE void rm_block(const SelCtx& c, uint32_t strip, uint32_t stride, uint32_t j) {
    const idx_t* idx = reinterpret_cast<const idx_t*>(c.idx);
    uint32_t i[B];
    elem_t v[B];
#pragma GCC unroll 16
    for (uint32_t k = 0; k < B; ++k) {
        i[k] = clamp(idx[j + k], c.cm);
    }
#pragma GCC unroll 16
    for (uint32_t k = 0; k < B; ++k) {
        v[k] = *reinterpret_cast<const elem_t*>(rm_src(c, strip, stride, i[k], j + k));
    }
    if constexpr (SELECT_VARIANT == 2 && elem_bytes == 2 && (B % 2) == 0) {
        u32a_t* st = reinterpret_cast<u32a_t*>(c.stage + j * 2);  // caller guarantees 4-byte alignment
#pragma GCC unroll 8
        for (uint32_t k = 0; k < B; k += 2) {
            st[k / 2] = static_cast<uint32_t>(v[k]) | (static_cast<uint32_t>(v[k + 1]) << 16);
        }
    } else {
        elema_t* st = reinterpret_cast<elema_t*>(c.stage);
#pragma GCC unroll 16
        for (uint32_t k = 0; k < B; ++k) {
            st[j + k] = v[k];
        }
    }
}

// ROW_MAJOR select of elements [j0, j1).
FORCE_INLINE void select_rm(const Geometry& g, const SelCtx& c, uint32_t j0, uint32_t j1) {
    uint32_t strip = 0;
    uint32_t stride = 0;
    if constexpr (dim_case != DIM_W) {
        const uint32_t w0 = c.ku * unit_elems;
        strip = c.slab + ((w0 * elem_bytes) & (win - 1));
        stride = g.slab_stride;
    }
#if SELECT_VARIANT == 0
    volatile tt_l1_ptr elem_t* stage = reinterpret_cast<volatile tt_l1_ptr elem_t*>(c.stage);
    const idx_t* idx = reinterpret_cast<const idx_t*>(c.idx);
    for (uint32_t j = j0; j < j1; ++j) {
        stage[j] = *reinterpret_cast<const elem_t*>(rm_src(c, strip, stride, clamp(idx[j], c.cm), j));
    }
#else
    uint32_t j = j0;
    if constexpr (SELECT_VARIANT == 2 && elem_bytes == 2) {
        if (j < j1 && ((c.stage + j * 2) & 2)) {  // one element to reach a 4-byte staging address
            rm_block<1>(c, strip, stride, j);
            ++j;
        }
    }
    constexpr uint32_t B = SELECT_VARIANT == 3 ? 16 : 8;
    for (; j + B <= j1; j += B) {
        rm_block<B>(c, strip, stride, j);
    }
    for (; j < j1; ++j) {
        rm_block<1>(c, strip, stride, j);
    }
#endif
}

// TILE select of faces [j0/256, j1/256). Padded positions (outside rows_valid x cols_valid) store 0.
FORCE_INLINE void select_tile(const Geometry& g, const SelCtx& c, uint32_t j0, uint32_t j1) {
    const idx_t* idx = reinterpret_cast<const idx_t*>(c.idx);
    const elem_t* slab = reinterpret_cast<const elem_t*>(c.slab);
    const uint32_t rows_valid = g.H_o - c.hu * 32 < 32 ? g.H_o - c.hu * 32 : 32;
    const uint32_t cols_valid = g.K_o - c.ku * 32 < 32 ? g.K_o - c.ku * 32 : 32;
    const bool full = rows_valid == 32 && cols_valid == 32;
#if SELECT_VARIANT == 0
    volatile tt_l1_ptr elem_t* stage = reinterpret_cast<volatile tt_l1_ptr elem_t*>(c.stage);
#else
    elema_t* stage = reinterpret_cast<elema_t*>(c.stage);
#endif
    uint32_t j = j0;
    for (uint32_t f = j0 / 256; f < j1 / 256; ++f) {
        const uint32_t row0 = (f >> 1) * 16;
        const uint32_t col0 = (f & 1) * 16;
        for (uint32_t rr = 0; rr < 16; ++rr) {
            const uint32_t row = row0 + rr;
            if (row >= rows_valid) {
                for (uint32_t cc = 0; cc < 16; ++cc, ++j) {
                    stage[j] = 0;
                }
                continue;
            }
            const uint32_t rbase = face_off(row, 0);
#if SELECT_VARIANT == 0
            for (uint32_t cc = 0; cc < 16; ++cc, ++j) {
                const uint32_t col = col0 + cc;
                const uint32_t i = clamp(idx[j], c.cm);
                elem_t v = slab[tile_off(i, rbase, col, j)];
                if (!full && (row >= rows_valid || col >= cols_valid)) {
                    v = 0;
                }
                stage[j] = v;
            }
#else
            if (full || col0 + 16 <= cols_valid) {
                uint32_t i[16];
                elem_t v[16];
#pragma GCC unroll 16
                for (uint32_t cc = 0; cc < 16; ++cc) {
                    i[cc] = clamp(idx[j + cc], c.cm);
                }
#pragma GCC unroll 16
                for (uint32_t cc = 0; cc < 16; ++cc) {
                    v[cc] = slab[tile_off(i[cc], rbase, col0 + cc, j + cc)];
                }
                if constexpr (SELECT_VARIANT == 2 && elem_bytes == 2) {
                    u32a_t* st = reinterpret_cast<u32a_t*>(c.stage + j * 2);  // tile stage: 64B aligned
#pragma GCC unroll 8
                    for (uint32_t cc = 0; cc < 16; cc += 2) {
                        st[cc / 2] = static_cast<uint32_t>(v[cc]) | (static_cast<uint32_t>(v[cc + 1]) << 16);
                    }
                } else {
#pragma GCC unroll 16
                    for (uint32_t cc = 0; cc < 16; ++cc) {
                        stage[j + cc] = v[cc];
                    }
                }
                j += 16;
            } else {
                for (uint32_t cc = 0; cc < 16; ++cc, ++j) {
                    const uint32_t col = col0 + cc;
                    elem_t v = 0;
                    if (col < cols_valid) {
                        v = slab[tile_off(clamp(idx[j], c.cm), rbase, col, j)];
                    }
                    stage[j] = v;
                }
            }
#endif
        }
    }
}

FORCE_INLINE void select_range(const Geometry& g, const SelCtx& c, uint32_t j0, uint32_t j1) {
    if constexpr (tiled) {
        select_tile(g, c, j0, j1);
    } else {
        select_rm(g, c, j0, j1);
    }
}

// Split point of a unit: the reader selects [0, split_point), the writer the rest.
// READER_SHARE_64 = reader share in 64ths (0 = no split). TILE: whole faces; RM: even element count.
#ifndef READER_SHARE_64
#define READER_SHARE_64 0
#endif
FORCE_INLINE uint32_t split_point(uint32_t n) {
    if constexpr (tiled) {
        return ((READER_SHARE_64 * 4 + 32) / 64) * 256;
    } else {
        return ((n * READER_SHARE_64) / 64) & ~1u;
    }
}

}  // namespace g6g
