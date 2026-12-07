// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_gather generic path ("element_window", Refinement 4): every call form the last-dim TILE regimes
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
// where b' is the output batch coordinate re-strided over the input's batch extents. Per unit this
// collapses to   src_page = unit_base + (i >> page_shift) * page_mul   plus an in-page byte offset,
// and the reader fetches one aligned `win`-byte window per element (math.md F3, all uint32 math).
// Raw dataflow by design: no kernel_lib helper performs a data-dependent element select.
#pragma once

#include <cstdint>
#include <type_traits>

#include "api/alignment.h"

namespace g6g {

constexpr uint32_t DIM_W = 0;
constexpr uint32_t DIM_H = 1;
constexpr uint32_t DIM_B = 2;
constexpr uint32_t MAX_BATCH_DIMS = 6;
constexpr uint32_t INVALID_OFF = 0xFFFF;  // padded TILE position: no read, the writer stores 0
constexpr uint32_t ALIGN = 64;            // same-low-bits alignment for ROW_MAJOR partial pages

constexpr uint32_t tiled = get_compile_time_arg_val(0);
constexpr uint32_t dim_case = get_compile_time_arg_val(1);
constexpr uint32_t elem_bytes = get_compile_time_arg_val(2);
constexpr uint32_t idx_bytes = get_compile_time_arg_val(3);
constexpr uint32_t win = get_compile_time_arg_val(4);         // window bytes (DRAM 64 / L1 16)
constexpr uint32_t unit_elems = get_compile_time_arg_val(5);  // TILE 1024; ROW_MAJOR chunk CH
constexpr uint32_t cb_idx = get_compile_time_arg_val(6);
constexpr uint32_t cb_win = get_compile_time_arg_val(7);
constexpr uint32_t cb_out = get_compile_time_arg_val(8);
constexpr uint32_t x_rm_split = get_compile_time_arg_val(9);    // RM: an x row spans > 1 page
constexpr uint32_t io_rm_split = get_compile_time_arg_val(10);  // RM: an idx/out row spans > 1 page
constexpr uint32_t num_ct_args = 11;

static_assert(elem_bytes == 1 || elem_bytes == 2 || elem_bytes == 4, "g6_gather: element size 1, 2 or 4");
static_assert(idx_bytes == 2 || idx_bytes == 4, "g6_gather: index element size 2 or 4");
using elem_t = std::conditional_t<elem_bytes == 1, uint8_t, std::conditional_t<elem_bytes == 2, uint16_t, uint32_t>>;
using idx_t = std::conditional_t<idx_bytes == 2, uint16_t, uint32_t>;

// Common runtime args (one copy, all cores).
struct Geometry {
    uint32_t x_addr, idx_addr, out_addr;
    uint32_t nb;              // output batch dims (rank - 2)
    uint32_t H_o;             // output rows per batch (logical)
    uint32_t K_o;             // output last-dim extent (logical)
    uint32_t Hu_o;            // TILE: output tile rows; RM: H_o
    uint32_t Ku_o;            // TILE: output tile columns; RM: chunks per row
    uint32_t Hu_i;            // TILE: input tile rows; RM: input rows per batch H_i
    uint32_t Wt_i;            // TILE: input tile columns; RM: 1
    uint32_t D;               // extent of x along dim (clamp bound)
    uint32_t mul_b;           // DIM_B: input pages (TILE) / rows (RM) per step of the gathered batch coordinate
    uint32_t x_page_bytes;    // RM split only
    uint32_t x_ppr;           // RM: x pages per row
    uint32_t idx_page_bytes;  // RM split only
    uint32_t idx_ppr;
    uint32_t out_page_bytes;
    uint32_t out_ppr;
    uint32_t x_acc_page, idx_acc_page, out_acc_page;  // aligned page sizes for the accessors
    uint32_t ob[MAX_BATCH_DIMS];                      // output batch extents
    uint32_t sb[MAX_BATCH_DIMS];                      // input batch strides (0 on the gathered dim)
};
constexpr uint32_t NUM_GEOMETRY_ARGS = 22 + 2 * MAX_BATCH_DIMS;

FORCE_INLINE Geometry load_geometry() {
    Geometry g;
    uint32_t* dst = reinterpret_cast<uint32_t*>(&g);
    for (uint32_t k = 0; k < NUM_GEOMETRY_ARGS; ++k) {
        dst[k] = get_common_arg_val<uint32_t>(k);
    }
    return g;
}

// Per-unit decomposition: batch index b (flat over the output batch dims), row/tile-row hu, column
// unit ku, and the input batch base b_in = sum_k coord_k * sb[k].
struct Unit {
    uint32_t b_in;
    uint32_t hu;     // TILE: tile row; RM: row h
    uint32_t ku;     // TILE: tile column; RM: chunk
    uint32_t row_o;  // RM: output row (flat over batch and H)
};

FORCE_INLINE Unit decompose(const Geometry& g, uint32_t u) {
    Unit un;
    un.ku = u % g.Ku_o;
    uint32_t t = u / g.Ku_o;
    un.row_o = t;
    un.hu = t % g.Hu_o;
    uint32_t b = t / g.Hu_o;
    uint32_t b_in = 0;
    for (uint32_t k = g.nb; k-- > 0;) {
        const uint32_t c = b % g.ob[k];
        b /= g.ob[k];
        b_in += c * g.sb[k];
    }
    un.b_in = b_in;
    return un;
}

// CB pages carry ALIGN bytes of slack: every kernel addresses a page from its ALIGN-rounded start.
FORCE_INLINE uint32_t page_base(uint32_t l1) { return align_power_of_2(l1, ALIGN); }

FORCE_INLINE uint32_t face_off(uint32_t row, uint32_t col) {
    return (((row >> 4) << 1) + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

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

}  // namespace g6g
