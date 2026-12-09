// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy, regime `row_shuffle` (Perf 1): the head split / head merge — out = src.transpose(-3, -2) of a src
// [*batch, A, B, D] with D a multiple of 32 — as a compute-engine row shuffle instead of row_gather's 32-B NoC piece
// moves. Partial blocks (perf_experiments/rs_partial): A and B need NOT be multiples of 16; the last 16-block of each
// may be partial.
//   Partial A (last block ab = A16 - 1 holds a_last < 16 source matrices): source chunks k >= a_last do not exist. The
//   reader does not read them; it fills their cb_in slots from MEM_ZEROS (local), so the shuffle writes +0 into output
//   rows k >= a_last (output tile padding).
//   Partial B (last block bb = B16 - 1 holds b_last < 16 rows of each source chunk): source rows >= b_last are src tile
//   padding (may hold anything); they only reach output chunks j >= b_last, which do not exist: the writer skips them.
//
// The view decomposes into UNITS. A unit is 16 source CHUNKS k -> 16 output CHUNKS j, a chunk being one 16-row half of
// a tile (two faces, contiguous in its DRAM page), with
//     output chunk j, face q, row k  =  source chunk k, face q, row j          (a 16 x 16 transpose of face rows)
// Unit (n, bb, ab, ct): batch n, source tile-row half bb (of B16 = ceil(B / 16)), source matrix block ab (16 matrices,
// of A16 = ceil(A / 16)), column tile ct (of D / 32):
//     source chunk k = page n * src_batch_pages + (16 ab + k) * src_mat_pages + (bb / 2) * ct_n + ct, half bb % 2
//     output chunk j = page n * dst_batch_pages + (16 bb + j) * dst_mat_pages + (ab / 2) * ct_n + ct, half ab % 2
// When A % 32 is in [1, 16] the output tiles of the last block (ab = A16 - 1, even) have a padding bottom half: zeros.
// Q-split units (Perf 2, NQ = 1, views of at most ROW_SHUFFLE_QSPLIT_MAX_UNITS units): a unit is one face column q of a
// unit above — kernel unit u = unit u / 2, face column u % 2 — so the work spreads over twice the cores, one 16 x 16
// face per chunk on both sides.
// Unit order: u = ((n * B16 + bb) * A16 + ab) * ct_n + ct. Cores take units round robin (core i: i, i + n_cores, ...),
// so at any wave the busy units are one contiguous range and their DRAM banks spread. Every kernel derives its units
// from its core index and the common geometry: no per-core runtime args (they cost dispatch time per call).
//
// Common geometry args (every kernel, after its own leading args): [units, n_cores, row_width, A16, B16, ct_n,
// src_mat_pages, dst_mat_pages, src_batch_pages, dst_batch_pages, zero_last, a_last, b_last] (A16 / B16 ceil-based).

#pragma once

#include <stdint.h>

#if defined(COMPILE_FOR_TRISC)
#include "api/compute/common.h"
#else
#include "api/dataflow/dataflow_api.h"
#endif
#include "api/tile_constants.h"
#include "aten_strided_copy_args.hpp"

namespace row_shuffle {

constexpr uint32_t NK = tt::constants::FACE_HEIGHT;  // chunks per unit, both sides (the 16 x 16 face-row transpose)
constexpr uint32_t GEOMETRY_ARGS = aten_strided_copy::ROW_SHUFFLE_GEOMETRY_ARGS;

struct Geometry {
    uint32_t units, n_cores, row_width, a16, b16, ct_n, src_mat_pages, dst_mat_pages, src_batch_pages, dst_batch_pages,
        zero_last, a_last, b_last;
};

FORCE_INLINE Geometry load(const tt_l1_ptr uint32_t* a) {
    return Geometry{a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8], a[9], a[10], a[11], a[12]};
}

// this core's index in the row-major core set, and its unit count (round robin)
FORCE_INLINE uint32_t core_index(const Geometry& g) {
    return get_relative_logical_y() * g.row_width + get_relative_logical_x();
}
FORCE_INLINE uint32_t core_units(const Geometry& g, uint32_t i) {
    if (i >= g.n_cores) {
        return 0;
    }
    return g.units / g.n_cores + (i < g.units % g.n_cores ? 1 : 0);
}

struct Unit {
    uint32_t src_page0;  // page of source chunk 0; chunk k: + k * src_mat_pages
    uint32_t src_half;   // 0 / 1: which 16-row half of the source pages
    uint32_t dst_page0;  // page of output chunk 0; chunk j: + j * dst_mat_pages
    uint32_t dst_half;   // 0 / 1: which 16-row half of the output pages
    bool zero;           // the output pages' other half is padding (zeros)
    uint32_t ka;         // source chunks that exist (16, or a_last in the last A block): chunks k >= ka are zeros
    uint32_t jb;         // output chunks that exist (16, or b_last in the last B block): the writer skips j >= jb
};

#if !defined(COMPILE_FOR_TRISC)
FORCE_INLINE Unit unit_of(const Geometry& g, uint32_t u) {
    const uint32_t r0 = u / g.ct_n;
    const uint32_t ct = u - r0 * g.ct_n;
    const uint32_t r1 = r0 / g.a16;
    const uint32_t ab = r0 - r1 * g.a16;
    const uint32_t n = r1 / g.b16;
    const uint32_t bb = r1 - n * g.b16;
    Unit x;
    x.src_page0 = n * g.src_batch_pages + NK * ab * g.src_mat_pages + (bb >> 1) * g.ct_n + ct;
    x.src_half = bb & 1;
    x.dst_page0 = n * g.dst_batch_pages + NK * bb * g.dst_mat_pages + (ab >> 1) * g.ct_n + ct;
    x.dst_half = ab & 1;
    x.zero = g.zero_last != 0 && ab + 1 == g.a16;
    x.ka = ab + 1 == g.a16 ? g.a_last : NK;
    x.jb = bb + 1 == g.b16 ? g.b_last : NK;
    return x;
}

// kernel unit u: NQ = 2 a whole unit (face column q0 = 0 first), NQ = 1 face column q0 = u % 2 of unit u / 2
template <uint32_t NQ>
FORCE_INLINE Unit unit_of(const Geometry& g, uint32_t u, uint32_t& q0) {
    if constexpr (NQ == 2) {
        q0 = 0;
        return unit_of(g, u);
    } else {
        q0 = u & 1;
        return unit_of(g, u >> 1);
    }
}
#endif

}  // namespace row_shuffle
