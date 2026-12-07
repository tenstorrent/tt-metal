// SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// g6_chunk regime "seg" (Refinement 2b) — unit cursor shared by its reader and writer.
//
// ROW_MAJOR interleaved x whose rows are too long to stage whole, or a call with more pieces
// than the common-arg budget. A unit is one chunk of <= cw_e elements of one row of one piece;
// units run piece-major: (k, out_row, j). Piece k has rows_k rows of width_k elements and
// nch_k = ceil(width_k / cw_e) chunks per row; pieces 0..P-2 are identical (main), P-1 is last.
//   cut_last = 1 (cut on the last dim): src_row = out_row, the chunk starts at element k*S + j*cw_e.
//   cut_last = 0 (cut on dim d < rank-1; rows grid [outer, A_d, inner] around d): out_row =
//     (o*L_k + t)*inner + c  <-  src_row = (o*A_d + k*S + t)*inner + c; chunk at element j*cw_e.
// Destination offset in the piece row is always j*cw_e elements (a multiple of the NoC alignment).

#pragma once

#include <cstdint>

namespace g6_chunk {

template <
    uint32_t P,
    uint32_t S,
    uint32_t L_last,
    uint32_t cut_last,
    uint32_t A_d,
    uint32_t inner,
    uint32_t rows_main,
    uint32_t rows_last,
    uint32_t width_main,
    uint32_t width_last,
    uint32_t cw_e>
struct SegCursor {
    static constexpr uint32_t nch_main = (width_main + cw_e - 1) / cw_e;
    static constexpr uint32_t nch_last = (width_last + cw_e - 1) / cw_e;
    static constexpr uint32_t units_main = rows_main * nch_main;
    uint32_t k, out_row, src_row, src_elem, dst_elem, n;

    void decode(uint32_t g) {
        k = g / units_main;
        if (k > P - 1) {
            k = P - 1;
        }
        const uint32_t q = g - k * units_main;
        const bool last = k == P - 1;
        const uint32_t nch = last ? nch_last : nch_main;
        const uint32_t width = last ? width_last : width_main;
        out_row = q / nch;
        const uint32_t j = q - out_row * nch;
        dst_elem = j * cw_e;
        n = (width - dst_elem) < cw_e ? (width - dst_elem) : cw_e;
        if constexpr (cut_last != 0) {
            src_row = out_row;
            src_elem = k * S + dst_elem;
        } else {
            const uint32_t lt_k = last ? L_last : S;
            const uint32_t slab = lt_k * inner;
            const uint32_t o = out_row / slab;
            const uint32_t rem = out_row - o * slab;
            const uint32_t t = rem / inner;
            const uint32_t c = rem - t * inner;
            src_row = (o * A_d + k * S + t) * inner + c;
            src_elem = dst_elem;
        }
    }
};

}  // namespace g6_chunk
