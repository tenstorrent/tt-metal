// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy, the transposed-window path (Perf 2, perf_experiments/transpose_window_lean): tile_transpose for
// transposed views whose PRE-transpose view is a row_gather "consecutive source rows" view (K^T windows that start
// mid-tile: k[:, :, 8:40].transpose(-2, -1)). Shared by aten_strided_copy_transpose_window_{reader,writer}.cpp (host:
// create_transpose_window_descriptor builds the args); the compute stage is aten_strided_copy_transpose_compute.cpp.
//
// Common-runtime-arg layout (identical for the reader and the writer; multicast once, no per-core args):
//   [0] src_addr [1] dst_addr [2] W [3] H [4] src_tile_cols [5] src_tiles_per_matrix [6] valid_rows [7] valid_cols
//   [8, 8+R)        walk extents (pre-transpose output order: tile column, tile row, outer dims; dim 0 fastest)
//   [8+R, 8+2R)     carry deltas C[d] = delta[d] - sum_{k<d} (extent[k] - 1) * delta[k] (mod 2^32, elements)
//   [8+2R, 8+2R+3)  dim 0's element delta split as (matrix, row, col): the common step, no division
//   [8+2R+3, +R)    dst page strides of the walk dims (transposed: pre tile (i, j) -> output tile (j, i))
//   then work_split::SPLIT_ARGS, then the 3 partial-class tables (partial_tile_common.hpp), then the per-core table:
//   ENTRY words per kernel core in row-major order: [tile count, m, row, col, class of the first tile, first dst page,
//   first walk index] (zeros for an idle core). A core finds its entry from its logical (x, y) and the core-set row
//   width (4 uncached L1 loads, ~13 cycles each, are the prologue's cost); a one-tile core runs no division at all, a
//   core with more tiles also derives its walk digits (one division per live dim) to step.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/tile_constants.h"
#include "aten_strided_copy_args.hpp"
#include "work_split_common.hpp"

namespace transpose_window {

constexpr uint32_t TILE_DIM = tt::constants::TILE_HEIGHT;
constexpr uint32_t FACE_DIM = tt::constants::FACE_HEIGHT;
constexpr uint32_t DRAM_ALIGN = NOC_DRAM_READ_ALIGNMENT_BYTES;
constexpr uint32_t ENTRY = aten_strided_copy::WINDOW_START_ENTRY;

template <uint32_t R, uint32_t CLASS_WORDS>
struct Args {
    static constexpr uint32_t SRC_ADDR = 0, DST_ADDR = 1, W = 2, H = 3, STC = 4, STPM = 5, VALID_ROWS = 6,
                              VALID_COLS = 7;
    static constexpr uint32_t EXTENT = 8;
    static constexpr uint32_t CARRY = EXTENT + R;
    static constexpr uint32_t STEP0 = CARRY + R;
    static constexpr uint32_t DST_STRIDE = STEP0 + 3;
    static constexpr uint32_t SPLIT = DST_STRIDE + R;
    static constexpr uint32_t CLASS = SPLIT + work_split::SPLIT_ARGS;
    static constexpr uint32_t TABLE = CLASS + 3 * CLASS_WORDS;
};

template <uint32_t tile_bytes>
struct Geometry {
    static constexpr uint32_t face_bytes = tile_bytes / (tt::constants::TILE_HW / tt::constants::FACE_HW);
    static constexpr uint32_t face_row_bytes = face_bytes / FACE_DIM;
    static constexpr uint32_t elem_bytes = face_row_bytes / FACE_DIM;
    static constexpr uint32_t face_pair_bytes = 2 * face_bytes;
    static FORCE_INLINE uint32_t row_offset(uint32_t r) {
        return (r / FACE_DIM) * face_pair_bytes + (r & (FACE_DIM - 1)) * face_row_bytes;
    }
};

// This core's range of the walk: count, and its table entry past the count: [m, row, col, class, dst page, first].
struct Start {
    uint32_t count;
    uint32_t unused;
    const tt_l1_ptr uint32_t* entry;
};

template <uint32_t R, uint32_t CLASS_WORDS>
FORCE_INLINE Start core_start() {
    using A = Args<R, CLASS_WORDS>;
    const uint32_t i = get_relative_logical_y() * get_common_arg_val<uint32_t>(A::SPLIT) + get_relative_logical_x();
    const tt_l1_ptr uint32_t* entry =
        reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::TABLE + ENTRY * i));
    return {entry[0], 0, entry + 1};  // first: loaded by the multi-tile paths only (entry[5])
}

// The reader's walk over the pre-transpose tiles of this core: split position + class of the current tile.
template <uint32_t R, uint32_t CLASS_WORDS, uint32_t ROW_PARTIAL, uint32_t COL_PARTIAL>
struct Walk {
    using A = Args<R, CLASS_WORDS>;
    uint32_t idx[R];
    uint32_t e;  // element index of the current tile's (row 0, col 0) (multi-tile cores only)
    uint32_t m, row, col;
    uint32_t cls;  // partial class of the current tile
    uint32_t W, H, WH;
    uint32_t live;
    uint32_t col_flag, row_flag;
    const tt_l1_ptr uint32_t* extent;
    const tt_l1_ptr uint32_t* carry;

    FORCE_INLINE void init(const Start& s) {
        H = get_common_arg_val<uint32_t>(A::H);
        m = s.entry[0];
        row = s.entry[1];
        col = s.entry[2];
        cls = s.entry[3];
        if (s.count > 1) {
            W = get_common_arg_val<uint32_t>(A::W);
            WH = W * H;
            extent = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::EXTENT));
            carry = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::CARRY));
            const tt_l1_ptr uint32_t* sp = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::SPLIT));
            live = sp[6];
            work_split::walk_digits<R>(s.entry[5], extent, live, idx);
            e = m * WH + row * W + col;
            col_flag = get_common_arg_val<uint32_t>(A::VALID_COLS) < TILE_DIM ? COL_PARTIAL : 0;
            row_flag = get_common_arg_val<uint32_t>(A::VALID_ROWS) < TILE_DIM ? ROW_PARTIAL : 0;
        }
    }

    // next tile (multi-tile cores only): dim 0 by its split delta, a carry by re-splitting the element index
    FORCE_INLINE void step() {
        if (++idx[0] < extent[0]) {
            e += carry[0];
            col += get_common_arg_val<uint32_t>(A::STEP0 + 2);
            row += get_common_arg_val<uint32_t>(A::STEP0 + 1);
            m += get_common_arg_val<uint32_t>(A::STEP0);
            if (col >= W) {
                col -= W;
                ++row;
            }
            if (row >= H) {
                row -= H;
                ++m;
            }
        } else {
            idx[0] = 0;
            for (uint32_t d = 1; d < live; ++d) {
                if (++idx[d] < extent[d]) {
                    e += carry[d];
                    m = e / WH;
                    uint32_t in_m = e - m * WH;
                    asm("" : "+r"(in_m));
                    row = in_m / W;
                    col = in_m - row * W;
                    break;
                }
                idx[d] = 0;
            }
        }
        cls = ((idx[0] == extent[0] - 1) ? col_flag : 0) | ((idx[1] == extent[1] - 1) ? row_flag : 0);
    }
};

// Segments of rows [r, r_end) of a pre-transpose tile whose row 0 is source (m, row0) (column tile ctile): maximal runs
// inside one dst face, one src face and one src matrix (consecutive output rows = consecutive source rows; a matrix
// carry moves to the next matrix's row 0). fn(src tile, in-tile src row, dst row, rows).
template <typename Fn>
FORCE_INLINE void for_each_segment(
    uint32_t m,
    uint32_t row,
    uint32_t ctile,
    uint32_t r,
    uint32_t r_end,
    uint32_t H,
    uint32_t stc,
    uint32_t stpm,
    Fn&& fn) {
    while (r < r_end) {
        const uint32_t tile = m * stpm + (row / TILE_DIM) * stc + ctile;
        const uint32_t srow = row & (TILE_DIM - 1);
        uint32_t n = FACE_DIM - (r & (FACE_DIM - 1));
        const uint32_t n_src = FACE_DIM - (srow & (FACE_DIM - 1));
        n = n_src < n ? n_src : n;
        n = H - row < n ? H - row : n;
        n = r_end - r < n ? r_end - r : n;
        fn(tile, srow, r, n);
        r += n;
        row += n;
        if (row >= H) {
            row -= H;
            ++m;
        }
    }
}

// (m, row) advanced by k rows (k < 32; a matrix carry per H rows)
FORCE_INLINE void advance_rows(uint32_t& m, uint32_t& row, uint32_t k, uint32_t H) {
    row += k;
    while (row >= H) {
        row -= H;
        ++m;
    }
}

FORCE_INLINE uint32_t place(uint32_t at, uint32_t mod) {
    const uint32_t a = (at & ~(DRAM_ALIGN - 1)) + mod;
    return a < at ? a + DRAM_ALIGN : a;
}

}  // namespace transpose_window
