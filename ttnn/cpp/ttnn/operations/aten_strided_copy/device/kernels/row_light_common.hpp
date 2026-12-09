// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy, the light row_gather path (Perf 2, perf_experiments/decode_lean): every output tile has ONE valid
// row, its row 0, which is one 32-element piece = the face-0 row + the face-1 row of one source tile row (decode head
// splits, last-token slices, single-row selects). Kernel: aten_strided_copy_row_light.cpp.
//
// Common-runtime-arg layout (host: create_row_light_descriptor in aten_strided_copy_program_descriptor.py):
//   [0] src_addr  [1] dst_addr  [2] valid_cols  [3] W  [4] H  [5] src_tile_cols  [6] src_tiles_per_matrix
//   [7] n_tc (walk extent 0 = output tile columns)
//   [8, 8+R)        walk extents (dim 0 fastest; output order: tc, tr, outer dims)
//   [8+R, 8+2R)     carry deltas C[d] = delta[d] - sum_{k<d} (extent[k] - 1) * delta[k] (mod 2^32): the element step
//                   when dim d steps and every lower dim wraps
//   [8+2R, 8+2R+3)  dim 0's element delta split as (matrix, row, col) (the common step: no division)
//   then work_split::SPLIT_ARGS, then the 3 partial-class tables (partial_tile_common.hpp layout), then the per-core
//   start table: 4 words per kernel core in row-major order, [m, row, col, tile column] of the core's first tile (zeros
//   for an idle core). Common args are multicast once, so the table costs no per-core dispatch, and a one-tile core
//   runs no division at all.
//
// Walk: the position is kept both as an element index `e` and split (m, row, col). The common step adds dim 0's split
// delta (one carry per component); a carry into dim d > 0 adds C[d] to e and re-splits it (two divisions, once per
// extent-0 tiles).

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/tile_constants.h"
#include "aten_strided_copy_args.hpp"
#include "work_split_common.hpp"

namespace row_light {

constexpr uint32_t TILE_DIM = tt::constants::TILE_HEIGHT;
constexpr uint32_t FACE_DIM = tt::constants::FACE_HEIGHT;
constexpr uint32_t DRAM_ALIGN = NOC_DRAM_READ_ALIGNMENT_BYTES;

struct Pos {
    uint32_t m, row, col;
};

template <uint32_t R, uint32_t CLASS_WORDS>
struct Args {
    static constexpr uint32_t SRC_ADDR = 0, DST_ADDR = 1, VALID_COLS = 2, W = 3, H = 4, STC = 5, STPM = 6, NTC = 7;
    static constexpr uint32_t EXTENT = 8;
    static constexpr uint32_t CARRY = EXTENT + R;
    static constexpr uint32_t STEP0 = CARRY + R;
    static constexpr uint32_t SPLIT = STEP0 + 3;
    static constexpr uint32_t CLASS = SPLIT + work_split::SPLIT_ARGS;
    static constexpr uint32_t TABLE = CLASS + 3 * CLASS_WORDS;
};

// The core's walk: tile count, digits, element index and split position of its current tile.
template <uint32_t R, uint32_t CLASS_WORDS>
struct Walk {
    using A = Args<R, CLASS_WORDS>;
    uint32_t idx[R];
    uint32_t e;
    Pos p;
    uint32_t W, H, WH;
    const tt_l1_ptr uint32_t* extent;
    const tt_l1_ptr uint32_t* carry;
    Pos step0;
    uint32_t live;

    FORCE_INLINE void split() {
        const uint32_t m = e / WH;
        uint32_t in_m = e - m * WH;
        asm("" : "+r"(in_m));  // keep the remainder a multiply-subtract (no second divide)
        const uint32_t row = in_m / W;
        p = Pos{m, row, in_m - row * W};
    }

    // returns the core's tile count (0: an idle core of the kernel's core set); its first output tile (walk order =
    // dst page) in *first
    FORCE_INLINE uint32_t init(uint32_t* first) {
        W = get_common_arg_val<uint32_t>(A::W);
        H = get_common_arg_val<uint32_t>(A::H);
        WH = W * H;
        extent = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::EXTENT));
        carry = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::CARRY));
        step0 =
            Pos{get_common_arg_val<uint32_t>(A::STEP0),
                get_common_arg_val<uint32_t>(A::STEP0 + 1),
                get_common_arg_val<uint32_t>(A::STEP0 + 2)};
        // work_split::core_share's rule, with the core index taken once
        const tt_l1_ptr uint32_t* sp = reinterpret_cast<const tt_l1_ptr uint32_t*>(get_common_arg_addr(A::SPLIT));
        const uint32_t i = get_relative_logical_y() * sp[0] + get_relative_logical_x();
        live = sp[6];
        if (i >= sp[1]) {
            return 0;
        }
        const uint32_t n1 = sp[2], u1 = sp[3], u2 = sp[4];
        const uint32_t count = i < n1 ? u1 : u2;
        *first = i < n1 ? i * u1 : n1 * u1 + (i - n1) * u2;
        // the first tile's position and tile column straight from the host's table; the digits (divisions) only when
        // the core steps at all
        const tt_l1_ptr uint32_t* ent = reinterpret_cast<const tt_l1_ptr uint32_t*>(
            get_common_arg_addr(A::TABLE + aten_strided_copy::LIGHT_START_ENTRY * i));
        p = Pos{ent[0], ent[1], ent[2]};
        if (count > 1) {
            work_split::walk_digits<R>(*first, extent, live, idx);
            e = p.m * WH + p.row * W + p.col;
        } else {
            for (uint32_t d = 1; d < R; ++d) {
                idx[d] = 0;  // a one-tile core never steps past its tile: only idx[0] (its column class) is read
            }
            e = 0;
        }
        idx[0] = ent[3];
        return count;
    }

    FORCE_INLINE void step() {
        if (++idx[0] < extent[0]) {
            e += carry[0];
            p.col += step0.col;
            p.row += step0.row;
            p.m += step0.m;
            if (p.col >= W) {
                p.col -= W;
                ++p.row;
            }
            if (p.row >= H) {
                p.row -= H;
                ++p.m;
            }
            return;
        }
        idx[0] = 0;
        for (uint32_t d = 1; d < live; ++d) {
            if (++idx[d] < extent[d]) {
                e += carry[d];
                split();
                return;
            }
            idx[d] = 0;
        }
    }
};

}  // namespace row_light
