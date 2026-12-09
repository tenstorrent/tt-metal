// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy: the element-space walk shared by the readers whose output tiles are not whole source tiles
// (row_gather, element_gather_tile, element_gather_general).
//
// A position is an element of src split as (matrix, row < H, col < W); every walk / row / column delta is split the
// same way on the host (aten_strided_copy_program_descriptor.py `_split_position`), so position += delta is three adds
// and at most one carry per component: no division on the hot path. The walk keeps one position per level (level d =
// the output tile whose walk digits 0..d-1 are zero and d.. are the current ones), so a carry restores the lower levels
// by copying instead of rewinding with a multiply.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace element_walk {

struct Pos {
    uint32_t m;    // source matrix
    uint32_t row;  // row inside the matrix, < H
    uint32_t col;  // column inside the row, < W
};

// p += delta: each component of delta is below its radix, so one carry per component at most
FORCE_INLINE void advance(Pos& p, const Pos& delta, uint32_t W, uint32_t H) {
    p.col += delta.col;
    p.row += delta.row;
    p.m += delta.m;
    if (p.col >= W) {
        p.col -= W;
        ++p.row;
    }
    if (p.row >= H) {
        p.row -= H;
        ++p.m;
    }
}

// CORE_START_FROM_INDEX (work_split_common.hpp): the position of every live walk level from this core's walk digits.
// level d = base + sum over k >= d of idx[k] * delta[k] (in elements), split into (matrix, row, col): two divisions per
// live level, once per kernel. Levels from live_rank up are never read (a dim of extent 1 never steps), so they are
// left unset.
FORCE_INLINE void start_levels(
    uint32_t base,
    const tt_l1_ptr Pos* delta,
    const uint32_t* idx,
    uint32_t live_rank,
    uint32_t W,
    uint32_t H,
    Pos* level) {
    const uint32_t matrix_elems = W * H;
    uint32_t e = base;
    for (uint32_t d = live_rank; d-- > 0;) {
        const Pos& step = delta[d];
        e += idx[d] * (step.m * matrix_elems + step.row * W + step.col);
        const uint32_t m = e / matrix_elems;
        const uint32_t in_matrix = e - m * matrix_elems;
        const uint32_t row = in_matrix / W;
        level[d] = Pos{m, row, in_matrix - row * W};
    }
}

// Step the walk odometer one output tile: dim 0 advances level 0; a carry steps the next dim and copies its level down.
// At the end of the walk every digit wraps to 0 and no level moves (no position past the view is ever formed).
template <uint32_t max_rank>
FORCE_INLINE void step(
    uint32_t* idx, Pos* level, const tt_l1_ptr uint32_t* extent, const tt_l1_ptr Pos* delta, uint32_t W, uint32_t H) {
    if (++idx[0] < extent[0]) {
        advance(level[0], delta[0], W, H);
        return;
    }
    idx[0] = 0;
    for (uint32_t d = 1; d < max_rank; ++d) {
        if (++idx[d] < extent[d]) {
            advance(level[d], delta[d], W, H);
            for (uint32_t e = 0; e < d; ++e) {
                level[e] = level[d];
            }
            return;
        }
        idx[d] = 0;
    }
}

}  // namespace element_walk
