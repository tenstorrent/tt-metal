// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// aten_compare — the output-tile walk shared by the reader, compute and writer kernels (tile_stream regime).
//
// The walk is a 5-level odometer over the output tiles: three leading (batch) dims, then the two tile axes of a
// matrix in the program's walk order (row-major: ht then wt, wt fastest; ht-fastest when only row-kind operands are
// broadcast, so a row page stays resident down a tile column). A core owns a contiguous run of this walk.
//
// Every tensor (a, b, out) maps the walk to its own page ids by strides (0 along a dim the tensor is broadcast over;
// `op_Ht > 1 ? ht : 0`, `op_Wt > 1 ? wt : 0`). Stepping the odometer reports the level that incremented without a
// wrap; each tensor adds its precomputed delta for that level, so page ids are stepped with counters — no per-tile
// div / mod. The host computes the deltas (aten_compare_program_descriptor.py, _walk_plan) as
//   delta[d] = stride[d] - sum_{j > d} (ext[j] - 1) * stride[j]   (mod 2^32).
//
// Fast path (`walk_linear`, compile time): when every tensor's page id equals the walk index (none / none operands,
// tile-aligned output) the kernels step a plain counter and read none of the walk args — measured: on 1-4 tiles per
// core the walk's arg loads and stepping cost the reader 0.25-0.9 us.
//
// Runtime-arg layouts (host and kernels agree on these offsets; the arrays are common runtime args, the start
// position is a per-core runtime arg):
//   ext[WALK_DIMS]       extents of the walk levels, outermost first
//   delta_T[WALK_DIMS]   per-tensor page-id deltas
//   ctr0[WALK_DIMS]      the core's first walk position;  idx0_T  the tensor's page id there

#pragma once

#include <cstdint>

namespace aten_compare {

constexpr uint32_t WALK_DIMS = 5;
constexpr uint32_t TILE_DIM = 32;

struct Walk {
    uint32_t ctr[WALK_DIMS];
    uint32_t ext[WALK_DIMS];

    // Move to the next output tile of the walk; returns the level (0 = outermost) that incremented without wrapping.
    uint32_t advance() {
        for (uint32_t d = WALK_DIMS - 1; d > 0; --d) {
            if (++ctr[d] < ext[d]) {
                return d;
            }
            ctr[d] = 0;
        }
        ++ctr[0];
        return 0;
    }
};

struct TileIndex {
    uint32_t idx;
    uint32_t delta[WALK_DIMS];

    void step(uint32_t level) { idx += delta[level]; }
};

// Loaders: `Common` / `PerCore` are the kernel-type's arg getters (get_common_arg_val / get_arg_val).
template <typename Getter>
inline void load_array(uint32_t* dst, Getter get, uint32_t first) {
    for (uint32_t i = 0; i < WALK_DIMS; ++i) {
        dst[i] = get(first + i);
    }
}

// ---- row1_gather regime (out_H == 1: every output tile has one valid row) ----
//
// A core's run is consumed in *working tiles*: up to `gather_tiles` consecutive output tiles of the walk whose row 0s
// are stacked as the rows of one tile (the reader gathers them, compute runs once per working tile, the writer
// scatters the result rows back into whole output tiles). A working tile also ends at the core's last tile and, when
// `break_at_row_end` (a resident broadcast operand: with out_H == 1 its page depends on the leading dims only, so it
// can change only between output rows), at the last tile of an output row — so the operand's one pinned page serves
// every row of the working tile. Reader, compute and writer all segment their walk with this one function, so they
// agree on every working tile's extent by construction. The walk is row-major (wt fastest, level WALK_DIMS - 1).
//   visit(j)     output tile j of the working tile, at the walk's current position
//   step(level)  the walk advanced to the next output tile (level from Walk::advance); not called past the last tile
// Returns the working tile's row count; `tiles_left` (the core's output tiles not yet visited) is decremented by it.
template <typename Visit, typename Step>
inline uint32_t walk_working_tile(
    Walk& walk,
    uint32_t& tiles_left,
    uint32_t gather_tiles,
    bool break_at_row_end,
    const Visit& visit,
    const Step& step) {
    constexpr uint32_t wt_level = WALK_DIMS - 1;
    uint32_t rows = 0;
    bool last;
    do {
        visit(rows);
        ++rows;
        const bool row_end = walk.ctr[wt_level] + 1 == walk.ext[wt_level];
        last = --tiles_left == 0 || rows == gather_tiles || (break_at_row_end && row_end);
        if (tiles_left != 0) {
            step(walk.advance());
        }
    } while (!last);
    return rows;
}

// Byte offset of working-tile row j inside a tile of `row_bytes`-wide face rows: the row's left half (face 0 or 2) —
// its right half is one face (16 face rows) further. Working rows sit `row_stride` face-tile rows apart (2-byte
// holders use the even rows only: a gathered DRAM piece must land at the same offset mod 64 as its source).
inline uint32_t gather_row_offset(uint32_t j, uint32_t row_stride, uint32_t row_bytes) {
    constexpr uint32_t FACE_ROWS = 16;
    const uint32_t r = j * row_stride;
    return (r / FACE_ROWS) * 2 * FACE_ROWS * row_bytes + (r % FACE_ROWS) * row_bytes;
}

}  // namespace aten_compare
