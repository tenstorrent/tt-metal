// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// aten_strided_copy: the partial-tile machinery shared by every regime's reader and writer (tile_copy,
// tile_copy_repeat, row_gather).
//
// A tile on the last tile column / row of the view is partial when the view ends mid-tile there. Its class
// (ROW_PARTIAL | COL_PARTIAL bits) selects a host-built run table (aten_strided_copy_program_descriptor.py
// `_class_run_table`): the data runs (valid face-row bands) and the zero runs (every other byte outside the valid rows,
// and the whole right face column when cols <= 16). Column tails (padding columns inside the valid rows) are not in
// the table.
//
// Zero-fill placement (host knob ZERO_FILL_IN_WRITER): the zero runs are filled into a block's cb_tile_block slots
// either by the reader (with its data reads, under its barrier) or by the writer, BEFORE it waits on the block: the
// writer is otherwise idle until the reader pushes, so the fill leaves the reader's critical path. The bytes are
// disjoint from everything the reader writes into the slot (data bands, column tails), and the writer has already
// flushed and popped the previous user of those slots, so no ordering beyond the writer's own read barrier (before
// its tile writes) is needed.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/tile_constants.h"
#include "aten_strided_copy_args.hpp"

namespace partial_tile {

constexpr uint32_t TILE_DIM = tt::constants::TILE_HEIGHT;  // the op refuses any other tile shape

// One partial class's run table, read in place from the common-runtime-arg region (no copy in the prologue).
template <uint32_t MAX_DATA_RUNS, uint32_t MAX_ZERO_RUNS>
struct ClassRuns {
    static constexpr uint32_t WORDS = 2 + MAX_DATA_RUNS + MAX_ZERO_RUNS;
    uint32_t n_data;
    uint32_t n_zero;
    uint32_t data[MAX_DATA_RUNS];  // (start << 16) | length
    uint32_t zero[MAX_ZERO_RUNS];  // (start << 16) | length
};

FORCE_INLINE uint32_t run_start(uint32_t run) { return run >> aten_strided_copy::RUN_START_SHIFT; }
FORCE_INLINE uint32_t run_length(uint32_t run) { return run & aten_strided_copy::RUN_LENGTH_MASK; }

// Zero the class's zero runs of the slot at `slot_addr`, from MEM_ZEROS in MEM_ZEROS_SIZE-bounded pieces. The raw
// stateful read must already point at this core (noc_async_read_set_state(get_noc_addr(MEM_ZEROS_BASE))). Runs start
// on face-row boundaries (16-B aligned), so the MEM_ZEROS source satisfies the L1 loopback alignment rule.
template <typename Runs>
FORCE_INLINE void zero_class_runs(uint32_t slot_addr, const tt_l1_ptr Runs& runs) {
    for (uint32_t i = 0; i < runs.n_zero; ++i) {
        uint32_t dst = slot_addr + run_start(runs.zero[i]);
        uint32_t remaining = run_length(runs.zero[i]);
        while (remaining > MEM_ZEROS_SIZE) {
            noc_async_read_with_state(MEM_ZEROS_BASE, dst, MEM_ZEROS_SIZE);
            dst += MEM_ZEROS_SIZE;
            remaining -= MEM_ZEROS_SIZE;
        }
        noc_async_read_with_state(MEM_ZEROS_BASE, dst, remaining);
    }
}

// The partial class of consecutive tiles of a walk whose innermost dims are (gather group g, tile column, tile row):
// the group extent is 1 when the walk has no gather dim (tile_copy, tile_copy_repeat's reader walk). A step only
// adds; a carry resets the dim (no division).
template <uint32_t ROW_PARTIAL, uint32_t COL_PARTIAL>
struct ClassWalk {
    uint32_t g, col, row;         // current indices
    uint32_t n_g, n_col, n_row;   // extents
    uint32_t col_flag, row_flag;  // class bit applied on the last tile column / row (0 when that edge is full)

    FORCE_INLINE void init(
        uint32_t g0,
        uint32_t col0,
        uint32_t row0,
        uint32_t extent_g,
        uint32_t extent_col,
        uint32_t extent_row,
        uint32_t valid_rows,
        uint32_t valid_cols) {
        g = g0;
        col = col0;
        row = row0;
        n_g = extent_g;
        n_col = extent_col;
        n_row = extent_row;
        col_flag = valid_cols < TILE_DIM ? COL_PARTIAL : 0;
        row_flag = valid_rows < TILE_DIM ? ROW_PARTIAL : 0;
    }
    FORCE_INLINE bool any_partial() const { return (col_flag | row_flag) != 0; }
    FORCE_INLINE uint32_t cls() const {
        return ((col == n_col - 1) ? col_flag : 0) | ((row == n_row - 1) ? row_flag : 0);
    }
    FORCE_INLINE void step() {
        if (++g < n_g) {
            return;
        }
        g = 0;
        if (++col < n_col) {
            return;
        }
        col = 0;
        if (++row == n_row) {
            row = 0;
        }
    }
};

// Column tails: the padding columns [valid_cols, 32) inside the valid rows of a column-partial tile (the class run
// tables leave them out: they share face rows with data). None when valid_cols is 16 (the right face column is a zero
// run) or
// 32. Zeroed from MEM_ZEROS at a source offset matching the destination mod 16 (L1 loopback rule); the raw stateful
// read must already point at this core (noc_async_read_set_state(get_noc_addr(MEM_ZEROS_BASE))).
template <uint32_t tile_bytes>
struct ColumnTails {
    static constexpr uint32_t FACE_DIM = tt::constants::FACE_HEIGHT;
    static constexpr uint32_t face_bytes = tile_bytes / (tt::constants::TILE_HW / tt::constants::FACE_HW);
    static constexpr uint32_t face_row_bytes = face_bytes / FACE_DIM;
    static constexpr uint32_t elem_bytes = face_row_bytes / FACE_DIM;
    uint32_t in_row_offset;  // in-tile offset of row 0's first padding column
    uint32_t bytes;          // padding bytes per row
    bool any;

    FORCE_INLINE void init(uint32_t valid_cols) {
        const uint32_t face_col = valid_cols & (FACE_DIM - 1);  // first padding column inside its face
        any = valid_cols < TILE_DIM && valid_cols != FACE_DIM;
        bytes = (FACE_DIM - face_col) * elem_bytes;
        in_row_offset = (valid_cols > FACE_DIM ? face_bytes : 0) + face_col * elem_bytes;
    }
    FORCE_INLINE void zero(uint32_t slot_addr, uint32_t rows) const {
        const uint32_t row0 = slot_addr + in_row_offset;
        for (uint32_t r = 0; r < rows; ++r) {
            const uint32_t dst = row0 + (r / FACE_DIM) * 2 * face_bytes + (r & (FACE_DIM - 1)) * face_row_bytes;
            noc_async_read_with_state(MEM_ZEROS_BASE + (dst & (NOC_L1_READ_ALIGNMENT_BYTES - 1)), dst, bytes);
        }
    }
};

// Writer side of the zero-fill placement: zero the zero runs of the next `block_extent` slots starting at
// `block_base` (the writer's cb_tile_block read pointer before it waits on the block), stepping `walk` once per slot.
// Returns whether any fill was issued (the caller then read-barriers before writing the block out).
template <typename Walk, typename Runs>
FORCE_INLINE bool zero_block_padding(
    Walk& walk, const tt_l1_ptr Runs* class_runs, uint32_t block_base, uint32_t block_extent, uint32_t tile_bytes) {
    bool issued = false;
    for (uint32_t t = 0; t < block_extent; ++t) {
        const uint32_t cls = walk.cls();
        walk.step();
        if (cls == 0) {
            continue;
        }
        if (!issued) {
            noc_async_read_set_state(get_noc_addr(MEM_ZEROS_BASE));
            issued = true;
        }
        zero_class_runs(block_base + t * tile_bytes, class_runs[cls - 1]);
    }
    return issued;
}

}  // namespace partial_tile
