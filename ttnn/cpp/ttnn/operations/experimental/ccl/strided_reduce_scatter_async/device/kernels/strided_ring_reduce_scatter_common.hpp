// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <utility>

/**
 * Common utility functions for ring reduce scatter kernels.
 */

/**
 * Given the index of the slice being processed in this ring iteration, compute:
 *   - mm_N_full_blocks_per_slice: the number of mm_N_full_block_wt-wide N-blocks that
 *     cover the slice (may be more than 1 when the slice straddles an N-block boundary, or
 *     fewer than the full N when slice_Wt < mm_N_full_block_wt).
 *   - cols_before_actual_slice: the number of columns at the start of the first covering
 *     N-block that lie to the LEFT of the slice (i.e. that must be skipped). Zero when
 *     slice_Wt is divisible by mm_N_full_block_wt and the slice is aligned.
 *
 * Returns {mm_N_full_blocks_per_slice, cols_before_actual_slice}.
 */
FORCE_INLINE std::pair<uint32_t, uint32_t> get_slice_N_block_info(
    const uint32_t actual_slice_idx, const uint32_t slice_Wt, const uint32_t mm_N_full_block_wt) {
    const uint32_t slice_actual_begin = actual_slice_idx * slice_Wt;
    const uint32_t slice_actual_end = slice_actual_begin + slice_Wt;
    const uint32_t slice_N_begin = (slice_actual_begin / mm_N_full_block_wt) * mm_N_full_block_wt;
    const uint32_t slice_N_end =
        ((slice_actual_end + mm_N_full_block_wt - 1) / mm_N_full_block_wt) * mm_N_full_block_wt;
    const uint32_t mm_N_full_blocks_per_slice = (slice_N_end - slice_N_begin) / mm_N_full_block_wt;
    const uint32_t cols_before_actual_slice = slice_actual_begin - slice_N_begin;
    return {mm_N_full_blocks_per_slice, cols_before_actual_slice};
}

/**
 * Row scatter (dim 2, RS_SCATTER_ROWS): slice s is rows [s * rows_per_slice, (s + 1) * rows_per_slice) of the full
 * width. Its tiles come from every N block (one chunk piece per MM core column) and from the MM core rows
 * first .. last that hold those rows (rows_per_core rows each); their rows outside the slice are ghost tiles.
 */
struct RowSliceCores {
    uint32_t first;
    uint32_t last;
};

FORCE_INLINE RowSliceCores get_row_slice_cores(
    const uint32_t slice_idx, const uint32_t rows_per_slice, const uint32_t rows_per_core, const uint32_t mm_cores_y) {
    const uint32_t first_row = slice_idx * rows_per_slice;
    const uint32_t last = (first_row + rows_per_slice - 1) / rows_per_core;
    return {first_row / rows_per_core, last < mm_cores_y - 1 ? last : mm_cores_y - 1};
}

FORCE_INLINE uint32_t wrap_slice_idx(const int32_t slice_idx, const bool direction, const uint32_t ring_size) {
    /**
     * Wrap the slice index to the range [0, ring_size)
     * based on the direction of the ring.
     */
    if (direction) {
        return slice_idx < 0 ? slice_idx + ring_size : slice_idx;
    } else {
        return slice_idx >= (int)ring_size ? (uint32_t)slice_idx - ring_size : (uint32_t)slice_idx;
    }
}

FORCE_INLINE uint32_t get_effective_chunk_width_in_tiles(
    const uint32_t chunk_idx, const uint32_t chunk_width_in_tiles, const uint32_t mm_N_full_block_wt) {
    /**
     * Get the effective width of the chunk in tiles,
     * given that it may end with a partial row at
     * the end of the N-block.
     */
    const uint32_t start_col = chunk_idx * chunk_width_in_tiles;
    const uint32_t remaining_width = mm_N_full_block_wt - start_col;

    return std::min(remaining_width, chunk_width_in_tiles);
}

// A tile advance decomposed into whole chunk-pieces / rows / columns
struct TileAdvanceSteps {
    uint32_t pieces;  // whole chunk-pieces to advance (added to mm_core_idx)
    uint32_t rows;    // whole rows to advance within a chunk piece
    uint32_t cols;    // remaining columns to advance
};

FORCE_INLINE TileAdvanceSteps
decompose_tile_advance(uint32_t advance_by_tiles, const uint32_t subchunk_size, const uint32_t chunk_width_in_tiles) {
    /**
     * Decompose 'advance_by_tiles' into whole chunk-pieces, whole rows, and residual columns.
     * This carries the (only) two divisions; call once per run, not per tile.
     * Note: subchunk_size == mm_block_unit_ht * chunk_width_in_tiles
     */
    uint32_t pieces = 0;
    if (advance_by_tiles >= subchunk_size) [[unlikely]] {
        pieces = advance_by_tiles / subchunk_size;
        advance_by_tiles -= pieces * subchunk_size;
    }
    uint32_t rows = 0;
    if (advance_by_tiles >= chunk_width_in_tiles) {
        rows = advance_by_tiles / chunk_width_in_tiles;
        advance_by_tiles -= rows * chunk_width_in_tiles;
    }
    return {pieces, rows, advance_by_tiles};
}

FORCE_INLINE void get_next_tile_coordinates(
    uint32_t& tile_row_in_mm_M_unit_block,
    uint32_t& chunk_col_in_tiles,
    uint32_t& mm_core_idx,
    const TileAdvanceSteps& steps,
    const uint32_t chunk_width_in_tiles,
    const uint32_t mm_block_unit_ht) {
    /**
     * Update the within-chunk-piece coordinates of a tile by a precomputed advance
     * (see decompose_tile_advance). Division-free: only adds, compares and subtracts.
     * Equivalent to the original divide-per-call form; the two divisions have been hoisted out.
     */
    mm_core_idx += steps.pieces;

    if (steps.rows != 0) {
        const uint32_t new_row = tile_row_in_mm_M_unit_block + steps.rows;
        if (new_row >= mm_block_unit_ht) {
            mm_core_idx += 1;
            tile_row_in_mm_M_unit_block = new_row - mm_block_unit_ht;
        } else {
            tile_row_in_mm_M_unit_block = new_row;
        }
    }

    uint32_t new_col = chunk_col_in_tiles + steps.cols;
    if (new_col >= chunk_width_in_tiles) {
        tile_row_in_mm_M_unit_block += 1;
        new_col -= chunk_width_in_tiles;
        if (tile_row_in_mm_M_unit_block >= mm_block_unit_ht) {
            mm_core_idx += 1;
            tile_row_in_mm_M_unit_block = 0;
        }
    }

    chunk_col_in_tiles = new_col;
}

/**
 * Return the actual height (in tiles) of the M-block at index m_block_iter.
 * All blocks except the last have height mm_block_ht. The last block is clamped
 * to the remaining rows, which may be less than mm_block_ht when slice_Ht_per_core
 * is not a multiple of mm_block_ht.
 */
FORCE_INLINE uint32_t get_current_mm_block_ht(
    const uint32_t m_block_iter,
    const uint32_t mm_M_unit_blocks_per_core,
    const uint32_t mm_block_ht,
    const uint32_t slice_Ht_per_core) {
    return (m_block_iter == mm_M_unit_blocks_per_core - 1) ? (slice_Ht_per_core - m_block_iter * mm_block_ht)
                                                           : mm_block_ht;
}

FORCE_INLINE uint32_t how_many_tiles_to_read_formula(
    const uint32_t tile_row_in_mm_M_unit_block,
    const uint32_t chunk_col_in_tiles,
    const uint32_t mm_core_idx,
    const uint32_t advance_by_tiles,
    const uint32_t last_mm_core_idx,
    const uint32_t subchunk_size,
    const uint32_t chunk_width_in_tiles) {
    /**
     * Calculate the number of tiles to read from the current chunk piece.
     */
    if (mm_core_idx > last_mm_core_idx) {
        return 0;
    }
    const uint32_t current_tile_offset = tile_row_in_mm_M_unit_block * chunk_width_in_tiles + chunk_col_in_tiles;
    const uint32_t current_block_tiles_remaining = subchunk_size - current_tile_offset - 1;
    const uint32_t future_blocks_tiles = (last_mm_core_idx - mm_core_idx) * subchunk_size;
    const uint32_t all_tiles = current_block_tiles_remaining + future_blocks_tiles;
    return 1 + all_tiles / advance_by_tiles;
}

FORCE_INLINE std::pair<uint32_t, uint32_t> coordinates_to_slice_coordinates(
    const uint32_t tile_row_in_mm_M_unit_block,
    const uint32_t chunk_col_in_tiles,
    const uint32_t mm_core_idx,
    const uint32_t N_full_block_idx,
    const uint32_t M_block_idx,
    const uint32_t chunk_idx,
    const uint32_t N_full_block_wt,
    const uint32_t tiles_ht_per_core,
    const uint32_t mm_block_unit_ht,
    const uint32_t chunk_width_in_tiles) {
    const uint32_t rows_before_this_core = mm_core_idx * tiles_ht_per_core;
    const uint32_t rows_before_piece = M_block_idx * mm_block_unit_ht;
    const uint32_t slice_row = rows_before_this_core + rows_before_piece + tile_row_in_mm_M_unit_block;
    const uint32_t slice_col =
        N_full_block_idx * N_full_block_wt + chunk_idx * chunk_width_in_tiles + chunk_col_in_tiles;

    return {slice_row, slice_col};
}

FORCE_INLINE uint32_t
slice_coordinates_to_slice_tile_index(const uint32_t slice_row, const uint32_t slice_col, const uint32_t slice_Wt) {
    return slice_row * slice_Wt + slice_col;
}

FORCE_INLINE uint32_t slice_coordinates_to_global_tile_index(
    const uint32_t slice_row,
    const uint32_t slice_col,
    const uint32_t slice_idx,
    const uint32_t slice_Wt,
    const uint32_t global_Wt) {
    const uint32_t global_col = slice_col + slice_idx * slice_Wt;
    return slice_row * global_Wt + global_col;
}

FORCE_INLINE std::pair<uint32_t, uint32_t> coordinates_to_tile_indices(
    const uint32_t tile_row_in_mm_M_unit_block,
    const uint32_t chunk_col_in_tiles,
    const uint32_t mm_core_idx,
    const uint32_t N_full_block_idx,
    const uint32_t M_block_idx,
    const uint32_t chunk_idx,
    const uint32_t N_full_block_wt,
    const uint32_t tiles_ht_per_core,
    const uint32_t mm_block_unit_ht,
    const uint32_t chunk_width_in_tiles,
    const uint32_t actual_slice_idx,
    const uint32_t slice_Wt,
    const uint32_t input_tensor_Wt) {
    const auto [slice_row, slice_col] = coordinates_to_slice_coordinates(
        tile_row_in_mm_M_unit_block,
        chunk_col_in_tiles,
        mm_core_idx,
        N_full_block_idx,
        M_block_idx,
        chunk_idx,
        N_full_block_wt,
        tiles_ht_per_core,
        mm_block_unit_ht,
        chunk_width_in_tiles);
    return {
        slice_coordinates_to_slice_tile_index(slice_row, slice_col, slice_Wt),
        slice_coordinates_to_global_tile_index(slice_row, slice_col, actual_slice_idx, slice_Wt, input_tensor_Wt)};
}
