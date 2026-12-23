// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "internal/risc_attribs.h"

// Chunk geometry of the strided all-gather kernels.

FORCE_INLINE uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

FORCE_INLINE void advance_subchunk(
    uint32_t& tensor_row, uint32_t& subchunk_start_row, uint32_t& subchunk_end_row, uint32_t subchunk_height_stride) {
    uint32_t new_subchunk_rows = tensor_row - subchunk_end_row;
    subchunk_start_row = subchunk_start_row + subchunk_height_stride;
    subchunk_end_row = subchunk_end_row + subchunk_height_stride;
    tensor_row = subchunk_start_row + (new_subchunk_rows - 1);
}

FORCE_INLINE int32_t get_chunk_tile(
    uint32_t& tensor_row,
    uint32_t& tensor_col,
    uint32_t num_workers,
    uint32_t& subchunk_start_row,
    uint32_t& subchunk_end_row,
    uint32_t subchunk_height_stride,
    uint32_t chunk_start_col,
    uint32_t chunk_end_col,
    uint32_t chunk_width,
    uint32_t tensor_Wt,
    uint32_t tensor_Ht,
    bool transposed = false) {
    // Compute the returned tile index
    uint32_t tile_index = -1;
    if (tensor_row < tensor_Ht) {
        tile_index = transposed ? tensor_col * tensor_Ht + tensor_row : tensor_row * tensor_Wt + tensor_col;
    }

    // Update the next tensor row and col
    tensor_col = tensor_col + num_workers;
    if (tensor_col > chunk_end_col) {
        uint32_t tensor_col_chunk_space = tensor_col - chunk_start_col;
        uint32_t tensor_row_delta = tensor_col_chunk_space / chunk_width;
        tensor_row = tensor_row + tensor_row_delta;
        tensor_col = chunk_start_col + tensor_col_chunk_space - (tensor_row_delta * chunk_width);
        if (tensor_row > subchunk_end_row) {
            advance_subchunk(tensor_row, subchunk_start_row, subchunk_end_row, subchunk_height_stride);
        }
    }

    // Return the tile index
    return tile_index;
}

FORCE_INLINE uint32_t
get_sender_id(uint32_t direction, uint32_t my_chip_id, uint32_t slices_received, uint32_t ring_size) {
    int32_t sender_chip_id;
    if (direction == 1) {
        sender_chip_id = my_chip_id + slices_received + 1;
        return (sender_chip_id >= (int)ring_size) ? sender_chip_id - ring_size : sender_chip_id;
    } else {
        sender_chip_id = my_chip_id - (slices_received + 1);
        return (sender_chip_id < 0) ? ring_size + sender_chip_id : sender_chip_id;
    }
}

FORCE_INLINE uint32_t next_mm_aligned_chunk_height(
    uint32_t input_chunk_start_tile, uint32_t M_tiles_per_core, uint32_t input_tensor_Wt, uint32_t mm_block_h) {
    uint32_t input_row = input_chunk_start_tile / input_tensor_Wt;
    if ((input_row + mm_block_h) > M_tiles_per_core) {
        return M_tiles_per_core - input_row;
    } else {
        return mm_block_h;
    }
}

// Advance chunk_start_tile past one chunk without moving data
FORCE_INLINE void advance_chunk_start_tile(
    uint32_t& chunk_start_tile, uint32_t chunk_width, uint32_t subchunk_height, uint32_t input_tensor_Wt) {
    uint32_t chunk_start_row = chunk_start_tile / input_tensor_Wt;
    uint32_t new_chunk_start_tile = chunk_start_tile + chunk_width;
    uint32_t new_chunk_row = new_chunk_start_tile / input_tensor_Wt;
    if (new_chunk_row != chunk_start_row) {
        chunk_start_tile = (chunk_start_row + subchunk_height) * input_tensor_Wt;
    } else {
        chunk_start_tile = new_chunk_start_tile;
    }
}
