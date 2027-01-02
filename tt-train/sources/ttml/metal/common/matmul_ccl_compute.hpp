// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Compute-kernel code of the matmuls fused with a CCL: all_gather_minimal_matmul_outer_dim_async and
// minimal_matmul_row_reduce_scatter_async.

#pragma once

#include <algorithm>
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"

// Copies only the real tiles of a partial block and pushes all of its rows: the caller reserves the whole block in
// out_cb.
inline void copy_and_pack_block(
    uint32_t in_cb, uint32_t out_cb, uint32_t M_block_tiles, uint32_t N_block_tiles, uint32_t rows, uint32_t cols) {
    CircularBuffer cb_out(out_cb);
    reconfig_data_format_srca(in_cb);
    pack_reconfig_data_format(out_cb);
    copy_init(in_cb);

    for (uint32_t m = 0; m < M_block_tiles; m++) {
        if (m < rows) {
            for (uint32_t n = 0; n < cols; n++) {
                tile_regs_acquire();
                tile_regs_wait();
                copy_tile(in_cb, (m * N_block_tiles) + n, 0);
                pack_tile<true>(0, out_cb, n);
                tile_regs_commit();
                tile_regs_release();
            }
        }
        cb_out.push_back(N_block_tiles);
    }
}

// One K block of a block's matmul, subblock by subblock: an M_block_tiles x K_block_tiles block of in0 times a
// K_block_tiles x N_block_tiles one of in1. The partials are packed to their tiles' places in out_cb, where, as in
// in1_cb, a row is full_N_block_tiles wide.
template <bool transpose_b>
inline void matmul_blocks(
    const uint32_t in0_cb,
    const uint32_t in1_cb,
    const uint32_t out_cb,
    const uint32_t M_block_tiles,
    const uint32_t N_block_tiles,
    const uint32_t full_N_block_tiles,
    const uint32_t K_block_tiles,
    const uint32_t subblock_h,
    const uint32_t subblock_w) {
    uint32_t in0_index_offset = 0;

    for (uint32_t M_start = 0; M_start < M_block_tiles; M_start += subblock_h) {
        const uint32_t rows = std::min(subblock_h, M_block_tiles - M_start);
        // A short last subblock gets its own init instead of padding the block.
        if (rows != subblock_h) {
            matmul_block_init(in0_cb, in1_cb, transpose_b, subblock_w, rows, K_block_tiles);
        }
        uint32_t in1_index_offset = 0;
        for (uint32_t N_start = 0; N_start < N_block_tiles; N_start += subblock_w) {
            tile_regs_acquire();

            uint32_t in0_index = in0_index_offset;
            uint32_t in1_index = in1_index_offset;

            for (uint32_t inner_dim = 0; inner_dim < K_block_tiles; inner_dim++) {
                matmul_block(in0_cb, in1_cb, in0_index, in1_index, 0, transpose_b, subblock_w, rows, K_block_tiles);
                in0_index++;
                in1_index += full_N_block_tiles;
            }
            tile_regs_commit();
            tile_regs_wait();
            uint32_t write_dst_index = 0;
            for (uint32_t h = 0; h < rows; h++) {
                for (uint32_t w = 0; w < subblock_w; w++) {
                    uint32_t out_tile_id = ((M_start + h) * full_N_block_tiles) + N_start + w;
                    pack_tile<true>(write_dst_index, out_cb, out_tile_id);
                    write_dst_index++;
                }
            }
            tile_regs_release();

            in1_index_offset += subblock_w;
        }
        if (rows != subblock_h) {
            matmul_block_init(in0_cb, in1_cb, transpose_b, subblock_w, subblock_h, K_block_tiles);
        }
        in0_index_offset += rows * K_block_tiles;
    }
}
