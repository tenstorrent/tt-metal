// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// R16 matmul B-strip mover, then C writer. Strip order: [k tile][column tile 0..2C-1].
// A chunk covers chunk_kt k tiles: one piece per k tile.
// With R16_OUT_IN_PLACE compute packs straight into the output tensor and nothing is written here.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "r16_block.hpp"
#include "r16_strip.hpp"

void kernel_main() {
    constexpr uint32_t cb_b = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t semaphore_id = get_compile_time_arg_val(2);
    constexpr uint32_t kt_dim = get_compile_time_arg_val(3);
    constexpr R16BlockGrid grid{
        .row_blocks = get_compile_time_arg_val(4),
        .col_blocks = get_compile_time_arg_val(5),
        .g_dim = get_compile_time_arg_val(6),
        .c_dim = get_compile_time_arg_val(7),
    };
    constexpr uint32_t chunk_kt = get_compile_time_arg_val(8);
    constexpr uint32_t n_cols = get_compile_time_arg_val(9);
    // Relay mode: 0 is off; 1 + h means the strip travels as two halves and a sender here sends
    // half h. See r16_strip.hpp.
    constexpr uint32_t relay_half = get_compile_time_arg_val(10);
    constexpr uint32_t alt_semaphore_id = get_compile_time_arg_val(11);
    constexpr uint32_t staging_semaphore_id = get_compile_time_arg_val(12);
    constexpr auto b_args = TensorAccessorArgs<13>();
    // The halves are halves of one column block: compute then waits for both, chunk by chunk.
    static_assert(relay_half == 0 || grid.col_blocks == 1);

    const R16StripArgs args(0);

    if constexpr (relay_half != 0) {
        constexpr uint32_t half = relay_half - 1;
        constexpr uint32_t strip_cols = grid.region_cols();
        constexpr uint32_t half_cols = strip_cols / 2;
        constexpr R16StripShape shape{
            .cb = cb_b,
            .num_chunks = kt_dim / chunk_kt,
            .pieces = chunk_kt,
            .tiles_per_piece = half_cols,
            .semaphore_id = semaphore_id,
        };
        // A sender's shard is its half alone: [k tile][half_cols column tiles].
        r16_move_split_strip(
            args,
            shape,
            half,
            alt_semaphore_id,
            staging_semaphore_id,
            [](uint32_t chunk, uint32_t piece) { return (chunk * chunk_kt + piece) * strip_cols + half * half_cols; },
            [](uint32_t chunk, uint32_t piece) { return (chunk * chunk_kt + piece) * half_cols; });
    } else {
        // The strip goes out column block by column block, the order compute consumes it in: the
        // first Dst blocks then wait only for the columns they use.
        constexpr uint32_t strip_cols = grid.region_cols();
        constexpr uint32_t block_cols = 2 * grid.c_dim;
        constexpr uint32_t chunks_per_block = kt_dim / chunk_kt;
        constexpr R16StripShape shape{
            .cb = cb_b,
            .num_chunks = grid.col_blocks * chunks_per_block,
            .pieces = chunk_kt,
            .tiles_per_piece = block_cols,
            .semaphore_id = semaphore_id,
        };

        auto k_tile = [](uint32_t chunk, uint32_t piece) { return (chunk % chunks_per_block) * chunk_kt + piece; };
        auto first_col = [](uint32_t chunk) { return (chunk / chunks_per_block) * block_cols; };
        r16_move_strip(
            b_args,
            args,
            shape,
            [&](uint32_t chunk, uint32_t piece) { return k_tile(chunk, piece) * strip_cols + first_col(chunk); },
            [&](uint32_t chunk, uint32_t piece, uint32_t t) {
                return k_tile(chunk, piece) * n_cols + args.first_tile + first_col(chunk) + t;
            });
    }

#ifndef R16_OUT_IN_PLACE
    constexpr auto c_args = TensorAccessorArgs<decltype(b_args)::next_compile_time_args_offset()>();
    const uint32_t c_addr = get_arg_val<uint32_t>(R16StripArgs::COUNT);
    const uint32_t c_row0 = get_arg_val<uint32_t>(R16StripArgs::COUNT + 1);
    const auto c = TensorAccessor(c_args, c_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    for (uint32_t index = 0; index < grid.num_blocks(); ++index) {
        const R16Block block = grid.block(index);
        cb_wait_front(cb_out, grid.tiles_per_block());
        uint32_t l1_addr = get_read_ptr(cb_out);
        // Compute packs a block combo by combo, 4 tiles each, in Dst slot order.
        for (uint32_t combo = 0; combo < grid.combos(); ++combo) {
            for (uint32_t slot = 0; slot < R16BlockGrid::TILES_PER_COMBO; ++slot) {
                const uint32_t row = c_row0 + grid.tile_row(block, combo, slot);
                const uint32_t col = args.first_tile + grid.tile_col(block, combo, slot);
                noc_async_write(l1_addr, c.get_noc_addr(row * n_cols + col), tile_bytes);
                l1_addr += tile_bytes;
            }
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, grid.tiles_per_block());
    }
#endif
}
