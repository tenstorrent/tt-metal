// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// R16 matmul A-strip mover. Strip order: [row tile 0..2R-1][k tile].
// A chunk covers chunk_kt k tiles of one row block (2 * g_dim row tiles): one piece per row tile.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "r16_strip.hpp"

void kernel_main() {
    constexpr uint32_t cb_a = get_compile_time_arg_val(0);
    constexpr uint32_t semaphore_id = get_compile_time_arg_val(1);
    constexpr uint32_t kt_dim = get_compile_time_arg_val(2);
    constexpr uint32_t row_blocks = get_compile_time_arg_val(3);
    constexpr uint32_t g_dim = get_compile_time_arg_val(4);
    constexpr uint32_t chunk_kt = get_compile_time_arg_val(5);
    // Relay mode: the strip is passed core to core along the row. See r16_strip.hpp.
    constexpr bool relay = get_compile_time_arg_val(6) != 0;
    constexpr auto a_args = TensorAccessorArgs<7>();

    constexpr uint32_t rows_per_block = 2 * g_dim;
    constexpr uint32_t chunks_per_block = kt_dim / chunk_kt;
    constexpr R16StripShape shape{
        .cb = cb_a,
        .num_chunks = row_blocks * chunks_per_block,
        .pieces = rows_per_block,
        .tiles_per_piece = chunk_kt,
        .semaphore_id = semaphore_id,
    };

    const R16StripArgs args(0);
    auto piece_offset = [](uint32_t chunk, uint32_t piece) {
        const uint32_t row = rows_per_block * (chunk / chunks_per_block) + piece;
        return row * kt_dim + (chunk % chunks_per_block) * chunk_kt;
    };
    if constexpr (relay) {
        r16_chain_strip(args, shape, piece_offset);
    } else {
        // A is M x K, so its tile rows are kt_dim pages long, like the strip's.
        r16_move_strip(a_args, args, shape, piece_offset, [&](uint32_t chunk, uint32_t piece, uint32_t t) {
            return args.first_tile * kt_dim + piece_offset(chunk, piece) + t;
        });
    }
}
