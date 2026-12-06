// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// R16 matmul B-strip mover, then C writer. Strip layout and chunks: R16BStrip.
// It also reads its share of an A strip that the core's A mover sends without owning it.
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
    constexpr uint32_t cb_a = get_compile_time_arg_val(13);
    constexpr uint32_t a_read_semaphore_id = get_compile_time_arg_val(14);
    constexpr uint32_t b_read_semaphore_id = get_compile_time_arg_val(15);
    static constexpr R16AStrip a_strip{
        .kt_dim = kt_dim,
        .row_blocks = grid.row_blocks,
        .g_dim = grid.g_dim,
        .chunk_kt = get_compile_time_arg_val(16),
    };
    constexpr bool a_from_tensor = get_compile_time_arg_val(17) != 0;
    constexpr bool b_from_tensor = get_compile_time_arg_val(18) != 0;
    constexpr uint32_t write_turn_semaphore_id = get_compile_time_arg_val(19);
    constexpr auto a_args = TensorAccessorArgs<20>();
    constexpr auto b_args = TensorAccessorArgs<decltype(a_args)::next_compile_time_args_offset()>();
    // The halves are halves of one column block: compute then waits for both, chunk by chunk.
    static_assert(relay_half == 0 || grid.col_blocks == 1);

    const R16StripArgs args(0);
    // The column block this core's region starts with. An in-place output is not written out, so
    // its regions all start with the first.
#ifdef R16_OUT_IN_PLACE
    [[maybe_unused]] constexpr R16FirstColBlockZero first_col_block;
#else
    const uint32_t first_col_block = get_arg_val<uint32_t>(R16StripArgs::COUNT + R16ReadArgs::COUNT + 6);
#endif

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
        static constexpr R16BStrip b_strip{
            .kt_dim = kt_dim,
            .col_blocks = grid.col_blocks,
            .c_dim = grid.c_dim,
            .chunk_kt = chunk_kt,
            .n_cols = n_cols,
        };
        r16_move_and_read<b_from_tensor, a_from_tensor, b_strip, a_strip>(
            args,
            R16StripArgs::COUNT,
            b_args,
            b_strip.shape(cb_b, semaphore_id),
            b_read_semaphore_id,
            a_args,
            a_strip.shape(cb_a, a_read_semaphore_id),
            first_col_block);
    }

#ifndef R16_OUT_IN_PLACE
    constexpr auto c_args = TensorAccessorArgs<decltype(b_args)::next_compile_time_args_offset()>();
    constexpr uint32_t c_arg = R16StripArgs::COUNT + R16ReadArgs::COUNT;
    const uint32_t c_addr = get_arg_val<uint32_t>(c_arg);
    const uint32_t c_row0 = get_arg_val<uint32_t>(c_arg + 1);
    constexpr uint32_t block_tiles = grid.tiles_per_block();
    const uint32_t first = get_arg_val<uint32_t>(c_arg + 2) % block_tiles;
    // Output to DRAM: the cores of a grid column write in turns, one block each, round and round.
    // A tile goes to one bank, which takes in about half of what a link carries, so tiles queue
    // up in the links. With every core writing at once those queues hold up the tiles of other
    // banks that share a link.
    // turn: 0 no turns, 1 the core that starts a round, 2 any other core of the column.
    const uint32_t turn = get_arg_val<uint32_t>(c_arg + 3);
    volatile tt_l1_ptr uint32_t* turns =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(write_turn_semaphore_id));
    const uint64_t next_turns = get_noc_addr(
        get_arg_val<uint32_t>(c_arg + 4), get_arg_val<uint32_t>(c_arg + 5), reinterpret_cast<uint32_t>(turns));
    const auto c = TensorAccessor(c_args, c_addr);
    const uint32_t tile_bytes = get_tile_size(cb_out);
    for (uint32_t index = 0; index < grid.num_blocks(); ++index) {
        const R16Block block = grid.block(index, first_col_block);
        // The output's pages are dealt round robin over the banks. Tiles go out bank by bank, and
        // each writer starts at a place of its own in that order (first): writers then aim at
        // different banks at any time. The order is worked out while compute is still busy.
        // Compute packs a block combo by combo, 4 tiles each, in Dst slot order.
        uint64_t noc_addr[block_tiles];
        uint8_t order[block_tiles];
        for (uint32_t tile = 0; tile < block_tiles; ++tile) {
            const uint32_t combo = tile / R16BlockGrid::TILES_PER_COMBO;
            const uint32_t slot = tile % R16BlockGrid::TILES_PER_COMBO;
            const uint32_t row = c_row0 + grid.tile_row(block, combo, slot);
            const uint32_t col = args.first_tile + grid.tile_col(block, combo, slot);
            noc_addr[tile] = c.get_noc_addr(row * n_cols + col);
            // The upper word of a NoC address names the tile the bank is reached through.
            uint32_t at = tile;
            for (; at > 0 && (noc_addr[order[at - 1]] >> 32) > (noc_addr[tile] >> 32); --at) {
                order[at] = order[at - 1];
            }
            order[at] = tile;
        }
        // With turns, each bank also gets one of the four unicast virtual channels: a tile that
        // waits for its bank then holds up fewer tiles for other banks. With every core writing
        // at once the four together overfill the link buffers.
        uint8_t vc[block_tiles];
        for (uint32_t i = 0, bank = 0; i < block_tiles; ++i) {
            bank += i > 0 && (noc_addr[order[i]] >> 32) != (noc_addr[order[i - 1]] >> 32);
            vc[order[i]] = turn != 0 ? bank & 3 : NOC_UNICAST_WRITE_VC;
        }
        cb_wait_front(cb_out, block_tiles);
        if (turn != 0) {
            noc_semaphore_wait_min(turns, index + turn - 1);
        }
        const uint32_t l1_addr = get_read_ptr(cb_out);
        for (uint32_t i = 0; i < block_tiles; ++i) {
            const uint32_t tile = order[(first + i) % block_tiles];
            noc_async_write(l1_addr + tile * tile_bytes, noc_addr[tile], tile_bytes, noc_index, vc[tile]);
        }
        if (turn != 0) {
            noc_semaphore_inc(next_turns, 1);
        }
        noc_async_write_barrier();
        cb_pop_front(cb_out, block_tiles);
    }
    noc_async_atomic_barrier();
#endif
}
