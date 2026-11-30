// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// worker_input_reader: an all-to-all worker's input reader - its column slice of the owned rows and the shared expert
// Runs on: all-to-all worker cores (plan.workers), RISCV_1 (NCRISC), NoC 1
// Responsibilities:
//  - reads my worker_columns tile columns of y_own (row-major, TILE_HEIGHT rows a row tile) and the shared expert's
//    tiles from DRAM over NoC 1, row tile by row tile, for each row block in turn (block b's rows are y_own's /
//    the shared expert's l x the block stride further)
//  - pushes them to worker_tilize_add_compute (CB_ROWS, CB_SHARED_EXPERT); skip_padding: the block's live row-tile
//    mask via CB_LIVE_ROW_TILES
//  - pace_row_tiles > 0 (no shared expert): reads a live row tile only once every carrying port has started the live
//    row tile pace_row_tiles earlier (PACE_SEM: +1 from each carrying port a live row tile it starts,
//    port_staging_reader; re-armed at the end). Unpaced, the workers' DRAM traffic (y_own's reads, the staging /
//    output writes) bunches into the call's first third and the fabric-bound port phase comes out ~15% longer (pacing
//    the ports instead does not help); with the shared expert the reader's own reads pace it
//  - otherwise synchronises only through the CBs
// Note: NoC 1 is safe for DRAM here: y_own and the shared expert were written by an earlier program, not by this one

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/padded_row_tiles.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

// (moe_tail_program_factory's all_to_all_cb; the pace semaphore's id, port_common.hpp's PACE_SEM)
constexpr uint32_t CB_ROWS = 0, CB_SHARED_EXPERT = 2, PACE_SEM = 1;

void kernel_main() {
    moe_block_args::load();  // (my args: this chip's block of the DRAM table, common/args_table.hpp)
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr bool has_shared_expert = get_named_compile_time_arg_val(moe_tail_named_args::kHasSharedExpert) != 0;
    constexpr auto rows_args = TensorAccessorArgs<0>();
    constexpr auto shared_expert_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    // row blocks: their count and, a block, y_own's / the shared expert's rows that much further in every bank (bytes)
    constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
    constexpr uint32_t rows_block_stride_bytes =
        get_named_compile_time_arg_val(moe_tail_named_args::kRowsBlockStrideBytes);
    constexpr uint32_t shared_expert_block_stride_bytes =
        get_named_compile_time_arg_val(moe_tail_named_args::kSharedExpertBlockStrideBytes);
    constexpr bool skip_padding = get_named_compile_time_arg_val(moe_tail_named_args::kSkipPadding) != 0;
    constexpr uint32_t pace_row_tiles = get_named_compile_time_arg_val(moe_tail_named_args::kPaceRowTiles);
    // (a row-major row of one tile column: TILE_WIDTH bfloat16 values)
    constexpr uint32_t tile_row_bytes = moe_block_tiles::kBf16TileBytes / tt::constants::TILE_HEIGHT;

    const uint32_t rows_address = moe_block_args::arg(0), shared_expert_address = moe_block_args::arg(1);
    const uint32_t first_column = moe_block_args::arg(2), owned_row_tiles = moe_block_args::arg(3);
    const uint32_t hidden_tiles = moe_block_args::arg(4);
    constexpr uint32_t padding_args = 5;
    // (pace_row_tiles > 0: the carrying ports' count, after the padding args)
    const uint32_t num_pacing_ports =
        pace_row_tiles > 0 ? moe_block_args::arg(padding_args + (skip_padding ? 7 : 0)) : 0;
    volatile tt_l1_ptr uint32_t* pace = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(PACE_SEM));
    uint32_t live_row_tiles = 0;  // (this call's, every block's)
    for (uint32_t block = 0; block < row_blocks; ++block) {
        const auto rows =
            TensorAccessor(rows_args, rows_address + block * rows_block_stride_bytes, hidden_tiles * tile_row_bytes);
        const auto shared_expert = TensorAccessor(
            shared_expert_args,
            shared_expert_address + block * shared_expert_block_stride_bytes,
            moe_block_tiles::kBf16TileBytes);
        uint64_t live_mask = 0;
        if constexpr (skip_padding) {  // (my live row tiles: to the compute in a CB_LIVE_ROW_TILES page, words 0 / 1)
            cb_reserve_back(CB_LIVE_ROW_TILES, 1);
            const uint32_t page = get_write_ptr(CB_LIVE_ROW_TILES);
            live_mask = read_live_row_tile_mask(padding_args, page, owned_row_tiles, block);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page)[0] = static_cast<uint32_t>(live_mask);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page)[1] = static_cast<uint32_t>(live_mask >> 32);
            cb_push_back(CB_LIVE_ROW_TILES, 1);
        }
        for (uint32_t row_tile = 0; row_tile < owned_row_tiles; ++row_tile) {
            if (!row_tile_is_live<skip_padding>(live_mask, row_tile)) {
                continue;
            }
            if constexpr (pace_row_tiles > 0) {  // (every carrying port has started live row tile - pace_row_tiles)
                if (live_row_tiles >= pace_row_tiles) {
                    noc_semaphore_wait_min(pace, num_pacing_ports * (live_row_tiles - pace_row_tiles + 1));
                }
                ++live_row_tiles;
            }
            cb_reserve_back(CB_ROWS, worker_columns);
            const uint32_t rows_l1 = get_write_ptr(CB_ROWS);
            for (uint32_t i = 0; i < tt::constants::TILE_HEIGHT; ++i) {
                noc_async_read(
                    rows.get_noc_addr(row_tile * tt::constants::TILE_HEIGHT + i, first_column * tile_row_bytes),
                    rows_l1 + i * worker_columns * tile_row_bytes,
                    worker_columns * tile_row_bytes);
            }
            if constexpr (has_shared_expert) {
                cb_reserve_back(CB_SHARED_EXPERT, worker_columns);
                const uint32_t shared_expert_l1 = get_write_ptr(CB_SHARED_EXPERT);
                for (uint32_t column = 0; column < worker_columns; ++column) {
                    noc_async_read(
                        shared_expert.get_noc_addr(row_tile * hidden_tiles + first_column + column),
                        shared_expert_l1 + column * moe_block_tiles::kBf16TileBytes,
                        moe_block_tiles::kBf16TileBytes);
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_ROWS, worker_columns);
            if constexpr (has_shared_expert) {
                cb_push_back(CB_SHARED_EXPERT, worker_columns);
            }
        }
    }
    if constexpr (pace_row_tiles > 0) {  // (every port's increments in, then re-armed)
        noc_semaphore_wait_min(pace, num_pacing_ports * live_row_tiles);
        noc_semaphore_inc(get_noc_addr(get_semaphore(PACE_SEM)), 0u - num_pacing_ports * live_row_tiles);
        noc_async_atomic_barrier();
    }
}
