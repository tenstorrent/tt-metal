// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// owner_worker_reader: an owner-rows tail worker's reader (MoEBlockConfig.shared_owner_tail) - its column slice of
// y_own and of the shared expert's owner rows
// Runs on: all-to-all worker cores (plan.workers), RISCV_1 (NCRISC), NoC 1
// Responsibilities:
//  - reads my worker_columns tile columns of y_own (row-major, TILE_HEIGHT rows a row tile) into CB_ROWS, up to
//    tilize_ahead row tiles ahead of the shared expert's (the compute's schedule: tilize ahead, then add row tile a)
//  - the shared expert's tiles of row tile a into CB_SHARED_EXPERT: my own chip's column block straight from its
//    columns [S/SP, H/TP] (my owner rows: position x owned_row_tiles on); another chip's from the landing buffer
//    [S/N, H], once every port that lands something here said so (LANDED_SEM, re-armed here)
// Note: NoC 1, the endpoint the fabric routers write the landing buffer through (BH DRAM cross-port stale read); y_own
//       and the shared expert's columns are an earlier program's

#include "../../../../common/kernels/moe_block_args.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../../../common/kernels/tile_bytes.hpp"
#include "../tail_named_args.hpp"

// (moe_tail_program_factory's all_to_all_cb; the landed semaphore id, port_common.hpp's)
constexpr uint32_t CB_ROWS = 0, CB_SHARED_EXPERT = 2, LANDED_SEM = 1;

void kernel_main() {
    moe_block_args::load();  // (my args: this chip's block of the DRAM table, common/args_table.hpp)
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr uint32_t tilize_ahead = get_named_compile_time_arg_val(moe_tail_named_args::kTilizeAhead);
    constexpr auto rows_args = TensorAccessorArgs<0>();
    constexpr auto columns_args = TensorAccessorArgs<rows_args.next_compile_time_args_offset()>();
    constexpr auto landing_args = TensorAccessorArgs<columns_args.next_compile_time_args_offset()>();
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
    // (a row-major row of one tile column: TILE_WIDTH bfloat16 values)
    constexpr uint32_t tile_row_bytes = tile_bytes / tt::constants::TILE_HEIGHT;

    const uint32_t rows_address = moe_block_args::arg(0), columns_address = moe_block_args::arg(1);
    const uint32_t landing_address = moe_block_args::arg(2), first_column = moe_block_args::arg(3);
    const uint32_t owned_row_tiles = moe_block_args::arg(4), hidden_tiles = moe_block_args::arg(5);
    const uint32_t block_tiles = moe_block_args::arg(6), my_position = moe_block_args::arg(7);
    const uint32_t arrival_ports = moe_block_args::arg(8);  // (0: my columns are my own chip's block)
    const auto rows = TensorAccessor(rows_args, rows_address, hidden_tiles * tile_row_bytes);
    const auto columns = TensorAccessor(columns_args, columns_address, tile_bytes);
    const auto landing = TensorAccessor(landing_args, landing_address, tile_bytes);
    const uint32_t my_block = first_column / block_tiles;
    const bool from_landing = my_block != my_position;

    auto push_rows = [&](uint32_t row_tile) {
        cb_reserve_back(CB_ROWS, worker_columns);
        const uint32_t rows_l1 = get_write_ptr(CB_ROWS);
        for (uint32_t i = 0; i < tt::constants::TILE_HEIGHT; ++i) {
            noc_async_read(
                rows.get_noc_addr(row_tile * tt::constants::TILE_HEIGHT + i, first_column * tile_row_bytes),
                rows_l1 + i * worker_columns * tile_row_bytes,
                worker_columns * tile_row_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(CB_ROWS, worker_columns);
    };
    bool landed = !from_landing || arrival_ports == 0;
    uint32_t tilized = 0;
    for (uint32_t row_tile = 0; row_tile < owned_row_tiles; ++row_tile) {
        const uint32_t ahead_end =
            row_tile + tilize_ahead < owned_row_tiles ? row_tile + tilize_ahead : owned_row_tiles;
        while (tilized < ahead_end) {
            push_rows(tilized++);
        }
        if (!landed) {  // (every port that lands something on this chip has all of it in; re-armed for the next call)
            volatile tt_l1_ptr uint32_t* landed_count =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(LANDED_SEM));
            noc_semaphore_wait_min(landed_count, arrival_ports);
            noc_semaphore_inc(get_noc_addr(get_semaphore(LANDED_SEM)), 0u - arrival_ports);
            noc_async_atomic_barrier();
            landed = true;
        }
        cb_reserve_back(CB_SHARED_EXPERT, worker_columns);
        const uint32_t shared_expert_l1 = get_write_ptr(CB_SHARED_EXPERT);
        for (uint32_t column = 0; column < worker_columns; ++column) {
            const uint64_t source = from_landing ? landing.get_noc_addr(row_tile * hidden_tiles + first_column + column)
                                                 : columns.get_noc_addr(
                                                       (my_position * owned_row_tiles + row_tile) * block_tiles +
                                                       first_column - my_block * block_tiles + column);
            noc_async_read(source, shared_expert_l1 + column * tile_bytes, tile_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(CB_SHARED_EXPERT, worker_columns);
    }
}
