// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Worker NCRISC reads its columns of y_own one tile row at a time into CB_ROWS.
// For resident output it uses NoC 0 and the writer prefetches the shared expert on NoC 1.
// For DRAM staging it uses NoC 1 and also reads the optional shared expert into CB_SHARED_EXPERT.
// Both inputs come from an earlier program. Padded calls pass the live mask via CB_LIVE_ROW_TILES.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/padded_row_tiles.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

// (moe_tail_program_factory's all_to_all_cb)
constexpr uint32_t CB_ROWS = 0, CB_SHARED_EXPERT = 2;

void kernel_main() {
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr bool resident = get_named_compile_time_arg_val(moe_tail_named_args::kResidentOutput) != 0;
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
    // (a row-major row of one tile column: TILE_WIDTH bfloat16 values)
    constexpr uint32_t tile_row_bytes = moe_block_tiles::kBf16TileBytes / tt::constants::TILE_HEIGHT;

    uint32_t rows_address, shared_expert_address, first_column, owned_row_tiles, hidden_tiles;
    if constexpr (resident && moe_block_args::kEnabled) {
        // Source 0 in sources_of is refreshed on every cache hit. The writer handles
        // the shared expert. All remaining reader arguments are kept in runtime args.
        static_assert(!resident || (!skip_padding && !has_shared_expert));
        rows_address = get_common_arg_val<uint32_t>(moe_block_args::kCommonIndex + 6);
        shared_expert_address = 0;
        first_column = get_arg_val<uint32_t>(0);
        owned_row_tiles = get_arg_val<uint32_t>(1);
        hidden_tiles = get_arg_val<uint32_t>(2);
        const uint32_t start_delay = get_arg_val<uint32_t>(3);
        if (start_delay != 0) {
            riscv_wait(start_delay);
        }
    } else {
        moe_block_args::load();
        rows_address = moe_block_args::arg(0);
        shared_expert_address = moe_block_args::arg(1);
        first_column = moe_block_args::arg(2);
        owned_row_tiles = moe_block_args::arg(3);
        hidden_tiles = moe_block_args::arg(4);
    }
    constexpr uint32_t padding_args = 5;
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
            cb_reserve_back(CB_ROWS, worker_columns);
            const uint32_t rows_l1 = get_write_ptr(CB_ROWS);
            for (uint32_t i = 0; i < tt::constants::TILE_HEIGHT; ++i) {
                noc_async_read(
                    rows.get_noc_addr(row_tile * tt::constants::TILE_HEIGHT + i, first_column * tile_row_bytes),
                    rows_l1 + i * worker_columns * tile_row_bytes,
                    worker_columns * tile_row_bytes);
                // Issue the first tile row in one burst to start the fabric. Bound later bursts
                // so the worker reads leave bandwidth for incoming fabric writes.
                if constexpr (resident) {
                    if (i + 1 == tt::constants::TILE_HEIGHT / 2 && (block != 0 || row_tile != 0)) {
                        noc_async_read_barrier();
                    }
                }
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
}
