// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Worker NCRISC reads the combined rows on NoC 0. The writer fetches the optional shared
// expert on NoC 1. For padded calls the reader also sends the live tile mask to compute.

#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/all_to_all/padded_row_tiles.hpp"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/moe_tail/device/kernels/tail_named_args.hpp"

// (moe_tail_program_factory's all_to_all_cb)
constexpr uint32_t CB_ROWS = 0;

void kernel_main() {
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr auto rows_args = TensorAccessorArgs<0>();
    constexpr uint32_t row_blocks = get_named_compile_time_arg_val(moe_tail_named_args::kRowBlocks);
    constexpr uint32_t rows_block_stride_bytes =
        get_named_compile_time_arg_val(moe_tail_named_args::kRowsBlockStrideBytes);
    constexpr bool skip_padding = get_named_compile_time_arg_val(moe_tail_named_args::kSkipPadding) != 0;
    // (a row-major row of one tile column: TILE_WIDTH bfloat16 values)
    constexpr uint32_t tile_row_bytes = moe_block_tiles::kBf16TileBytes / tt::constants::TILE_HEIGHT;

    uint32_t rows_address, first_column, owned_row_tiles, hidden_tiles;
    if constexpr (!skip_padding && moe_block_args::kEnabled) {
        // Source 0 in sources_of is refreshed on every cache hit. The writer handles
        // the shared expert. All remaining reader arguments are kept in runtime args.
        rows_address = get_common_arg_val<uint32_t>(moe_block_args::kCommonIndex + 6);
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
        first_column = moe_block_args::arg(1);
        owned_row_tiles = moe_block_args::arg(2);
        hidden_tiles = moe_block_args::arg(3);
    }
    constexpr uint32_t padding_args = 4;
    PaddedRows padded_rows{};
    if constexpr (skip_padding) {
        padded_rows = read_padded_rows(padding_args, get_write_ptr(CB_PADDING_SCRATCH));
    }
    for (uint32_t block = 0; block < row_blocks; ++block) {
        const auto rows =
            TensorAccessor(rows_args, rows_address + block * rows_block_stride_bytes, hidden_tiles * tile_row_bytes);
        uint64_t live_mask = 0;
        if constexpr (skip_padding) {  // (my live row tiles: to the compute in a CB_LIVE_ROW_TILES page, words 0 / 1)
            cb_reserve_back(CB_LIVE_ROW_TILES, 1);
            const uint32_t page = get_write_ptr(CB_LIVE_ROW_TILES);
            live_mask = live_row_tile_mask(padded_rows, first_owned_row(padding_args, block), owned_row_tiles);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page)[0] = static_cast<uint32_t>(live_mask);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page)[1] = static_cast<uint32_t>(live_mask >> 32);
            cb_push_back(CB_LIVE_ROW_TILES, 1);
            if (block == 0 && live_mask != 0) {
                const uint32_t delay = moe_block_args::arg(padding_args + 7);
                if (delay != 0) {
                    riscv_wait(delay);
                }
            }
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
                if (i + 1 == tt::constants::TILE_HEIGHT / 2 && (block != 0 || row_tile != 0)) {
                    noc_async_read_barrier();
                }
            }
            noc_async_read_barrier();
            cb_push_back(CB_ROWS, worker_columns);
        }
    }
}
