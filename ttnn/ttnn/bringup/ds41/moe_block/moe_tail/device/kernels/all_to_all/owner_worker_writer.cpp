// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// owner_worker_writer: an owner-rows tail worker's writer (MoEBlockConfig.shared_owner_tail) - my columns of each
// owner row tile from CB_OUTPUT into the output [S/N, H] (this chip's own rows: nothing leaves the chip)
// Runs on: all-to-all worker cores (plan.workers), RISCV_0 (BRISC), NoC 0

#include "../../../../common/kernels/moe_block_args.hpp"
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "../../../../common/kernels/tile_bytes.hpp"
#include "../tail_named_args.hpp"

// (moe_tail_program_factory's all_to_all_cb)
constexpr uint32_t CB_OUTPUT = 3;

void kernel_main() {
    moe_block_args::load();  // (my args: this chip's block of the DRAM table, common/args_table.hpp)
    constexpr uint32_t worker_columns = get_named_compile_time_arg_val(moe_tail_named_args::kWorkerColumns);
    constexpr auto output_args = TensorAccessorArgs<0>();
    constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;
    const uint32_t output_address = moe_block_args::arg(0), first_column = moe_block_args::arg(1);
    const uint32_t owned_row_tiles = moe_block_args::arg(2), hidden_tiles = moe_block_args::arg(3);
    const auto output = TensorAccessor(output_args, output_address, tile_bytes);
    for (uint32_t row_tile = 0; row_tile < owned_row_tiles; ++row_tile) {
        cb_wait_front(CB_OUTPUT, worker_columns);
        const uint32_t tiles_l1 = get_read_ptr(CB_OUTPUT);
        for (uint32_t column = 0; column < worker_columns; ++column) {
            noc_async_write(
                tiles_l1 + column * tile_bytes,
                output.get_noc_addr(row_tile * hidden_tiles + first_column + column),
                tile_bytes);
        }
        noc_async_writes_flushed();
        cb_pop_front(CB_OUTPUT, worker_columns);
    }
    noc_async_write_barrier();
}
