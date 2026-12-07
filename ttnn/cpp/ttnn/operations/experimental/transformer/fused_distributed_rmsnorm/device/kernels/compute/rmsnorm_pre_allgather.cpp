// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

/*
 * This kernel computes rmsnorm statistics.
 * For rmsnorm we compute E(x**2) and return it as a one tile wide output
 * tensor containing E(x**2) in the left most column per tile.
 */

#include <cstdint>

#include "api/compute/reduce.h"
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/layernorm.h"
#include "api/debug/dprint_pages.h"
#include "api/dataflow/dataflow_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_tile_cols = get_arg(args::num_tile_cols);
    constexpr uint32_t block_size = get_arg(args::block_size);

    uint32_t num_tile_rows_to_process = get_arg(args::num_tile_rows_to_process);
    constexpr uint32_t onetile = 1;

    DataflowBuffer dfb_input(dfb::input);
    DataflowBuffer dfb_reduce_scalar(dfb::reduce_scalar);
    DataflowBuffer dfb_intermediate(dfb::intermediate);
    DataflowBuffer dfb_output(dfb::output);

    compute_kernel_hw_startup(dfb::input, dfb::input, dfb::intermediate);

    for (uint32_t tile_row_num = 0; tile_row_num < num_tile_rows_to_process; tile_row_num++) {
        /*
         * x**2
         */
        reconfig_data_format(dfb::input, dfb::input);
        pack_reconfig_data_format(dfb::intermediate);

        // Disable L1 accumulation when starting a new row
        PACK((llk_pack_reconfig_l1_acc(0)));

        mul_init(dfb::input, dfb::input);
        dfb_intermediate.reserve_back(onetile);
        for (uint32_t col_tile = 0; col_tile < num_tile_cols; col_tile += block_size) {
            dfb_input.wait_front(block_size);

            tile_regs_acquire();
            for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                mul_tiles(dfb::input, dfb::input, i, i, i);
            }
            tile_regs_commit();

            tile_regs_wait();
            for (uint32_t i = 0; i < block_size && col_tile + i < num_tile_cols; i++) {
                // Pack tiles onto each other in dfb::intermediate
                pack_tile<true>(i /*index into DST*/, dfb::intermediate, 0 /*index into intermediate DFB*/);

                if (col_tile == 0 && i == 0) {
                    // After packing the first tile in this row, enable L1 accumulation
                    PACK((llk_pack_reconfig_l1_acc(1)));
                }
            }
            tile_regs_release();

            dfb_input.pop_front(block_size);
        }
        dfb_intermediate.push_back(onetile);

        // Disable L1 accumulation
        PACK((llk_pack_reconfig_l1_acc(0)));

        /*
         * sum(x**2)
         */
        compute_kernel_lib::
            reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, dfb::intermediate, dfb::reduce_scalar, dfb::output>(
                dfb_intermediate, dfb_reduce_scalar, dfb_output, compute_kernel_lib::ReduceInputBlockShape::single());
    }
    dfb_reduce_scalar.pop_front(onetile);
}
