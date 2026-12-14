// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/kernel_thread_globals.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"

void kernel_main() {
    constexpr std::uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr std::uint32_t tile_cols = get_arg(args::tile_cols);
    constexpr std::uint32_t chunk_cols = get_arg(args::chunk_cols);
    static_assert(
        2 * chunk_cols <= compute_kernel_lib::DEST_AUTO_LIMIT, "sum x and sum x^2 of a chunk must fit in Dest");
    const std::uint32_t rows_per_neo = tile_rows / get_num_threads();

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_scaler(dfb::scaler);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup(dfb_in.get_id(), dfb_scaler.get_id(), dfb_out.get_id());
    dfb_scaler.wait_front(1);

    for (std::uint32_t first_col = 0; first_col < tile_cols; first_col += chunk_cols) {
        const std::uint32_t num_cols = std::min(chunk_cols, tile_cols - first_col);

        // Dest: [column sums of x per column | elementwise sums of x*x per column]. The x*x tiles stay unreduced:
        // the 32-row sum is left to the column-to-group fold, which keeps it in fp32.
        tile_regs_acquire();
        for (std::uint32_t j = 0; j < rows_per_neo; ++j) {
            // Quasar unpack ignores the STRIDED entry stride for tile index > 0, so read one tile at a time.
            for (std::uint32_t c = 0; c < num_cols; ++c) {
                dfb_in.wait_front(1);
                reduce_init<PoolType::SUM, ReduceDim::REDUCE_COL>(
                    dfb_in.get_id(), dfb_scaler.get_id(), dfb_out.get_id());
                reduce_tile<PoolType::SUM, ReduceDim::REDUCE_COL>(dfb_in.get_id(), dfb_scaler.get_id(), 0, 0, c);
                reduce_uninit(dfb_in.get_id());
                mul_init(dfb_in.get_id(), dfb_in.get_id(), true);
                mul_tiles(dfb_in.get_id(), dfb_in.get_id(), 0, 0, num_cols + c);
                dfb_in.pop_front(1);
            }
        }
        tile_regs_commit();

        dfb_out.reserve_back(2 * num_cols);
        tile_regs_wait();
        pack_block(0, dfb_out.get_id(), 2 * num_cols);
        tile_regs_release();
        dfb_out.push_back(2 * num_cols);
    }

    dfb_scaler.pop_front(1);

    dfb_in.finish();
    dfb_scaler.finish();
    dfb_out.finish();
}
