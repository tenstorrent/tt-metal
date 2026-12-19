// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/compute/eltwise_unary/eltwise_unary.h"
#ifdef FP32_ACCUMULATE
#include "api/compute/reconfig_data_format.h"
#endif
#include "api/compute/reshuffle.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t tiles_per_core = get_arg(args::tiles_per_core);

    constexpr uint32_t max_tiles_per_core = get_arg(args::max_tiles_per_core);
    constexpr uint32_t input_height = get_arg(args::input_height);

    DataflowBuffer dfb_grad(dfb::grad);
    DataflowBuffer dfb_out_intermed(dfb::out_intermed);
    DataflowBuffer dfb_mask(dfb::mask);
    DataflowBuffer dfb_chunk_count_scratch(dfb::chunk_count_scratch);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup(dfb::grad, dfb::out);
#ifndef FP32_ACCUMULATE
    copy_init(dfb::grad);
#endif

    for (uint32_t i = 0; i < input_height; ++i) {
        dfb_grad.wait_front(max_tiles_per_core);

        // Get chunk_count from DFB using mailbox-based synchronization (issue #27979)
        uint32_t chunk_count = dfb_chunk_count_scratch.read_tile_value(0, 0);

        for (uint32_t chunk = 0; chunk < chunk_count; ++chunk) {
            dfb_mask.wait_front(1);

            // Get idx_addr from DFB using mailbox-based synchronization (issue #27979)
            uint32_t idx_addr = dfb_mask.get_tile_address(0);
#if defined(ARCH_BLACKHOLE)
            // Workaround for tt-metal issue #11816:
            // Flush the cache, forces going to L1 to access data
            asm volatile("fence");
#endif

            dfb_out_intermed.wait_front(max_tiles_per_core);

            dfb_out.reserve_back(max_tiles_per_core);

            for (uint32_t hidden_dim = 0; hidden_dim < tiles_per_core; hidden_dim++) {
                tile_regs_acquire();
                tile_regs_wait();

#ifdef FP32_ACCUMULATE
                // The gradient and partial sum may use different formats and unpack modes.
                reconfig_data_format_srca(dfb::grad);
                copy_init(dfb::grad);
#endif
                copy_tile(dfb::grad, hidden_dim, 0);

#ifdef FP32_ACCUMULATE
                reconfig_data_format_srca(dfb::out_intermed);
                copy_init(dfb::out_intermed);
#endif
                copy_tile(dfb::out_intermed, hidden_dim, 1);

                reshuffle_rows_tile_init();
                // reshuffle_rows_tile expects that tiles have a header of 16 bytes.
                // This isn't true, so we have to subtract 16 bytes from the address.
                // Check implementation of reshuffle_rows_tile in LLK for more details.
                // tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_reshuffle_rows.h
                reshuffle_rows_tile(0, idx_addr - 16);

                pack_tile(1, dfb::out, hidden_dim);  // reshuffle puts output into Tile 1 in DEST

                tile_regs_commit();
                tile_regs_release();
            }

            dfb_out.push_back(max_tiles_per_core);
            dfb_out_intermed.pop_front(max_tiles_per_core);

            dfb_mask.pop_front(1);
        }

        dfb_grad.pop_front(max_tiles_per_core);
    }
}
