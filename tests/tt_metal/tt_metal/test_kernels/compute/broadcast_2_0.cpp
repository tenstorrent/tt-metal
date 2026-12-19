// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/dataflow_buffer.h"

#ifndef BCAST_ROW_IDX
#define BCAST_ROW_IDX 0
#endif

#ifndef BCAST_NUM_TILES
#define BCAST_NUM_TILES 1
#endif

void kernel_main() {
    constexpr uint32_t onetile = 1;
    constexpr uint32_t num_tiles = BCAST_NUM_TILES;

    DataflowBuffer dfb0(dfb::in0);
    DataflowBuffer dfb1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t icb0 = dfb::in0;
    constexpr uint32_t icb1 = dfb::in1;
    constexpr uint32_t ocb = dfb::out;

#ifndef BCAST_OP_INIT
    compute_kernel_hw_startup(icb0, icb1, ocb);
    bcast_init<BCAST_LLKOP, BCAST_DIM>(icb0, icb1);
#else
    compute_kernel_hw_startup(icb0, icb1, ocb);
    BCAST_OP_INIT(icb0, icb1);
#endif

    // All tiles stay resident so tile i of each input is read at index i.
    dfb1.wait_front(num_tiles);
    dfb0.wait_front(num_tiles);

    for (uint32_t i = 0; i < num_tiles; ++i) {
        dfb_out.reserve_back(onetile);
        tile_regs_acquire();
        tile_regs_wait();

#ifndef BCAST_SPECIFIC
        // For template version, use compile-time check for ROW broadcast
        if constexpr (BCAST_DIM == BroadcastType::ROW) {
            BCAST_OP<BCAST_DIM>(icb0, icb1, i, i, 0, BCAST_ROW_IDX);
        } else {
            BCAST_OP<BCAST_DIM>(icb0, icb1, i, i, 0);
        }
#else
// For specific function calls, check if BCAST_IS_ROW is defined
#ifdef BCAST_IS_ROW
        // Row broadcast functions have the bcast_row_idx parameter
        BCAST_OP(icb0, icb1, i, i, 0, BCAST_ROW_IDX);
#else
        // Col and Scalar broadcast functions don't have the parameter
        BCAST_OP(icb0, icb1, i, i, 0);
#endif
#endif

        pack_tile(0, ocb);

        tile_regs_commit();
        tile_regs_release();
        dfb_out.push_back(onetile);
    }

    dfb0.pop_front(num_tiles);
    dfb1.pop_front(num_tiles);
}
