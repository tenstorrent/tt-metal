// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Metal 2.0 version of bcast_h.cpp: named runtime args and DataflowBuffer bindings "in0" / "in1" (consumer) and
// "out" (producer). Referenced only by test_bcast.cpp.

#include <cstdint>
#include "api/compute/bcast.h"
#include "api/compute/eltwise_binary.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t onetile = 1;
    uint32_t B = get_arg(args::B);
    uint32_t Ht = get_arg(args::Ht);
    uint32_t Wt = get_arg(args::Wt);

    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t icb0 = dfb::in0;
    constexpr uint32_t icb1 = dfb::in1;
    constexpr uint32_t ocb = dfb::out;

    compute_kernel_hw_startup(icb0, icb1, ocb);
    bcast_init<BCAST_LLKOP, BCAST_DIM>(icb0, icb1);

    for (uint32_t b = 0; b < B; b++) {
        for (uint32_t h = 0; h < Ht; h++) {
            for (uint32_t w = 0; w < Wt; w++) {
                // For this bcast-h op the reader will wrap the RHS source tile around at Wt
                // so here we just linearly read 2 parallel arrays and apply bcast op per tile
                // (bcast_h propagates the op down the H dimension, so it can be though of as bcast to H)
                dfb_in1.wait_front(onetile);

                dfb_out.reserve_back(onetile);

                tile_regs_acquire();

                dfb_in0.wait_front(onetile);

                BCAST_OP<BroadcastType::ROW>(icb0, icb1, 0, 0, 0);

                tile_regs_commit();
                tile_regs_wait();

                pack_tile(0, ocb);

                dfb_in0.pop_front(onetile);

                tile_regs_release();

                dfb_out.push_back(onetile);
                dfb_in1.pop_front(onetile);
            }
        }
    }
}
