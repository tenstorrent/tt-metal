// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// sfpu_binary_int32_after_fpu_init.cpp on dataflow buffers: an Int32 binary SFPU op (SFPU_OP_INIT_0 /
// SFPU_OP_CHAIN_0, e.g. gcd_tile / lcm_tile) on two Int32 tiles unpacked to DST[0] and DST[1], result packed from
// DST[2]. An FPU binary op is initialised after the copies, as a fused FPU + SFPU kernel would, so the FPU binary
// init and not a datacopy init is the last address-mode programmer before the SFPU op runs.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/gcd.h"
#include "api/compute/lcm.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_tiles = get_arg(args::num_tiles);

    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);
    const uint32_t in0_id = dfb_in0.get_id();
    const uint32_t in1_id = dfb_in1.get_id();
    const uint32_t out_id = dfb_out.get_id();

    compute_kernel_hw_startup(in0_id, in1_id, out_id);
    SFPU_OP_INIT_0

    for (uint32_t t = 0; t < num_tiles; ++t) {
        dfb_in0.wait_front(1);
        dfb_in1.wait_front(1);
        dfb_out.reserve_back(1);

        tile_regs_acquire();
        // Both operands unpack straight to Dest, so the unpacker borrows it for the copies.
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_init(in0_id);
        copy_tile(in0_id, /*in_tile_index=*/0, /*dst_tile_index=*/0);
        copy_init(in1_id);
        copy_tile(in1_id, /*in_tile_index=*/0, /*dst_tile_index=*/1);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

        add_init(in0_id, in1_id);

        SFPU_OP_CHAIN_0
        tile_regs_commit();

        tile_regs_wait();
        pack_tile(/*dst_index=*/2, out_id);
        tile_regs_release();

        dfb_out.push_back(1);
        dfb_in0.pop_front(1);
        dfb_in1.pop_front(1);
    }
}
