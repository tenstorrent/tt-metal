// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// Quasar, 32-bit Dest: a Float32 operand unpacked to Dest and a Float16_b operand on the SrcA route, in one kernel
// that starts up from the Float32 operand, as a binary kernel with a Float32 a and a Float16_b b does.
//
// The start-up programs both unpackers from the Float32 to-Dest DFB. On a 32-bit Dest, the SrcA-route datacopy
// retags SrcB with a row of its operand through unpacker 1, so that copy needs unpacker 1 in the Float16_b
// operand's format. Each iteration, in one acquire:
//   (1) copy_tile(f32_in [Float32, UnpackToDest], 0, /*idst=*/0)
//   (2) copy_tile(bf16_in [Float16_b, UnpackToSrc], 0, /*idst=*/1)
// then packs DST[0] and DST[1] (Float32). NUM_ITERS_VAL iterations alternate the two Dest halves.

void kernel_main() {
    DataflowBuffer f32_dfb(dfb::f32_in);
    DataflowBuffer bf16_dfb(dfb::bf16_in);
    DataflowBuffer out_dfb(dfb::out);
    const uint32_t dfb_f32 = f32_dfb.get_id();
    const uint32_t dfb_bf16 = bf16_dfb.get_id();
    const uint32_t dfb_out = out_dfb.get_id();

    compute_kernel_hw_startup(dfb_f32, dfb_out);

    for (uint32_t iter = 0; iter < NUM_ITERS_VAL; ++iter) {
        f32_dfb.wait_front(1);
        bf16_dfb.wait_front(1);
        out_dfb.reserve_back(2);

        tile_regs_acquire();

        // (1) The unpacker writes Dest directly, so it borrows the section from MATH.
        copy_init(dfb_f32);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(dfb_f32, 0, /*idst=*/0);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

        // (2) The SrcA route: unpack to SrcA, then the datacopy into the 32-bit Dest.
        reconfig_data_format_srca(dfb_f32, dfb_bf16);
        copy_init(dfb_bf16);
        copy_tile(dfb_bf16, 0, /*idst=*/1);
        reconfig_data_format_srca(dfb_bf16, dfb_f32);

        tile_regs_commit();
        tile_regs_wait();

        pack_tile(0, dfb_out);  // the Float32 input, bit for bit
        pack_tile(1, dfb_out);  // the Float16_b input, widened to Float32
        tile_regs_release();

        f32_dfb.pop_front(1);
        bf16_dfb.pop_front(1);
        out_dfb.push_back(2);
    }
}
