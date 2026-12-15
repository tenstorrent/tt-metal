// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

// Quasar, 32-bit Dest, in a kernel that unpacks to Dest (the host puts the Float16_b DFB in the to-Dest mode; a
// Float16_b operand still takes the SrcA route): an Int8 matmul, a Float16_b copy, then the same matmul again.
//
// On a 32-bit Dest, the SrcA-route copy init sets unpacker 1 to Float16_b, because its datacopy retags SrcB through
// unpacker 1. Unpacker 1 also feeds in0 to SrcB in the matmul, and no reconfig names SrcB in between, as a WH/BH
// kernel would not: the matmul operands did not change. So the second matmul init must give unpacker 1 in0's Int8
// format. In one acquire:
//   (1) matmul_tiles(in0, in1) -> DST[0]
//   (2) copy_tile(bf16_in)     -> DST[1]   (the SrcA route; not packed)
//   (3) matmul_tiles(in0, in1) -> DST[2]
// then packs DST[0] and DST[2] (Int32).

void kernel_main() {
    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_bf16(dfb::bf16_in);
    DataflowBuffer dfb_out(dfb::out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(dfb::in0, dfb::in1, dfb::out);

    dfb_out.reserve_back(2);
    dfb_in0.wait_front(1);
    dfb_in1.wait_front(1);
    dfb_bf16.wait_front(1);
    tile_regs_acquire();

    // (1) in1 goes to SrcA through unpacker 0, in0 to SrcB through unpacker 1.
    matmul_init(dfb::in0, dfb::in1);
    matmul_tiles(dfb::in0, dfb::in1, 0, 0, /*idst=*/0);

    // (2) The SrcA route: unpack to SrcA, then the datacopy into the 32-bit Dest. No loan: the unpacker does not
    // write Dest on this route.
    reconfig_data_format_srca(dfb::in1, dfb::bf16_in);
    copy_init(dfb::bf16_in);
    copy_tile(dfb::bf16_in, 0, /*idst=*/1);
    reconfig_data_format_srca(dfb::bf16_in, dfb::in1);

    // (3) The same matmul. SrcB gets no reconfig: its operand is still in0.
    matmul_init(dfb::in0, dfb::in1);
    matmul_tiles(dfb::in0, dfb::in1, 0, 0, /*idst=*/2);

    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, dfb::out);
    pack_tile(2, dfb::out);
    tile_regs_release();

    dfb_in0.pop_front(1);
    dfb_in1.pop_front(1);
    dfb_bf16.pop_front(1);
    dfb_out.push_back(2);
}
