// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reduce.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

// Quasar, 32-bit Dest, in a kernel that unpacks to Dest (the host puts the Float16_b DFB in the to-Dest mode; a
// Float16_b operand still takes the SrcA route): an Int8 row SUM reduce, a Float16_b copy, then the same reduce again.
//
// A row SUM reduce swaps the operands: the scaler (in1) goes to SrcA through unpacker 0, and the data (in0) to SrcB
// through unpacker 1. On a 32-bit Dest, the SrcA-route copy init sets unpacker 1 to Float16_b, because its datacopy
// retags SrcB through unpacker 1, and no reconfig names SrcB in between, as a WH/BH kernel would not: the reduce
// operands did not change. So the second reduce init must give unpacker 1 the data's Int8 format. In one acquire:
//   (1) reduce_tile(in0, in1) -> DST[0]
//   (2) copy_tile(bf16_in)    -> DST[1]   (the SrcA route; not packed)
//   (3) reduce_tile(in0, in1) -> DST[2]
// then packs DST[0] and DST[2] (Int32) under the reduce's packer mask.

void kernel_main() {
    DataflowBuffer dfb_in0(dfb::in0);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_bf16(dfb::bf16_in);
    DataflowBuffer dfb_out(dfb::out);

    // The row SUM reduce reads the scaler through SrcA and the data through SrcB.
    compute_kernel_hw_startup(dfb::in1, dfb::in0, dfb::out);

    dfb_out.reserve_back(2);
    dfb_in0.wait_front(1);
    dfb_in1.wait_front(1);
    dfb_bf16.wait_front(1);
    tile_regs_acquire();

    // (1)
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb::in0, dfb::in1, dfb::out);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb::in0, dfb::in1, 0, 0, /*idst=*/0);

    // (2) The SrcA route: unpack to SrcA, then the datacopy into the 32-bit Dest. No loan: the unpacker does not
    // write Dest on this route.
    reconfig_data_format_srca(dfb::in1, dfb::bf16_in);
    copy_init(dfb::bf16_in);
    copy_tile(dfb::bf16_in, 0, /*idst=*/1);
    reconfig_data_format_srca(dfb::bf16_in, dfb::in1);

    // (3) The same reduce. SrcB gets no reconfig: its operand is still in0.
    reduce_init<PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb::in0, dfb::in1, dfb::out);
    reduce_tile<PoolType::SUM, ReduceDim::REDUCE_ROW>(dfb::in0, dfb::in1, 0, 0, /*idst=*/2);

    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, dfb::out);
    pack_tile(2, dfb::out);
    tile_regs_release();
    reduce_uninit(dfb::in0);

    dfb_in0.pop_front(1);
    dfb_in1.pop_front(1);
    dfb_bf16.pop_front(1);
    dfb_out.push_back(2);
}
