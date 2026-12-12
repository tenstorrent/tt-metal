// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Two-input SFPU op on Dest: copy two tiles to Dest, add them into a third Dest tile, pack. out = in + in1.
// MATH lends the Dest section to the SFPU TRISC for the add.
// Bindings: dfb::in CONSUMER; dfb::in1 CONSUMER; dfb::out PRODUCER.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_entries = get_arg(args::num_entries);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t in0_id = dfb::in;
    constexpr uint32_t in1_id = dfb::in1;
    const uint32_t out_id = dfb_out.get_id();
    using AddOp = SfpuOp<op::Add<>, SfpuReg::Dest, Dest<in0_id, in1_id>>;  // the Dest tiles are copies of in and in1

    compute_kernel_hw_startup(in0_id, out_id);
    copy_init(in0_id);
    AddOp::init();

    for (uint32_t i = 0; i < num_entries; i++) {
        dfb_in.wait_front(1);
        dfb_in1.wait_front(1);
        dfb_out.reserve_back(1);

        tile_regs_acquire();
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_init(in0_id);
        copy_tile(in0_id, /*tile_index=*/0, /*dst_index=*/0);
        copy_init(in1_id);
        copy_tile(in1_id, /*tile_index=*/0, /*dst_index=*/1);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
        AddOp::tile(/*idst0=*/0, /*idst1=*/1, /*odst=*/2);  // Dest[2] = Dest[0] + Dest[1]
        tile_regs_return<DstClient::MATH, DstClient::SFPU>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(/*dst_index=*/2, out_id);
        tile_regs_release();

        dfb_out.push_back(1);
        dfb_in.pop_front(1);
        dfb_in1.pop_front(1);
    }
}
