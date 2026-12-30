// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SFPU op on Dest, then a two-input SFPU op on the SrcS pipeline that reads its result: input 0 is the Dest tile the
// exp left, input 1 comes from L1. out = exp(in) - in1; sub tells the two inputs apart.
// Bindings: dfb::in CONSUMER; dfb::in1 CONSUMER; dfb::out PRODUCER.
// The in1 CONSUMER end and the out PRODUCER end are handed to the SFPU pipeline.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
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
    constexpr uint32_t out_id = dfb::out;
    using ExpOp = SfpuOp<op::Exp<false>, SfpuReg::Dest, Dest<in0_id>>;  // exp on the Dest tile copied from in
    // Input 0 is the Dest tile the exp left; input 1 comes from in1; the result goes to out.
    using SubOp = SfpuOp<op::Sub, SfpuReg::SrcS, Dest<in0_id>, Unpack<in1_id>, Pack<out_id>>;

    // Packer 0 packs nothing here; it is set up for the output format only.
    compute_kernel_hw_startup(in0_id, out_id);
    copy_init(in0_id);

    for (uint32_t i = 0; i < num_entries; i++) {
        dfb_in.wait_front(1);
        dfb_in1.wait_front(1);
        dfb_out.reserve_back(1);

        // Dest[1] = in. Tile 1, so the Dest tile offset of both SFPU ops is used.
        tile_regs_acquire();
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(in0_id, /*in_tile_index=*/0, /*dst_tile_index=*/1);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

        // SFPU on trisc3: exp(Dest[1]) in place, then Dest[1] - in1 -> out. MATH lends it the Dest section.
        // Two SFPU ops take turns, so each init() is called again after the init() of the other.
        tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
        ExpOp::init();
        ExpOp::tile(/*idst=*/1);
        SubOp::init();
        SubOp::unpack(dfb_in1);
        SubOp::pack(dfb_out);
        SubOp::tile(/*idst=*/1);
        tile_regs_return<DstClient::MATH, DstClient::SFPU>();

        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();

        dfb_in.pop_front(1);
        dfb_in1.pop_front(1);  // must not free the entry before unpacker 2 has read it
        dfb_out.push_back(1);  // must not post the entry before packer 1 has written it
    }
}
