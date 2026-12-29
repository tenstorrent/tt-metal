// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SFPU op alone on Dest: copy a tile to Dest, exp in place, pack. out = exp(in).
// PACK lends the Dest section to the SFPU TRISC for the exp.
// Bindings: dfb::in CONSUMER and dfb::out PRODUCER.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    const uint32_t per_core_block_cnt = get_arg(args::per_core_block_cnt);
    const uint32_t per_core_block_size = get_arg(args::per_core_block_size);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t in_id = dfb::in;  // the DFB id is a compile-time constant: it names the tiles' format
    const uint32_t out_id = dfb_out.get_id();
    using ExpOp = SfpuOp<op::Exp<false>, SfpuReg::Dest, Dest<in_id>>;  // exp on Dest tiles copied from in_id

    compute_kernel_hw_startup(in_id, out_id);
    copy_init(in_id);
    ExpOp::init();

    for (uint32_t block = 0; block < per_core_block_cnt; ++block) {
        for (uint32_t i = 0; i < per_core_block_size; ++i) {
            dfb_in.wait_front(1);
            dfb_out.reserve_back(1);

            tile_regs_acquire();
            tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
            copy_tile(in_id, /*in_tile_index=*/0, /*dst_tile_index=*/0);
            tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
            tile_regs_commit();
            tile_regs_wait();
            tile_regs_borrow<DstClient::PACK, DstClient::SFPU>();
            ExpOp::tile(/*idst=*/0);  // exp(Dest[0]) in place
            tile_regs_return<DstClient::PACK, DstClient::SFPU>();
            pack_tile(/*ifrom_dst=*/0, out_id);
            tile_regs_release();

            dfb_out.push_back(1);
            dfb_in.pop_front(1);
        }
    }
}
