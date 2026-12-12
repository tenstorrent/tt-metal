// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SFPU op alone on Dest: copy a tile to Dest, square in place, pack. out = in * in.
// Bindings: dfb::in CONSUMER and dfb::out PRODUCER.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t num_entries = get_arg(args::num_entries);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t in_id = dfb::in;  // the DFB id is a compile-time constant: it names the tiles' format
    const uint32_t out_id = dfb_out.get_id();
    using SquareOp = SfpuOp<op::Square, SfpuReg::Dest, Dest<in_id>>;  // square on Dest tiles copied from in_id

    compute_kernel_hw_startup(in_id, out_id);
    copy_init(in_id);
    SquareOp::init();

    for (uint32_t i = 0; i < num_entries; i++) {
        dfb_in.wait_front(1);
        dfb_out.reserve_back(1);

        tile_regs_acquire();
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(in_id, /*tile_index=*/0, /*dst_index=*/0);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
        SquareOp::tile(/*dst_index=*/0);  // Dest[0] * Dest[0] in place
        tile_regs_return<DstClient::MATH, DstClient::SFPU>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(/*dst_index=*/0, out_id);
        tile_regs_release();

        dfb_out.push_back(1);
        dfb_in.pop_front(1);
    }
}
