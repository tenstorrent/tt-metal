// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Any two-input float SFPU op on the SrcS pipeline: input 0 is a tile copied to Dest, input 1 comes from L1.
// out = op(in, in1).
// Bindings: dfb::in CONSUMER; dfb::in1 CONSUMER; dfb::out PRODUCER.
// The in1 CONSUMER end and the out PRODUCER end are handed to the SFPU pipeline.
// Defines:
//   SFPU_TEST_OP           the op tag, e.g. op::Atan2<false>
//   SFPU_TEST_INIT_VALUES  the values init() takes, if the op has any
//   SFPU_TEST_TILE_VALUES  the run-time values tile() takes, if the op has any

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/experimental/sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#ifndef SFPU_TEST_INIT_VALUES
#define SFPU_TEST_INIT_VALUES
#endif
// tile() takes the run-time values after the Dest tile index.
#ifdef SFPU_TEST_TILE_VALUES
#define SFPU_TEST_TILE_ARGS , SFPU_TEST_TILE_VALUES
#else
#define SFPU_TEST_TILE_ARGS
#endif

void kernel_main() {
    constexpr uint32_t num_entries = get_arg(args::num_entries);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t in0_id = dfb::in;
    constexpr uint32_t in1_id = dfb::in1;
    constexpr uint32_t out_id = dfb::out;
    // Input 0 is the Dest tile copied from in; input 1 comes from in1; the result goes to out.
    using TestOp = SfpuOp<SFPU_TEST_OP, SfpuReg::SrcS, Dest<in0_id>, Unpack<in1_id>, Pack<out_id>>;

    // Packer 0 packs nothing here; it is set up for the output format only.
    compute_kernel_hw_startup(in0_id, out_id);
    copy_init(in0_id);
    TestOp::init(SFPU_TEST_INIT_VALUES);

    for (uint32_t i = 0; i < num_entries; i++) {
        dfb_in.wait_front(1);
        dfb_in1.wait_front(1);
        dfb_out.reserve_back(1);

        // Dest[1] = in. Tile 1, so the Dest tile offset of the SFPU op is used.
        tile_regs_acquire();
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(in0_id, /*in_tile_index=*/0, /*dst_tile_index=*/1);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();

        // SFPU on trisc3: op(Dest[1], in1) -> out. MATH lends it the Dest section.
        tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
        TestOp::unpack(dfb_in1);
        TestOp::pack(dfb_out);
        TestOp::tile(/*idst=*/1 SFPU_TEST_TILE_ARGS);
        tile_regs_return<DstClient::MATH, DstClient::SFPU>();

        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();

        dfb_in.pop_front(1);
        dfb_in1.pop_front(1);  // must not free the entry before unpacker 2 has read it
        dfb_out.push_back(1);  // must not post the entry before packer 1 has written it
    }
}
