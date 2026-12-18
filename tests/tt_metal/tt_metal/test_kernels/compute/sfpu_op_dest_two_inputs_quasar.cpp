// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Any two-input SFPU op on Dest: copy two tiles to Dest, run the op on them into a Dest tile, pack.
// out = op(in, in1).
// Bindings: dfb::in CONSUMER; dfb::in1 CONSUMER; dfb::out PRODUCER.
// Defines:
//   SFPU_TEST_OP           the op tag, e.g. op::CompFloat<SfpuType::lt>
//   SFPU_TEST_DEST_LAYOUT  the layout of integer Dest tiles, e.g. sfpi::DataLayout::SM32; float tiles are named by
//                          their DFBs
//   SFPU_TEST_OUT_TILE     the Dest tile of the result; 2 unless stated (the op::Mask and op::MaskPosinf cases state 0)
//   SFPU_TEST_INIT_VALUES  the values init() takes, if the op has any
//   SFPU_TEST_TILE_VALUES  the run-time values tile() takes, if the op has any

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

#ifndef SFPU_TEST_OUT_TILE
#define SFPU_TEST_OUT_TILE 2
#endif
#ifndef SFPU_TEST_INIT_VALUES
#define SFPU_TEST_INIT_VALUES
#endif
// tile() takes the run-time values after vector_mode.
#ifdef SFPU_TEST_TILE_VALUES
#define SFPU_TEST_TILE_ARGS VectorMode::RC, SFPU_TEST_TILE_VALUES
#else
#define SFPU_TEST_TILE_ARGS VectorMode::RC
#endif

void kernel_main() {
    constexpr uint32_t num_entries = get_arg(args::num_entries);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_in1(dfb::in1);
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t in0_id = dfb::in;
    constexpr uint32_t in1_id = dfb::in1;
    const uint32_t out_id = dfb_out.get_id();
#ifdef SFPU_TEST_DEST_LAYOUT
    using TestOp = SfpuOp<SFPU_TEST_OP, SfpuReg::Dest, Dest<SFPU_TEST_DEST_LAYOUT>>;  // integer tiles state it
#else
    using TestOp = SfpuOp<SFPU_TEST_OP, SfpuReg::Dest, Dest<in0_id, in1_id>>;  // the Dest tiles are copies of in, in1
#endif

    compute_kernel_hw_startup(in0_id, out_id);
    TestOp::init(SFPU_TEST_INIT_VALUES);

    for (uint32_t i = 0; i < num_entries; i++) {
        dfb_in.wait_front(1);
        dfb_in1.wait_front(1);
        dfb_out.reserve_back(1);

        tile_regs_acquire();
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        // The two inputs may differ in format (the quant family: Int32 values, an fp32 scale).
        reconfig_data_format_srca(in1_id, in0_id);
        copy_init(in0_id);
        copy_tile(in0_id, /*in_tile_index=*/0, /*dst_tile_index=*/0);
        reconfig_data_format_srca(in0_id, in1_id);
        copy_init(in1_id);
        copy_tile(in1_id, /*in_tile_index=*/0, /*dst_tile_index=*/1);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        // SFPU on trisc3: MATH lends it the Dest section.
        tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
        TestOp::tile(/*idst0=*/0, /*idst1=*/1, /*odst=*/SFPU_TEST_OUT_TILE, SFPU_TEST_TILE_ARGS);
        tile_regs_return<DstClient::MATH, DstClient::SFPU>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(/*ifrom_dst=*/SFPU_TEST_OUT_TILE, out_id);
        tile_regs_release();

        dfb_out.push_back(1);
        dfb_in.pop_front(1);
        dfb_in1.pop_front(1);
    }
}
