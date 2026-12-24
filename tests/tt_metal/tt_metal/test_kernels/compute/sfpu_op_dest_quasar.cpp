// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Any one-input SFPU op, or a fill, on Dest: copy a tile to Dest, run the op in place, pack. out = op(in).
// Bindings: dfb::in CONSUMER and dfb::out PRODUCER.
// Defines:
//   SFPU_TEST_OP           the op tag, e.g. op::Rdiv<false, RoundingMode::None>
//   SFPU_TEST_DEST_LAYOUT  the layout of integer Dest tiles, e.g. sfpi::DataLayout::SM32; float tiles are named by
//                          their DFB
//   SFPU_TEST_INIT_VALUES  the values init() takes, if the op has any
//   SFPU_TEST_TILE_VALUES  the run-time values tile() takes, if the op has any

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/experimental/sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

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
    DataflowBuffer dfb_out(dfb::out);
    constexpr uint32_t in_id = dfb::in;  // the DFB id is a compile-time constant: it names the tiles' format
    const uint32_t out_id = dfb_out.get_id();
#ifdef SFPU_TEST_DEST_LAYOUT
    using TestOp = SfpuOp<SFPU_TEST_OP, SfpuReg::Dest, Dest<SFPU_TEST_DEST_LAYOUT>>;  // integer tiles state it
#else
    using TestOp = SfpuOp<SFPU_TEST_OP, SfpuReg::Dest, Dest<in_id>>;  // the op on Dest tiles copied from in_id
#endif

    compute_kernel_hw_startup(in_id, out_id);
    copy_init(in_id);
    TestOp::init(SFPU_TEST_INIT_VALUES);

    for (uint32_t i = 0; i < num_entries; i++) {
        dfb_in.wait_front(1);
        dfb_out.reserve_back(1);

        tile_regs_acquire();
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(in_id, /*in_tile_index=*/0, /*dst_tile_index=*/0);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        // SFPU on trisc3: MATH lends it the Dest section.
        tile_regs_borrow<DstClient::MATH, DstClient::SFPU>();
        TestOp::tile(/*idst=*/0, SFPU_TEST_TILE_ARGS);  // op(Dest[0]) in place
        tile_regs_return<DstClient::MATH, DstClient::SFPU>();
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(/*ifrom_dst=*/0, out_id);
        tile_regs_release();

        dfb_out.push_back(1);
        dfb_in.pop_front(1);
    }
}
