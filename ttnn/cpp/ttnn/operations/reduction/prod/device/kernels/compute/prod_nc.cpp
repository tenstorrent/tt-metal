// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#ifdef PROD_FPU
#include "api/compute/eltwise_binary.h"
#else
#include "api/compute/eltwise_binary_sfpu.h"
#endif
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// On Quasar an unpack straight to DEST must borrow the DEST section from MATH; no-op elsewhere.
#define PROD_COPY_TILE(dfb_id, dst_idx)                         \
    do {                                                        \
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>(); \
        copy_tile(dfb_id, 0, dst_idx);                          \
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>(); \
    } while (0)

void kernel_main() {
    const auto num_input_tiles = get_arg(args::num_input_tiles);
    const auto num_output_tiles = get_arg(args::num_output_tiles);

    // dfb::in = input DFB (c_0), dfb::out = output DFB (c_3).
    constexpr std::uint32_t onetile = 1;
    constexpr std::uint32_t dst0 = 0;

    DataflowBuffer dfb_in0_obj(dfb::in);
    DataflowBuffer dfb_out0_obj(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::in, dfb::out);
    pack_reconfig_data_format(dfb::out);
#ifndef PROD_FPU
    constexpr std::uint32_t dst1 = 1;
    copy_init(dfb::in);
    mul_binary_tile_init();
#endif

    for (std::uint32_t i = 0; i < num_output_tiles; ++i) {
        // Each output tile is an independent reduction of num_input_tiles; the running product lives in DEST.
        tile_regs_acquire();

        dfb_in0_obj.wait_front(onetile);
#ifdef PROD_FPU
        copy_init(dfb::in);
        copy_tile(dfb::in, 0, dst0);
        dfb_in0_obj.pop_front(onetile);

        // The FPU reads the running product back through SrcA, which truncates it to 19 bits every factor.
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb::in);
        for (std::uint32_t j = 1; j < num_input_tiles; ++j) {
            dfb_in0_obj.wait_front(onetile);
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb::in, 0, dst0);
            dfb_in0_obj.pop_front(onetile);
        }
#else
        PROD_COPY_TILE(dfb::in, dst0);
        dfb_in0_obj.pop_front(onetile);

        // The SFPU multiplies DEST tiles in place, so the product is rounded only to DEST's width.
        for (std::uint32_t j = 1; j < num_input_tiles; ++j) {
            dfb_in0_obj.wait_front(onetile);
            PROD_COPY_TILE(dfb::in, dst1);
            dfb_in0_obj.pop_front(onetile);
            mul_binary_tile(dst0, dst1, dst0);
        }
#endif

        tile_regs_commit();

        dfb_out0_obj.reserve_back(onetile);
        tile_regs_wait();
        pack_tile(dst0, dfb::out);
        dfb_out0_obj.push_back(onetile);
        tile_regs_release();
    }
}
