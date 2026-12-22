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
#include "api/compute/compute_kernel_api.h"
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
    // dfb::in = input DFB (c_0), dfb::out = final output DFB (c_3).
    DataflowBuffer input_dfb_obj(dfb::in);
    DataflowBuffer final_output_dfb_obj(dfb::out);

    const int one_tile = 1;
    constexpr auto num_tiles = get_arg(args::num_tiles);

    compute_kernel_hw_startup(dfb::in, dfb::in, dfb::out);
    pack_reconfig_data_format(dfb::out);
#ifndef PROD_FPU
    copy_init(dfb::in);
    mul_binary_tile_init();
#endif

    final_output_dfb_obj.reserve_back(one_tile);

    // The running product of each element position lives in DEST for the whole reduction.
    tile_regs_acquire();

    input_dfb_obj.wait_front(one_tile);
#ifdef PROD_FPU
    copy_init(dfb::in);
    copy_tile(dfb::in, 0, 0);
    input_dfb_obj.pop_front(one_tile);

    // The FPU reads the running product back through SrcA, which truncates it to 19 bits every factor.
    mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb::in);
    for (std::uint32_t t = 1; t < num_tiles; t++) {
        input_dfb_obj.wait_front(one_tile);
        mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(dfb::in, 0, 0);
        input_dfb_obj.pop_front(one_tile);
    }
#else
    PROD_COPY_TILE(dfb::in, 0);
    input_dfb_obj.pop_front(one_tile);

    // The SFPU multiplies DEST tiles in place, so the product is rounded only to DEST's width.
    for (std::uint32_t t = 1; t < num_tiles; t++) {
        input_dfb_obj.wait_front(one_tile);
        PROD_COPY_TILE(dfb::in, 1);
        input_dfb_obj.pop_front(one_tile);
        mul_binary_tile(0, 1, 0);
    }
#endif

    tile_regs_commit();
    tile_regs_wait();

    pack_tile(0, dfb::out);
    final_output_dfb_obj.push_back(one_tile);
    tile_regs_release();
}
