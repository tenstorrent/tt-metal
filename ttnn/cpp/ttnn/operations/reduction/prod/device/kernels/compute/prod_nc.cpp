// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "prod_copy_tile.hpp"

void kernel_main() {
    const auto num_input_tiles = get_arg(args::num_input_tiles);
    const auto num_output_tiles = get_arg(args::num_output_tiles);

    // dfb::in = input DFB (c_0), dfb::out = output DFB (c_3).
    constexpr std::uint32_t onetile = 1;
    constexpr std::uint32_t dst0 = 0;
    constexpr std::uint32_t dst1 = 1;

    DataflowBuffer dfb_in0_obj(dfb::in);
    DataflowBuffer dfb_out0_obj(dfb::out);

    compute_kernel_hw_startup(dfb::in, dfb::in, dfb::out);
    pack_reconfig_data_format(dfb::out);
    copy_init(dfb::in);
    mul_binary_tile_init();

    for (std::uint32_t i = 0; i < num_output_tiles; ++i) {
        // Each output tile is an independent reduction of num_input_tiles. The running product stays in
        // fp32 DEST and is multiplied on the SFPU, so it is rounded to the output dtype only once, at pack.
        tile_regs_acquire();

        dfb_in0_obj.wait_front(onetile);
        PROD_COPY_TILE(dfb::in, dst0);
        dfb_in0_obj.pop_front(onetile);

        for (std::uint32_t j = 1; j < num_input_tiles; ++j) {
            dfb_in0_obj.wait_front(onetile);
            PROD_COPY_TILE(dfb::in, dst1);
            dfb_in0_obj.pop_front(onetile);
            mul_binary_tile(dst0, dst1, dst0);
        }

        tile_regs_commit();

        dfb_out0_obj.reserve_back(onetile);
        tile_regs_wait();
        pack_tile(dst0, dfb::out);
        dfb_out0_obj.push_back(onetile);
        tile_regs_release();
    }
}
