// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rounding.h"
#include "api/dataflow/dataflow_buffer.h"
#include "experimental/kernel_args.h"

// Stochastic rounding of Float32 tiles to BFloat16 on the SFPU (DataflowBuffer bindings, named compile-time args).
void kernel_main() {
    constexpr uint32_t num_tiles = get_arg(args::num_tiles);
    constexpr uint32_t seed = get_arg(args::seed);

    DataflowBuffer dfb_in(dfb::in);
    DataflowBuffer dfb_out(dfb::out);
    const uint32_t in_id = dfb_in.get_id();
    const uint32_t out_id = dfb_out.get_id();

    compute_kernel_hw_startup(in_id, out_id);
    copy_init(in_id);
    // The SFPU PRNG is seeded once, by the thread that runs the SFPU.
    MATH(init_prng_seed(seed));

    for (uint32_t t = 0; t < num_tiles; ++t) {
        dfb_out.reserve_back(1);
        tile_regs_acquire();
        dfb_in.wait_front(1);
        tile_regs_borrow<DstClient::MATH, DstClient::UNPACK>();
        copy_tile(in_id, 0, 0);
        tile_regs_return<DstClient::MATH, DstClient::UNPACK>();
        stochastic_round_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, out_id);
        dfb_in.pop_front(1);
        tile_regs_release();
        dfb_out.push_back(1);
    }
}
