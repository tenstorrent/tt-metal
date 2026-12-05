// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// moe_front gather core, compute kernel: the 9 reduced shared tiles (silu(gate) 0..3, up 0..3, sigmoid(scalar gate);
// pages 0..8 of cb_gin: the activations were applied by the reducers) -> 5 output tiles (cb_gout): mid_n = silu(gate)_n
// * up_n (n = 0..3, fp32 in dest, rounded to bf16 once when packed) and the sigmoid gate copied through.  Named
// compile-time args: cb_gin, cb_gout.  No runtime args.

#include <cstdint>

#include "api/debug/kernel_profiler.hpp"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    if constexpr (get_named_compile_time_arg_val("noop") != 0) {  // debug: the dispatch floor of this program shape
        return;
    }
    constexpr uint32_t c_gin = get_named_compile_time_arg_val("cb_gin");
    constexpr uint32_t c_gout = get_named_compile_time_arg_val("cb_gout");
    constexpr uint32_t mid_tiles = 4;

    compute_kernel_hw_startup(c_gin, c_gin, c_gout);
    DataflowBuffer gin(c_gin);
    DataflowBuffer gout(c_gout);
    {
        DeviceZoneScopedN("gc_wait");
        gin.wait_front(2 * mid_tiles + 1);
    }
    DeviceZoneScopedN("gc_act");
    gout.reserve_back(mid_tiles + 1);
    pack_reconfig_data_format(c_gout);
    reconfig_data_format_srca(c_gin);
    copy_init(c_gin);
    tile_regs_acquire();
    for (uint32_t n = 0; n < mid_tiles; ++n) {
        copy_tile(c_gin, n, n);                          // gate_n -> dest n
        copy_tile(c_gin, mid_tiles + n, mid_tiles + n);  // up_n -> dest 4 + n
    }
    mul_binary_tile_init();
    for (uint32_t n = 0; n < mid_tiles; ++n) {
        mul_binary_tile<true>(n, mid_tiles + n, n);
    }
    tile_regs_commit();
    tile_regs_wait();
    for (uint32_t n = 0; n < mid_tiles; ++n) {
        pack_tile(n, c_gout);
    }
    tile_regs_release();
    tile_regs_acquire();
    copy_tile(c_gin, 2 * mid_tiles, 0);  // the sigmoid of the scalar gate
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, c_gout);
    tile_regs_release();
    gout.push_back(mid_tiles + 1);
    gin.pop_front(2 * mid_tiles + 1);
}
