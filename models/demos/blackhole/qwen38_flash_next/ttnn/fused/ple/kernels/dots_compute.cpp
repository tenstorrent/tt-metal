// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PLE gate, a device's part of the dot products: row b of the output's column 0 = sum over the device's `tiles` tiles
// of key row b x query row b (the branch rows 0-3), fp32 dest; the other columns zero. CBs: 0 key (bf16), 1 query
// (bf16), 16 dots (fp32). Compile-time args: 0 tiles.
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/reduce.h"
#include "ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp"
#include "../../gr_span/kernels/hifi4.h"

void kernel_main() {
    constexpr uint32_t tiles = get_compile_time_arg_val(0), cb_key = 0, cb_query = 1, cb_dots = 16;
    compute_kernel_hw_startup(cb_key, cb_query, cb_dots);
    hifi4::mul_init(cb_key, cb_query);
    PACK((llk_pack_reduce_mask_config<ReduceDim::REDUCE_ROW, PackMode::Default>(cb_dots)));
    cb_wait_front(cb_key, tiles);
    cb_wait_front(cb_query, tiles);
    tile_regs_acquire();
    for (uint32_t t = 0; t < tiles; ++t) {
        hifi4::mul(cb_key, cb_query, t, t, 0);  // adds to the dest
    }
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    sfpu_reduce<PoolType::SUM, DataFormat::Float32, ReduceDim::REDUCE_ROW>(0, 1, 1);
    tile_regs_commit();
    cb_reserve_back(cb_dots, 1);
    tile_regs_wait();
    pack_tile(0, cb_dots);
    tile_regs_release();
    cb_push_back(cb_dots, 1);
    PACK((llk_pack_reduce_mask_clear()));
    cb_pop_front(cb_key, tiles);
    cb_pop_front(cb_query, tiles);
}
