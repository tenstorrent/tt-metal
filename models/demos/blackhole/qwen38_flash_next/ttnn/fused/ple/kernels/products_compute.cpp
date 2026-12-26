// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// PLE gate products, `tiles` per core: fp32(key) * fp32(query) packed fp32, the LLK calls of gate_compute.cpp's step 1
// in the same order (so each product tile is bit for bit the one-core gate's). 32-bit dest.
// CBs: 0 key (bf16), 1 query (bf16), 16 products (fp32). Compile-time args: 0 tiles.
#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    constexpr uint32_t tiles = get_compile_time_arg_val(0);
    constexpr uint32_t cb_key = 0, cb_query = 1, cb_products = 16;
    compute_kernel_hw_startup(cb_key, cb_query, cb_products);
    DataflowBuffer key(cb_key), query(cb_query), products(cb_products);

    reconfig_data_format(cb_key, cb_query);
    pack_reconfig_data_format(cb_products);
    copy_init(cb_key);
    mul_binary_tile_init();
    for (uint32_t t = 0; t < tiles; ++t) {
        key.wait_front(1);
        query.wait_front(1);
        tile_regs_acquire();
        reconfig_data_format_srca(cb_query, cb_key);
        copy_init(cb_key);
        copy_tile(cb_key, 0, 0);
        reconfig_data_format_srca(cb_key, cb_query);
        copy_init(cb_query);
        copy_tile(cb_query, 0, 1);
        mul_binary_tile(0, 1, 0);
        tile_regs_commit();
        products.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, cb_products);
        tile_regs_release();
        products.push_back(1);
        key.pop_front(1);
        query.pop_front(1);
    }
}
