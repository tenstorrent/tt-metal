// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Statistics, compute: four sums of products over a unit's tiles, each reduced along the row into its own column.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"
constexpr uint32_t hidden = get_named_compile_time_arg_val("hidden"),
                   tile_rows = get_named_compile_time_arg_val("tile_rows");
constexpr uint32_t cb_key = 0, cb_query = 1, cb_value = 2, cb_scale = 3, cb_ones = 4, cb_scaled = 5, cb_sum = 6,
                   cb_out = 16;

void sum_of_products(uint32_t a, uint32_t b) {
    pack_reconfig_data_format(cb_sum);
    mul_init(a, b, true);
    tile_regs_acquire();
    for (uint32_t i = 0; i < hidden; ++i) {
        mul_tiles(a, b, i, i, 0);
    }
    tile_regs_commit();
    tile_regs_wait();
    CircularBuffer(cb_sum).reserve_back(1);
    pack_tile(0, cb_sum);
    tile_regs_release();
    CircularBuffer(cb_sum).push_back(1);
}

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(0), end = get_arg_val<uint32_t>(1);
    CircularBuffer key(cb_key), query(cb_query), value(cb_value), scale(cb_scale), ones(cb_ones), scaled(cb_scaled),
        sum(cb_sum), out(cb_out);
    compute_kernel_hw_startup(cb_key, cb_key, cb_sum);
    ones.wait_front(4);
    for (uint32_t u = first; u < end; ++u) {
        if (u == first || u % tile_rows == 0) {
            if (u != first) {
                scale.pop_front(hidden);
            }
            scale.wait_front(hidden);
        }
        key.wait_front(hidden);
        query.wait_front(hidden);
        value.wait_front(hidden);
        reconfig_data_format(cb_key, cb_scale);
        pack_reconfig_data_format(cb_scaled);
        mul_init(cb_key, cb_scale);
        scaled.reserve_back(hidden);
        for (uint32_t i = 0; i < hidden; i += 4) {
            tile_regs_acquire();
            for (uint32_t j = 0; j < 4; ++j) {
                mul_tiles(cb_key, cb_scale, i + j, i + j, j);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t j = 0; j < 4; ++j) {
                pack_tile(j, cb_scaled);
            }
            tile_regs_release();
        }
        scaled.push_back(hidden);
        scaled.wait_front(hidden);
        sum_of_products(cb_key, cb_key);
        sum_of_products(cb_query, cb_query);
        sum_of_products(cb_scaled, cb_query);
        sum_of_products(cb_value, cb_value);
        key.pop_front(hidden);
        query.pop_front(hidden);
        value.pop_front(hidden);
        scaled.pop_front(hidden);
        sum.wait_front(4);
        reconfig_data_format<SrcOrder::Reverse>(cb_sum, cb_ones);
        pack_reconfig_data_format(cb_out);
        matmul_init(cb_sum, cb_ones);
        tile_regs_acquire();
        for (uint32_t j = 0; j < 4; ++j) {
            matmul_tiles(cb_sum, cb_ones, j, j, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        out.reserve_back(1);
        pack_tile(0, cb_out);
        tile_regs_release();
        out.push_back(1);
        sum.pop_front(4);
    }
}
