// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Reader of heads_rope. Unit u = row * H + h: tiles [q0 q1 k0 k1 v0 v1] of head h in tile row `row` of the packed
// qkv; units are pushed in full batches (the last one padded). The four table tiles of a tile row are pushed once per
// row.
// Compile-time args: H, St, units per batch, TensorAccessorArgs(qkv), (rot)
// Runtime args: qkv_addr, rot_addr, count, start

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/tensor/noc_traits.h"

void kernel_main() {
    const uint32_t x_addr = get_arg_val<uint32_t>(0);
    const uint32_t r_addr = get_arg_val<uint32_t>(1);
    const uint32_t end = get_arg_val<uint32_t>(2) + get_arg_val<uint32_t>(3);
    const uint32_t start = get_arg_val<uint32_t>(3);
    constexpr uint32_t H = get_compile_time_arg_val(0);
    constexpr uint32_t St = get_compile_time_arg_val(1);
    constexpr uint32_t batch = get_compile_time_arg_val(2);
    constexpr auto x_args = TensorAccessorArgs<3>();
    constexpr auto r_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();

    Noc noc;
    CircularBuffer cb_x(tt::CBIndex::c_0);
    CircularBuffer cb_r(tt::CBIndex::c_1);
    const uint32_t x_bytes = get_tile_size(tt::CBIndex::c_0);
    const uint32_t r_bytes = get_tile_size(tt::CBIndex::c_1);
    const auto x = TensorAccessor(x_args, x_addr);
    const auto r = TensorAccessor(r_args, r_addr);

    for (uint32_t b = start; b < end; b += batch) {
        cb_x.reserve_back(6 * batch);
        uint32_t tables = 0;
        for (uint32_t j = 0; j < batch && b + j < end; ++j) {
            const uint32_t row = (b + j) / H;
            const uint32_t h = (b + j) % H;
            if (h == 0 || b + j == start) {
                cb_r.reserve_back(4 * (tables + 1));
                for (uint32_t i = 0; i < 4; ++i) {
                    noc.async_read(
                        r, cb_r, r_bytes, {.page_id = (row % St) * 4 + i}, {.offset_bytes = (4 * tables + i) * r_bytes});
                }
                ++tables;
            }
            for (uint32_t i = 0; i < 6; ++i) {
                const uint32_t page = row * 6 * H + (i / 2) * 2 * H + 2 * h + (i & 1);
                noc.async_read(x, cb_x, x_bytes, {.page_id = page}, {.offset_bytes = (6 * j + i) * x_bytes});
            }
        }
        noc.async_read_barrier();
        cb_x.push_back(6 * batch);
        if (tables) {
            cb_r.push_back(4 * tables);
        }
    }
}
