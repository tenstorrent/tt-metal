// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Stand-in for compute on the receivers (BRISC): pops each round's blocks in the op's order, optionally after a fixed
// delay (the compute pace), and in verify mode first writes the multicast block to DRAM for the host check.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr bool A_SIDE = get_compile_time_arg_val(0) != 0;
    constexpr uint32_t cb_x = get_compile_time_arg_val(1);  // Q: qr; A: wk
    constexpr uint32_t x_blk = get_compile_time_arg_val(2);
    constexpr uint32_t cb_y = get_compile_time_arg_val(3);  // Q: wq_b (side input); A: wp
    constexpr uint32_t y_blk = get_compile_time_arg_val(4);
    constexpr uint32_t cb_side = get_compile_time_arg_val(5);  // A: hidden band
    constexpr uint32_t side_blk = get_compile_time_arg_val(6);
    constexpr uint32_t nkb = get_compile_time_arg_val(7);
    constexpr bool VERIFY = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t delay = get_compile_time_arg_val(9);
    constexpr uint32_t x_tile_bytes = get_compile_time_arg_val(10);
    constexpr uint32_t y_tile_bytes = get_compile_time_arg_val(11);
    constexpr bool Q_WQB = get_compile_time_arg_val(12) != 0;
    constexpr auto ox_args = TensorAccessorArgs<13>();
    constexpr auto oy_args = TensorAccessorArgs<ox_args.next_compile_time_args_offset()>();

    const uint32_t core_i = get_arg_val<uint32_t>(0);
    const auto ox = TensorAccessor(ox_args, get_common_arg_val<uint32_t>(0), x_tile_bytes);
    const auto oy = TensorAccessor(oy_args, get_common_arg_val<uint32_t>(1), y_tile_bytes);

    auto dump = [&](const auto& out, uint32_t cb, uint32_t blk, uint32_t tile_bytes, uint32_t page0) {
        if constexpr (VERIFY) {
            const uint32_t src = get_read_ptr(cb);
            for (uint32_t t = 0; t < blk; ++t) {
                noc_async_write_tile(page0 + t, out, src + t * tile_bytes);
            }
            noc_async_write_barrier();
        }
    };
    if constexpr (!A_SIDE) {
        for (uint32_t kb = 0; kb < nkb; ++kb) {
            cb_wait_front(cb_x, x_blk);
            if constexpr (Q_WQB) {
                cb_wait_front(cb_y, y_blk);
            }
            dump(ox, cb_x, x_blk, x_tile_bytes, (core_i * nkb + kb) * x_blk);
            if constexpr (delay > 0) {
                riscv_wait(delay);
            }
            cb_pop_front(cb_x, x_blk);
            if constexpr (Q_WQB) {
                cb_pop_front(cb_y, y_blk);
            }
        }
    } else {
        for (uint32_t kb = 0; kb < nkb; ++kb) {
            cb_wait_front(cb_side, side_blk);
            cb_wait_front(cb_x, x_blk);
            dump(ox, cb_x, x_blk, x_tile_bytes, (core_i * nkb + kb) * x_blk);
            if constexpr (delay > 0) {
                riscv_wait(delay);
            }
            cb_pop_front(cb_x, x_blk);
            cb_pop_front(cb_side, side_blk);
        }
        for (uint32_t kb = 0; kb < nkb; ++kb) {
            cb_wait_front(cb_side, side_blk);
            cb_wait_front(cb_y, y_blk);
            dump(oy, cb_y, y_blk, y_tile_bytes, (core_i * nkb + kb) * y_blk);
            if constexpr (delay > 0) {
                riscv_wait(delay);
            }
            cb_pop_front(cb_y, y_blk);
            cb_pop_front(cb_side, side_blk);
        }
    }
}
