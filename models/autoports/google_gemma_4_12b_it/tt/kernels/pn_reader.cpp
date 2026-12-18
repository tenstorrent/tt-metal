// SPDX-License-Identifier: Apache-2.0
// Prefill norm + residual block (PN) reader (NCRISC): a ones tile, this core's CW gamma tiles once, then per row tile
// its CW tiles of a and of x.
// Compile-time args: cb_a, cb_x, cb_g, cb_ones, CW, HT, then TensorAccessor args: a, x, g
// Runtime args: n_rows, r0, rstep, c0, a_addr, x_addr, g_addr
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t cb_a = get_compile_time_arg_val(0);
constexpr uint32_t cb_x = get_compile_time_arg_val(1);
constexpr uint32_t cb_g = get_compile_time_arg_val(2);
constexpr uint32_t cb_ones = get_compile_time_arg_val(3);
constexpr uint32_t CW = get_compile_time_arg_val(4);
constexpr uint32_t HT = get_compile_time_arg_val(5);
constexpr uint32_t TA0 = 6;

void kernel_main() {
    const uint32_t n_rows = get_arg_val<uint32_t>(0);
    if (n_rows == 0) {
        return;
    }
    const uint32_t r0 = get_arg_val<uint32_t>(1);
    const uint32_t rstep = get_arg_val<uint32_t>(2);
    const uint32_t c0 = get_arg_val<uint32_t>(3);
    const uint32_t a_addr = get_arg_val<uint32_t>(4);
    const uint32_t x_addr = get_arg_val<uint32_t>(5);
    const uint32_t g_addr = get_arg_val<uint32_t>(6);
    constexpr auto a_args = TensorAccessorArgs<TA0>();
    constexpr auto x_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<x_args.next_compile_time_args_offset()>();
    const uint32_t ta = get_tile_size(cb_a);
    const uint32_t tx = get_tile_size(cb_x);
    const uint32_t tg = get_tile_size(cb_g);
    const auto at = TensorAccessor(a_args, a_addr, ta);
    const auto xt = TensorAccessor(x_args, x_addr, tx);
    const auto gt = TensorAccessor(g_args, g_addr, tg);

    // ones tile (bf16 1.0 everywhere; the layout does not matter)
    cb_reserve_back(cb_ones, 1);
    {
        volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_ones));
        for (uint32_t i = 0; i < 512; ++i) {
            p[i] = 0x3F803F80u;
        }
    }
    cb_push_back(cb_ones, 1);

    for (uint32_t k = 0, r = r0; k < n_rows; ++k, r += rstep) {
        const uint32_t t0 = r * HT + c0;
        DeviceZoneScopedN("PN-RD");
        // a first (the squares need only a), then x
        cb_reserve_back(cb_a, CW);
        uint32_t la = get_write_ptr(cb_a);
        for (uint32_t i = 0; i < CW; ++i, la += ta) {
            noc_async_read_tile(t0 + i, at, la);
        }
        noc_async_read_barrier();
        cb_push_back(cb_a, CW);
        if (k == 0) {
            cb_reserve_back(cb_g, CW);
            uint32_t l1 = get_write_ptr(cb_g);
            for (uint32_t i = 0; i < CW; ++i, l1 += tg) {
                noc_async_read_tile(c0 + i, gt, l1);
            }
            noc_async_read_barrier();
            cb_push_back(cb_g, CW);
        }
        cb_reserve_back(cb_x, CW);
        uint32_t lx = get_write_ptr(cb_x);
        for (uint32_t i = 0; i < CW; ++i, lx += tx) {
            noc_async_read_tile(t0 + i, xt, lx);
        }
        noc_async_read_barrier();
        cb_push_back(cb_x, CW);
    }
}
