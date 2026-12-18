// SPDX-License-Identifier: Apache-2.0
// Prefill norm + residual block (PN) writer (BRISC): exchanges the row partial sums of squares within the row group
// (each core writes its partial into slot cg of every peer's cb_parts set (round & 1), then increments the peer's
// semaphore; a core may use round j's NG partials once its semaphore reaches NG * (j + 1)), and writes the outputs.
// Double-buffered slots are enough: a core sends round j + 1 only after it read every round-j partial, i.e. after
// every peer sent round j, which each peer does only after it finished reading round j - 1.
// Compile-time args: cb_psum, cb_parts, cb_x2w, cb_h, CW, NG, MODE, HT, then TensorAccessor args: out1, out2
// Runtime args: n_rows, r0, rstep, c0, cg, out1_addr, out2_addr, then NG peer cores (noc x, y)
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/tensor/tensor_accessor.h"
#include "api/debug/kernel_profiler.hpp"

constexpr uint32_t cb_psum = get_compile_time_arg_val(0);
constexpr uint32_t cb_parts = get_compile_time_arg_val(1);
constexpr uint32_t cb_x2w = get_compile_time_arg_val(2);
constexpr uint32_t cb_h = get_compile_time_arg_val(3);
constexpr uint32_t CW = get_compile_time_arg_val(4);
constexpr uint32_t NG = get_compile_time_arg_val(5);
constexpr uint32_t MODE = get_compile_time_arg_val(6);
constexpr uint32_t HT = get_compile_time_arg_val(7);
constexpr uint32_t TA0 = 8;

void kernel_main() {
    const uint32_t n_rows = get_arg_val<uint32_t>(0);
    if (n_rows == 0) {
        return;
    }
    const uint32_t r0 = get_arg_val<uint32_t>(1);
    const uint32_t rstep = get_arg_val<uint32_t>(2);
    const uint32_t c0 = get_arg_val<uint32_t>(3);
    const uint32_t cg = get_arg_val<uint32_t>(4);
    const uint32_t o1_addr = get_arg_val<uint32_t>(5);
    const uint32_t o2_addr = get_arg_val<uint32_t>(6);
    constexpr uint32_t P0 = 7;
    constexpr auto o1_args = TensorAccessorArgs<TA0>();
    constexpr auto o2_args = TensorAccessorArgs<o1_args.next_compile_time_args_offset()>();
    const uint32_t t1 = get_tile_size(cb_x2w);
    const uint32_t t2 = get_tile_size(cb_h);
    const auto o1 = TensorAccessor(o1_args, o1_addr, t1);
    const auto o2 = TensorAccessor(o2_args, o2_addr, t2);

    const uint32_t pb = get_tile_size(cb_psum);
    const uint32_t parts_base = get_write_ptr(cb_parts);
    const uint32_t sem_addr = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem_addr);
    uint32_t j = 0;

    auto exchange = [&]() {
        {
            DeviceZoneScopedN("PN-WPSUM");
            cb_wait_front(cb_psum, 1);
        }
        DeviceZoneScopedN("PN-EXCH");
        const uint32_t src = get_read_ptr(cb_psum);
        const uint32_t slot = parts_base + ((j & 1) * NG + cg) * pb;
        for (uint32_t p = 0; p < NG; ++p) {
            const uint32_t px = get_arg_val<uint32_t>(P0 + 2 * p);
            const uint32_t py = get_arg_val<uint32_t>(P0 + 2 * p + 1);
            noc_async_write(src, get_noc_addr(px, py, slot), pb);
        }
        noc_async_write_barrier();
        for (uint32_t p = 0; p < NG; ++p) {
            const uint32_t px = get_arg_val<uint32_t>(P0 + 2 * p);
            const uint32_t py = get_arg_val<uint32_t>(P0 + 2 * p + 1);
            noc_semaphore_inc(get_noc_addr(px, py, sem_addr), 1);
        }
        cb_pop_front(cb_psum, 1);
        ++j;
        noc_semaphore_wait_min(sem, NG * j);
        cb_reserve_back(cb_parts, NG);
        cb_push_back(cb_parts, NG);
    };
    auto write_out = [&](uint32_t cb, const auto& acc, uint32_t tb, uint32_t t0) {
        {
            DeviceZoneScopedN("PN-WOUT");
            cb_wait_front(cb, CW);
        }
        DeviceZoneScopedN("PN-WR");
        uint32_t l1 = get_read_ptr(cb);
        for (uint32_t i = 0; i < CW; ++i, l1 += tb) {
            noc_async_write_tile(t0 + i, acc, l1);
        }
        noc_async_write_barrier();
        cb_pop_front(cb, CW);
    };

    for (uint32_t k = 0, r = r0; k < n_rows; ++k, r += rstep) {
        const uint32_t t0 = r * HT + c0;
        exchange();
        write_out(cb_x2w, o1, t1, t0);
        if constexpr (MODE == 0) {
            exchange();
            write_out(cb_h, o2, t2, t0);
        }
    }
    noc_async_atomic_barrier();
}
