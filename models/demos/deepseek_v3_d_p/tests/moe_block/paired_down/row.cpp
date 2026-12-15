// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
void kernel_main() {
    constexpr uint32_t h = get_named_compile_time_arg_val("h");
    constexpr uint32_t out = get_named_compile_time_arg_val("out");
    constexpr uint32_t n = get_named_compile_time_arg_val("columns");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    const uint32_t ready = get_semaphore(get_named_compile_time_arg_val("row_done"));
    auto* flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(ready);
    constexpr auto ha = TensorAccessorArgs<0>();
    constexpr auto wa = TensorAccessorArgs<ha.next_compile_time_args_offset()>();
    constexpr auto ya = TensorAccessorArgs<wa.next_compile_time_args_offset()>();
    const auto hi = TensorAccessor(ha, get_arg_val<uint32_t>(0), get_tile_size(h));
    const auto yo = TensorAccessor(ya, get_arg_val<uint32_t>(2), get_tile_size(out));
    auto* clocks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(3));
    auto now = []() { return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L); };
    const uint32_t row = get_arg_val<uint32_t>(4);
    const uint32_t col = get_arg_val<uint32_t>(5);
    const uint32_t x = get_arg_val<uint32_t>(7);
    const uint32_t y = get_arg_val<uint32_t>(8);
    const uint32_t xmin = get_arg_val<uint32_t>(9);
    const uint32_t xmax = get_arg_val<uint32_t>(10);
    clocks[0] = now();
    cb_reserve_back(h, 64);
    const uint32_t start = get_write_ptr(h);
    const uint32_t side = get_arg_val<uint32_t>(18);
    if (x == row % cols) {
        for (uint32_t i = 0; i < 16; i++) {
            noc_async_read_page(get_arg_val<uint32_t>(17) * 16 + i, hi, start + i * get_tile_size(h));
        }
        noc_async_read_barrier();
    }
    for (uint32_t slice = 0; slice < 4; ++slice) {
        if (x == row % cols) {
            if (slice) {
                const uint32_t arrived = get_semaphore(get_named_compile_time_arg_val("arrived") + slice - 1);
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrived), 2);
            }
            const uint32_t part = start + slice * 16 * get_tile_size(h);
            noc_async_write_multicast(
                part, get_noc_multicast_addr(xmin, y, xmax, y, part), 16 * get_tile_size(h), cols - 1);
            noc_async_write_barrier();
            *flag = slice + 1;
            noc_semaphore_set_multicast(ready, get_noc_multicast_addr(xmin, y, xmax, y, ready), cols - 1);
            noc_async_write_barrier();
        } else {
            noc_semaphore_wait_min(flag, slice + 1);
        }
        cb_push_back(h, 16);
    }
    clocks[2] = now();
    cb_wait_front(out, n);
    clocks[1] = now();
    const uint32_t bytes = get_tile_size(out);
    if (row < 5) {
        for (uint32_t i = 0; i < n; i++) {
            noc_async_write_page(row * 192 + side * 96 + col + i, yo, get_read_ptr(out) + i * bytes);
        }
        noc_async_write_barrier();
    } else {
        const uint32_t index = row < 7 ? row - 5 : row - 7;
        const uint32_t port_x = get_arg_val<uint32_t>(19);
        for (uint32_t first = col; first < col + n;) {
            const uint32_t link = first / 48;
            const uint32_t port_y = get_arg_val<uint32_t>(20 + (row < 7 ? 0 : 2) + link);
            const uint32_t remaining = 48 - first % 48;
            const uint32_t count = col + n - first < remaining ? col + n - first : remaining;
            const uint32_t dst = start + (index * 48 + first % 48) * bytes;
            noc_async_write(
                get_read_ptr(out) + (first - col) * bytes, get_noc_addr(port_x, port_y, dst), count * bytes);
            noc_async_write_barrier();
            const uint32_t arrived = get_semaphore(get_named_compile_time_arg_val("y_ready") + index);
            noc_semaphore_inc(get_noc_addr(port_x, port_y, arrived), count);
            first += count;
        }
        noc_async_atomic_barrier();
    }
    clocks[3] = now();
    cb_pop_front(out, n);
}
