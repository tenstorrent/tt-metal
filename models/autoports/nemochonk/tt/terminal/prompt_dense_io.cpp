// SPDX-License-Identifier: Apache-2.0
#include "../gdp/projection/sync.hpp"

// Produce one 32-row by 1024-value strip at a time, reducing the input CB by 128 KiB.
// Padded final rows are independent GEMM rows and never appear in an output page.
void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0), cols = get_compile_time_arg_val(1);
    constexpr auto args = TensorAccessorArgs<3>();
    const uint32_t index = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    uint32_t sync = 5;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        const auto src = TensorAccessor(args, get_arg_val<uint32_t>(2 + pass), 6144);
        const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(3 + pass), 6144);
        await_input(sync);
        for (uint32_t start = 0; start < rows; start += m * 32) {
            for (uint32_t i = 0; i < m; ++i) {
                for (uint32_t stripe = 0; stripe < 3; ++stripe) {
                    cb_reserve_back(0, 32);
                    const auto tile = get_write_ptr(0);
                    for (uint32_t t = 0; t < 32 && start + i * 32 + t < rows; ++t) {
                        const auto page = src.get_noc_addr(start + i * 32 + t);
                        noc_async_read(page + stripe * 2048, tile + t * 2048, 2048);
                    }
                    noc_async_read_barrier();
                    cb_push_back(0, 32);
                }
            }
            for (uint32_t c = 0; c < cols; ++c) {
                cb_wait_front(16, m);
                const auto tile = get_read_ptr(16);
                for (uint32_t t = 0; t < m * 32 && start + t < rows; ++t) {
                    const auto p = tile + (t / 16) * 1024 + (t % 16) * 32;
                    const auto dst = dest.get_noc_addr(start + t) + (index * cols + c) * 64;
                    noc_async_write(p, dst, 32);
                    noc_async_write(p + 512, dst + 32, 32);
                }
                noc_async_write_barrier();
                cb_pop_front(16, m);
            }
        }
        signal_next(sync);
        sync += 4 + get_arg_val<uint32_t>(sync + 3);
    }
}
