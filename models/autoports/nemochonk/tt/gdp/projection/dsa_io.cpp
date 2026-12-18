// SPDX-License-Identifier: Apache-2.0
#include "sync.hpp"

// Each DSA projection has a dedicated program. The first reads from
// LayerNorm and the second sends completed partial panels to TP4.
void kernel_main() {
    constexpr uint32_t pass = get_compile_time_arg_val(4);
    constexpr uint32_t kt = pass ? get_compile_time_arg_val(1) : 96;
    constexpr uint32_t cols = pass ? get_compile_time_arg_val(3) : get_compile_time_arg_val(2);
    constexpr auto args = TensorAccessorArgs<9>();
    const auto src = TensorAccessor(args, get_arg_val<uint32_t>(2 + pass * 2), kt * 64);
    const auto dst =
        TensorAccessor(args, get_arg_val<uint32_t>(3 + pass * 2), pass ? 6144 : get_compile_time_arg_val(8) * 2);
    const uint32_t worker = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    for (uint32_t start = 0; start < rows; start += 64) {
        if constexpr (!pass) {
            await_panel(6, 1 + start / 64);
        }
        for (uint32_t i = 0; i < 2; ++i) {
            cb_reserve_back(0, kt);
            for (uint32_t j = 0; j < 32; ++j) {
                const uint32_t t = (worker + j) % 32;
                const uint32_t row = start + i * 32 + t;
                if (row < rows) {
                    noc_async_read(src.get_noc_addr(row), get_write_ptr(0) + t * kt * 64, kt * 64);
                }
            }
            noc_async_read_barrier();
            cb_push_back(0, kt);
        }
        cb_wait_front(16, 2 * cols);
        for (uint32_t t = 0; t < 64 && start + t < rows; ++t) {
            noc_async_write(
                get_read_ptr(16) + t * cols * 64, dst.get_noc_addr(start + t) + worker * cols * 64, cols * 64);
        }
        noc_async_write_barrier();
        cb_pop_front(16, 2 * cols);
        if constexpr (pass) {
            publish_panel(6, 1 + start / 64);
        }
    }
}
