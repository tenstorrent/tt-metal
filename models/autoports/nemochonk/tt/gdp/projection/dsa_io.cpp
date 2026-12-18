// SPDX-License-Identifier: Apache-2.0
#include "sync.hpp"

// Each DSA projection has a dedicated program. The first reads from
// LayerNorm and the second sends completed partial panels to TP4.
void kernel_main() {
    constexpr uint32_t pass = get_compile_time_arg_val(4);
    constexpr uint32_t kt = pass ? get_compile_time_arg_val(1) : 96;
    constexpr uint32_t cols = pass ? get_compile_time_arg_val(3) : get_compile_time_arg_val(2);
#ifdef NEMO_L1_X
    static_assert(!pass && kt == 96);
    constexpr uint32_t activation = 52, sync = 7 + 32;
    const bool local = get_arg_val<uint32_t>(6);
#else
    constexpr uint32_t activation = 0, sync = 6;
#endif
    constexpr auto args = TensorAccessorArgs<9>();
    const auto src = TensorAccessor(args, get_arg_val<uint32_t>(2 + pass * 2), kt * 64);
    const auto dst =
        TensorAccessor(args, get_arg_val<uint32_t>(3 + pass * 2), pass ? 6144 : get_compile_time_arg_val(8) * 2);
    const uint32_t worker = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr uint32_t panel = m * 32;
    auto load_rows = [&](uint32_t begin) {
        if constexpr (!pass) {
            if (!(begin % 64)) {
                await_panel(sync, 1 + begin / 64);
            }
        }
        cb_reserve_back(activation, kt);
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t t = (worker + j) % 32;
            const uint32_t row = begin + t;
            if (row < rows) {
                uint64_t address;
#ifdef NEMO_L1_X
                if (local) {
                    const uint32_t xy = get_arg_val<uint32_t>(7 + t);
                    address = get_noc_addr(xy >> 16, xy & 65535, get_write_ptr(activation) + (row / 32) * 6144);
                } else
#endif
                {
                    address = src.get_noc_addr(row);
                }
                noc_async_read(address, get_write_ptr(activation) + t * kt * 64, kt * 64);
            }
        }
        noc_async_read_barrier();
        cb_push_back(activation, kt);
    };
#ifdef DSA_PREFETCH
    // Reuse the single 32-row ring as soon as the last tilize is done.
    load_rows(0);
#endif
    for (uint32_t start = 0; start < rows; start += panel) {
#ifdef DSA_PREFETCH
        for (uint32_t i = 1; i < m; ++i) {
            load_rows(start + i * 32);
        }
        if (start + panel < rows) {
            load_rows(start + panel);
        }
#else
        for (uint32_t i = 0; i < m; ++i) {
            load_rows(start + i * 32);
        }
#endif
        cb_wait_front(16, m * cols);
        for (uint32_t t = 0; t < panel && start + t < rows; ++t) {
            noc_async_write(
                get_read_ptr(16) + t * cols * 64, dst.get_noc_addr(start + t) + worker * cols * 64, cols * 64);
        }
        noc_async_write_barrier();
        cb_pop_front(16, m * cols);
        if constexpr (pass) {
            for (uint32_t i = 0; i < m / 2; ++i) {
                publish_panel(sync, 1 + start / 64 + i);
            }
        }
    }
}
