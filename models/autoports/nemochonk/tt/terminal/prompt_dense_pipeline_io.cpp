// SPDX-License-Identifier: Apache-2.0
#include "prompt_dense_pipeline_fetch.hpp"

// Helpers and projection workers share the CB52 base address. On helpers
// it holds tiled X, on up workers tiled hidden, and on down workers only
// its address is used. The boundary keeps at most eight 64-row panels live.
void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr bool down = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t chunk = get_compile_time_arg_val(3);
    constexpr auto args = TensorAccessorArgs<4>();
    const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(0), 6144);
    const uint32_t index = get_arg_val<uint32_t>(1);
    constexpr uint32_t src = 2, sync = src + 32;
    const uint32_t base = get_read_ptr(52);
    for (uint32_t start = 0; start < rows; start += 64) {
        const uint32_t panel = 1 + start / 64;
        await_panel(sync, panel);
        for (uint32_t i = 0; i < 2; i += m) {
            const uint32_t first = start / 32 + i;
            fetch_dense_input<m, chunk, src, false>(first, index, base, down);
            if constexpr (down) {
                cb_wait_front(16, 3 * m);
                for (uint32_t t = 0; t < 32 * m; ++t) {
                    const auto addr = dest.get_noc_addr(first * 32 + t) + index * 192;
                    noc_async_write(get_read_ptr(16) + t * 192, addr, 192);
                }
                noc_async_write_barrier();
                cb_pop_front(16, 3 * m);
            } else {
                cb_wait_front(52, 3 * m);
                cb_pop_front(52, 3 * m);
            }
        }
        publish_panel(sync, panel);
    }
}
