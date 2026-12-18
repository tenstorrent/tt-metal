// SPDX-License-Identifier: Apache-2.0
#include "../gdp/projection/sync.hpp"

// Helpers and projection workers share the CB52 base address. On helpers
// it holds tiled X, on up workers tiled hidden, and on down workers only
// its address is used. The boundary keeps at most eight 64-row panels live.
void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0);
    constexpr bool down = get_compile_time_arg_val(1);
    constexpr uint32_t rows = get_compile_time_arg_val(2);
    constexpr uint32_t chunk = 12 / m, groups = chunk / 3;
    constexpr auto args = TensorAccessorArgs<3>();
    const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(0), 6144);
    const uint32_t index = get_arg_val<uint32_t>(1);
    constexpr uint32_t src = 2, sync = src + 32;
    const uint32_t base = get_read_ptr(52);
    for (uint32_t start = 0; start < rows; start += 64) {
        const uint32_t panel = 1 + start / 64;
        await_panel(sync, panel);
        for (uint32_t i = 0; i < 2; i += m) {
            const uint32_t first = start / 32 + i;
            for (uint32_t block = 0; block < 32; block += groups) {
                cb_reserve_back(2, m * chunk);
                const uint32_t local = get_write_ptr(2);
                for (uint32_t r = 0; r < m * groups; ++r) {
                    const uint32_t j = (index + r) % (m * groups);
                    const uint32_t page = first + j / groups;
                    const uint32_t group = block + j % groups;
                    const uint32_t source = down ? group : (group + page * 8) % 32;
                    const uint32_t xy = get_arg_val<uint32_t>(src + source);
                    const auto remote = get_noc_addr(xy >> 16, xy & 65535, base + page % 16 * 6144);
                    noc_async_read(remote, local + j * 6144, 6144);
                }
                noc_async_read_barrier();
                cb_push_back(2, m * chunk);
            }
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
