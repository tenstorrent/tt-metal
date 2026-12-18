// SPDX-License-Identifier: Apache-2.0
#include "../gdp/projection/sync.hpp"

// The upstream normalization distributes every three K tiles to one of
// 32 helpers. The intermediate activation stays tiled on its producing
// worker for the lifetime of this program. Each page holds 32 rows.
// Resident weights use two-page panels, streamed weights use four.
void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0), cols = get_compile_time_arg_val(1);
    constexpr uint32_t chunk = get_compile_time_arg_val(2), workers = 96 / cols;
    constexpr uint32_t helpers = 3, peers = helpers + 32, up = peers + workers, down = up + 4 + workers;
    constexpr auto args = TensorAccessorArgs<3>();
    const uint32_t index = get_arg_val<uint32_t>(0), rows = get_arg_val<uint32_t>(1);
    const auto dest = TensorAccessor(args, get_arg_val<uint32_t>(2), 6144);
    static_assert((m == 4 && chunk == 12 && (cols == 3 || cols == 4)) || (m == 2 && chunk == 24 && cols == 2));
    constexpr uint32_t batch = 32 * m;
    const uint32_t hidden_tiles = (rows + batch - 1) / batch * m * cols;
    for (uint32_t pass = 0; pass < 2; ++pass) {
        if (pass) {
            await_input(down);
        }
        const uint32_t width = pass ? cols : 3;
        const uint32_t parts = chunk / width;
        for (uint32_t start = 0; start < rows; start += batch) {
            if (!pass) {
                const uint32_t last = start / 64 + m / 2;
                await_panel(up, last * 64 <= rows ? last : (rows + 63) / 64);
            }
            for (uint32_t block = 0; block < 96 / chunk; ++block) {
                cb_reserve_back(2, m * chunk);
                for (uint32_t r = 0; r < m * parts; ++r) {
                    uint32_t i = (index + r) % (m * parts);
                    uint32_t page = start / 32 + i / parts;
                    if (page * 32 >= rows) {
                        continue;
                    }
                    uint32_t group = block * parts + i % parts;
                    uint32_t source = pass ? peers + group : helpers + (group + page * 8) % 32;
                    uint32_t xy = get_arg_val<uint32_t>(source);
                    uint32_t base = pass ? get_read_ptr(54) : get_write_ptr(52);
                    uint32_t bytes = width * 2048;
                    auto addr = get_noc_addr(xy >> 16, xy & 65535, base + page * bytes);
                    noc_async_read(addr, get_write_ptr(2) + i * bytes, bytes);
                }
                noc_async_read_barrier();
                cb_push_back(2, m * chunk);
            }
            if (pass) {
                for (uint32_t i = 0; i < m; ++i) {
                    cb_wait_front(16, cols);
                    for (uint32_t t = 0; t < 32 && start + 32 * i + t < rows; ++t) {
                        const uint32_t bytes = cols * 64;
                        auto addr = dest.get_noc_addr(start + 32 * i + t) + index * bytes;
                        noc_async_write(get_read_ptr(16) + t * bytes, addr, bytes);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(16, cols);
                }
                publish_panel(down, 1 + start / 64);
                if (m == 4 && start + 64 < rows) {
                    publish_panel(down, 2 + start / 64);
                }
            }
        }
        if (!pass) {
            cb_wait_front(54, hidden_tiles);
            signal_next(up);
        }
    }
    // CB54 remains read-only until the last worker exits.
}
