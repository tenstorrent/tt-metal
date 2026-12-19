// SPDX-License-Identifier: Apache-2.0
#include "../../gdp/projection/sync.hpp"

// Spare BRISC on each entry or LayerNorm worker. The NCRISC releases
// immutable CB52 rows through CB14. Scatter each into the BF16 faces of
// 32 three-tile strips (entry) or 24 four-tile strips (LayerNorm).
void kernel_main() {
    constexpr uint32_t workers = get_compile_time_arg_val(0);
    static_assert(workers == 32 || workers == 24);
    constexpr uint32_t width = 96 / workers;
    const auto id = get_arg_val<uint32_t>(0);
    const auto src = get_write_ptr(52);
    const auto tiles = get_write_ptr(2);
    uint32_t row = id;
    for (uint32_t p = 0; p < 6; ++p) {
        for (; row < (p + 1) * 64; row += workers) {
            cb_wait_front(14, 1);
            const uint32_t page = row / 32;
            const auto out = tiles + page * width * 2048 + (row / 16 % 2) * 1024 + (row % 16) * 32;
            for (uint32_t j = 0; j < workers; ++j) {
                const uint32_t g = (j + id) % workers;
                const auto xy = get_arg_val<uint32_t>(1 + (g + page * 8) % workers);
                noc_async_write_one_packet_set_state(get_noc_addr(xy >> 16, xy & 65535, 0), 32);
                for (uint32_t k = 0; k < width; ++k) {
                    const auto in = src + (row / workers) * 6144 + (g * width + k) * 64;
                    noc_async_write_one_packet_with_state(in, out + k * 2048);
                    noc_async_write_one_packet_with_state(in + 32, out + k * 2048 + 512);
                }
            }
            cb_pop_front(14, 1);
        }
        noc_async_write_barrier();
        publish_panel(1 + workers, p + 1);
    }
}
