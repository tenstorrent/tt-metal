// SPDX-License-Identifier: Apache-2.0
#include "../../gdp/projection/sync.hpp"

void kernel_main() {
    constexpr uint32_t panels = get_compile_time_arg_val(0);
    const auto id = get_arg_val<uint32_t>(0);
    const auto base = get_write_ptr(52);
    for (uint32_t p = 0; p < panels; ++p) {
        await_panel(33, p + 1);
        cb_reserve_back(52, 96);
        const auto source = base + (2 * p + id % 2) * 6144;
        for (uint32_t j = 0; j < 32; ++j) {
            const uint32_t row = (j + id) % 32;
            const auto xy = get_arg_val<uint32_t>(1 + row);
            noc_async_read(get_noc_addr(xy >> 16, xy & 65535, source), base + row * 6144, 6144);
        }
        noc_async_read_barrier();
        cb_push_back(52, 96);
    }
}
