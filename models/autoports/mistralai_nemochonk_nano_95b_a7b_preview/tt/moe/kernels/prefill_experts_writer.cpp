// SPDX-License-Identifier: Apache-2.0
// Prefill routed experts writer (BRISC): Y tiles (m, n) of each entry -> Y_g (bf16 TILE [Npad, 768] interleaved).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_y = get_compile_time_arg_val(0);
    constexpr uint32_t MT_MAX = get_compile_time_arg_val(1);
    constexpr uint32_t YT = 2048;
    const uint32_t y_addr = get_arg_val<uint32_t>(0);
    const uint32_t n_entries = get_arg_val<uint32_t>(3);
    for (uint32_t en = 0; en < n_entries; ++en) {
        const uint32_t row0 = get_arg_val<uint32_t>(5 + 3 * en);
        const uint32_t mt = get_arg_val<uint32_t>(6 + 3 * en);
        for (uint32_t n = 0; n < 24; ++n) {
            cb_wait_front(cb_y, MT_MAX);
            uint32_t src = get_read_ptr(cb_y);
            for (uint32_t m = 0; m < mt; ++m) {
                const uint32_t p = (row0 + m) * 24 + n;
                noc_async_write(src, get_noc_addr_from_bank_id<true>(p % 8, y_addr + (p / 8) * YT), YT);
                src += YT;
            }
            noc_async_write_barrier();
            cb_pop_front(cb_y, MT_MAX);
        }
    }
}
