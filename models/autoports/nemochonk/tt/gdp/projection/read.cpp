// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Each decode bank reader owns [up columns, down columns] in K-major
// order within a column. Reuse its range once for each 128-row panel.
void kernel_main() {
    constexpr uint32_t m = get_compile_time_arg_val(0), k_down = get_compile_time_arg_val(1);
    constexpr uint32_t up = get_compile_time_arg_val(2), down = get_compile_time_arg_val(3);
    constexpr uint32_t first = get_compile_time_arg_val(4), stop = get_compile_time_arg_val(5);
    constexpr uint32_t chunk = get_compile_time_arg_val(6);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint64_t base = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(0));
    for (uint32_t pass = first; pass < stop; ++pass) {
        const uint32_t tiles = pass ? down * k_down : up * 96;
        const uint32_t offset = get_arg_val<uint32_t>(2) + (pass ? up * 96 * 2048 : 0);
        for (uint32_t start = 0; start < get_arg_val<uint32_t>(3); start += m * 32) {
            for (uint32_t t = 0; t < tiles; t += chunk) {
                cb_reserve_back(1, chunk);
                noc_async_read(base + offset + t * 2048, get_write_ptr(1), chunk * 2048);
                noc_async_read_barrier();
                cb_push_back(1, chunk);
            }
        }
    }
}
