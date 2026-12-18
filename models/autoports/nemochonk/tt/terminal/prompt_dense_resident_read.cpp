// SPDX-License-Identifier: Apache-2.0
// Decode stores every worker's up columns before the same worker's
// down columns. The two selected columns can cross that boundary.
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const auto weights = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(0));
    constexpr uint32_t bytes = 96 * 2048, packet = 12288;
    noc_async_read_one_packet_set_state<true>(weights, packet, get_arg_val<uint32_t>(2));
    for (uint32_t pass = 0; pass < 2; ++pass) {
        cb_reserve_back(1, 192);
        const uint32_t base = get_write_ptr(1);
        for (uint32_t c = 0; c < 2; ++c) {
            uint32_t src = get_arg_val<uint32_t>(3 + 2 * pass + c);
            for (uint32_t off = 0; off < bytes; off += packet) {
                noc_async_read_one_packet_with_state<true, true>(
                    static_cast<uint32_t>(weights) + src + off, base + c * bytes + off, get_arg_val<uint32_t>(2));
            }
        }
        noc_async_read_barrier();
        cb_push_back(1, 192);
    }
}
