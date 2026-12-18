// SPDX-License-Identifier: Apache-2.0
#include "route_rows.hpp"
void kernel_main() {
#ifdef MOE_PAYLOAD
    read_projection();
#ifdef NEMO_PARALLEL_ROUTE
    route_rows();
#endif
#endif
    constexpr uint32_t k = get_compile_time_arg_val(0);
    constexpr uint32_t readers = 96 / k;
    uint32_t bank = get_arg_val<uint32_t>(0);
    uint32_t r = get_arg_val<uint32_t>(1);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 1);
    invalidate_l1_cache();
    const auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(20));
    const uint32_t groups = records[0];
    for (uint32_t g = 0; g < groups; ++g) {
        const uint32_t id = records[(1 + g) * ((MOE_GROUP + 17) / 16) * 16];
        uint64_t src = get_noc_addr_from_bank_id<true>(bank, get_arg_val<uint32_t>(2 + id / 64));
        src += (readers * (id % 64) + r) * k * 1088;
        cb_reserve_back(1, k);
        uint32_t dst = get_write_ptr(1);
#ifdef NEMO_PROBE_WEIGHTS
#ifdef MOE_PAYLOAD
#error Timing only
#endif
        if (g < 4) {
#endif
            for (uint32_t i = 0; i < k * 1088; i += 4352) {
                noc_async_read_one_packet(src + i, dst + i, 4352);
            }
            noc_async_read_barrier();
#ifdef NEMO_PROBE_WEIGHTS
        }
#endif
        cb_push_back(1, k);
    }
}
