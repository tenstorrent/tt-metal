// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

// Receive rows on the query sender itself. Match the existing exit-only
// connection/io.cpp sequence. Release the slot after the output DMA.
void kernel_main() {
    constexpr auto a = TensorAccessorArgs<0>();
    const auto link = get_arg_val<uint32_t>(0);
    const auto res = TensorAccessor(a, get_arg_val<uint32_t>(1), 6144);
    const auto update = TensorAccessor(a, get_arg_val<uint32_t>(2), 6144);
    const auto out = TensorAccessor(a, get_arg_val<uint32_t>(3), 6144);
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5)), 1);
    auto retired = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));
    for (uint32_t t = 0; t < 256; ++t) {
        const uint32_t i = link + t * 2;
        auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(53) + (t % 16) * 64);
        cb_reserve_back(3, 9);
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_read(res.get_noc_addr(3 * i + j), get_write_ptr(3) + j * 6144, 6144);
        }
        noc_async_read_barrier();
        // Two packets from each of the three peers and one local credit.
        noc_semaphore_wait(ready, 7 * (1 + t / 16));
        cb_reserve_back(4, 12);
        cb_push_back(4, 12);
        cb_push_back(3, 9);
        cb_wait_front(12, 9);
        noc_async_write(get_write_ptr(13), update.get_noc_addr(i), 6144);
        for (uint32_t j = 0; j < 3; ++j) {
            noc_async_write(get_read_ptr(12) + j * 6144, out.get_noc_addr(i * 3 + j), 6144);
        }
        noc_async_write_barrier();
        cb_pop_front(12, 9);
        if ((t + 1) % 8 == 0) {
            noc_semaphore_set(retired, t + 1);
        }
    }
}
