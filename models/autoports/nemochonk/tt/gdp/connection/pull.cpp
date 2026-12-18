// SPDX-License-Identifier: Apache-2.0
#include "../projection/sync.hpp"

void kernel_main() {
#ifdef MOE_PAYLOAD
    constexpr uint32_t payload_pages = 4;
#else
    constexpr uint32_t payload_pages = 3;
#endif
    constexpr uint32_t payload_bytes = payload_pages * 2048;
    constexpr auto a = TensorAccessorArgs<0>();
    const auto partial = TensorAccessor(a, get_arg_val<uint32_t>(0), payload_bytes);
    uint32_t rows = get_arg_val<uint32_t>(1);
    uint32_t link = get_arg_val<uint32_t>(2), links = get_arg_val<uint32_t>(3);
#ifndef NEMO_GDP_PANELS
    await_input(4);
#endif
    for (uint32_t i = link; i < rows; i += links) {
#ifdef NEMO_GDP_PANELS
        if (i % 64 < links) {
            await_panel(4, 1 + i / 64);
        }
#endif
#ifdef NEMO_STREAM_TAIL
        // Shared workers publish a single completion. Routed outputs
        // arrive in 128-row windows with a private byte for each one.
        if (i % 128 < links) {
            uint32_t p = i / 128;
            uint32_t shift = 8 * (3 - p % 4);
            auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + p / 4));
            noc_semaphore_wait_min(flag, 16 * (0x01010101u & (~0u << shift)));
        }
#endif
        cb_reserve_back(15, payload_pages);
        noc_async_read(partial.get_noc_addr(i), get_write_ptr(15), payload_bytes);
        noc_async_read_barrier();
        cb_push_back(15, payload_pages);
    }
}
