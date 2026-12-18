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
#if !defined(NEMO_GDP_PANELS) && !defined(NEMO_STREAM_SHARED)
    await_input(4);
#endif
#ifdef NEMO_PULL_ROWS
    constexpr uint32_t burst = NEMO_PULL_ROWS;
    static_assert(64 % burst == 0);
#else
    constexpr uint32_t burst = 1;
#endif
    for (uint32_t i = link; i < rows; i += links * burst) {
#ifdef NEMO_STREAM_SHARED
        constexpr uint32_t block = NEMO_STREAM_SHARED / 4;
        static_assert(block % 128 == 0);
        if (i % block < links) {
            const auto shift = 8 * (3 - i / block);
            auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(6));
            noc_semaphore_wait_min(ready, 0x10101010u & (~0u << shift));
        }
#endif
#ifdef NEMO_GDP_PANELS
        if (i % 64 < links) {
            await_panel(4, 1 + i / 64);
        }
#endif
#if defined(NEMO_HALF_SUM) || defined(NEMO_MOE_LARGE)
#ifdef NEMO_SUM_SUBPANELS
        constexpr uint32_t credit = 8, panel = 64;
#elif defined(NEMO_MOE_LARGE)
        constexpr uint32_t credit = 0, panel = 128;
#else
        constexpr uint32_t credit = 0, panel = 64;
#endif
        if (i % panel < links) {
            const uint32_t p = i / panel;
            const uint32_t shift = 4 * (7 - p % 8);
            auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(credit + p / 8));
            noc_semaphore_wait_min(flag, 0x88888888u & (~0u << shift));
        }
#elif defined(NEMO_STREAM_TAIL)
        // Shared workers publish a single completion. Routed outputs
        // arrive in 128-row windows with a private byte for each one.
        if (i % 128 < links) {
            uint32_t p = i / 128;
            uint32_t shift = 8 * (3 - p % 4);
            auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(p / 4));
            noc_semaphore_wait_min(flag, 16 * (0x01010101u & (~0u << shift)));
        }
#endif
        // One or two links partition each 128-row panel evenly. Only
        // the final batch can be shorter, so a batch never wraps in L1.
        const uint32_t pending = (rows - i + links - 1) / links;
        const uint32_t count = burst == 1 || pending >= burst ? burst : pending;
        cb_reserve_back(15, payload_pages * count);
        const uint32_t dst = get_write_ptr(15);
        for (uint32_t j = 0; j < count; ++j) {
            noc_async_read(partial.get_noc_addr(i + links * j), dst + payload_bytes * j, payload_bytes);
        }
        noc_async_read_barrier();
        cb_push_back(15, payload_pages * count);
    }
}
