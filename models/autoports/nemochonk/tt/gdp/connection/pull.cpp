// SPDX-License-Identifier: Apache-2.0
#include "../projection/sync.hpp"
#ifdef NEMO_LOCAL_W2
#include "local_w2.hpp"
#endif
#include "../markers.hpp"
#ifdef MOE_PAYLOAD
#include "../../moe/prompt/sum_panels.hpp"
#endif

void kernel_main() {
#ifdef MOE_PAYLOAD
    constexpr uint32_t payload_pages = 4;
#else
    constexpr uint32_t payload_pages = 3;
#endif
    constexpr uint32_t payload_bytes = payload_pages * 2048;
    [[maybe_unused]] constexpr auto a = TensorAccessorArgs<0>();
#ifdef NEMO_LOCAL_W2
    static_assert(payload_bytes == 6144);
    const uint32_t base = local_w2_base();
#else
    const auto partial = TensorAccessor(a, get_arg_val<uint32_t>(0), payload_bytes);
#endif
    uint32_t rows = get_arg_val<uint32_t>(1);
    uint32_t link = get_arg_val<uint32_t>(2), links = get_arg_val<uint32_t>(3);
    Markers stamps;
    stamps.clear_totals(0);
    stamps.mark(0);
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
#ifdef NEMO_SHORT_W2
        static_assert(burst == 8 && payload_pages == 3);
        if (i % 32 < links) {
            stamps.accumulate(2, [&]() { await_panel(4, 1 + i / 32); });
        }
#else
        if (i % 64 < links) {
#ifdef NEMO_GDP_CADENCE
            stamps.wave(0, i);
#endif
            stamps.accumulate(2, [&]() { await_panel(4, 1 + i / 64); });
#ifdef NEMO_GDP_CADENCE
            stamps.wave(1, i);
#endif
        }
#endif
#endif
#if defined(NEMO_HALF_SUM) || defined(NEMO_MOE_LARGE)
        constexpr uint32_t panel = sum_panels::rows;
#ifdef NEMO_MOE_HALF_PULL
        static_assert(panel == 128 && burst == 8 && payload_pages == 4 && NEMO_STREAM_SHARED == 4096);
        // Eight workers report each completed half. The first half uses
        // sender words 8..11 and the second keeps words 0..3. The shared
        // quarter is still required. No 16-row pull crosses a half.
        if (i % 64 < links) {
            const uint32_t p = i / panel;
            const uint32_t slot = sum_panels::credit(p) + (i % panel < 64 ? 8 : 0);
            const uint32_t shift = 4 * (7 - p % 8);
            auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(slot));
#else
        if (i % panel < links) {
            const uint32_t p = i / panel;
            const uint32_t shift = 4 * (7 - p % 8);
            auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sum_panels::credit(p)));
#endif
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
        stamps.accumulate(3, [&]() { cb_reserve_back(15, payload_pages * count); });
        const uint32_t dst = get_write_ptr(15);
        for (uint32_t j = 0; j < count; ++j) {
#ifdef NEMO_LOCAL_W2
            const auto src = local_w2_row(base, i + links * j);
#else
            const auto src = partial.get_noc_addr(i + links * j);
#endif
            noc_async_read(src, dst + payload_bytes * j, payload_bytes);
        }
        noc_async_read_barrier();
#ifdef NEMO_MOE_LOCAL_DELIVERY
        static_assert(burst == 8 && payload_bytes == 8192);
        // Prefetch DRAM up to the CB15 limit, but wait for the
        // publisher's permission before touching any helper slots.
        if (i % 64 < links) {
            cb_wait_front(30, 1);
        }
        auto route = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(30));
        const auto base = route[0];
        for (uint32_t j = 0; j < burst; ++j) {
            const auto row = i + links * j;
            const auto xy = route[1 + row % 16];
            const auto slot = base + (row / 16 % 16) * 4 * payload_bytes;
            noc_async_write_one_packet(
                dst + j * payload_bytes, get_noc_addr(xy >> 16, xy & 65535, slot), payload_bytes);
        }
        // Retain the original notification on the other NoC. The
        // sender cannot consume a row or signal before local write ACK.
        noc_async_write_barrier();
        if (i % 64 + links * burst >= 64) {
            cb_pop_front(30, 1);
        }
#endif
        cb_push_back(15, payload_pages * count);
#ifdef NEMO_GDP_CADENCE
        if (i % 64 < links) {
            stamps.wave(2, i);
        }
        if (i % 64 + links * count >= 64) {
            stamps.wave(3, i);
        }
#endif
    }
#ifdef NEMO_PROFILE
    stamps.mark(1);
    stamps.write(a, 82 + link);
#ifdef NEMO_GDP_CADENCE
    stamps.save_waves(a, 64 + link, 4);
#endif
#endif
}
