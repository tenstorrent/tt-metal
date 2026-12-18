// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "fourth.hpp"

namespace fourth {
inline void exchange(uint32_t slot) {
    static_assert(rows == batch && shared_workers == 16);
    const uint32_t bank = slot % 8;
    const bool down = slot >= 8;
    constexpr uint32_t tilers = shared + shared_workers, helpers_base = tilers + 16;
    const uint32_t other = helpers_base + (down ? 0 : 8);
    events::stamp(2);
    wait(2, 1);
    events::stamp(3);
    invalidate_l1_cache();
    auto records = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(20));
    const uint32_t groups = size(3, records[0]);
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, groups);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, groups);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, groups);
    const uint32_t ring = get_write_ptr(16), counters = get_write_ptr(24);
    const auto out = TensorAccessor(a, get_arg_val<uint32_t>(10), 2048);
    auto entry = [&](uint32_t g) { return records + stride * (1 + index(3, g)); };
    auto publish = [&]() {
        for (uint32_t c = 0; c < 8; ++c) {
            noc_semaphore_inc(peer(other + c, counters + 16 * bank), 1);
        }
        noc_async_atomic_barrier();
    };

    uint32_t panel = 0;
    auto ready = [&](uint32_t next) {
        while (panel < panels && records[1 + panel] <= next) {
            for (uint32_t j = 0; j < 8; ++j) {
                noc_semaphore_inc(peer(tilers + 2 * j + 1, counters + 16 * (panel / 4)), 1u << (8 * (3 - panel % 4)));
            }
            noc_async_atomic_barrier();
            events::stamp(8 + panel / 2);
            ++panel;
        }
    };
    uint32_t lo = 0, hi = 0;
    auto reorder = [&](uint32_t g) {
        auto e = entry(g);
        const uint32_t n = e[1];
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t row = e[2 + i] / 10;
            const uint32_t addr = (row < 2048 ? lo : hi) + (row % 2048) * 64;
            const uint32_t dst = ring + (g % slots) * 6144 + i / 16 * 1024 + i % 16 * 32;
            for (uint32_t j = 0; j < 3; ++j) {
                const auto src = peer(gated + 16 + 3 * bank + j, addr);
                noc_async_read_one_packet(src, dst + j * 2048, 32);
                noc_async_read_one_packet(src + 32, dst + j * 2048 + 512, 32);
            }
        }
        noc_async_read_barrier();
        publish();
    };
    if (down) {
        // No groups from this lane precede the cut. Release those
        // reductions even before fetching the first latent stripe.
        ready(index(3, 0));
        wait(6, 1);
        invalidate_l1_cache();
        lo = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4));
        hi = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(5));
        for (uint32_t g = 0; g < lead && g < groups; ++g) {
            reorder(g);
        }
    }
    events::stamp(4);
    const uint32_t bytes = down ? 8192 : 6144, tiles = down ? 32 : 24;
    for (uint32_t g = 0; g < groups; ++g) {
        if (g == groups / 2) {
            events::stamp(5);
        }
        cb_reserve_back(0, tiles);
        const auto dst = get_write_ptr(0);
        for (uint32_t j = 0; j < 8; ++j) {
            const auto c = (j + bank) % 8;
            noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counters + 16 * c), g + 1);
            noc_async_read(peer(other + c, ring + (g % slots) * bytes), dst + c * bytes, bytes);
        }
        noc_async_read_barrier();
        cb_push_back(0, tiles);
        if (down) {
            // Every W1 has consumed g. Only a completed W2 gather
            // releases g+lead, keeping both rings within their capacity.
            if (g + lead < groups) {
                reorder(g + lead);
            }
            cb_wait_front(17, 3);
            const auto e = entry(g);
            const uint32_t n = e[1];
            for (uint32_t i = 0; i < n; ++i) {
                noc_async_write_one_packet(get_read_ptr(17) + 192 * i, out.get_noc_addr(e[2 + i]) + 192 * bank, 192);
            }
            noc_async_write_barrier();
            cb_pop_front(17, 3);
            ready(index(3, g + 1));
        } else {
            cb_wait_front(16, 4);
            publish();
            cb_pop_front(16, 4);
        }
    }
#ifdef NEMO_PROMPT_EVENTS
    events::stamp(6);
    auto meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29));
    meta[24] = get_write_ptr(20);
    meta[25] = counters;
    meta[26] = ring;
    meta[27] = lo;
    meta[28] = hi;
    meta[29] = groups;
    events::flush(32 + slot);
#endif
}
}  // namespace fourth
