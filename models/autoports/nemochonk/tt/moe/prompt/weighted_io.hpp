// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"

namespace weighted {
inline void zero_pad(uint32_t count = 10) {
    // Expert scatter writes the first 768 values in each 1024-value page.
    // Install zero tails once; each row reuses this same ten-page CB.
    for (uint32_t e = 0; e < count; ++e) {
        auto p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(18) + 2048 * e + 1536);
        for (uint32_t j = 0; j < 128; ++j) {
            p[j] = 0;
        }
    }
}

#ifdef NEMO_SUM_READER
// Lane three has no expert list. Once its gate selection has finished,
// NCRISC becomes the sole producer of the two 10-page rows of CB18.
template <typename T>
inline void read_products(uint32_t bank, const T& products) {
    static_assert(NEMO_SUM_READER == 1 || NEMO_SUM_READER == 2);
    // BRISC resets CB24 before acknowledging the planner. Both
    // processors observe the same one-shot release and W2 counters.
    noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 1);
    zero_pad(20);
    for (uint32_t p = 0; p < 32; ++p) {
        const uint32_t shift = 8 * (3 - p % 4);
        auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(24) + 16 * (p / 4));
        noc_semaphore_wait_min(flag, 24 * (0x01010101u & (~0u << shift)));
        for (uint32_t row = 128 * p + bank; row < 128 * (p + 1); row += 8) {
            cb_reserve_back(18, 10);
            const auto dst = get_write_ptr(18);
            for (uint32_t e = 0; e < 10; ++e) {
                noc_async_read_one_packet(products.get_noc_addr(10 * row + e), dst + 2048 * e, 1536);
            }
            noc_async_read_barrier();
            cb_push_back(18, 10);
        }
    }
}
#endif

#ifdef NEMO_HOLD_PRODUCTS
// CB1 has one allocation over all projection workers. Its read
// cursor on this data mover never advances. On sum workers the
// projection tilizes inputs only and the weight RISC exits after
// selection, leaving its entire high-plane storage available.
inline uint32_t product_ptr(uint32_t row, uint32_t route) {
    static_assert(16 * 10 * 1536 <= 5 * 96 * 576);
    return get_read_ptr(1) + (row / 8 * 10 + route) * 1536;
}
#endif

template <typename T>
void fetch(uint32_t row, const T& selected, const T& products, uint32_t scratch) {
    cb_reserve_back(18, 10);
#ifdef NEMO_HOLD_PRODUCTS
    // The first selector already acquired this base. CB22 on the
    // planner retains every selected row unchanged after publication.
    const auto xy = get_arg_val<uint32_t>(1);
    const auto base = *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(route_slice::inbox));
    noc_async_read_one_packet(get_noc_addr(xy >> 16, xy & 65535, base + 128 * row), scratch, 128);
    for (uint32_t e = 0; e < 10; ++e) {
        noc_async_read_one_packet(get_noc_addr(product_ptr(row, e)), get_write_ptr(18) + 2048 * e, 1536);
    }
#else
    noc_async_read(selected.get_noc_addr(row), scratch, 128);
    for (uint32_t e = 0; e < 10; ++e) {
        noc_async_read(products.get_noc_addr(10 * row + e), get_write_ptr(18) + 2048 * e, 1536);
    }
#endif
}
inline void send_weights(uint32_t scratch) {
    invalidate_l1_cache();
    auto weights = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + 64);
    for (uint32_t e = 0; e < 10; ++e) {
        ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, weights[e]);
    }
}

template <typename T>
void publish(uint32_t row, const T& partial) {
    cb_wait_front(19, 1);
    noc_async_write(get_read_ptr(19), partial.get_noc_addr(row) + 6144, 2048);
}
inline void retire() {
    noc_async_write_barrier();
    cb_pop_front(19, 1);
}

#ifdef NEMO_SUM_READER
template <typename T>
inline void finish_row(uint32_t row, const T& partial, uint32_t scratch) {
    send_weights(scratch + 128 * ((row % 128) / 8));
    // In the two-slot case overlap write n with math n+1. Retire
    // the previous slot before publish() inspects the new CB head.
    constexpr bool defer = NEMO_SUM_READER == 2;
    if (defer && row % 64 >= 8) {
        retire();
    }
    publish(row, partial);
    if (!defer || row % 64 >= 56) {
        retire();
    }
}
#endif

template <typename T>
void row(uint32_t row, const T& selected, const T& products, const T& partial, uint32_t scratch) {
    fetch(row, selected, products, scratch);
    noc_async_read_barrier();
    cb_push_back(18, 10);
    send_weights(scratch);
    publish(row, partial);
    retire();
}

#ifdef NEMO_SUM_AHEAD
constexpr bool ahead = NEMO_SUM_AHEAD & 1;
constexpr bool defer = NEMO_SUM_AHEAD & 2;

// Only issue reads inside this panel. The fabric receives its ready
// signal after all contributions, including the final write, retire.
template <typename T>
void panel(uint32_t begin, uint32_t end, const T& selected, const T& products, const T& partial, uint32_t scratch) {
    uint32_t slot = scratch;
    for (uint32_t r = begin; r < end; r += 8) {
        if (!ahead || r == begin) {
            fetch(r, selected, products, slot);
        }
        noc_async_read_barrier();
        cb_push_back(18, 10);
        const auto other = slot == scratch ? scratch + 128 : scratch;
        if (ahead && r + 8 < end) {
            fetch(r + 8, selected, products, other);
        }
        send_weights(slot);
        if (defer && r != begin) {
            retire();
        }
        publish(r, partial);
        if (!defer || r + 8 >= end) {
            retire();
        }
        slot = other;
    }
}
#endif
}  // namespace weighted
