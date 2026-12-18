// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace dsa {
// This mode is limited to B1 and at most 131072 keys. There are
// at most seven digit rounds, including both saturated tails.
static_assert(N == 64 && SIDE == 8 && BINS == 8);
constexpr uint32_t COUNT_MASK = (1u << 18) - 1;
constexpr uint32_t phase_bit(uint32_t round) { return 1u << (18 + round); }

inline void initialize_histograms(uint32_t id, uint32_t buf) {
    // Clear any tags from an earlier launch before receivers are eligible
    // for remote writes. Two dimensions give all 64 workers this guarantee.
    for (uint32_t i = 0; i < 3 * 64; ++i) {
        words(buf + 256)[i] = 0;
    }
    for (uint32_t i = 0; i < 64; ++i) {
        words(buf + 3072)[i] = 0;
    }
    asm volatile("fence" ::: "memory");
    for (uint32_t i = 0; i < SIDE; ++i) {
        signal(peer(id / SIDE * SIDE + i), 8);
    }
    noc_async_atomic_barrier();
    wait_for(8, SIDE);
    for (uint32_t i = 0; i < SIDE; ++i) {
        signal(peer(id % SIDE + i * SIDE), 9);
    }
    noc_async_atomic_barrier();
    wait_for(9, SIDE);
}

// The payload remains in the receiver's inbox until that receiver also
// contributes to the next round. Vertical partials alternate inboxes since
// the final horizontal exchange can finish in one row before another.
template <bool vertical, bool split>
inline void send_phase(uint32_t id, uint32_t src, uint32_t dst) {
    const auto offset = vertical ? id / SIDE : id % SIDE;
    const auto base = vertical ? id % SIDE : (id / SIDE) * SIDE;
    const auto step = vertical ? SIDE : 1;
    for (uint32_t i = 0; i < SIDE; ++i) {
        noc_async_write(src + (split ? i * BYTES : 0), at(peer(base + i * step), dst + offset * BYTES), BYTES);
    }
    // Ensure the source can be reused. Arrival is checked per word below.
    noc_async_writes_flushed();
    invalidate_l1_cache();
}

template <bool sum>
inline void receive_phase(uint32_t src, uint32_t dst, uint32_t tag) {
    for (uint32_t i = 0; i < BINS; ++i) {
        auto data = words(src + 4 * i);
        while (true) {
            uint32_t ready = tag, total = 0;
#pragma GCC unroll 8
            for (uint32_t j = 0; j < SIDE; ++j) {
                const auto v = data[j * BINS];
                ready &= v;
                if constexpr (sum) {
                    total += v;
                }
            }
            if (ready) {
                if constexpr (sum) {
                    words(dst)[i] = total;
                }
                break;
            }
            invalidate_l1_cache();
        }
    }
}

inline void tagged_histogram(uint32_t id, uint32_t buf, Epoch& epoch) {
    const auto round = epoch.total++;
    const auto tag = phase_bit(round);
    const auto inbox = buf + (round % 2 ? 3072 : 512);
    send_phase<false, true>(id, buf, buf + 256);
    receive_phase<true>(buf + 256, buf, tag);
    send_phase<true, false>(id, buf, inbox);
    receive_phase<true>(inbox, buf, tag << 3);
    send_phase<false, false>(id, buf, buf + 768);
    receive_phase<false>(buf + 768, buf, tag << 6);
}
}  // namespace dsa
