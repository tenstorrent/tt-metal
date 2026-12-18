// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace dsa {
// Up to seven digit rounds per selection, including saturated tails.
#ifdef NEMO_BATCH_TAGS
static_assert(N == 16 && SIDE == 4 && BINS == 16 && GROUPS == 4);
static_assert(rounds(16) == 1);
#else
static_assert(N == 64 && SIDE == 8 && BINS == 8);
#endif
#ifdef TP_INDEX
// A rank sees at most 262144 keys, or 262400 with one additional
// padded table row of 32 pages. Two selections use up to 14 tags.
// An older (smaller) tag cannot have every bit of the current tag.
constexpr uint32_t COUNT_MASK = (1u << 19) - 1;
#ifdef TP_BITMAP_PAD
static_assert(boundary(1049600, 1) == 262400 && COUNT_MASK >= 262400);
#endif
constexpr uint32_t phase_bit(uint32_t round) { return (round + 1) << 19; }
#else
constexpr uint32_t COUNT_MASK = (1u << 18) - 1;
constexpr uint32_t phase_bit(uint32_t round) { return 1u << (18 + round); }
#endif
inline void initialize_histograms(uint32_t id, uint32_t buf) {
    // Clear stale tags before any remote phase writes. Two dimensions
    // synchronize every worker within this query group.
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
    for (uint32_t j = 0; j < SIDE; ++j) {
#if HIST_SCHEDULE & 2
        const uint32_t i = (j + offset) & (SIDE - 1);
        noc_async_write_one_packet(
            src + (split ? i * BYTES : 0), at(peer(base + i * step), dst + offset * BYTES), BYTES);
#else
        noc_async_write(src + (split ? j * BYTES : 0), at(peer(base + j * step), dst + offset * BYTES), BYTES);
#endif
    }
    // Ensure the source can be reused. Arrival is checked per word below.
    noc_async_writes_flushed();
    invalidate_l1_cache();
}

template <bool sum>
inline void receive_phase(uint32_t src, uint32_t dst, uint32_t tag) {
#if HIST_SCHEDULE & 1
    // Adjacent counters may become visible in different cycles. Commit both
    // only when every contributor has published both words with this tag.
    for (uint32_t i = 0; i < BINS; i += 2) {
        const auto data = words(src + 4 * i);
        while (true) {
            uint32_t ready = tag, even = 0, odd = 0;
#pragma GCC unroll 8
            for (uint32_t j = 0; j < SIDE; ++j) {
                const uint32_t a = data[j * BINS], b = data[j * BINS + 1];
                ready &= a & b;
                if constexpr (sum) {
                    even += a;
                    odd += b;
                }
            }
            if (ready == tag) {
                if constexpr (sum) {
#ifdef TP_INDEX
                    words(dst)[i] = (even & COUNT_MASK) | tag;
                    words(dst)[i + 1] = (odd & COUNT_MASK) | tag;
#else
                    words(dst)[i] = even;
                    words(dst)[i + 1] = odd;
#endif
                }
                break;
            }
            invalidate_l1_cache();
        }
    }
#else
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
            if (ready == tag) {
                if constexpr (sum) {
#ifdef TP_INDEX
                    words(dst)[i] = (total & COUNT_MASK) | tag;
#else
                    words(dst)[i] = total;
#endif
                }
                break;
            }
            invalidate_l1_cache();
        }
    }
#endif
}

inline void tagged_histogram(uint32_t id, uint32_t buf, Epoch& epoch) {
    const auto round = epoch.total++;
    const auto tag = phase_bit(round);
    const auto inbox = buf + (round % 2 ? 3072 : 512);
    send_phase<false, true>(id, buf, buf + 256);
    receive_phase<true>(buf + 256, buf, tag);
    send_phase<true, false>(id, buf, inbox);
#ifdef TP_INDEX
    constexpr uint32_t shift = 0;
#elif defined(NEMO_BATCH_TAGS)
    // Four identical one-hot tags add into the next even bit.
    // The sum of all counts stays below the first tag.
    constexpr uint32_t shift = 2;
    static_assert((1u << shift) == SIDE && phase_bit(6) <= (0xffffffffu >> (2 * shift)));
#else
    constexpr uint32_t shift = 3;
#endif
    receive_phase<true>(inbox, buf, tag << shift);
    send_phase<false, false>(id, buf, buf + 768);
    receive_phase<false>(buf + 768, buf, tag << (2 * shift));
}
}  // namespace dsa
