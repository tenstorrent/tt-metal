// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "noc.hpp"

namespace dsa {
// A logical 8 x 8 grid of workers. Bucket i goes to column i / 8,
// contributions at the same column are summed vertically, and the resulting
// eight counters per column are shared across each row. Three separate
// cumulative counters keep a fast neighbor from signaling a preceding phase.
struct Epoch {
    uint32_t row = 0;
    uint32_t column = 0;
    uint32_t total = 0;
    uint32_t next_column = 0;
};

template <bool vertical, bool split>
inline void exchange(uint32_t id, uint32_t sem, uint32_t& epoch, uint32_t src, uint32_t dst) {
    const uint32_t offset = vertical ? id / 8 : id % 8;
    const uint32_t base = vertical ? id % 8 : (id / 8) * 8;
    const uint32_t step = vertical ? 8 : 1;
    for (uint32_t i = 0; i < 8; ++i) {
        noc_async_write(src + (split ? i * 32 : 0), at(peer(base + i * step), dst + offset * 32), 32);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < 8; ++i) {
        signal(peer(base + i * step), sem);
    }
    noc_async_atomic_barrier();
    epoch += 8;
    wait_for(sem, epoch);
    invalidate_l1_cache();
}

inline void sum8(uint32_t src, uint32_t dst) {
    for (uint32_t i = 0; i < 8; ++i) {
        auto data = words(src + 4 * i);
        uint32_t total = 0;
        uint32_t next_column = 0;
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) {
            total += data[j * 8];
        }
        words(dst)[i] = total;
    }
}

inline void histogram(uint32_t id, uint32_t buf, Epoch& epoch) {
    exchange<false, true>(id, 8, epoch.row, buf, buf + 256);
    sum8(buf + 256, buf);
    // Rows can finish the third exchange at different times. A fast row
    // may already be sending its next vertical partial while a slow row
    // has yet to consume this one. Alternate both inbox and notification.
    const bool odd = (epoch.total & 8) != 0;
    const auto inbox = buf + (odd ? 3072 : 512);
    exchange<true, false>(id, odd ? 11 : 9, odd ? epoch.next_column : epoch.column, buf, inbox);
    sum8(inbox, buf);
    exchange<false, false>(id, 10, epoch.total, buf, buf + 768);
}

inline uint32_t ordered(uint32_t bits) {
    // IEEE-754 ascending integer order. Treat both signed zeros identically.
    if ((bits << 1) == 0) {
        bits = 0;
    }
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

inline void clear_histogram(uint32_t buf) {
    for (uint32_t i = 0; i < 64; ++i) {
        words(buf)[i] = 0;
    }
}

// Compact the strictly winning positions and a stable prefix of exact ties
// directly into destination workers' 32-index gather vectors.
inline void distribute(uint32_t id, uint32_t buf, Epoch& epoch, uint32_t wins, uint32_t tied, uint32_t take) {
    words(buf)[0] = wins;
    words(buf)[1] = tied;
    const uint32_t counts = buf + 1024;
    for (uint32_t i = 0; i < N; ++i) {
        noc_async_write(buf, at(peer(i), counts + id * 32), 32);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < N; ++i) {
        signal(peer(i), 8);
    }
    noc_async_atomic_barrier();
    epoch.row += N;
    wait_for(8, epoch.row);
    invalidate_l1_cache();
    uint32_t earlier = 0, prior_ties = 0;
    for (uint32_t i = 0; i < id; ++i) {
        earlier += words(counts)[8 * i];
        prior_ties += words(counts)[8 * i + 1];
    }
    const uint32_t offset = earlier + (prior_ties < take ? prior_ties : take);
    const uint32_t left = prior_ties < take ? take - prior_ties : 0;
    const uint32_t n = wins + (tied < left ? tied : left);
    // Keep source and destination aligned even for a partial first packet.
    const auto src = buf + 12288 + (offset % 16) * 4;
    for (uint32_t i = 0; i < n; ++i) {
        words(src)[i] = i < wins ? words(buf + 4096)[i] : words(buf + 24576)[2 * (i - wins) + 1];
    }
    cb_reserve_back(SELECTED, 1);
    for (uint32_t i = 0; i < n;) {
        const auto j = offset + i;
        const uint32_t chunk = n - i < 32 - j % 32 ? n - i : 32 - j % 32;
        noc_async_write(src + 4 * i, at(peer(j / 32), get_write_ptr(SELECTED) + (j % 32) * 4), chunk * 4);
        i += chunk;
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < N; ++i) {
        signal(peer(i), 9);
    }
    noc_async_atomic_barrier();
    epoch.column += N;
    wait_for(9, epoch.column);
    cb_push_back(SELECTED, 1);
}

inline void topk(uint32_t id, uint32_t count, Epoch& epoch, uint32_t user) {
    const uint32_t start = stripe_start(count, id), tiles = stripe_tiles(count, id);
    const uint32_t buf = get_write_ptr(RADIX);
    auto hist = words(buf);
    auto pairs = words(buf + 24576);
    auto out = words(buf + 4096);
    uint32_t active = 0;
    clear_histogram(buf);
    for (uint32_t i = 0; i < tiles; ++i) {
        cb_wait_front(RANK_SCORE, 1);
        invalidate_l1_cache();
        const auto data = words(get_read_ptr(RANK_SCORE));
        const auto first = start + i * 32;
        constexpr uint32_t pages = get_compile_time_arg_val(2);
        if constexpr (pages > 0) {
            const auto debug = TensorAccessor(TensorAccessorArgs<3>(), get_arg_val<uint32_t>(67), 128);
            const auto dest = debug.get_noc_addr(user * pages + first / 32);
            noc_async_write(get_read_ptr(RANK_SCORE), dest, 64);
            noc_async_write(get_read_ptr(RANK_SCORE) + 1024, dest + 64, 64);
            noc_async_write_barrier();
        }
        const uint32_t n = count - first < 32 ? count - first : 32;
        for (uint32_t c = 0; c < n; ++c) {
            const auto key = ordered(data[(c / 16) * 256 + c % 16]);
            const uint32_t digit = key >> 26;
            hist[digit] = hist[digit] + 1;
            pairs[2 * active] = key;
            pairs[2 * active + 1] = first + c;
            ++active;
        }
        cb_pop_front(RANK_SCORE, 1);
    }

    uint32_t wins = 0;
    uint32_t take = TOPK;
    uint32_t shift = 26;
    while (true) {
        histogram(id, buf, epoch);
        auto totals = words(buf + 768);
        uint32_t bin = 63;
        while (bin > 0 && totals[bin] < take) {
            take -= totals[bin];
            --bin;
        }
        const bool done = shift == 0 || totals[bin] == take;
        const uint32_t next_shift = shift > 6 ? shift - 6 : 0;
        clear_histogram(buf);
        uint32_t keep = 0;
        for (uint32_t i = 0; i < active; ++i) {
            const auto key = pairs[2 * i];
            const auto index = pairs[2 * i + 1];
            const auto digit = (key >> shift) & 63;
            if (digit > bin) {
                out[wins++] = index;
            } else if (digit == bin) {
                pairs[2 * keep] = key;
                pairs[2 * keep + 1] = index;
                ++keep;
                if (!done) {
                    const auto d = (key >> next_shift) & 63;
                    hist[d] = hist[d] + 1;
                }
            }
        }
        if (done) {
            distribute(id, buf, epoch, wins, keep, take);
            break;
        }
        active = keep;
        shift = next_shift;
    }
}
}  // namespace dsa
