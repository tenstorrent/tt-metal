// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "noc.hpp"

namespace dsa {
// The logical worker grid is square. Bucket i goes to column i / BINS,
// contributions at the same column are summed vertically, and the resulting
// BINS counters per column are shared across each row. Three separate
// cumulative counters keep a fast neighbor from signaling a preceding phase.
constexpr uint32_t SIDE = N == 64 ? 8 : 4;
constexpr uint32_t BINS = 64 / SIDE;
constexpr uint32_t BYTES = BINS * 4;
struct Epoch {
    uint32_t row = 0;
    uint32_t column = 0;
    uint32_t total = 0;
    uint32_t next_column = 0;
};

template <bool vertical, bool split>
inline void exchange(uint32_t id, uint32_t sem, uint32_t& epoch, uint32_t src, uint32_t dst) {
    const uint32_t offset = vertical ? id / SIDE : id % SIDE;
    const uint32_t base = vertical ? id % SIDE : (id / SIDE) * SIDE;
    const uint32_t step = vertical ? SIDE : 1;
    for (uint32_t i = 0; i < SIDE; ++i) {
        noc_async_write(src + (split ? i * BYTES : 0), at(peer(base + i * step), dst + offset * BYTES), BYTES);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < SIDE; ++i) {
        signal(peer(base + i * step), sem);
    }
    noc_async_atomic_barrier();
    epoch += SIDE;
    wait_for(sem, epoch);
    invalidate_l1_cache();
}

inline void sum_bins(uint32_t src, uint32_t dst) {
    for (uint32_t i = 0; i < BINS; ++i) {
        auto data = words(src + 4 * i);
        uint32_t total = 0;
#pragma GCC unroll 8
        for (uint32_t j = 0; j < SIDE; ++j) {
            total += data[j * BINS];
        }
        words(dst)[i] = total;
    }
}

inline void histogram(uint32_t id, uint32_t buf, Epoch& epoch) {
    exchange<false, true>(id, 8, epoch.row, buf, buf + 256);
    sum_bins(buf + 256, buf);
    // Rows can finish the third exchange at different times. A fast row
    // may already be sending its next vertical partial while a slow row
    // has yet to consume this one. Alternate both inbox and notification.
    const bool odd = (epoch.total & SIDE) != 0;
    const auto inbox = buf + (odd ? 3072 : 512);
    exchange<true, false>(id, odd ? 11 : 9, odd ? epoch.next_column : epoch.column, buf, inbox);
    sum_bins(inbox, buf);
    exchange<false, false>(id, 10, epoch.total, buf, buf + 768);
}

inline uint32_t ordered(uint32_t bits) {
    // IEEE-754 ascending integer order. Treat both signed zeros identically.
    if ((bits << 1) == 0) {
        bits = 0;
    }
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

// A monotone window into ordered IEEE keys. Interior bins each identify
// eleven high bits exactly, including the sign. If the cutoff falls in a
// saturated bin, restart refinement on its survivors at the full width.
inline uint32_t first_digit(uint32_t key) {
#ifdef WINDOW_INDEX
    const auto hi = key >> 21;
    const auto anchor = (key >> 31) ? 1537u : 479u;
    const auto low = hi < anchor ? 0 : (hi - anchor > 31 ? 31 : hi - anchor);
    return ((key >> 31) << 5) | low;
#else
    return key >> 26;
#endif
}
inline void clear_histogram(uint32_t buf) {
    for (uint32_t i = 0; i < 64; ++i) {
        words(buf)[i] = 0;
    }
}

// Compact the strictly winning positions and a stable prefix of exact ties
// directly into destination workers' 32-index gather vectors.
inline void distribute(
    uint32_t id, uint32_t buf, Epoch& epoch, uint32_t wins, uint32_t tied, uint32_t take, uint32_t count) {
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
    auto winner = [&](uint32_t i) { return i < wins ? words(buf + 4096)[i] : words(buf + 24576)[2 * (i - wins) + 1]; };
    if constexpr (GROUPS == 1) {
        for (uint32_t i = 0; i < n; ++i) {
            words(src)[i] = winner(i);
        }
    } else {
        // Stable partition by original worker. Within each stripe higher
        // radix digits appear first, followed by the kept ties. Preserving
        // this order also preserves all 64 softmax and PV partials.
        const auto tiles = (count + 31) / 32;
        auto stripe = [&](uint32_t j) { return (tiles * (id * 4 + j) / 64) * 32; };
        const auto b = stripe(1), c = stripe(2), d = stripe(3);
        auto owner = [&](uint32_t token) { return (token >= b) + (token >= c) + (token >= d); };
        uint32_t cursor[4] = {};
        for (uint32_t i = 0; i < n; ++i) {
            const auto x = owner(winner(i));
            if (x < 3) {
                cursor[x + 1]++;
            }
        }
        cursor[2] += cursor[1];
        cursor[3] += cursor[2];
        for (uint32_t i = 0; i < n; ++i) {
            const auto token = winner(i);
            words(src)[cursor[owner(token)]++] = token;
        }
    }
    cb_reserve_back(SELECTED, 1);
    for (uint32_t i = 0; i < n;) {
        const auto j = offset + i;
        const uint32_t chunk = n - i < ROWS - j % ROWS ? n - i : ROWS - j % ROWS;
        noc_async_write(src + 4 * i, at(peer(j / ROWS), get_write_ptr(SELECTED) + (j % ROWS) * 4), chunk * 4);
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
        const uint32_t n = count - first < 32 ? count - first : 32;
        for (uint32_t c = 0; c < n; ++c) {
#ifdef PACKED_INDEX
            const auto j = n == 32 ? (c % 8) * 4 + c / 8 : c;
#else
            const auto j = c;
#endif
            const auto bits = data[(j / 16) * 256 + j % 16];
            const auto key = ordered(bits);
            const auto digit = first_digit(key);
            hist[digit] = hist[digit] + 1;
            pairs[2 * active] = key;
            pairs[2 * active + 1] = first + c;
            ++active;
            if constexpr (pages > 0) {
                words(buf + 3584)[c] = bits;
            }
        }
        if constexpr (pages > 0) {
            const auto debug = TensorAccessor(TensorAccessorArgs<3>(), get_arg_val<uint32_t>(67), 128);
            const auto dest = debug.get_noc_addr(user * pages + first / 32);
            noc_async_write(buf + 3584, dest, 128);
            noc_async_write_barrier();
        }
        cb_pop_front(RANK_SCORE, 1);
    }

    uint32_t wins = 0;
    uint32_t take = TOPK;
#ifdef WINDOW_INDEX
    uint32_t shift = 32;
#else
    uint32_t shift = 26;
#endif
    while (true) {
        histogram(id, buf, epoch);
        auto totals = words(buf + 768);
        uint32_t bin = 63;
        while (bin > 0 && totals[bin] < take) {
            take -= totals[bin];
            --bin;
        }
        const bool done = shift == 0 || totals[bin] == take;
        const auto bucket = bin & 31;
        const uint32_t next_shift = shift == 32 ? (bucket == 0 || bucket == 31 ? 26 : 15) : (shift > 6 ? shift - 6 : 0);
        clear_histogram(buf);
        uint32_t keep = 0;
        for (uint32_t i = 0; i < active; ++i) {
            const auto key = pairs[2 * i];
            const auto index = pairs[2 * i + 1];
            const auto digit = shift == 32 ? first_digit(key) : (key >> shift) & 63;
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
            distribute(id, buf, epoch, wins, keep, take, count);
            break;
        }
        active = keep;
        shift = next_shift;
    }
}
}  // namespace dsa
