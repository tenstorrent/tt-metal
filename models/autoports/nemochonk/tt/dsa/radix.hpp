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
inline uint32_t index_clock() {
#ifdef INDEX_TIMING
    return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
#else
    return 0;
#endif
}

struct Epoch {
#ifdef DSA_BIN_RANGES
    uint32_t sizes[4] = {};
#endif
#if (defined(DSA_OWNER_HEADS) || defined(ROW_PREFIX)) && defined(INDEX_TIMING)
    uint32_t score_wait = 0;
    uint32_t hist_time = 0;
    uint32_t refine_time = 0;
    uint32_t distribute_time = 0;
#endif
    uint32_t row = 0;
    uint32_t column = 0;
    uint32_t total = 0;
    uint32_t next_column = 0;
};

#ifdef PHASE_TAGS
}  // namespace dsa
#include "tagged.hpp"
namespace dsa {
#endif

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
#ifdef DIGIT_LOOKUP
// Until the first radix pass finishes, the local winner array
// is unused. The TP merge consumes explicit keys and positions.
inline void prepare_digits(uint32_t buf) {
    auto addresses = words(buf + 4096);
    for (uint32_t sign = 0; sign < 2; ++sign) {
        const auto anchor = sign ? 1537u : 479u;
        const auto offset = buf + 128 * sign;
#pragma GCC unroll 8
        for (uint32_t i = 1024 * sign; i < anchor; ++i) {
            addresses[i] = offset;
        }
        for (uint32_t bin = 0; bin < 32; ++bin) {
            addresses[anchor + bin] = offset + 4 * bin;
        }
#pragma GCC unroll 8
        for (uint32_t i = anchor + 32; i < 1024 * (sign + 1); ++i) {
            addresses[i] = offset + 124;
        }
    }
}

inline uint32_t key_bits(uint32_t bits) {
    const auto sign = 0u - (bits >> 31);
    const auto key = bits ^ (sign | 0x80000000u);
    return key + (key == 0x7fffffffu);
}

inline void ingest_keys(uint32_t buf, uint32_t score, uint32_t output, [[maybe_unused]] uint32_t base) {
    const auto addresses = words(buf + 4096);
    const auto data = words(score);
    auto pairs = words(output);
    // A row-major page arrives as eight banks of four vectors.
    // A tiled page already has chronological columns within each face.
    for (uint32_t offset = 0; offset < 4; ++offset) {
        for (uint32_t face = 0; face < 2; ++face) {
            uint32_t key[4], bin[4];
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
#ifdef TILED_DIGITS
                key[i] = key_bits(data[face * 256 + offset * 4 + i]);
#else
                key[i] = key_bits(data[face * 256 + i * 4 + offset]);
#endif
            }
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                bin[i] = addresses[key[i] >> 21];
#ifdef TILED_DIGITS
                pairs[(face * 16 + offset * 4 + i) * 2] = key[i];
#else
                const auto slot = offset * 8 + face * 4 + i;
                pairs[slot * 2] = key[i];
#if NEMO_BATCH_DIGITS == 1
                pairs[slot * 2 + 1] = base + slot;
#endif
#endif
            }
#pragma GCC unroll 4
            for (uint32_t i = 0; i < 4; ++i) {
                auto counter = words(bin[i]);
                counter[0] = counter[0] + 1;
            }
        }
    }
}
#endif
#ifdef FILTER_INDEX
// Invert first_digit, including the two saturated tails of each sign.
// The interval of a bin begins at its lower edge and includes ties.
inline uint32_t lower_key(uint32_t bin) {
    if (bin == 0 || bin == 32) {
        return bin << 26;
    }
    return ((bin < 32 ? 479u : 1537u) + (bin & 31)) << 21;
}
#endif
inline void clear_histogram(uint32_t buf, uint32_t initial = 0) {
    for (uint32_t i = 0; i < 64; ++i) {
        words(buf)[i] = initial;
    }
}

// Workers own contiguous stripes of token positions, and receive their
// rank's retained stripes in that same order. Sorting only within each
// stripe therefore gives one deterministic global order at both stages.
// The second word in the TP packet is the position, the first its score.
template <uint32_t stride>
inline void chronological(uint32_t addr, uint32_t n) {
    auto data = words(addr);
    auto token = [&](uint32_t j) { return data[stride * j + stride - 1]; };
    auto pass = [&](uint32_t gap) {
        for (uint32_t i = gap; i < n; ++i) {
            const auto pos = token(i);
            if (token(i - gap) < pos) {
                continue;
            }
            const auto score = stride == 2 ? data[2 * i] : 0;
            auto j = i;
            do {
                if constexpr (stride == 2) {
                    data[2 * j] = data[2 * (j - gap)];
                }
                data[stride * j + stride - 1] = token(j - gap);
                j -= gap;
            } while (j >= gap && token(j - gap) > pos);
            if constexpr (stride == 2) {
                data[2 * j] = score;
            }
            data[stride * j + stride - 1] = pos;
        }
    };
    // A balanced query yields about 32 entries. Use extra Shellsort
    // passes if the winners concentrate on a small subset of workers.
    if (n > 48) {
        for (uint32_t gap = 364; gap >= 4; gap /= 3) {
            pass(gap);
        }
    }
    pass(1);
}

// Compact the strictly winning positions and a stable prefix of exact ties
// directly into destination workers' 32-index gather vectors.
inline void distribute(
    uint32_t id,
    uint32_t buf,
    Epoch& epoch,
    uint32_t wins,
    uint32_t tied,
    uint32_t take,
    uint32_t count,
    bool share,
    bool ordered_output,
    [[maybe_unused]] uint32_t origin) {
    words(buf)[0] = wins;
    words(buf)[1] = tied;
    const uint32_t counts = buf + 1024;
#ifdef ROW_PREFIX
    static_assert(N == 64 && SIDE == 8 && ROWS == 32 && GROUPS == 1);
#ifdef TP_INDEX
    // TP owns semaphores 12–14. Tagged histograms use only 8 and 9
    // for their initial handshake. Count both prefixes cumulatively.
    constexpr uint32_t prefix = 10, sent = 8;
    auto& row = epoch.row;
    auto& column = epoch.column;
#ifdef NEMO_TP_PACKETS
    // Only the final pass delivers 32 gather IDs per worker.
    if (!share) {
        epoch.next_column += ROWS;
    }
#else
    epoch.next_column += ROWS;
#endif
    const auto goal = SIDE + epoch.next_column;
#else
    constexpr uint32_t prefix = 12, sent = 14, goal = ROWS;
    uint32_t row = 0, column = 0;
#endif
    exchange<false, false>(id, prefix, row, buf, counts);
    uint32_t earlier = 0, prior_ties = 0, row_wins = 0, row_ties = 0;
    for (uint32_t i = 0; i < SIDE; ++i) {
        if (i == id % SIDE) {
            earlier = row_wins;
            prior_ties = row_ties;
        }
        row_wins += words(counts)[8 * i];
        row_ties += words(counts)[8 * i + 1];
    }
    words(buf)[0] = row_wins;
    words(buf)[1] = row_ties;
    const auto totals = counts + SIDE * BYTES;
    exchange<true, false>(id, prefix + 1, column, buf, totals);
    for (uint32_t i = 0; i < id / SIDE; ++i) {
        earlier += words(totals)[8 * i];
        prior_ties += words(totals)[8 * i + 1];
    }
#else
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
#endif
    const uint32_t offset = earlier + (prior_ties < take ? prior_ties : take);
    const uint32_t left = prior_ties < take ? take - prior_ties : 0;
    const uint32_t n = wins + (tied < left ? tied : left);
    // Keep source and destination aligned even for a partial first packet.
    const auto src = buf + 12288 + (offset % 16) * 4;
#ifdef DSA_BIN_RANGES
    // No worker can produce PV until the global selected-ID barrier.
    // The candidate's leading two bits encode its legacy B1 stripe.
    const auto lists = words(get_read_ptr(PV));
    for (uint32_t i = 0; i < n - wins; ++i) {
        const auto token = words(buf + 24576)[2 * i + 1];
        const auto lane = token >> 30;
        lists[lane * TOPK + epoch.sizes[lane]++] = token & 0x3fffffff;
    }
    auto cursor = words(src);
    for (uint32_t lane = 0; lane < 4; ++lane) {
        const auto size = epoch.sizes[lane];
#pragma GCC unroll 8
        for (uint32_t i = 0; i < size; ++i) {
            cursor[i] = lists[lane * TOPK + i];
        }
        cursor += size;
    }
    {
#else
    auto winner = [&](uint32_t i) { return i < wins ? words(buf + 4096)[i] : words(buf + 24576)[2 * (i - wins) + 1]; };
#ifdef TP_INDEX
    if (share) {
        // Keep the ordered key alongside the absolute position. Each
        // worker receives exactly 32 of its chip's local winners.
        const auto block = get_write_ptr(TP_BUFFER);
        const auto staging = block + 4096 + (offset % 8) * 8;
        auto score = [&](uint32_t i) {
            return i < wins ? words(block + 22528)[i] : words(buf + 24576)[2 * (i - wins)];
        };
#ifdef TP_BITMAP
        if (wins && n > 48) {
            // The extra 1024 padded positions require one more page
            // on the largest TP4 stripe, with no CB size change.
            // Neither the packed nor the BF16 reader can publish KV_RM
            // until the global merge has produced the selected IDs.
#ifdef NEMO_TP_BALANCE
            constexpr uint32_t capacity = history_capacity();
#elif defined(TP_BITMAP_PAD)
            constexpr uint32_t capacity = 4128;
            static_assert(stripe_tiles(262400, N - 1) * 32 == capacity);
#else
            constexpr uint32_t capacity = 4096;
#endif
            static_assert(N == 64 && capacity + capacity / 32 <= 16 * 2048 / 4);
            const auto first = origin + stripe_start(count, id);
            const auto pages = stripe_tiles(count, id);
            auto keys = words(get_read_ptr(KV_RM));
            auto bits = keys + capacity;
            for (uint32_t j = 0; j < pages; ++j) {
                bits[j] = 0;
            }
            for (uint32_t i = 0; i < n; ++i) {
                const auto pos = winner(i) - first;
                keys[pos] = score(i);
                bits[pos / 32] = bits[pos / 32] | (1u << (pos % 32));
            }
            auto out = words(staging);
            for (uint32_t j = 0; j < pages; ++j) {
                for (uint32_t mask = bits[j]; mask; mask &= mask - 1) {
                    const auto pos = j * 32 + __builtin_ctz(mask);
                    out[0] = keys[pos];
                    out[1] = first + pos;
                    out += 2;
                }
            }
        } else
#endif
        {
            for (uint32_t i = 0; i < n; ++i) {
                words(staging)[2 * i] = score(i);
                words(staging)[2 * i + 1] = winner(i);
            }
            // The stable prefix of exact ties is already chronological.
#ifdef TP_BITMAP
            if (wins)
#endif
            {
                chronological<2>(staging, n);
            }
        }
#ifdef NEMO_TP_PACKETS
        // The gather destination is now one contiguous range on the
        // fabric worker. Offsets are in ordered (key, position) pairs.
        // The staging address already matches the low six address bits.
        static_assert(N == 64 && ROWS == 32 && TOPK == 2048);
        static_assert(2048 + 8 * TOPK <= 16 * 2048);
        if (n) {
            const auto sender = get_arg_val<uint32_t>(68);
            noc_async_write(staging, at(sender, block + 2048 + offset * 8), n * 8);
            noc_async_write_barrier();
        }
        // Each writer signals TP_READY after returning. All 64 of
        // those increments precede the first local or remote packet.
        return;
#else
        for (uint32_t i = 0; i < n;) {
            const auto j = offset + i;
            const uint32_t chunk = n - i < 32 - j % 32 ? n - i : 32 - j % 32;
            noc_async_write(staging + 8 * i, at(peer(j / 32), block + (j % 32) * 8), chunk * 8);
            i += chunk;
        }
#endif
    } else
#endif
    {
        if constexpr (GROUPS == 1) {
#ifdef TP_ORDINAL
            // In the final merge the 128 candidates arrived in time order.
            // Mark winning packet offsets, including the kept prefix of ties.
            if (origin == 0xffffffffu) {
                const auto packet = words(get_write_ptr(TP_BUFFER) + 1024);
                uint32_t bits[4] = {};
                for (uint32_t i = 0; i < n; ++i) {
                    const auto pos = winner(i);
                    bits[pos / 32] |= 1u << (pos % 32);
                }
                auto out = words(src);
                for (uint32_t j = 0; j < 4; ++j) {
                    for (uint32_t mask = bits[j]; mask; mask &= mask - 1) {
                        const auto pos = 32 * j + __builtin_ctz(mask);
                        *out++ = packet[2 * pos + 1];
                    }
                }
                ordered_output = false;
            } else
#endif
            {
                for (uint32_t i = 0; i < n; ++i) {
                    words(src)[i] = winner(i);
                }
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
#endif
#ifdef CHRONOLOGICAL
        if (ordered_output) {
            chronological<1>(src, n);
        }
#endif
        cb_reserve_back(SELECTED, 1);
        for (uint32_t i = 0; i < n;) {
            const auto j = offset + i;
            const uint32_t chunk = n - i < ROWS - j % ROWS ? n - i : ROWS - j % ROWS;
            noc_async_write(src + 4 * i, at(peer(j / ROWS), get_write_ptr(SELECTED) + (j % ROWS) * 4), chunk * 4);
            i += chunk;
        }
    }
    noc_async_write_barrier();
#ifdef ROW_PREFIX
    // Every ID belongs to exactly one packet. Only release the local
    // gather once the sum of completed packet lengths reaches 32.
    for (uint32_t i = 0; i < n;) {
        const auto j = offset + i;
        const uint32_t chunk = n - i < ROWS - j % ROWS ? n - i : ROWS - j % ROWS;
        noc_semaphore_inc(at(peer(j / ROWS), get_semaphore(sent)), chunk);
        i += chunk;
    }
    noc_async_atomic_barrier();
    wait_for(sent, goal);
#else
    for (uint32_t i = 0; i < N; ++i) {
        signal(peer(i), 9);
    }
    noc_async_atomic_barrier();
    epoch.column += N;
    wait_for(9, epoch.column);
#endif
    if (!share) {
        cb_push_back(SELECTED, 1);
    }
}

inline void refine(
    uint32_t id,
    uint32_t count,
    Epoch& epoch,
    uint32_t active,
    bool share,
    bool ordered_output,
    [[maybe_unused]] uint32_t origin = 0xffffffffu) {
    const auto buf = get_write_ptr(RADIX);
    auto hist = words(buf);
    auto pairs = words(buf + 24576);
#ifdef DSA_BIN_RANGES
    auto out = words(get_read_ptr(PV));
#if NEMO_BATCH_DIGITS == 2
    const auto tiles = (count + 31) / 32;
    const auto cut = [&](uint32_t lane) { return (tiles * (id * 4 + lane) / 64) * 32; };
    const auto start = stripe_start(count, id), x = cut(1), y = cut(2), z = cut(3);
    const auto packed_position = [&](uint32_t i) {
        const auto first = start + i;
        const auto lane = static_cast<uint32_t>((first >= x) + (first >= y) + (first >= z));
        return (lane << 30) | (origin + first);
    };
#endif
#else
    auto out = words(buf + 4096);
#endif
    uint32_t wins = 0;
    uint32_t take = TOPK;
#ifdef WINDOW_INDEX
    uint32_t shift = 32;
#else
    uint32_t shift = 26;
#endif
    while (true) {
#if (defined(DSA_OWNER_HEADS) || defined(ROW_PREFIX)) && defined(INDEX_TIMING)
        const auto hist_start = index_clock();
#endif
#ifdef PHASE_TAGS
        tagged_histogram(id, buf, epoch);
#else
        histogram(id, buf, epoch);
#endif
#if (defined(DSA_OWNER_HEADS) || defined(ROW_PREFIX)) && defined(INDEX_TIMING)
        const auto refine_start = index_clock();
        epoch.hist_time += refine_start - hist_start;
#endif
        auto totals = words(buf + 768);
#ifdef PHASE_TAGS
        auto bucket_size = [&](uint32_t digit) { return totals[digit] & COUNT_MASK; };
#else
        auto bucket_size = [&](uint32_t digit) { return totals[digit]; };
#endif
        uint32_t bin = 63;
        while (bin > 0 && bucket_size(bin) < take) {
            take -= bucket_size(bin);
            --bin;
        }
        const bool done = shift == 0 || bucket_size(bin) == take;
        const auto bucket = bin & 31;
        const uint32_t next_shift = shift == 32 ? (bucket == 0 || bucket == 31 ? 26 : 15) : (shift > 6 ? shift - 6 : 0);
#ifdef PHASE_TAGS
        clear_histogram(buf, phase_bit(epoch.total));
#else
        clear_histogram(buf);
#endif
        uint32_t keep = 0;
        auto accept = [&](uint32_t i, uint32_t key, uint32_t digit) {
#if NEMO_BATCH_DIGITS == 2
            // Even a short final page occupies consecutive positions. Lane
            // boundaries are multiples of 32 so all scores on a page agree.
            const auto index = shift == 32 ? packed_position(i) : pairs[2 * i + 1];
#elif defined(DIGIT_LOOKUP) && !defined(NEMO_BATCH_DIGITS)
            const auto index =
                shift == 32 && origin != 0xffffffffu ? origin + stripe_start(count, id) + i : pairs[2 * i + 1];
#else
            const auto index = pairs[2 * i + 1];
#endif
            if (digit > bin) {
#ifdef TP_INDEX
                if (share) {
                    words(get_write_ptr(TP_BUFFER) + 22528)[wins] = key;
                }
#endif
#ifdef DSA_BIN_RANGES
                const auto lane = index >> 30;
                out[lane * TOPK + epoch.sizes[lane]++] = index & 0x3fffffff;
                ++wins;
#else
                out[wins++] = index;
#endif
            } else if (digit == bin) {
                pairs[2 * keep] = key;
                pairs[2 * keep + 1] = index;
                ++keep;
                if (!done) {
                    const auto d = (key >> next_shift) & 63;
                    hist[d] = hist[d] + 1;
                }
            }
        };
#ifdef FILTER_INDEX
        if (shift == 32) {
            const auto lower = lower_key(bin);
#if defined(DSA_BIN_RANGES) || defined(LOCAL_RANGES)
            const auto high = bin == 63 ? 0xffffffffu : lower_key(bin + 1) - 1;
            auto filter = [&](uint32_t i, uint32_t key) {
                if (__builtin_expect(key >= lower, 0)) {
                    accept(i, key, bin + (key > high));
                }
            };
            uint32_t i = 0;
            for (; i + 3 < active; i += 4) {
                const auto a = pairs[2 * i], b = pairs[2 * i + 2], c = pairs[2 * i + 4], d = pairs[2 * i + 6];
                filter(i, a);
                filter(i + 1, b);
                filter(i + 2, c);
                filter(i + 3, d);
            }
            for (; i < active; ++i) {
                filter(i, pairs[2 * i]);
            }
#else
            // Most scores miss the lowest eligible bucket. Do not
            // read positions or extract digits for those scores.
#pragma GCC unroll 4
            for (uint32_t i = 0; i < active; ++i) {
                const auto key = pairs[2 * i];
                if (__builtin_expect(key >= lower, 0)) {
                    accept(i, key, first_digit(key));
                }
            }
#endif
        } else
#endif
        {
            for (uint32_t i = 0; i < active; ++i) {
                const auto key = pairs[2 * i];
                accept(i, key, shift == 32 ? first_digit(key) : (key >> shift) & 63);
            }
        }
#if (defined(DSA_OWNER_HEADS) || defined(ROW_PREFIX)) && defined(INDEX_TIMING)
        const auto accepted = index_clock();
        epoch.refine_time += accepted - refine_start;
#endif
        if (done) {
            distribute(id, buf, epoch, wins, keep, take, count, share, ordered_output, origin);
#if (defined(DSA_OWNER_HEADS) || defined(ROW_PREFIX)) && defined(INDEX_TIMING)
            epoch.distribute_time += index_clock() - accepted;
#endif
            break;
        }
        active = keep;
        shift = next_shift;
    }
}

inline uint32_t topk(uint32_t id, uint32_t count, Epoch& epoch, uint32_t user, uint32_t origin, bool share) {
    const uint32_t start = stripe_start(count, id), tiles = stripe_tiles(count, id);
    const uint32_t buf = get_write_ptr(RADIX);
    auto hist = words(buf);
    auto pairs = words(buf + 24576);
    uint32_t active = 0;
#ifdef PHASE_TAGS
    clear_histogram(buf, phase_bit(0));
#else
    clear_histogram(buf);
#endif
#ifdef DSA_BIN_RANGES
    static_assert(GROUPS == 4);
    const auto total = (count + 31) / 32;
    const auto cut = [&](uint32_t lane) { return (total * (id * 4 + lane) / 64) * 32; };
    const auto x = cut(1), y = cut(2), z = cut(3);
#endif
    for (uint32_t i = 0; i < tiles; ++i) {
#if defined(ROW_PREFIX) && defined(INDEX_TIMING)
        const auto before = index_clock();
#endif
        cb_wait_front(RANK_SCORE, 1);
#if defined(ROW_PREFIX) && defined(INDEX_TIMING)
        epoch.score_wait += index_clock() - before;
#endif
        invalidate_l1_cache();
        const auto data = words(get_read_ptr(RANK_SCORE));
        const auto first = start + i * 32;
#ifdef DSA_BIN_RANGES
        const auto tag = static_cast<uint32_t>((first >= x) + (first >= y) + (first >= z)) << 30;
#else
        constexpr uint32_t tag = 0;
#endif
        constexpr uint32_t pages = get_compile_time_arg_val(2);
        const uint32_t n = count - first < 32 ? count - first : 32;
#ifdef DIGIT_LOOKUP
        if constexpr (pages == 0) {
            if (n == 32) {
                ingest_keys(buf, get_read_ptr(RANK_SCORE), buf + 24576 + active * 8, tag | (origin + first));
                active += 32;
                cb_pop_front(RANK_SCORE, 1);
                continue;
            }
        }
#endif
        for (uint32_t c = 0; c < n; ++c) {
#if defined(PACKED_INDEX) && !defined(TILED_INDEX_CACHE)
            const auto j = n == 32 ? (c % 8) * 4 + c / 8 : c;
#else
            const auto j = c;
#endif
            const auto bits = data[(j / 16) * 256 + j % 16];
            const auto key = ordered(bits);
            const auto digit = first_digit(key);
            hist[digit] = hist[digit] + 1;
            pairs[2 * active] = key;
            pairs[2 * active + 1] = tag | (origin + first + c);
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

    const auto ready = index_clock();
    refine(id, count, epoch, active, share, count >= TP_MINIMUM, origin);
    return ready;
}

#ifdef TP_INDEX
inline void merge_ranks(uint32_t id, Epoch& epoch) {
    const auto buf = get_write_ptr(RADIX);
    auto hist = words(buf);
    auto pairs = words(buf + 24576);
    const auto packet = words(get_write_ptr(TP_BUFFER) + 1024);
#ifdef PHASE_TAGS
    clear_histogram(buf, phase_bit(epoch.total));
#else
    clear_histogram(buf);
#endif
    for (uint32_t i = 0; i < 128; ++i) {
        const auto key = packet[2 * i];
        const auto digit = first_digit(key);
        hist[digit] = hist[digit] + 1;
        pairs[2 * i] = key;
#ifdef TP_ORDINAL
        pairs[2 * i + 1] = i;
#else
        pairs[2 * i + 1] = packet[2 * i + 1];
#endif
    }
    refine(id, 4 * TOPK, epoch, 128, false, true);
}
#endif
}  // namespace dsa
