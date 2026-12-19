// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "refine.hpp"

namespace pf::terminal_rank {
constexpr uint32_t CAP = 6144, MASK = 65535, GAP = 8192;

// The low half of each count is the merged population, its high
// half the subset from the last shard. No carry can occur.
template <uint32_t Shift = 20>
inline refine::Window rank(uint32_t scores, uint32_t prefix, uint32_t n, uint32_t hist, uint32_t near) {
    static_assert(Shift == 20 || Shift == 21);
    constexpr uint32_t digits = 1u << (32 - Shift), bins = 1u << (Shift - 13);
    constexpr uint32_t offset = 4 * digits, bytes = 4 * (bins + 2);
    static_assert(CAP <= MASK && offset + bytes + 2 * CAP + 4 * (256 + 48) <= 32768);
    auto keys = words(scores);
    auto coarse = words(hist);
#pragma GCC unroll 16
    for (uint32_t j = 0; j < digits; ++j) {
        coarse[j] = 0;
    }
    auto count = [&](uint32_t first, uint32_t last, uint32_t delta) {
        auto i = first;
        auto add = [&](uint32_t slot) { coarse[slot] = coarse[slot] + delta; };
        for (; i + 3 < last; i += 4) {
            const auto a = keys[i], b = keys[i + 1], c = keys[i + 2], d = keys[i + 3];
            add(a >> Shift);
            add(b >> Shift);
            add(c >> Shift);
            add(d >> Shift);
        }
        for (; i < last; ++i) {
            add(keys[i] >> Shift);
        }
    };
    count(0, prefix, 1);
    count(prefix, n, 65537);
    uint32_t above = 0, high = digits - 1;
    for (; high; --high) {
        const auto sum = above + coarse[high];
        if ((sum & MASK) >= TOP) {
            break;
        }
        above = sum;
    }
    const auto start = high << (Shift - 13);
    auto fine = words(hist + offset);
    auto candidates = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(hist + offset + bytes);
    for (uint32_t i = 0; i < bins + 2; ++i) {
        fine[i] = 0;
    }
    uint32_t count_near = 0;
    auto gather = [&](uint32_t i, uint32_t key) {
        const auto d = (key >> 13) + 1 - start;
        if (d < bins + 2) {
            candidates[count_near++] = i;
            fine[d] = fine[d] + 1 + (uint32_t(i >= prefix) << 16);
        }
    };
    uint32_t i = 0;
    for (; i + 3 < n; i += 4) {
        const auto a = keys[i], b = keys[i + 1], c = keys[i + 2], d = keys[i + 3];
        gather(i, a);
        gather(i + 1, b);
        gather(i + 2, c);
        gather(i + 3, d);
    }
    for (; i < n; ++i) {
        gather(i, keys[i]);
    }
    uint32_t bin = bins;
    for (; bin > 1; --bin) {
        const auto sum = above + fine[bin];
        if ((sum & MASK) >= TOP) {
            break;
        }
        above = sum;
    }
    const auto at = fine[bin], below = fine[bin - 1], upper = fine[bin + 1];
    // Every key that could enter the near list is in the complete
    // 8192-wide crossing digit or its two neighbours. Include the
    // entire lower digit when certifying local survival.
    if ((at & MASK) > 48 || ((below + at + upper) & MASK) > 256 || ((above + at + below) >> 16) > TOP) {
        return {};
    }
    const auto middle = start + bin - 1;
    auto close = words(hist + offset + bytes + 2 * CAP);
    auto crossing = close + 256;
    uint32_t possible = 0, length = 0;
    for (uint32_t j = 0; j < count_near; ++j) {
        const auto index = candidates[j];
        const auto key = keys[index];
        const auto digit = key >> 13;
        if (digit + 1 - middle <= 2) {
            close[possible++] = index;
            if (digit == middle) {
                auto k = length++;
                while (k && crossing[k - 1] < key) {
                    crossing[k] = crossing[k - 1];
                    --k;
                }
                crossing[k] = key;
            }
        }
    }
    const auto threshold = crossing[TOP - (above & MASK) - 1];
    if (threshold <= GAP || threshold > 0xffffffffu - GAP) {
        return {};
    }
    const auto low = threshold - GAP;
    // Start above the upper neighbouring digit. The pass over close
    // counts any remaining fixed winners without materializing their
    // 2048 ranks. Only this count is needed for the stable repair.
    uint32_t kept = (above - upper) & MASK;
    auto list = words(near);
    uint32_t size = 0;
    for (uint32_t j = 0; j < possible; ++j) {
        const auto index = close[j];
        const auto key = keys[index];
        if (key - low <= 2 * GAP) {
            if (size == 96) {
                return {};
            }
            list[size++] = index;
        } else {
            kept += key > threshold;
        }
    }
    if (n - prefix > TOP && ((threshold + GAP) >> 21) != (low >> 21)) {
        uint32_t sum = 0;
        for (uint32_t j = (low >> 21) << (21 - Shift); j < digits; ++j) {
            sum += coarse[j];
        }
        // The original selector emits the higher bucket before the
        // lower one only when the latter overflowed the first pass.
        if ((sum >> 16) > TOP) {
            uint32_t head = 0, tail = 0;
            for (uint32_t j = 0; j < size; ++j) {
                const auto index = list[j];
                if (index < prefix || (keys[index] >> 21) > (low >> 21)) {
                    list[head++] = index;
                } else {
                    close[tail++] = index;
                }
            }
            for (uint32_t j = 0; j < tail; ++j) {
                list[head + j] = close[j];
            }
        }
    }
    return {threshold, kept, size};
}

// Stable repair has sorted exactly the near candidates. Once their
// membership is explicit, every other provisional score is immutable.
inline bool emit(
    uint32_t scores,
    uint32_t ids,
    uint32_t prefix,
    uint32_t n,
    uint32_t origin,
    uint32_t near,
    refine::Window window,
    uint32_t result) {
    const auto keys = words(scores);
    const auto tokens = words(ids);
    auto output = words(result);
    const auto take = TOP - window.kept;
    for (uint32_t j = 0; j < window.count; ++j) {
        const auto index = words(near)[j];
        keys[index] = j < take ? 0xffffffffu : 0u;
        if (index >= prefix) {
            tokens[index] = tokens[index] - origin;
        }
    }
    uint32_t previous = 0, inversions = 0, count = 0;
    auto write = [&](uint32_t first, uint32_t last, uint32_t base) {
        for (uint32_t j = first; j < last; ++j) {
            if (keys[j] > window.threshold) {
                const auto token = tokens[j] + base;
                inversions |= token - previous;
                previous = token;
                output[count++] = token;
            }
        }
    };
    write(0, prefix, 0);
    write(prefix, n, origin);
    return !(inversions >> 31);
}

#ifdef SCAN_EVENTS
// Per-mover profile words between the scan counters and BUSY_FLAGS.
// The unused timing row for the second query must have word one zero
// so it is excluded from the existing one-record-per-worker report.
constexpr uint32_t PROFILE = 1152;
static_assert(PROFILE >= 1024 + 32 && PROFILE + 64 <= 1280);
#endif

// A failed certificate starts the old ranker before any refinement.
// A failed repair has already joined the team. Replay only this
// mover's own row from the still-immutable remote source lists.
template <uint32_t Half, typename Peer>
inline bool attempt(Peer peer, uint32_t scores, uint32_t result, uint32_t end, uint32_t row, bool& joined) {
    constexpr uint32_t last = SHARDS - 1, page = TOP * 4;
    static_assert(SHARDS == 6 && QUERIES == 8 && TOP == 2048 && CHUNK == 6144 && LOCAL_ROWS == 2);
    static_assert(CAP % 8 == 0 && CAP <= SHARDS * TOP && 2 * SHARDS * page + 32768 == 131072);
    const auto tail = words(lengths(last))[row];
    uint32_t prefix = 0;
    for (uint32_t j = 0; j < last; ++j) {
        prefix += words(lengths(j))[row];
    }
    const auto n = prefix + tail;
#ifdef SCAN_EVENTS
    const auto begin = stamp();
    auto trace = words(get_read_ptr(INFO) + PROFILE + Half * 32);
    for (uint32_t j = 0; j < 8; ++j) {
        trace[j] = 0;
    }
    trace[0] = n;
    trace[2] = tail;
    trace[3] = 1;
#endif
    if (n <= TOP || n > CAP || end >= 0x80000000u) {
        return false;
    }
    const auto storage = get_read_ptr(SORT);
    const auto ids = scores + SHARDS * page, hist = ids + SHARDS * page;
    if (tail) {
        // The prefix lengths include their alignment pads. Only the DMA
        // from the last shard is rounded, leaving its logical size intact.
        const auto base = row < 4 ? storage : get_read_ptr(CUTOFF) + 131072;
        const auto src = base + row % 4 * 4 * page;
        const auto bytes = ((tail + 7) & ~7u) * 4;
        noc_async_read(peer(last, src), scores + prefix * 4, bytes);
        noc_async_read(peer(last, src + 2 * page), ids + prefix * 4, bytes);
    }
    uint32_t dst = 0;
    for (uint32_t j = 0; j < last; ++j) {
        const auto size = words(lengths(j))[row] * 4;
        if (size) {
            const auto start = storage + row * 2 * page;
            noc_async_read(peer(j, start), scores + dst, size);
            noc_async_read(peer(j, start + page), ids + dst, size);
            dst += size;
        }
    }
    noc_async_read_barrier();
    invalidate_l1_cache();
    const auto near = get_read_ptr(Q_RM) + Half * refine::team::ROW + refine::team::NEAR;
#ifdef SCAN_EVENTS
    trace[4] = stamp() - begin;
#endif
    const auto window = rank(scores, prefix, n, hist, near);
#ifdef SCAN_EVENTS
    trace[5] = stamp() - begin;
    const uint32_t status = ((window.threshold >> 16) << 12) | (window.count << 4);
    trace[3] = window.count ? status | 3 : 2;
#endif
    if (!window.count) {
        return false;
    }
    // Only the near rows need absolute IDs for IK reads. Revert
    // those few additions during emission to keep the tail uniform.
    const auto origin = boundary(end, last);
    const auto tokens = words(ids);
    for (uint32_t j = 0; j < window.count; ++j) {
        const auto index = words(near)[j];
        if (index >= prefix) {
            tokens[index] = tokens[index] + origin;
        }
    }
    joined = true;
#ifdef SCAN_PROFILE
    const auto start = stamp();
#endif
    const auto repaired = refine::cutoff<Half>(row, scores, ids, n, result, true, window);
#ifdef SCAN_PROFILE
    words(get_read_ptr(INFO) + 1024)[6 + Half] = stamp() - start;
#endif
#ifdef SCAN_EVENTS
    trace[6] = stamp() - begin;
#endif
    if (!repaired) {
        return false;
    }
    const bool ordered = emit(scores, ids, prefix, n, origin, near, window, result);
    if (!ordered) {
        sort_row(result, scores, end - QUERIES + row);
    }
#ifdef SCAN_EVENTS
    trace[3] = status | (ordered ? 4 : 5);
    trace[7] = stamp() - begin;
#endif
    return true;
}
}  // namespace pf::terminal_rank
