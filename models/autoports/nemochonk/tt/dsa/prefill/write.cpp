// SPDX-License-Identifier: Apache-2.0
#include "io.hpp"
#include "ckernel.h"
#include "ckernel_defs.h"

namespace pf {
constexpr bool profile = get_compile_time_arg_val(6) != 0;
inline uint32_t stamp() {
    if constexpr (profile) {
        return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
    return 0;
}
struct Counters {
    uint32_t entry = 0;
    uint32_t index = 0;
    uint32_t gather = 0;
    uint32_t selection = 0;
    uint32_t attention = 0;
};
inline uint32_t ordered(uint32_t bits) {
    if ((bits << 1) == 0) {
        bits = 0;
    }
    return bits ^ ((bits >> 31) ? 0xffffffffu : 0x80000000u);
}

// Rank by the top eleven bits of the monotonic IEEE key, then refine
// only the cutoff bin in eight-bit passes. No approximation of scores.
inline uint32_t coarse(uint32_t key) { return key >> 21; }

inline void clear(uint32_t hist, uint32_t n = 2048) {
    for (uint32_t d = 0; d < n; ++d) {
        words(hist)[d] = 0;
    }
}

inline void add(uint32_t hist, uint32_t key) {
    auto p = words(hist);
    const auto d = coarse(key);
    p[d] = p[d] + 1;
}

// Only previous winners have an explicit position. New keys are contiguous in
// absolute token order. Cutoff candidates stay in input order throughout every
// pass so ties at the final bit resolve by earliest position across stripes.
inline void select(
    uint32_t buf, uint32_t ids, uint32_t scratch, uint32_t n, uint32_t base, uint32_t counts, bool last) {
    const auto scores = words(buf);
    auto out = words(ids);
    if (n <= TOP) {
        // An earlier row can end in the previous stripe while a later row
        // crosses the boundary. Preserve its already selected positions.
        if (base) {
            return;
        }
        for (uint32_t j = 0; j < n; ++j) {
            out[j] = j;
        }
        return;
    }
    auto hist = words(counts);
    auto selected = words(scratch);
    auto other = words(scratch + TOP * 4);
    auto candidates = words(scratch + TOP * 8);
    uint32_t wins = 0;
    int shift = 32;
    while (true) {
        if (shift != 32) {
            clear(counts, 256);
            for (uint32_t j = 0; j < n; ++j) {
                const auto d = (scores[candidates[j]] >> shift) & 255;
                hist[d] = hist[d] + 1;
            }
        }
        uint32_t take = TOP - wins, bin = shift == 32 ? 2047 : 255;
        while (bin && hist[bin] < take) {
            take -= hist[bin];
            --bin;
        }
        const bool stop = shift == 0 || hist[bin] == take;
        uint32_t keep = 0;
        const auto lo = bin << 21;
        if (shift == 32 && !stop) {
            // The first pass is over the entire stripe.
            for (uint32_t j = 0; j < n; ++j) {
                const auto key = scores[j];
                if (key >= lo) {
                    if (coarse(key) == bin) {
                        candidates[keep++] = j;
                    } else {
                        selected[wins++] = j;
                    }
                }
            }
        } else {
            for (uint32_t j = 0; j < n; ++j) {
                const auto ix = shift == 32 ? j : candidates[j];
                const auto key = scores[ix];
                const auto d = shift == 32 ? coarse(key) : (key >> shift) & 255;
                if (d > bin || (stop && d == bin && take > 0)) {
                    take -= (d == bin);
                    selected[wins++] = ix;
                } else if (d == bin) {
                    candidates[keep++] = ix;
                }
            }
        }
        if (stop) {
            break;
        }
        shift = shift == 32 ? 13 : (shift < 8 ? 0 : shift - 8);
        n = keep;
    }
    if (base > 0) {
        for (uint32_t i = 0; i < TOP; ++i) {
            const auto ix = selected[i];
            other[i] = ix < TOP ? out[ix] : base + ix - TOP;
        }
    }
    if (!last) {
        auto keys = words(scratch + TOP * 8);
        for (uint32_t i = 0; i < TOP; ++i) {
            keys[i] = scores[selected[i]];
        }
        for (uint32_t i = 0; i < TOP; ++i) {
            scores[i] = keys[i];
        }
    }
    auto source = base > 0 ? other : selected;
    for (uint32_t i = 0; i < TOP; ++i) {
        out[i] = source[i];
    }
}

inline void index(uint32_t start, uint32_t query, uint32_t nr, uint32_t positions, Counters& perf) {
    const uint32_t end = start + query + nr;
    constexpr uint32_t bytes = (CHUNK + TOP) * 4;
    // Place the first half of the score rows in SORT (128 KiB), the
    // second half at the high end of CUTOFF (256 KiB). Histograms, the
    // two sets of winners and one full row of candidates grow from below.
    constexpr uint32_t first = (QUERIES + 1) / 2;
    static_assert(first * bytes <= 64 * 2048);
    static_assert(QUERIES * 8192 + TOP * 8 + bytes * (1 + QUERIES - first) <= 64 * 4096);
    const auto hist = get_write_ptr(CUTOFF);
    const auto data = get_write_ptr(SORT);
    auto row_addr = [&](uint32_t r) { return r < first ? data + bytes * r : hist + 64 * 4096 - (QUERIES - r) * bytes; };
    const auto scratch = hist + QUERIES * 8192;
    uint32_t sizes[QUERIES] = {};
    for (uint32_t base = 0; base < end; base += CHUNK) {
        const auto begin = stamp();
        for (uint32_t r = 0; r < nr; ++r) {
            const auto counts = hist + r * 8192;
            clear(counts);
            auto a = words(row_addr(r));
            for (uint32_t j = 0; j < sizes[r]; ++j) {
                add(counts, a[j]);
            }
        }
        const auto high = base + CHUNK < end ? base + CHUNK : end;
        for (uint32_t k = base; k < high; k += 32) {
            cb_wait_front(LOGITS, 1);
            invalidate_l1_cache();
            const auto scores = words(get_read_ptr(LOGITS));
            for (uint32_t r = 0; r < nr; ++r) {
                const auto limit = start + query + r + 1;
                const auto n = k >= limit ? 0 : (k + 32 <= limit ? 32 : limit - k);
                auto dest = words(row_addr(r) + sizes[r] * 4);
                const auto counts = hist + 8192 * r;
                if (PACKED_KEYS && n == 32) {
                    for (uint32_t row = 0; row < 4; ++row) {
                        // Read the four chronological groups of eight banks.
#pragma GCC unroll 8
                        for (uint32_t bank = 0; bank < 8; ++bank) {
                            const auto x = (bank / 4) * 256 + r * 16 + (bank % 4) * 4 + row;
                            const auto key = ordered(scores[x]);
                            add(counts, key);
                            dest[row * 8 + bank] = key;
                        }
                    }
                } else {
                    for (uint32_t j = 0; j < n; ++j) {
                        const auto c = PACKED_KEYS && k + 32 <= end ? (j % 8) * 4 + j / 8 : j;
                        const auto key = ordered(scores[(c / 16) * 256 + r * 16 + c % 16]);
                        add(counts, key);
                        dest[j] = key;
                    }
                }
                sizes[r] += n;
            }
            cb_pop_front(LOGITS, 1);
        }
        const auto done = stamp();
        for (uint32_t r = 0; r < nr; ++r) {
            select(row_addr(r), positions + r * TOP * 4, scratch, sizes[r], base, hist + r * 8192, high == end);
            sizes[r] = TOP;
        }
        perf.gather += done - begin;
        perf.selection += stamp() - done;
    }
}

inline void share() {
    const uint32_t xy = get_arg_val<uint32_t>(SENDER_ARG);
    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(READY)), 1);
    noc_async_atomic_barrier();
    auto done = words(get_semaphore(DELIVERED));
    // Three incoming blocks and one local read-complete notification.
    noc_semaphore_wait(done, 4);
    noc_semaphore_set(done, 0);
}

}  // namespace pf

void kernel_main() {
    using namespace pf;
    const auto id = get_arg_val<uint32_t>(0);
    const auto dst = TensorAccessor(ya, get_arg_val<uint32_t>(6), 2048);
    cb_wait_front(INFO, 1);
    invalidate_l1_cache();
    const auto start = words(get_read_ptr(INFO))[0];
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, start);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, start);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, start);
    const auto live = valid_rows(get_read_ptr(INFO));
#ifdef DYNAMIC_ROWS
    ckernel::mailbox_write(ckernel::ThreadId::UnpackThreadId, live);
    ckernel::mailbox_write(ckernel::ThreadId::MathThreadId, live);
    ckernel::mailbox_write(ckernel::ThreadId::PackThreadId, live);
#endif
    cb_reserve_back(SORT, 1);
    cb_reserve_back(CUTOFF, 1);
    cb_reserve_back(FLAT, 1);
    const auto flat = get_write_ptr(FLAT);
    if (live < TOKENS) {
        zero(flat, 2048);
        noc_async_read_barrier();
        for (uint32_t row = live + id; row < TOKENS; row += WORKERS) {
            noc_async_write(flat, dst.get_noc_addr(row), 2048);
        }
        noc_async_write_barrier();
    }
    const auto rank = get_arg_val<uint32_t>(RANK_ARG);
    for (uint32_t epoch = 0; epoch < TOKENS; epoch += EPOCH) {
        const auto i = epoch + id * GROUP;
        const auto nr = rows(i, GROUP, live);
        const auto mine = i + rank * QUERIES;
        const auto owned = rows(mine, QUERIES, live);
        const bool sparse = owned && start + mine + owned > TOP;
        Counters perf;
        perf.entry = stamp();
        if (RANKS > 1 || sparse) {
            cb_reserve_back(IDS, 4 * GROUP);
            const auto dst_id = get_write_ptr(IDS);
            if (sparse) {
                index(start, mine, owned, dst_id + rank * QUERIES * TOP * 4, perf);
            }
            if constexpr (RANKS > 1) {
                share();
            }
            if (const auto trace = get_arg_val<uint32_t>(7)) {
                const auto debug = TensorAccessor(pa, trace, TOP * 4);
                for (uint32_t r = 0; r < nr; ++r) {
                    if (start + i + r >= TOP) {
                        noc_async_write(dst_id + r * TOP * 4, debug.get_noc_addr(i + r), TOP * 4);
                    }
                }
                noc_async_write_barrier();
            }
            cb_push_back(IDS, 4 * GROUP);
        }
        perf.index = stamp();
        for (uint32_t r = 0; r < nr; ++r) {
            cb_wait_front(OUT, 8);
            for (uint32_t d = 0; d < 8; ++d) {
                for (uint32_t h = 0; h < 4; ++h) {
                    const auto src = get_read_ptr(OUT) + d * 2048 + h * 32;
                    const auto offset = flat + h * 512 + d * 64;
                    noc_async_read(get_noc_addr(src), offset, 32);
                    noc_async_read(get_noc_addr(src + 512), offset + 32, 32);
                }
            }
            noc_async_read_barrier();
            cb_pop_front(OUT, 8);
            noc_async_write(flat, dst.get_noc_addr(i + r), 2048);
            noc_async_write_barrier();
        }
        if constexpr (profile) {
            if (!nr) {
                continue;
            }
            perf.attention = stamp();
            const auto debug = TensorAccessor(pa, get_arg_val<uint32_t>(8), 64);
            auto timing = words(flat);
            timing[0] = id;
            timing[1] = nr;
            timing[2] = perf.gather;
            timing[3] = perf.selection;
            timing[4] = perf.index - perf.entry - perf.gather - perf.selection;
            timing[5] = perf.attention - perf.index;
            timing[6] = perf.attention - perf.entry;
            noc_async_write(flat, debug.get_noc_addr(i), 64);
            noc_async_write_barrier();
        }
    }
}
