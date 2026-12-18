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

// A monotone first digit covering the common exponent range with
// three mantissa bits. The four saturation buckets recurse on all bits.
inline uint32_t coarse(uint32_t key) {
    const uint32_t sign = key >> 31;
    const uint32_t start = sign ? 0xbb8 : 0x3c8;
    const uint32_t group = key >> 20;
    const uint32_t d = group < start ? 0 : (group - start > 127 ? 127 : group - start);
    return (sign << 7) | d;
}

inline void clear(uint32_t hist) {
    for (uint32_t d = 0; d < 256; ++d) {
        words(hist)[d] = 0;
    }
}

inline void add(uint32_t hist, uint32_t key) {
    auto p = words(hist);
    const auto d = coarse(key);
    p[d] = p[d] + 1;
}

// Select from a bounded stripe plus the preceding winners. Entries equal at
// the final cutoff are retained in input order, hence absolute token order.
inline uint32_t select(uint32_t buf, uint32_t scratch, uint32_t n, uint32_t counts) {
    if (n <= TOP) {
        return n;
    }
    auto a = words(buf);
    auto out = words(scratch);
    auto hist = words(counts);
    uint32_t wins = 0;
    int shift = 32;
    while (true) {
        if (shift != 32) {
            clear(counts);
            for (uint32_t j = 0; j < n; ++j) {
                const auto d = (a[2 * j] >> shift) & 255;
                hist[d] = hist[d] + 1;
            }
        }
        uint32_t take = TOP - wins, bin = 255;
        while (bin && hist[bin] < take) {
            take -= hist[bin];
            --bin;
        }
        const bool stop = shift == 0 || hist[bin] == take;
        uint32_t keep = 0;
        for (uint32_t j = 0; j < n; ++j) {
            const auto key = a[2 * j];
            const auto index = a[2 * j + 1];
            const auto d = shift == 32 ? coarse(key) : (key >> shift) & 255;
            if (d > bin || (stop && d == bin && take > 0)) {
                take -= (d == bin);
                out[2 * wins] = key;
                out[2 * wins + 1] = index;
                ++wins;
            } else if (d == bin) {
                a[2 * keep] = key;
                a[2 * keep + 1] = index;
                ++keep;
            }
        }
        if (stop) {
            break;
        }
        if (shift == 32) {
            const auto b = bin & 127;
            shift = (b == 0 || b == 127) ? 24 : 12;
        } else {
            shift = shift < 8 ? 0 : shift - 8;
        }
        n = keep;
    }
    for (uint32_t i = 0; i < TOP * 2; ++i) {
        a[i] = out[i];
    }
    return TOP;
}

inline void index(uint32_t start, uint32_t query, Counters& perf) {
    const auto nr = rows(query);
    const uint32_t end = start + query + nr;
    constexpr uint32_t bytes = (CHUNK + TOP) * 8;
    const auto data = get_write_ptr(SORT);
    const auto scratch = data + 2 * bytes;
    uint32_t sizes[2] = {0, 0};
    for (uint32_t base = 0; base < end; base += CHUNK) {
        const auto begin = stamp();
        const auto hist = scratch + TOP * 8;
        for (uint32_t r = 0; r < nr; ++r) {
            const auto counts = hist + r * 1024;
            clear(counts);
            auto a = words(data + r * bytes);
            for (uint32_t j = 0; j < sizes[r]; ++j) {
                add(counts, a[2 * j]);
            }
        }
        const auto high = base + CHUNK < end ? base + CHUNK : end;
        for (uint32_t k = base; k < high; k += 32) {
            cb_wait_front(LOGITS, 1);
            invalidate_l1_cache();
            const auto scores = words(get_read_ptr(LOGITS));
            for (uint32_t r = 0; r < nr; ++r) {
                const auto limit = start + query + r + 1;
                const auto n = k + 32 <= limit ? 32 : limit - k;
                auto dest = words(data + r * bytes + sizes[r] * 8);
                for (uint32_t j = 0; j < n; ++j) {
                    const auto key = ordered(scores[(j / 16) * 256 + r * 16 + j % 16]);
                    add(hist + 1024 * r, key);
                    dest[2 * j] = key;
                    dest[2 * j + 1] = k + j;
                }
                sizes[r] += n;
            }
            cb_pop_front(LOGITS, 1);
        }
        const auto done = stamp();
        for (uint32_t r = 0; r < nr; ++r) {
            sizes[r] = select(data + r * bytes, scratch, sizes[r], hist + r * 1024);
        }
        perf.gather += done - begin;
        perf.selection += stamp() - done;
    }
    cb_reserve_back(IDS, 8);
    for (uint32_t r = 0; r < nr; ++r) {
        auto p = words(get_write_ptr(IDS) + r * TOP * 4);
        auto a = words(data + r * bytes);
        for (uint32_t j = 0; j < sizes[r]; ++j) {
            p[j] = a[2 * j + 1];
        }
        if (const auto trace = get_arg_val<uint32_t>(7)) {
            if (start + query + r >= TOP) {
                const auto debug = TensorAccessor(pa, trace, TOP * 4);
                noc_async_write(get_write_ptr(IDS) + r * TOP * 4, debug.get_noc_addr(query + r), TOP * 4);
            }
        }
    }
    noc_async_write_barrier();
    cb_push_back(IDS, 8);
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
    cb_reserve_back(SORT, 1);
    cb_reserve_back(FLAT, 1);
    const auto flat = get_write_ptr(FLAT);
    for (uint32_t i = id * 2; i < TOKENS; i += 2 * WORKERS) {
        const auto nr = rows(i);
        Counters perf;
        perf.entry = stamp();
        if (start + i + nr > TOP) {
            index(start, i, perf);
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
