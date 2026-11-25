// SPDX-License-Identifier: Apache-2.0
// tp32pf device plan builder, MULTI-CORE, no inter-core communication (hy4opt2, TP32PF_PLAN_IMPL=3, default off).
// Output identical to hy4_tp32pf_plan.build_plan / plan_build2.cpp (pairs grouped by expert, stable (token, slot)
// order, every expert padded to an even number of M-tiles, LPT assignment of the units to NC compute cores). Every core
// reads the whole route tensor (all tokens, in L1) and computes the full expert histogram (pass 1) and the expert
// starts redundantly (a few us). Then:
//   ROLE 0 (NB workers): worker w owns the padded rows [w * MTW * 32, (w + 1) * MTW * 32) (a contiguous slice of the
//     row space, balanced whatever the routing skew): pass 2 scans all pairs in order keeping the row cursor of every
//     expert and stages the pairs whose row lies in the slice (gidx, dest, scr) + the pad rows of the slice, then
//     writes the slice to DRAM.
//   ROLE 1 (one core): LPT over the experts (counting-sorted by tile count) and the plan pages.
// The 8 experts of a token are distinct (top-8), so the 8 counter updates of a token are batched (independent loads).
// Every core runs two RISCs (HALF 0 = NCRISC / reader config, HALF 1 = BRISC / writer config) that split the tokens in
// two halves (pass 1 and pass 2 of each half; the second half's cursors start after the first half's counts, so the
// order is the stable (token, slot) order); hand-shake through L1 flags (cleared by HALF 0 at the end: L1 survives to
// the next launch). CT: 0 cb, 1 TT, 2 NC, 3 CAP, 4 NB, 5 ROLE, 6 STAGE (rows of the worker staging), 7 HALF,
// TensorAccessorArgs (route), (plan), (gidx), (dest), (scr). Common: 0 route, 1 plan, 2 gidx, 3 dest, 4 scr. RT worker:
// w.
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#define PZ(n)                 \
    {                         \
        DeviceZoneScopedN(n); \
    }

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t TT = get_compile_time_arg_val(1);
    constexpr uint32_t NC = get_compile_time_arg_val(2);
    constexpr uint32_t CAP = get_compile_time_arg_val(3);
    constexpr uint32_t NB = get_compile_time_arg_val(4);
    constexpr uint32_t ROLE = get_compile_time_arg_val(5);
    constexpr uint32_t STAGE = get_compile_time_arg_val(6);
    constexpr uint32_t HALF = get_compile_time_arg_val(7);
    constexpr auto r_args = TensorAccessorArgs<8>();
    constexpr auto p_args = TensorAccessorArgs<r_args.next_compile_time_args_offset()>();
    constexpr auto g_args = TensorAccessorArgs<p_args.next_compile_time_args_offset()>();
    constexpr auto d_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();
    constexpr auto s_args = TensorAccessorArgs<d_args.next_compile_time_args_offset()>();
    constexpr uint32_t NE = 256, TH = TT / 2, MAGIC = 0x5A5A5A5Au;
    const uint32_t base = get_write_ptr(cb);
    const auto ra = TensorAccessor(r_args, get_common_arg_val<uint32_t>(0), 2048);

    uint32_t* route = reinterpret_cast<uint32_t*>(base);  // [TT * 16]: this RISC fills and uses only its half
    uint32_t* cnt0 = route + TT * 16;                     // counts of half 0 / half 1
    uint32_t* cnt1 = cnt0 + NE;
    uint32_t* cur = cnt1 + NE;  // pass 2: absolute row cursor of every expert (this half) [per half]
    uint32_t* cur1 = cur + NE;
    uint32_t* start = cur1 + NE;  // HALF 0: first padded M-tile of every expert
    uint32_t* mts = start + NE;
    uint32_t* real = mts + NE;
    volatile uint32_t* flags = real + NE;  // [0] start, [1,2] hist done, [3,4] scatter done, [5,6] end
    uint32_t* extra = reinterpret_cast<uint32_t*>(const_cast<uint32_t*>(flags)) + 16;
    uint32_t* cnt = HALF ? cnt1 : cnt0;
    uint32_t* mycur = HALF ? cur1 : cur;

    if (HALF == 0) {
        for (uint32_t i = 0; i < 7; ++i) {
            flags[i] = 0;
        }
        flags[0] = MAGIC;
    } else {
        while (flags[0] != MAGIC) {
        }
    }
    for (uint32_t e = 0; e < NE; ++e) {
        cnt[e] = 0;
    }
    for (uint32_t pg = HALF * (TH / 32); pg < (HALF + 1) * (TH / 32); ++pg) {
        noc_async_read(ra.get_noc_addr(pg), base + pg * 2048, 2048);
    }
    noc_async_read_barrier();
    PZ("read")
    // ---- pass 1: histogram of the pairs of my half
    for (uint32_t t = HALF * TH; t < (HALF + 1) * TH; ++t) {
        const uint32_t* r = route + t * 16;
        const uint32_t e0 = r[0], e1 = r[1], e2 = r[2], e3 = r[3], e4 = r[4], e5 = r[5], e6 = r[6], e7 = r[7];
        const uint32_t c0 = cnt[e0], c1 = cnt[e1], c2 = cnt[e2], c3 = cnt[e3], c4 = cnt[e4], c5 = cnt[e5], c6 = cnt[e6],
                       c7 = cnt[e7];
        cnt[e0] = c0 + 1;
        cnt[e1] = c1 + 1;
        cnt[e2] = c2 + 1;
        cnt[e3] = c3 + 1;
        cnt[e4] = c4 + 1;
        cnt[e5] = c5 + 1;
        cnt[e6] = c6 + 1;
        cnt[e7] = c7 + 1;
    }
    PZ("pass1")
    flags[1 + HALF] = MAGIC;
    while (flags[2 - HALF] != MAGIC) {
    }
    // ---- expert starts (both halves compute the same prefix; HALF 0 keeps the arrays for the LPT), pad rows (experts
    // of my parity)
    const uint32_t w = (ROLE == 0) ? get_arg_val<uint32_t>(0) : 0;
    const uint32_t mtw_unset = 0;
    (void)mtw_unset;
    uint32_t s = 0, maxm = 0;
    for (uint32_t e = 0; e < NE; ++e) {
        const uint32_t ca = cnt0[e], c = ca + cnt1[e];
        const uint32_t m = (c + 31) >> 5;
        const uint32_t mp = (m + 1) & ~1u;
        if (HALF == 0) {
            start[e] = s;
            mts[e] = mp;
            real[e] = m;
        }
        if (HALF == 0) {
            cur[e] = s * 32;
        } else {
            cur1[e] = s * 32 + ca;
        }
        s += mp;
        if (mp > maxm) {
            maxm = mp;
        }
    }
    const uint32_t total_mt = s;
    PZ("prefix")

    if constexpr (ROLE == 1) {
        if (HALF == 0) {
            const auto pa = TensorAccessor(p_args, get_common_arg_val<uint32_t>(1), 2048);
            uint32_t* load = extra;
            uint32_t* nu = load + NC;
            uint32_t* plan = nu + NC;
            uint32_t* order = plan + NC * 512;  // experts sorted by (mts desc, e asc)
            uint32_t* bucket = order + NE;      // counting sort by mts / 2
            for (uint32_t c = 0; c < NC; ++c) {
                nu[c] = 0;
            }
            for (uint32_t b = 0; b <= (maxm >> 1) + 1; ++b) {
                bucket[b] = 0;
            }
            for (uint32_t e = 0; e < NE; ++e) {
                bucket[mts[e] >> 1] += 1;
            }
            uint32_t acc = 0;
            for (uint32_t b = (maxm >> 1) + 1; b-- > 0;) {
                const uint32_t n = bucket[b];
                bucket[b] = acc;
                acc += n;
            }
            for (uint32_t e = 0; e < NE; ++e) {
                order[bucket[mts[e] >> 1]++] = e;
            }
            // LPT (identical to plan_build2.cpp: heap over (load, core), largest unit first, ties by expert id)
            uint32_t* heap = load;
            for (uint32_t c = 0; c < NC; ++c) {
                heap[c] = c;
            }
            for (uint32_t i_ = 0; i_ < NE; ++i_) {
                const uint32_t e = order[i_];
                const uint32_t m = mts[e];
                if (m < 2) {
                    break;
                }
                #ifdef SPLITMT
            constexpr uint32_t SPLITMT_ = SPLITMT;
#else
            constexpr uint32_t SPLITMT_ = 0;
#endif
            // hy4opt: SPLITMT (define, default off): experts with more than SPLITMT M-tiles become several units of <= SPLITMT M-tiles (hot experts no longer set the makespan of K1c / K2f)
            const uint32_t CH_ = (SPLITMT_ && m > SPLITMT_) ? SPLITMT_ : m;
            for (uint32_t off = 0; off < m; off += CH_) {
                const uint32_t cm = (m - off < CH_) ? (m - off) : CH_;
                const uint32_t key = heap[0];
                const uint32_t bc = key & 127, bl = key >> 7;
                const uint32_t k = nu[bc];
                uint32_t* pc = plan + bc * 512;
                pc[1 + 3 * k] = e;
                pc[2 + 3 * k] = start[e] + off;
                pc[3 + 3 * k] = cm;
                pc[304 + k] = (real[e] > off) ? ((real[e] - off < cm) ? (real[e] - off) : cm) : 0;
                nu[bc] = k + 1;
                const uint32_t nk = ((bl + cm * 10 + 8) << 7) | bc;
                uint32_t i = 0;
                while (true) {
                    uint32_t l = 2 * i + 1;
                    if (l >= NC) {
                        break;
                    }
                    uint32_t r = l + 1;
                    uint32_t sm = (r < NC && heap[r] < heap[l]) ? r : l;
                    if (heap[sm] < nk) {
                        heap[i] = heap[sm];
                        i = sm;
                    } else {
                        break;
                    }
                }
                heap[i] = nk;
            }
            }
            for (uint32_t c = 0; c < NC; ++c) {
                plan[c * 512] = nu[c];
            }
            PZ("lpt")
            for (uint32_t c = 0; c < NC; ++c) {
                noc_async_write(reinterpret_cast<uint32_t>(plan) + c * 2048, pa.get_noc_addr(c), 2048);
            }
            noc_async_write_barrier();
            flags[0] = 0;  // clear the hand-shake (the other RISC passed its last wait before the hist sync)
            for (uint32_t i = 1; i < 7; ++i) {
                flags[i] = 0;
            }
            PZ("out")
        }
    } else {
        const auto ga = TensorAccessor(g_args, get_common_arg_val<uint32_t>(2), 2048);
        const auto da = TensorAccessor(d_args, get_common_arg_val<uint32_t>(3), 2048);
        const auto sa = TensorAccessor(s_args, get_common_arg_val<uint32_t>(4), 2048);
        uint32_t* gidx = extra;
        uint32_t* dest = gidx + STAGE;
        uint16_t* scr = reinterpret_cast<uint16_t*>(dest + STAGE);
        const uint32_t mtw = (((total_mt + NB - 1) / NB) + 1) & ~1u;  // M-tiles per worker (even)
        const uint32_t lo = w * mtw * 32;
        const uint32_t rtot = total_mt * 32;
        const uint32_t hi = (lo + mtw * 32 < rtot) ? (lo + mtw * 32) : rtot;
        const uint32_t rows = (lo < hi) ? (hi - lo) : 0;
        if (rows) {
            // pad rows of the slice (experts of my parity)
            {
                uint32_t s2 = 0;
                for (uint32_t e = 0; e < NE; ++e) {
                    const uint32_t c = cnt0[e] + cnt1[e];
                    const uint32_t m = (c + 31) >> 5;
                    const uint32_t mp = (m + 1) & ~1u;
                    if ((e & 1) == HALF) {
                        uint32_t a = s2 * 32 + c, b = (s2 + mp) * 32;
                        a = a > lo ? a : lo;
                        b = b < hi ? b : hi;
                        for (uint32_t row = a; row < b; ++row) {
                            #ifdef PADSP
                            gidx[row - lo] = row % TT;  // hy4opt PADSP: spread the (discarded) pad rows over all tokens / DRAM banks instead of hammering token 0's page
#else
                            gidx[row - lo] = 0;
#endif
                            dest[row - lo] = 0xFFFFFFFFu;
                            scr[row - lo] = 0;
                        }
                    }
                    s2 += mp;
                }
            }
            // pass 2: row cursors of all experts (my half of the tokens), stage the pairs of the slice
            for (uint32_t t = HALF * TH; t < (HALF + 1) * TH; ++t) {
                const uint32_t* r = route + t * 16;
                const uint32_t e0 = r[0], e1 = r[1], e2 = r[2], e3 = r[3], e4 = r[4], e5 = r[5], e6 = r[6], e7 = r[7];
                const uint32_t r0 = mycur[e0], r1 = mycur[e1], r2 = mycur[e2], r3 = mycur[e3], r4 = mycur[e4],
                               r5 = mycur[e5], r6 = mycur[e6], r7 = mycur[e7];
                mycur[e0] = r0 + 1;
                mycur[e1] = r1 + 1;
                mycur[e2] = r2 + 1;
                mycur[e3] = r3 + 1;
                mycur[e4] = r4 + 1;
                mycur[e5] = r5 + 1;
                mycur[e6] = r6 + 1;
                mycur[e7] = r7 + 1;
                const uint32_t u0 = r0 - lo, u1 = r1 - lo, u2 = r2 - lo, u3 = r3 - lo, u4 = r4 - lo, u5 = r5 - lo,
                               u6 = r6 - lo, u7 = r7 - lo;
                const uint32_t rows_ = rows;
                if ((u0 < rows_) | (u1 < rows_) | (u2 < rows_) | (u3 < rows_) | (u4 < rows_) | (u5 < rows_) |
                    (u6 < rows_) | (u7 < rows_)) {
                    const uint32_t dbase = ((t >> 5) << 16) | (t & 31);
                    const uint32_t uu[8] = {u0, u1, u2, u3, u4, u5, u6, u7};
                    for (uint32_t j = 0; j < 8; ++j) {
                        const uint32_t u = uu[j];
                        if (u < rows_) {
                            gidx[u] = t;
                            dest[u] = dbase | (j << 8);
                            scr[u] = (uint16_t)(r[8 + j] & 0xFFFF);
                        }
                    }
                }
            }
            PZ("pass2")
            flags[3 + HALF] = MAGIC;
            while (flags[4 - HALF] != MAGIC) {
            }
            // write my half of the slice (rows multiples of 64)
            const uint32_t half_rows = (((rows >> 1) + 63) & ~63u);
            const uint32_t r_lo = HALF ? (half_rows < rows ? half_rows : rows) : 0;
            const uint32_t r_hi = HALF ? rows : (half_rows < rows ? half_rows : rows);
            auto put = [&](const auto& acc, uint32_t src, uint32_t row_bytes) {
                uint32_t off = (lo + r_lo) * row_bytes, left = (r_hi - r_lo) * row_bytes;
                src += r_lo * row_bytes;
                while (left) {
                    const uint32_t pg = off >> 11, po = off & 2047;
                    const uint32_t n = (2048 - po) < left ? (2048 - po) : left;
                    noc_async_write(src, acc.get_noc_addr(pg, po), n);
                    src += n;
                    off += n;
                    left -= n;
                }
            };
            put(ga, reinterpret_cast<uint32_t>(gidx), 4);
            put(da, reinterpret_cast<uint32_t>(dest), 4);
            put(sa, reinterpret_cast<uint32_t>(scr), 2);
            noc_async_write_barrier();
        }
        flags[5 + HALF] = MAGIC;
        if (HALF == 0) {
            while (flags[6] != MAGIC) {
            }
            for (uint32_t i = 0; i < 7; ++i) {
                flags[i] = 0;
            }
        }
        PZ("w_out")
    }
}
