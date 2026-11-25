// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// DSV41_IDX_SEL3: consumer of the push-gather (see cs_wait.cpp) that ALSO does the merge top-K and the final id stage:
// waits for the 8 per-source flags, reads the 8 packed pages ([K bf16 vals][K u32 gids], each list sorted DESCENDING by
// value = the output of the local top-k) and writes ids[s] = the global ids of the K best of the W = 8K candidates,
// sorted ASCENDING, 0xFFFFFFFF last = exactly cs_final(topk_large_indices(cv), ci) of the stock chain.
// Stock tie order (probed on device, tests/test_idx_tie_probe.py, 13 distributions incl. +-0, all-equal, -inf tails):
// the stock top-K over the W positions p = c * K + i is the top-K of the total order (value as sign-magnitude with -0
// == +0, then the LLK stamp of position p: row | col << 6 | c << 11 with face = i / 256, wf = i % 256, row = wf / 16,
// col = face * 16 + wf % 16 [K = 512]; the larger stamp wins for values >= +0, the SMALLER for negative values);
// -inf candidates are never selected (their slots come out as sentinels). Algorithm: bisection on the 16-bit value key
// for the K-th value T (binary searches in the 8 sorted lists), everything above T is taken, the ties at T are taken in
// stamp order via a 16384-bit stamp bitmap. The id sort is the two-level bitmap of cs_final (ids < NW * 32).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include <ttnn/operations/pool/device/kernels/experimental_device_api.hpp>

static inline uint32_t vkey(uint32_t vb) {
    // monotone 16-bit key of a bf16 (-0.0 == +0.0, -inf -> 0x7F): positive: vb | 0x8000, negative: ~vb
    vb &= 0xFFFFu;
    vb -= (uint32_t)(vb == 0x8000u) << 15;
    const uint32_t mask = 0x8000u | ((0u - (vb >> 15)) & 0x7FFFu);
    return (vb ^ mask) & 0xFFFFu;
}

static const uint8_t DB_LO[32] = {0,  1,  28, 2,  29, 14, 24, 3, 30, 22, 20, 15, 25, 17, 4,  8,
                                  31, 27, 13, 23, 21, 19, 16, 7, 26, 12, 18, 6,  11, 5,  10, 9};
static const uint8_t DB_HI[32] = {0, 9,  1,  10, 13, 21, 2,  29, 11, 14, 16, 18, 22, 25, 3, 30,
                                  8, 12, 20, 28, 15, 17, 24, 7,  19, 27, 23, 6,  26, 5,  4, 31};
// index of the lowest / highest set bit of x != 0 (de Bruijn: no libgcc call)
static inline uint32_t ctz32(uint32_t x) { return DB_LO[((x & (0u - x)) * 0x077CB531u) >> 27]; }
static inline uint32_t hbit32(uint32_t x) {
    x |= x >> 1;
    x |= x >> 2;
    x |= x >> 4;
    x |= x >> 8;
    x |= x >> 16;
    return DB_HI[(x * 0x07C4ACDDu) >> 27];
}

void kernel_main() {
    constexpr uint32_t cb_id = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t NP = get_compile_time_arg_val(2);
    constexpr uint32_t NW = get_compile_time_arg_val(3);  // id bitmap words (ids < NW * 32)
    constexpr auto l_args = TensorAccessorArgs<4>();
    constexpr auto o_args = TensorAccessorArgs<l_args.next_compile_time_args_offset()>();
    constexpr uint32_t STAGE = get_compile_time_arg_val(
        o_args.next_compile_time_args_offset());  // profiling: 0 wait only, 1 +bisection, 2 +puts, 3 full
    constexpr uint32_t PB = K * 6;
    constexpr uint32_t SW = (NW + 31) / 32;
    constexpr uint32_t STAMP_WORDS = 512;  // 16384 stamp bits
    const uint32_t s = get_arg_val<uint32_t>(0);
    const uint32_t fx = get_arg_val<uint32_t>(1), fy = get_arg_val<uint32_t>(2);
    // args 3..10: the 8 flag addresses, 11: launch counter address
    const uint32_t a_l = get_common_arg_val<uint32_t>(0), a_o = get_common_arg_val<uint32_t>(1);
    Noc noc;
    const auto l_acc = TensorAccessor(l_args, a_l, PB);
    const auto o_acc = TensorAccessor(o_args, a_o, K * 4);
    experimental::CB cb(cb_id);
    cb.reserve_back(1);
    const uint32_t base = cb.get_write_ptr();  // [8 x PB][flag scratch 128][out K*4][stamp bitmap][id bitmap][summary]
    const uint32_t scr = base + 8 * PB;
    const uint32_t out_off = 8 * PB + 128;
    tt_l1_ptr uint32_t* outp = reinterpret_cast<tt_l1_ptr uint32_t*>(base + out_off);
    tt_l1_ptr uint32_t* sbm = outp + K;
    tt_l1_ptr uint32_t* ssm = sbm + STAMP_WORDS;  // 16 summary words of the stamp bitmap
    tt_l1_ptr uint32_t* bm = ssm + 16;
    tt_l1_ptr uint32_t* summ = bm + NW;
    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(11));
    const uint32_t target = *cnt + NP;
    *cnt = target;
    bool done;
    do {
        for (uint32_t c = 0; c < 8; ++c) {
            noc_async_read(get_noc_addr(fx, fy, get_arg_val<uint32_t>(3 + c)), scr + 16 * c, 4);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        done = true;
        for (uint32_t c = 0; c < 8; ++c) {
            done &= ((int32_t)(*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr + 16 * c) - target) >= 0);
        }
    } while (!done);
    for (uint32_t c = 0; c < 8; ++c) {
        noc.async_read(l_acc, cb, PB, {.page_id = c * NP + s, .offset_bytes = 0}, {.offset_bytes = c * PB});
    }
    noc.async_read_barrier();
    invalidate_l1_cache();

    auto vals = [&](uint32_t c) { return reinterpret_cast<tt_l1_ptr uint16_t*>(base + c * PB); };
    auto gids = [&](uint32_t c) { return reinterpret_cast<tt_l1_ptr uint32_t*>(base + c * PB + K * 2); };
    // count of elements of list c with key >= x, known to lie in [lo, hi] (list sorted descending)
    auto count_ge = [&](uint32_t c, uint32_t x, uint32_t lo, uint32_t hi) {
        tt_l1_ptr uint16_t* v = vals(c);
        while (lo < hi) {
            const uint32_t mid = (lo + hi) >> 1;
            if (vkey(v[mid]) >= x) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        return lo;
    };

    if constexpr (STAGE == 0) {
        noc.async_write(cb, o_acc, K * 4, {.offset_bytes = out_off}, {.page_id = s, .offset_bytes = 0});
        noc.async_write_barrier();
        return;
    }
    uint32_t lo_c[8], hi_c[8], tmp_c[8];
    // bracket from the 64th element of every list (K = 8 * 64): all lists have >= 64 elements >= min key[63] (count >=
    // K) and <= 63 elements > max key[63] (count < K)
    uint32_t kmin = 0xFFFFu, kmax = 0;
    for (uint32_t c = 0; c < 8; ++c) {
        const uint32_t kk = vkey(vals(c)[K / 8 - 1]);
        kmin = kk < kmin ? kk : kmin;
        kmax = kk > kmax ? kk : kmax;
    }
    uint32_t T = 0;
    uint32_t m = 0;  // ties to take at T
    if (kmin >= 0x80u) {
        // every list has >= 64 valid candidates: V >= K
        uint32_t xl = kmin, xh = kmax + 1;
        bool upl = false, uph = false;
        for (uint32_t c = 0; c < 8; ++c) {
            lo_c[c] = 0;
            hi_c[c] = K;
        }
        while (xh - xl > 1) {
            const uint32_t mid = (xl + xh) >> 1;
            uint32_t tot = 0;
            for (uint32_t c = 0; c < 8; ++c) {
                tmp_c[c] = count_ge(c, mid, lo_c[c], hi_c[c]);
                tot += tmp_c[c];
            }
            if (tot >= K) {
                xl = mid;
                upl = true;
                for (uint32_t c = 0; c < 8; ++c) {
                    hi_c[c] = tmp_c[c];
                }
            } else {
                xh = mid;
                uph = true;
                for (uint32_t c = 0; c < 8; ++c) {
                    lo_c[c] = tmp_c[c];
                }
            }
        }
        T = xl;
        uint32_t A = 0;
        for (uint32_t c = 0; c < 8; ++c) {
            if (!upl) {
                hi_c[c] = count_ge(c, xl, lo_c[c], hi_c[c]);
            }
            if (!uph) {
                lo_c[c] = count_ge(c, xh, lo_c[c], hi_c[c]);
            }
            A += lo_c[c];
        }
        m = K - A;
    } else {
        uint32_t V = 0;
        for (uint32_t c = 0; c < 8; ++c) {
            lo_c[c] = 0;
            hi_c[c] = count_ge(c, 0x80u, 0, K);  // valid (not -inf) elements: key of -inf is 0x7F
            V += hi_c[c];
        }
        if (V > K) {
            uint32_t xl = 0x80u, xh = 0x10000u;
            while (xh - xl > 1) {
                const uint32_t mid = (xl + xh) >> 1;
                uint32_t tot = 0;
                for (uint32_t c = 0; c < 8; ++c) {
                    tmp_c[c] = count_ge(c, mid, lo_c[c], hi_c[c]);
                    tot += tmp_c[c];
                }
                if (tot >= K) {
                    xl = mid;
                    for (uint32_t c = 0; c < 8; ++c) {
                        hi_c[c] = tmp_c[c];
                    }
                } else {
                    xh = mid;
                    for (uint32_t c = 0; c < 8; ++c) {
                        lo_c[c] = tmp_c[c];
                    }
                }
            }
            T = xl;
            uint32_t A = 0;
            for (uint32_t c = 0; c < 8; ++c) {
                A += lo_c[c];
            }
            m = K - A;
        } else {
            // at most K valid candidates: all of them; no tie handling
            for (uint32_t c = 0; c < 8; ++c) {
                lo_c[c] = hi_c[c];
            }
        }
    }

    if constexpr (STAGE == 1) {
        outp[0] = lo_c[0] + T;
        noc.async_write(cb, o_acc, K * 4, {.offset_bytes = out_off}, {.page_id = s, .offset_bytes = 0});
        noc.async_write_barrier();
        return;
    }
    for (uint32_t i = 0; i < SW; ++i) {
        summ[i] = 0;
    }
    auto put = [&](uint32_t id) {
        if (id >= NW * 32u) {
            return;
        }
        const uint32_t w = id >> 5;
        const uint32_t sb = 1u << (w & 31u);
        if (!(summ[w >> 5] & sb)) {
            summ[w >> 5] |= sb;
            bm[w] = 0;
        }
        bm[w] |= 1u << (id & 31u);
    };
    for (uint32_t c = 0; c < 8; ++c) {
        tt_l1_ptr uint32_t* g = gids(c);
        for (uint32_t i = 0; i < lo_c[c]; ++i) {
            put(g[i]);
        }
    }
    if (STAGE >= 3 && m > 0) {
        uint32_t Ttot = 0;
        for (uint32_t c = 0; c < 8; ++c) {
            Ttot += hi_c[c] - lo_c[c];
        }
        if (Ttot == m) {
            for (uint32_t c = 0; c < 8; ++c) {
                tt_l1_ptr uint32_t* g = gids(c);
                for (uint32_t i = lo_c[c]; i < hi_c[c]; ++i) {
                    put(g[i]);
                }
            }
        } else {
            for (uint32_t w = 0; w < 16; ++w) {
                ssm[w] = 0;
            }
            for (uint32_t c = 0; c < 8; ++c) {
                for (uint32_t i = lo_c[c]; i < hi_c[c]; ++i) {
                    const uint32_t face = i >> 8, wf = i & 255u;
                    const uint32_t st = (wf >> 4) | (((face << 4) + (wf & 15u)) << 6) | (c << 11);
                    const uint32_t w = st >> 5;
                    const uint32_t sb = 1u << (w & 31u);
                    if (!(ssm[w >> 5] & sb)) {
                        ssm[w >> 5] |= sb;
                        sbm[w] = 0;
                    }
                    sbm[w] |= 1u << (st & 31u);
                }
            }
            const bool positive = T >= 0x8000u;
            for (uint32_t k = 0; k < 16 && m > 0; ++k) {
                const uint32_t sg = positive ? (15 - k) : k;
                uint32_t sw = ssm[sg];
                while (sw && m > 0) {
                    const uint32_t j = positive ? hbit32(sw) : ctz32(sw);
                    sw &= ~(1u << j);
                    const uint32_t w = (sg << 5) + j;
                    uint32_t word = sbm[w];
                    while (word && m > 0) {
                        const uint32_t bit = positive ? hbit32(word) : ctz32(word);
                        word &= ~(1u << bit);
                        const uint32_t st = (w << 5) + bit;
                        const uint32_t c = st >> 11, col = (st >> 6) & 31u, row = st & 31u;
                        const uint32_t i = ((col >> 4) << 8) + (row << 4) + (col & 15u);
                        put(gids(c)[i]);
                        --m;
                    }
                }
            }
        }
    }
    uint32_t o = 0;
    for (uint32_t sg = 0; sg < SW; ++sg) {
        uint32_t sw = summ[sg];
        while (sw) {
            const uint32_t j = ctz32(sw);
            sw &= sw - 1;
            const uint32_t w = (sg << 5) + j;
            uint32_t b = bm[w];
            while (b) {
                const uint32_t t = ctz32(b);
                b &= b - 1;
                outp[o++] = (w << 5) + t;
            }
        }
    }
    for (; o < K; ++o) {
        outp[o] = 0xFFFFFFFFu;
    }
    asm volatile("" ::: "memory");
    noc.async_write(cb, o_acc, K * 4, {.offset_bytes = out_off}, {.page_id = s, .offset_bytes = 0});
    noc.async_write_barrier();
}
