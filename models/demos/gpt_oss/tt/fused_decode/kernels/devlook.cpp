// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DFLASH_DEV_LOOK (dflash/devlook.py): the lane round's prompt lookup on device, one core per lane row (BRISC), so a
// round queued from the device-written inputs (DFLASH_LANE_EARLY) has its lookup drafts without the host.
//   DL_KIND 0 (start of the round, after the input unpack): row j's anchor (token in_u[j], position in_i bound - B + 1),
//       its physical history p = map[j] (-1: no lookup, a dead row or a request without host history). Applies row j's
//       host patch (state words and / or history tokens), writes the anchor into history p, then exactly the host's
//       _lookup: the key = the last LOOK_N tokens; scanning backwards from the latest earlier end, the first 7 earlier
//       occurrences of the key (the host index's 8 latest ends minus the anchor's own), each extended backwards while
//       it matches (at most LOOK_BACK); the longest wins, the latest on ties; >= LOOK_MIN; source 1 if the earlier
//       occurrence lies in the output (best - N >= prompt length); the gate (match < LOOK_SURE, lema[src] <
//       GATE x dema, lskip < LOOK_EXPLORE: skip, lskip + 1; else lskip = 0); the 7 tokens after it (period wrap as
//       the host's _cand). Result row j of res: [flag, 7 tokens (-1: none), anchor position, p, distance, match, ...]
//       (the tail's draft program reads res instead of the host-written look).
//   DL_KIND 1 (end of the round, after the acceptance): from d_tok / v_tok (rows i U + j) the accepted drafts k
//       (uncapped: the gate EMAs, as the host's p.accepted()) and kc = min(k, kcap - anchor) (as the tail's
//       acceptance): history p gets v_tok[0 .. kc] at anchor + 1 .. anchor + kc + 1 (the accepted tokens and the
//       next anchor); the gate state: lookup rounds lema[src] += (a - lema[src]) / 4, others dema += 0.1 (a - dema)
//       (a = k + 1; Q16 fixed point, floor).
// Every DRAM access is a whole 64 B granule at a 64 B aligned address (Blackhole DRAM alignment); history writes are
// read-modify-write of granules (one core per history: no two cores touch one granule).
//
// compile-time args: [U, B, ROWS, N_I, N_U, NPHYS, HP, PW, LOOK_N, LOOK_MIN, LOOK_BACK, LOOK_SURE, LOOK_EXPLORE,
//                     GATE_Q16, SCAN, HMAX, DRAM interleaved accessor args (every tensor)]
// runtime args (per core): [j, in_i, in_u, map, res, patch, state, d_tok, v_tok, kcap, hist address x NPHYS]
// scratch: CB 0 (one page)

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t G = 64;  // DRAM granule (bytes)
constexpr int32_t FLAG_BASE = 1 << 23;
constexpr int32_t C_NONE = 0, C_SHORT = 1, C_GATE = 2, C_TAKE0 = 3;

inline volatile tt_l1_ptr uint32_t* W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline volatile tt_l1_ptr int32_t* I(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr int32_t*>(a); }
inline uint32_t al(uint32_t a) { return (a + G - 1) & ~(G - 1); }

inline bool feq(uint32_t a, uint32_t b) { return a == b || ((a | b) & 0x7FFFFFFFu) == 0; }
// FP32 bits -> int32, truncated toward zero (exact for integer values)
inline int32_t f2i(uint32_t b) {
    const int32_t e = static_cast<int32_t>((b >> 23) & 0xFF) - 127;
    if (e < 0) {
        return 0;
    }
    const uint32_t m = (b & 0x7FFFFFu) | 0x800000u;
    const uint32_t v = e <= 23 ? (m >> (23 - e)) : (e <= 30 ? (m << (e - 23)) : 0x7FFFFFFFu);
    return (b >> 31) ? -static_cast<int32_t>(v) : static_cast<int32_t>(v);
}
inline int32_t dbin(int32_t d) {  // vllm_batched.DIST_EDGES
    return d < 256 ? 0 : d < 1024 ? 1 : d < 2048 ? 2 : d < 4096 ? 3 : d < 8192 ? 4 : d < 16384 ? 5 : d < 65536 ? 6 : 7;
}
// int32 -> FP32 bits: exact for 0 <= v < 2^24; v < 0 -> -1.0 (DL_LOOKT: "no lookup draft")
inline uint32_t i2f(int32_t v) {
    if (v < 0) {
        return 0xBF800000u;
    }
    if (v == 0) {
        return 0;
    }
    const uint32_t x = static_cast<uint32_t>(v);
    const int32_t e = 31 - __builtin_clz(x);
    const uint32_t m = e <= 23 ? (x << (23 - e)) : (x >> (e - 23));
    return (static_cast<uint32_t>(e + 127) << 23) | (m & 0x7FFFFFu);
}
// byte offset of row r's column 0 in a [rows, 1] FP32 tile tensor's tile r / 32 (faces 0 / 2), granule aligned
inline uint32_t trow(uint32_t r) { return ((r & 31) < 16 ? 0u : 2048u) + (r & 15) * 64; }
}  // namespace

void kernel_main() {
    constexpr uint32_t U = get_compile_time_arg_val(0);
    constexpr uint32_t B = get_compile_time_arg_val(1);
    constexpr uint32_t ROWS = get_compile_time_arg_val(2);
    [[maybe_unused]] constexpr uint32_t N_I = get_compile_time_arg_val(3);
    [[maybe_unused]] constexpr uint32_t N_U = get_compile_time_arg_val(4);
    constexpr uint32_t NPHYS = get_compile_time_arg_val(5);
    constexpr uint32_t HP = get_compile_time_arg_val(6);  // tokens per history page
    [[maybe_unused]] constexpr uint32_t PW = get_compile_time_arg_val(7);
    [[maybe_unused]] constexpr int32_t LN = get_compile_time_arg_val(8);
    [[maybe_unused]] constexpr int32_t LMIN = get_compile_time_arg_val(9);
    [[maybe_unused]] constexpr int32_t LBACK = get_compile_time_arg_val(10);
    [[maybe_unused]] constexpr int32_t LSURE = get_compile_time_arg_val(11);
    [[maybe_unused]] constexpr int32_t LEXPL = get_compile_time_arg_val(12);
    [[maybe_unused]] constexpr uint32_t GATE_Q16 = get_compile_time_arg_val(13);
    [[maybe_unused]] constexpr int32_t SCAN = get_compile_time_arg_val(14);
    constexpr int32_t HMAX = get_compile_time_arg_val(15);
    constexpr auto da = TensorAccessorArgs<16>();
    static_assert(U * B == ROWS && U <= 32 && B <= 16 && HP % 16 == 0 && (HP & (HP - 1)) == 0, "devlook shapes");
    static_assert(LN == 4 && LBACK <= 64 && B - 1 <= 15, "devlook: key length 4, back <= 64, <= 15 drafts");
    auto acc = [&](uint32_t addr, uint32_t page) { return TensorAccessor(da, addr, page); };

    cb_reserve_back(0, 1);
    const uint32_t scr = al(get_write_ptr(0));
    const uint32_t j = get_arg_val<uint32_t>(0);
    const uint32_t res_a = get_arg_val<uint32_t>(4), state_a = get_arg_val<uint32_t>(6);
    const auto s_map = acc(get_arg_val<uint32_t>(3), U * 4);
    const auto s_res = acc(res_a, U * 64);
    const auto s_st = acc(state_a, NPHYS * 64);

    // scratch layout (64 B aligned): g_map, g_res, g_st, g_tmp (granules), then the kind's buffers
    const uint32_t g_map = scr, g_res = g_map + G, g_st = g_res + G, g_tmp = g_st + G, g_tmp2 = g_tmp + G;
    const uint32_t work = g_tmp2 + G;

    noc_async_read(s_map.get_noc_addr(0, (j * 4) & ~(G - 1)), g_map, G);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const int32_t p = I(g_map)[j & 15];
    const bool live = p >= 0 && p < static_cast<int32_t>(NPHYS);
    const uint32_t hist_a = live ? get_arg_val<uint32_t>(10 + p) : 0;
    const auto s_h = acc(hist_a, HP * 4);

    // history p positions [x0, x0 + n) <- the words at L1 src (read-modify-write of the edge granules); stage: L1
    // room for (n + 32) words, 64 B aligned. The writes are left in flight (the caller's write barrier).
    auto hist_write = [&](int32_t x0, int32_t n, uint32_t src, uint32_t stage) {
        if (x0 < 0) {
            n += x0;
            src += static_cast<uint32_t>(-x0) * 4;
            x0 = 0;
        }
        if (x0 + n > HMAX) {
            n = HMAX - x0;
        }
        if (n <= 0) {
            return;
        }
        noc_async_write_barrier();  // (an earlier write of the same granule lands before its read-modify-write)
        const int32_t g0 = x0 >> 4, g1 = (x0 + n - 1) >> 4;
        if (x0 & 15) {
            noc_async_read(s_h.get_noc_addr((g0 * 16) / HP, ((g0 * 16) % HP) * 4), stage, G);
        }
        if (((x0 + n) & 15) && (g1 != g0 || !(x0 & 15))) {
            noc_async_read(s_h.get_noc_addr((g1 * 16) / HP, ((g1 * 16) % HP) * 4), stage + (g1 - g0) * G, G);
        }
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr uint32_t* st = W(stage);
        volatile tt_l1_ptr uint32_t* sr = W(src);
        const int32_t o = x0 - g0 * 16;
        for (int32_t i = 0; i < n; ++i) {
            st[o + i] = sr[i];
        }
        for (int32_t g = g0; g <= g1; ++g) {
            noc_async_write(stage + (g - g0) * G, s_h.get_noc_addr((g * 16) / HP, ((g * 16) % HP) * 4), G);
        }
    };

#if DL_KIND == 0
    const auto s_in_i = acc(get_arg_val<uint32_t>(1), N_I * 4);
    const auto s_in_u = acc(get_arg_val<uint32_t>(2), N_U * 4);
    const uint32_t bo = (2 * ROWS + j) * 4;
    noc_async_read(s_in_i.get_noc_addr(0, bo & ~(G - 1)), g_tmp, G);
    noc_async_read(s_in_u.get_noc_addr(0, (j * 4) & ~(G - 1)), g_tmp2, G);
    noc_async_read_barrier();
    invalidate_l1_cache();
    const int32_t pos = I(g_tmp)[(bo & (G - 1)) / 4] - static_cast<int32_t>(B - 1);
    const uint32_t tok = W(g_tmp2)[j & 15];
    volatile tt_l1_ptr int32_t* R = I(g_res);
    for (uint32_t i = 0; i < 16; ++i) {
        R[i] = -1;
    }
    R[0] = FLAG_BASE + (C_NONE << 10);
    if (live && pos >= 0 && pos < HMAX) {
        // work: hdr granule, patch tokens (PW words), patch stage, anchor word + stage, S (64 words), ring of 3 pages
        const uint32_t hdr = work, ptok = hdr + G, pstage = al(ptok + PW * 4), aw = al(pstage + (PW + 32) * 4);
        const uint32_t astage = aw + G, suf = astage + 2 * G, ring = suf + 64 * 4;
        const auto s_pa = acc(get_arg_val<uint32_t>(5), PW * 4);
        noc_async_read(s_pa.get_noc_addr(j, 0), hdr, G);
        noc_async_read(s_st.get_noc_addr(0, p * 64), g_st, G);
        noc_async_read_barrier();
        invalidate_l1_cache();
        volatile tt_l1_ptr int32_t* H_ = I(hdr);
        volatile tt_l1_ptr int32_t* S_ = I(g_st);
        bool st_dirty = false;
        const int32_t flags = H_[0];
        if (flags & 1) {  // (host state: lema0, lema1, dema, lskip, prompt length)
            for (uint32_t i = 0; i < 5; ++i) {
                S_[i] = H_[3 + i];
            }
            st_dirty = true;
        }
        if (flags & 2) {  // (host history tokens: positions p0 .. p0 + n - 1)
            const int32_t p0 = H_[1];
            int32_t n = H_[2];
            n = n > static_cast<int32_t>(PW) - 16 ? static_cast<int32_t>(PW) - 16 : n;
            if (n > 0) {
                noc_async_read(s_pa.get_noc_addr(j, G), ptok, al(n * 4));
                noc_async_read_barrier();
                invalidate_l1_cache();
                hist_write(p0, n, ptok, pstage);
            }
        }
        if (flags) {  // (consumed: clear the header; a round queued after this one finds no patch)
            volatile tt_l1_ptr uint32_t* z = W(astage + G);
            for (uint32_t i = 0; i < 16; ++i) {
                z[i] = 0;
            }
            noc_async_write(astage + G, s_pa.get_noc_addr(j, 0), G);
        }
        W(aw)[0] = tok;
        hist_write(pos, 1, aw, astage);
        noc_async_write_barrier();  // (every history write lands before the reads below)
        R[8] = pos;
        R[9] = p;
        const int32_t L = pos + 1;
        int32_t best = -1, bm = 0, cnt = 0, scanned = 0;
        if (L > LN) {
            // pages of history p held in a ring of 3 (page P in slot P % 3): scanning page P reads P and P - 1
            const int32_t qhi = L - 2;
            const int32_t qlo = (SCAN > 0 && L - 1 - SCAN > 3) ? L - 1 - SCAN : 3;
            const int32_t plo = (qlo - 63 > 0 ? qlo - 63 : 0) / static_cast<int32_t>(HP);  // lowest page needed
            auto slot = [&](int32_t P) { return ring + static_cast<uint32_t>(P % 3) * HP * 4; };
            auto rd_page = [&](int32_t P) { noc_async_read(s_h.get_noc_addr(P, 0), slot(P), HP * 4); };
            int32_t lo = (L - 1) / static_cast<int32_t>(HP);  // lowest page resident
            rd_page(lo);
            if (lo - 1 >= plo) {
                rd_page(--lo);
            }
            noc_async_read_barrier();
            invalidate_l1_cache();
            auto Hv = [&](int32_t x) -> int32_t {
                return reinterpret_cast<const int32_t*>(slot(x / static_cast<int32_t>(HP)))[x % static_cast<int32_t>(HP)];
            };
            volatile tt_l1_ptr int32_t* Sf = I(suf);
            for (int32_t i = 0; i < 64; ++i) {
                Sf[i] = (L - 1 - i >= 0) ? Hv(L - 1 - i) : -1;
            }
            Sf[0] = static_cast<int32_t>(tok);
            const int32_t k0 = Sf[0], k1 = Sf[1], k2 = Sf[2], k3 = Sf[3];
            const int32_t* sfx = reinterpret_cast<const int32_t*>(suf);
            int32_t pend = -1;  // page in flight
            for (int32_t P = qhi / static_cast<int32_t>(HP); P >= qlo / static_cast<int32_t>(HP) && cnt < 7; --P) {
                if (P - 1 >= plo && P - 1 < lo) {  // (page P - 1 must be resident: the prefetch, or a read now)
                    if (pend != P - 1) {
                        rd_page(P - 1);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    lo = P - 1;
                    pend = -1;
                }
                if (P - 2 >= plo && P - 2 < lo && pend < 0) {  // (prefetch P - 2 into the slot page P + 1 held)
                    rd_page(P - 2);
                    pend = P - 2;
                }
                const int32_t base = P * static_cast<int32_t>(HP);
                const int32_t qa = qhi < base + static_cast<int32_t>(HP) - 1 ? qhi : base + static_cast<int32_t>(HP) - 1;
                const int32_t qb = qlo > base ? qlo : base;
                const int32_t* w0 = reinterpret_cast<const int32_t*>(slot(P));
                const int32_t* wp = w0 + (qa - base);
                const int32_t* const we = w0 + (qb - base);
                for (; wp >= we; --wp) {
                    // (the hot loop: 8 positions per step while none holds the anchor token)
                    while (wp - 7 >= we) {
                        const uint32_t hit = static_cast<uint32_t>(wp[0] == k0) | static_cast<uint32_t>(wp[-1] == k0) |
                                             static_cast<uint32_t>(wp[-2] == k0) | static_cast<uint32_t>(wp[-3] == k0) |
                                             static_cast<uint32_t>(wp[-4] == k0) | static_cast<uint32_t>(wp[-5] == k0) |
                                             static_cast<uint32_t>(wp[-6] == k0) | static_cast<uint32_t>(wp[-7] == k0);
                        if (hit) {
                            break;
                        }
                        wp -= 8;
                    }
                    if (wp < we || *wp != k0) {
                        continue;
                    }
                    const int32_t q = base + static_cast<int32_t>(wp - w0);
                    if (Hv(q - 1) != k1 || Hv(q - 2) != k2 || Hv(q - 3) != k3) {
                        continue;
                    }
                    int32_t m = LN;
                    while (m < LBACK && q - m >= 0 && Hv(q - m) == sfx[m]) {
                        ++m;
                    }
                    if (m > bm) {
                        bm = m;
                        best = q + 1;
                    }
                    if (++cnt >= 7) {
                        scanned += qa - q + 1;
                        break;
                    }
                }
                if (cnt < 7) {
                    scanned += qa - qb + 1;
                }
            }
            if (pend >= 0) {
                noc_async_read_barrier();  // (an unused prefetch: let it land before the slot is reused)
            }
        }
        int32_t code = C_NONE;
        if (best >= 0) {
            const int32_t d = L - best;
            R[10] = d;
            R[11] = bm;
            if (bm < LMIN) {
                code = C_SHORT;
            } else {
                const int32_t src = best - LN >= S_[4] ? 1 : 0;
                const uint64_t lhs = static_cast<uint64_t>(static_cast<uint32_t>(S_[src])) << 16;
                const uint64_t rhs = static_cast<uint64_t>(GATE_Q16) * static_cast<uint32_t>(S_[2]);
                if (bm < LSURE && S_[src] >= 0 && S_[2] >= 0 && lhs < rhs && S_[3] < LEXPL) {
                    S_[3] = S_[3] + 1;
                    code = C_GATE;
                } else {
                    S_[3] = 0;
                    code = C_TAKE0 + src;
                    // the tokens after the earlier occurrence: positions best .. min(best + 7, L) - 1 (wrapping by the
                    // period L - best past the anchor, as the host's _cand): at most 2 granules
                    const int32_t hi = best + static_cast<int32_t>(B - 1) < L ? best + static_cast<int32_t>(B - 1) : L;
                    const int32_t g0 = best >> 4, g1 = (hi - 1) >> 4;
                    for (int32_t g = g0; g <= g1; ++g) {
                        noc_async_read(s_h.get_noc_addr((g * 16) / HP, ((g * 16) % HP) * 4), astage + (g - g0) * G, G);
                    }
                    noc_async_read_barrier();
                    invalidate_l1_cache();
                    const int32_t per = L - best;
                    for (int32_t i = 0; i < static_cast<int32_t>(B - 1); ++i) {
                        int32_t x = best + i;
                        while (x >= L) {
                            x -= per;
                        }
                        R[1 + i] = I(astage)[x - g0 * 16];
                    }
                }
                st_dirty = true;
            }
        }
        R[0] = FLAG_BASE + (code << 10) + (dbin(best >= 0 ? L - best : 0) << 7) + (bm < 127 ? bm : 127);
        R[12] = cnt;
        R[13] = scanned;
        if (st_dirty) {
            noc_async_write(g_st, s_st.get_noc_addr(0, p * 64), G);
        }
    }
    noc_async_write(g_res, s_res.get_noc_addr(0, j * 64), G);
#ifdef DL_LOOKT
    {
        // (the unfused round, DFLASH_SAMPLE) the lane's look tile [rows, 1] FP32: row i U + j = res[j][i] (i >= 1:
        // the lookup draft or -1), row j = the flag (an exact FP32 integer >= 2^23: d_tok's rows < U are read by the
        // host only); one granule per row (its face row), so no two cores write one granule
        static_assert(B <= 8, "DL_LOOKT: res holds 7 drafts");
        const auto s_lt = acc(get_arg_val<uint32_t>(7), 4096);
        noc_async_write_barrier();  // (work is free again: the lookup's reads and writes are done)
        for (uint32_t i = 0; i < B; ++i) {
            const uint32_t r = i * U + j, buf = work + i * G;
            W(buf)[0] = i2f(R[i]);
            for (uint32_t c = 1; c < 16; ++c) {
                W(buf)[c] = 0xBF800000u;
            }
            noc_async_write(buf, s_lt.get_noc_addr(r / 32, trow(r)), G);
        }
    }
#endif
    noc_async_write_barrier();
#elif DL_KIND == 1
    if (!live) {
        return;
    }
    noc_async_read(s_res.get_noc_addr(0, j * 64), g_res, G);
    noc_async_read(s_st.get_noc_addr(0, p * 64), g_st, G);
    const auto s_d = acc(get_arg_val<uint32_t>(7), 4096);
    const auto s_v = acc(get_arg_val<uint32_t>(8), 4096);
    const uint32_t dbuf = work, vbuf = dbuf + B * G, tbuf = vbuf + B * G, stage = al(tbuf + 16 * 4);
    for (uint32_t i = 0; i < B; ++i) {
        const uint32_t r = i * U + j;
        if (i > 0) {
            noc_async_read(s_d.get_noc_addr(r / 32, trow(r)), dbuf + i * G, G);
        }
        noc_async_read(s_v.get_noc_addr(r / 32, trow(r)), vbuf + i * G, G);
    }
#ifdef DL_KCAP
    const auto s_cap = acc(get_arg_val<uint32_t>(9), 4096);
    noc_async_read(s_cap.get_noc_addr(0, j < 16 ? 0 : 1024), g_tmp, G);
#endif
    noc_async_read_barrier();
    invalidate_l1_cache();
    volatile tt_l1_ptr int32_t* R = I(g_res);
    const int32_t pos = R[8];
    if (pos < 0 || R[9] != p) {
        return;  // (the start program wrote no anchor for this row)
    }
    int32_t k = 0;
    while (k < static_cast<int32_t>(B) - 1 && feq(W(dbuf + (k + 1) * G)[0], W(vbuf + k * G)[0])) {
        ++k;
    }
    int32_t kc = k;
#ifdef DL_KCAP
    {
        const int32_t c = f2i(W(g_tmp)[j & 15]) - pos;
        kc = c < kc ? c : kc;
    }
#endif
    if (kc >= 0) {
        for (int32_t i = 0; i <= kc; ++i) {
            const int32_t v = f2i(W(vbuf + i * G)[0]);
            W(tbuf)[i] = static_cast<uint32_t>(v < 0 ? 0 : v);
        }
        hist_write(pos + 1, kc + 1, tbuf, stage);
    }
    // the gate's EMAs (Q16): the round's flag says whether it verified lookup tokens and from which source
    volatile tt_l1_ptr int32_t* S_ = I(g_st);
    const int32_t code = (R[0] >> 10) & 7;
    const int32_t a16 = (k + 1) << 16;
    if (code == C_TAKE0 || code == C_TAKE0 + 1) {
        const int32_t e = S_[code - C_TAKE0];
        S_[code - C_TAKE0] = e + ((a16 - e) >> 2);
    } else {
        const int32_t e = S_[2];
        S_[2] = e + static_cast<int32_t>((static_cast<int64_t>(a16 - e) * 6554) >> 16);
    }
    S_[5] = S_[5] + 1;
    noc_async_write(g_st, s_st.get_noc_addr(0, p * 64), G);
    noc_async_write_barrier();
#endif
}
