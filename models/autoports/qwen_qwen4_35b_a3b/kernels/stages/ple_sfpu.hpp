// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// qmk stage "ple_glue" on the compute engine (tt/mk/ple_stage.py add_ple(glue="sfpu"); doc/MK_DESIGN.md "PLE stage").
// Runs on the NG r cores (GrStream, role "gr") in the FLAT layout of gr_sfpu.hpp (RB = batch rows rounded up to a
// power of 2; core s holds of every branch b the T column tiles s T + t as chunks j = b T + t, each a tiny [RB, 32]
// tile; NQ [32, 32] fp32 pages per half; HV = 2 halves of 16 rows when B > 16). Exact fp32 SFPU math (no FPU).
//
// Inputs per core: key tiles b 64 + s T + t (the key projection's columns permuted core-major) and value tiles
// s T + t ([TR, 32] fp32 landing tiles -> flat by the BRISC), its r pages (in place), the conv taps h[t-9], h[t-6],
// h[t-3] (DRAM ring, flat pages, slot = step counter % 9, read at the start), compact per-column weights.
//   o1    cv0 = w0 h9 + w1 h6 + w2 h3                                              (before the projections land)
//   part  per (branch, row): A = sum k^2, D = sum k r wkq, Q = sum r^2, V = sum v^2 (packed: vector v = b KC + k at
//         lane-in-group v % 8 of plane qn NP + v / 8) -> all-gathered over the NG cores (inbox slot s; every core
//         sums them in the same order)
//   gate  g = D rsqrt(A/H + eps) rsqrt(Q/H + eps) / sqrt(H), signed sqrt (|g| clamped >= 1e-6), s = sigmoid(g),
//         a = s rsqrt(s^2 V/H + eps): S vectors (plane v; lane group g = batch row 4 k + g)
//   o2    gn = v (1 + wc) a; cv = cv0 + w3 gn; r += v s + silu(cv) (in place); gn -> the ring slot (DRAM)
// Buffers: one pool CB (page offsets: plg::Pool) sharing its region with the GR's gather buffer, token CBs for the
// hand-offs between RISCs. Weights (6 x NWP pool pages read from a DRAM tile tensor at the start, order wkq, 1 + wc,
// w0, w1, w2, w3; no lockstep L1 tensor) are flat with RW = min(RB, 4) replicated rows: for RB >= 4 a plane pair of
// data (4 rows of one (chunk, face)) maps to one weight plane pair.
#pragma once

#include <cstdint>

namespace plg {
constexpr uint32_t P32 = 4096;
// pages of the pool CB (CB_P, one region shared with the GR's gather buffer: builder alias "glue_scratch"; PLE is done
// with it before the GR's first gather write lands, see ple_stage.py)
template <class C>
struct Pool {
    static constexpr uint32_t NR = C::HV * C::NQ;
    static constexpr uint32_t H = 0;                     // taps: 2 x 3 pages (double-buffered)
    static constexpr uint32_t K = H + 6;                 // key, flat: NR
    static constexpr uint32_t V = K + NR;                // value, flat: HV
    static constexpr uint32_t CV = V + C::HV;            // cv0: NR
    static constexpr uint32_t PT = CV + NR;              // packed partials (message): HV
    static constexpr uint32_t INB = PT + C::HV;          // inbox: HV NI
    static constexpr uint32_t GN = INB + C::HV * C::NI;  // gn: 2 (double-buffered)
    static constexpr uint32_t W = GN + 2;                // WT_DRAM: weights, 6 NWP (read from DRAM by the BRISC)
    static constexpr uint32_t N = W + (C::WT_DRAM ? 6 * C::NWP : 0);
};
// the glue weights' CB and first page: WT_DRAM = pool pages W.. (from DRAM), else the tensor-backed CB_W
template <class C>
constexpr uint32_t wcb() {
    return C::WT_DRAM ? C::CB_P : C::CB_W;
}
template <class C>
constexpr uint32_t woff() {
    return C::WT_DRAM ? Pool<C>::W : 0;
}
}  // namespace plg

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
namespace plg {
FORCE_INLINE uint32_t cb_base(uint32_t cb) {
    return get_local_cb_interface(cb).fifo_limit - get_local_cb_interface(cb).fifo_size;
}
// n tiles of [TRB, 32] fp32 (STRIDE bytes apart) at src -> flat chunks of RB rows at dst
template <uint32_t TRB, uint32_t RB, uint32_t STRIDE>
FORCE_INLINE void to_flat(uint32_t dst, uint32_t src, uint32_t n) {
    constexpr uint32_t CH = 32 * RB * 4;
    if constexpr (TRB == RB && STRIDE == CH) {
        noc_async_read(get_noc_addr(src), dst, n * CH);
    } else {
        for (uint32_t i = 0; i < n; i++) {
            noc_async_read(get_noc_addr(src + i * STRIDE), dst + i * CH, CH / 2);
            noc_async_read(get_noc_addr(src + i * STRIDE + 16 * TRB * 4), dst + i * CH + CH / 2, CH / 2);
        }
    }
}
}  // namespace plg
#endif

#if defined(COMPILE_FOR_BRISC)
// ring taps, landing tiles -> flat, gn -> ring, r final -> DONE_SEM, step counter. C: CB_P (pool), token CBs T_H, T_K,
// T_V, T_GN, T_W, NG, T, RB, NQ, HV, NI, NWP, TR, B, K_SEM, V_SEM, DONE_SEM, CT (ring accessor, then the decode
// state's, then the weights'). Runtime args at RT: s, ring, kland, vland, step word address, K target, V target,
// decode state address, weights address (DRAM fp32 tiles: core s's 6 NWP pages at tiles s 6 NWP ..).
// Inactive rows (state POS = 0xFFFFFFFF) keep their ring rows: the gn page is written row piece by row piece (64 B,
// coalesced) for the active rows only (the host rotates an inactive row's ring by the skipped steps on resume)
template <class C>
FORCE_INLINE void ple2_br() {
    using namespace plg;
    using PP = Pool<C>;
    const uint32_t s = get_arg_val<uint32_t>(C::RT + 0);
    constexpr uint32_t ROW = C::HV * C::NQ * P32;  // one (slot, core) ring page
    constexpr auto rargs = TensorAccessorArgs<C::CT>();
    const auto ring = TensorAccessor(rargs, get_arg_val<uint32_t>(C::RT + 1), ROW);
    constexpr auto sargs = TensorAccessorArgs<rargs.next_compile_time_args_offset()>();
    const auto state = TensorAccessor(sargs, get_arg_val<uint32_t>(C::RT + 7), 64);
    const uint32_t kland = get_arg_val<uint32_t>(C::RT + 2), vland = get_arg_val<uint32_t>(C::RT + 3);
    volatile tt_l1_ptr uint32_t* step =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(C::RT + 4));
    const uint32_t c = step[0] % 9;
    const uint32_t pool = cb_base(C::CB_P);
    // the glue weights -> pool pages W.. (first: the TRISC's o1 needs them; same barrier as the state rows below)
    if constexpr (C::WT_DRAM) {
        constexpr auto wargs = TensorAccessorArgs<sargs.next_compile_time_args_offset()>();
        const auto wts = TensorAccessor(wargs, get_arg_val<uint32_t>(C::RT + 8), P32);
        for (uint32_t j = 0; j < 6 * C::NWP; j++) {
            noc_async_read_page(s * 6 * C::NWP + j, wts, pool + (PP::W + j) * P32);
        }
    }
    // active rows: bit u (rows >= B count as active); the state rows land in the second gn page (unused until o2)
    uint32_t act = 0xFFFFFFFFu;
    // C::PCH > 0 (speculative decoding, doc/SPEC_DESIGN.md 3c): per-row ring slots by POSITION, no step counter. One
    // ring of 18 times per user u = r / PCH: time t lives in slot t % 9 of row u + U * ((t % 18) / 9) (U = B / PCH
    // users; rows U .. 2U - 1 are spare in a chain stack). 18 >= 9 + K: a rejected draft at time t <= pos0 + K never
    // overwrites a time >= pos0 + 1 - 9 that the re-run still reads (a 9-slot ring did: F2 18:55Z). Chains of PCH <= 3
    // rows at consecutive positions never read a time written in the same step (taps t - 3, t - 6, t - 9)
    [[maybe_unused]] uint32_t prow_pos[C::PCH ? C::B : 1];
    {
        const uint32_t sbuf = pool + (PP::GN + 1) * P32;
        for (uint32_t u = 0; u < C::B; u++) {
            noc_async_read_page(u, state, sbuf + u * 64);
        }
        noc_async_read_barrier();
        if constexpr (C::WT_DRAM) {
            cb_reserve_back(C::T_W, 1);
            cb_push_back(C::T_W, 1);
        }
        invalidate_l1_cache();
        for (uint32_t u = 0; u < C::B; u++) {
            const uint32_t pu = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sbuf + u * 64)[1];
            if (pu == 0xFFFFFFFFu) {
                act &= ~(1u << u);
            }
            if constexpr (C::PCH > 0) {
                prow_pos[u] = pu;
            }
        }
    }
    static_assert(C::PCH <= 3, "PLE per-row ring: chains of <= 3 rows (dilation 3)");
    constexpr uint32_t PPR = 64 / C::RB;  // 64-B pieces per row per page (piece i = row i % RB)
    // C::PCH: time t's ring row of row r's user; piece k of page pg -> (page, byte offset)
    constexpr uint32_t PU = C::PCH ? C::B / C::PCH : 1;
    static_assert(C::PCH == 0 || 2 * PU <= C::B, "PLE 18-slot ring: needs 2 ring rows per user");
    [[maybe_unused]] auto head_off = [&](uint32_t r, uint32_t t, uint32_t pg, uint32_t k, uint32_t& hpg) -> uint32_t {
        const uint32_t hr = r / C::PCH + PU * ((t % 18) / 9);
        hpg = (hr / C::RB) * C::NQ + pg % C::NQ;
        return (k * C::RB + hr % C::RB) * 64;
    };
    // taps h[t-9], h[t-6], h[t-3] = slots c, c + 3, c + 6, one flat page at a time (3 pages, 2 buffers)
    for (uint32_t pg = 0; pg < PP::NR; pg++) {
        cb_reserve_back(C::T_H, 1);
        const uint32_t h = pool + (PP::H + 3 * (pg % 2)) * P32;
        if constexpr (C::PCH > 0) {
            // per active row of this page's half: its taps at slots (t + 3 i) % 9 from the head row's pieces
            const uint32_t v = pg / C::NQ;
            for (uint32_t rl = 0; rl < C::RB; rl++) {
                const uint32_t r = v * C::RB + rl;
                if (r >= C::B || !((act >> r) & 1)) {
                    // idle / padding row: zero taps (the counter ring's idle rows read zeros). Stale pool bytes here
                    // were non-finite at RB 8 and spread to every row (F2 U 2 / B 6, 19:50Z)
                    for (uint32_t i = 0; i < 3; i++) {
                        for (uint32_t k = 0; k < PPR; k++) {
                            volatile tt_l1_ptr uint32_t* z =
                                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(h + i * P32 + (k * C::RB + rl) * 64);
                            for (uint32_t w = 0; w < 16; w++) {
                                z[w] = 0;
                            }
                        }
                    }
                    continue;
                }
                for (uint32_t i = 0; i < 3; i++) {
                    const uint32_t tt = prow_pos[r] + 18 - 9 + 3 * i;  // time t - 9 + 3 i (+ 18: no wrap below 0)
                    const uint32_t sl = tt % 9;
                    for (uint32_t k = 0; k < PPR; k++) {
                        uint32_t hpg;
                        const uint32_t off = head_off(r, tt, pg, k, hpg);
                        noc_async_read(ring.get_noc_addr(sl * C::NG + s, hpg * P32 + off),
                                       h + i * P32 + (k * C::RB + rl) * 64, 64);  // fmt: skip
                    }
                }
            }
        } else {
            for (uint32_t i = 0; i < 3; i++) {
                noc_async_read(ring.get_noc_addr(((c + 3 * i) % 9) * C::NG + s, pg * P32), h + i * P32, P32);
            }
        }
        noc_async_read_barrier();
        cb_push_back(C::T_H, 1);
    }
    // key / value landing tiles ([TR, 32] fp32; half v = rows 16 v .. = faces 2 v, 2 v + 1) -> flat
    constexpr uint32_t TRB = C::HV == 1 ? C::TR : 16, STRIDE = 32 * C::TR * 4, HOFF = 16 * 32 * 4;
    qmk::sem_wait_ge(C::K_SEM, get_arg_val<uint32_t>(C::RT + 5));
    for (uint32_t v = 0; v < C::HV; v++) {
        to_flat<TRB, C::RB, STRIDE>(pool + (PP::K + v * C::NQ) * P32, kland + v * HOFF, 4 * C::T);
    }
    noc_async_read_barrier();
    cb_reserve_back(C::T_K, 1);
    cb_push_back(C::T_K, 1);
    if constexpr (C::SUB) {
        qmk::mark(20);
    }
    qmk::sem_wait_ge(C::V_SEM, get_arg_val<uint32_t>(C::RT + 6));
    for (uint32_t v = 0; v < C::HV; v++) {
        to_flat<TRB, C::RB, STRIDE>(pool + (PP::V + v) * P32, vland + v * HOFF, C::T);
    }
    noc_async_read_barrier();
    cb_reserve_back(C::T_V, 1);
    cb_push_back(C::T_V, 1);
    // gn pages (each pushed after its r page) -> ring slot c; after the last: r is final and the pool is free -> DONE
    for (uint32_t pg = 0; pg < PP::NR; pg++) {
        cb_wait_front(C::T_GN, 1);
        const uint32_t src = pool + (PP::GN + pg % 2) * P32;
        constexpr uint32_t RMASK = C::RB >= 32 ? 0xFFFFFFFFu : ((1u << C::RB) - 1);
        const uint32_t rm = (act >> ((pg / C::NQ) * C::RB)) & RMASK;  // this half's rows; piece i = row i % RB
        if constexpr (C::PCH > 0) {
            // per active row: its gn pieces -> slot t % 9 of the head row's pieces
            const uint32_t v = pg / C::NQ;
            for (uint32_t rl = 0; rl < C::RB; rl++) {
                const uint32_t r = v * C::RB + rl;
                if (r >= C::B || !((act >> r) & 1)) {
                    continue;
                }
                const uint32_t sl = prow_pos[r] % 9;
                for (uint32_t k = 0; k < PPR; k++) {
                    uint32_t hpg;
                    const uint32_t off = head_off(r, prow_pos[r], pg, k, hpg);
                    noc_async_write(src + (k * C::RB + rl) * 64, ring.get_noc_addr(sl * C::NG + s, hpg * P32 + off), 64);
                }
            }
        } else if (rm == RMASK) {
            noc_async_write(src, ring.get_noc_addr(c * C::NG + s, pg * P32), P32);
        } else if (rm != 0) {
            for (uint32_t i = 0; i < 64;) {
                if (!((rm >> (i % C::RB)) & 1)) {
                    i++;
                    continue;
                }
                uint32_t j = i + 1;
                while (j < 64 && ((rm >> (j % C::RB)) & 1)) {
                    j++;
                }
                noc_async_write(src + i * 64, ring.get_noc_addr(c * C::NG + s, pg * P32 + i * 64), (j - i) * 64);
                i = j;
            }
        }
        noc_async_writes_flushed();
        cb_pop_front(C::T_GN, 1);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(get_semaphore(C::DONE_SEM)), 1);
    if constexpr (C::SUB) {
        qmk::mark(21);
    }
    step[0] = (c + 1) % 9;
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_NCRISC)
// partials all-gather. C: CB_P, T_PT, T_INB, NG, NI, MP, HV, NQ, SEM_P. Runtime args at RT: s, then NG x (noc x, y)
template <class C>
FORCE_INLINE void ple2_nc() {
    using namespace plg;
    using PP = Pool<C>;
    const uint32_t s = get_arg_val<uint32_t>(C::RT + 0);
    constexpr uint32_t XY = C::RT + 1, MSG = C::MP * 128;
    const uint32_t pool = cb_base(C::CB_P);
    for (uint32_t v = 0; v < C::HV; v++) {
        cb_wait_front(C::T_PT, 1);
        const uint32_t src = pool + (PP::PT + v) * P32;
        const uint32_t inb = pool + (PP::INB + v * C::NI) * P32 + s * MSG;
        for (uint32_t i = 0; i < C::NG; i++) {
            noc_async_write(
                src, get_noc_addr(get_arg_val<uint32_t>(XY + 2 * i), get_arg_val<uint32_t>(XY + 2 * i + 1), inb), MSG);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < C::NG; i++) {
            qmk::sem_inc(get_arg_val<uint32_t>(XY + 2 * i), get_arg_val<uint32_t>(XY + 2 * i + 1), C::SEM_P);
        }
        cb_pop_front(C::T_PT, 1);
    }
    if constexpr (C::SUB) {
        qmk::mark(21);
    }
    for (uint32_t v = 0; v < C::HV; v++) {
        qmk::sem_wait_ge(C::SEM_P, (v + 1) * C::NG);
        cb_reserve_back(C::T_INB, 1);
        cb_push_back(C::T_INB, 1);
    }
    qmk::mark(C::MARK);
}
#endif

// ------------------------------------------------------------------------------------------------------- SFPU
#ifdef TRISC_MATH
#include "sfpi.h"

namespace ckernel::sfpu {

sfpi_inline sfpi::vFloat plg_ror(sfpi::vFloat v) { return sfpi::vFloat(sfpi::subvec_shflror1(v)); }

// sum over the 8 lanes of each lane group, broadcast to all 8 (gr_sfpu.hpp gr_rowsum8)
sfpi_inline sfpi::vFloat plg_rowsum8(sfpi::vFloat v) {
    v = v + plg_ror(v);
    v = v + plg_ror(plg_ror(v));
    const sfpi::vFloat t = plg_ror(plg_ror(v));
    v = v + plg_ror(plg_ror(t));
    return v;
}

sfpi_inline void plg_transp(sfpi::vFloat& a, sfpi::vFloat& b, sfpi::vFloat& c, sfpi::vFloat& d) {
    sfpi::vFloat e = 0.0f, f = 0.0f, g = 0.0f, h = 0.0f;
    sfpi::subvec_transp(a, b, c, d, e, f, g, h);
}

// lane-group sums of the batch rows of RB < 4 in the S pattern (gr_sfpu.hpp gr_fold)
template <int RB>
sfpi_inline sfpi::vFloat plg_fold(sfpi::vFloat v) {
    if constexpr (RB >= 4) {
        return v;
    } else {
        sfpi::vFloat a = v, b = 0.0f, c = 0.0f, d = 0.0f;
        plg_transp(a, b, c, d);
        if constexpr (RB == 2) {
            sfpi::vFloat e = a + c, f = b + d;
            sfpi::vFloat e2 = e, f2 = f;
            plg_transp(e, f, e2, f2);
            return e;
        } else {
            sfpi::vFloat s = (a + b) + (c + d);
            sfpi::vFloat s1 = s, s2 = s, s3 = s;
            plg_transp(s, s1, s2, s3);
            return s;
        }
    }
}

// 1 / sqrt(x), x > 0 normal: bit trick + 3 Newton steps (no programmable constants: sigmoid's stay intact)
sfpi_inline sfpi::vFloat plg_rsqrt(sfpi::vFloat x) {
    const sfpi::vInt i = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(x) >> 1);
    sfpi::vFloat y = sfpi::as<sfpi::vFloat>(sfpi::vInt(0x5f3759df) - i);
    const sfpi::vFloat hx = x * 0.5f;
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    y = y * (1.5f - hx * y * y);
    return y;
}

template <int RB>
constexpr int plg_kc() {
    return RB >= 4 ? RB / 4 : 1;
}
// weight plane of data plane p of data page Q (within the weight's page wpage(Q), see plg_wpage)
template <int RB, int Q>
constexpr int plg_wpl(int p) {
    if constexpr (RB >= 4) {
        return (128 * Q / RB) % 32 + 2 * ((4 * (p / 2)) / RB) + p % 2;
    } else {
        return p;
    }
}

// cv0 = w0 h9 + w1 h6 + w2 h3. slots 0..2 = taps (page Q), 3..5 = w0..w2 (their page of Q). Out: slot 0
template <int RB, int T, int Q>
inline void plg_o1() {
    constexpr int NPL = 4 * T * RB - 32 * Q < 32 ? 4 * T * RB - 32 * Q : 32;
#pragma GCC unroll 32
    for (int p = 0; p < NPL; p++) {
        const int w = plg_wpl<RB, Q>(p);
        sfpi::vFloat x = sfpi::dst_reg[p];
        sfpi::vFloat y = sfpi::dst_reg[96 + w];
        sfpi::vFloat acc = x * y;
        x = sfpi::dst_reg[32 + p];
        y = sfpi::dst_reg[128 + w];
        acc = acc + x * y;
        x = sfpi::dst_reg[64 + p];
        y = sfpi::dst_reg[160 + w];
        sfpi::dst_reg[p] = acc + x * y;
    }
}

// partials of data page Q: slot 0 = r, 1 = k, 2 = wkq (its page), 3 = value (half page 0), 4 = masks, 5 = the
// running partials (ACC). Out: slot 6 planes [0, MP): quantity qn (A, D, Q, V) vector v at plane qn NP + v / 8,
// lane-in-group v % 8
template <int RB, int T, int Q, int ACC>
inline void plg_part() {
    constexpr int TP = T * RB, KC = plg_kc<RB>(), NV = 4 * KC, NP = (NV + 7) / 8, MP = 4 * NP;
    constexpr int B0 = 32 * Q / TP, B1 = (32 * (Q + 1) / TP) < 4 ? 32 * (Q + 1) / TP : 4;
#pragma GCC unroll 8
    for (int j = 0; j < MP; j++) {
        if constexpr (ACC) {
            const sfpi::vFloat a = sfpi::dst_reg[160 + j];
            sfpi::dst_reg[192 + j] = a;
        } else {
            sfpi::dst_reg[192 + j] = 0.0f;
        }
    }
#pragma GCC unroll 4
    for (int b = B0; b < B1; b++) {
#pragma GCC unroll 4
        for (int k = 0; k < KC; k++) {
            const int v = b * KC + k;
            // one quantity at a time (the SFPU has 8 LREGs)
#pragma GCC unroll 4
            for (int qn = 0; qn < 4; qn++) {
                sfpi::vFloat acc = 0.0f;
#pragma GCC unroll 16
                for (int q = k; q < TP / 2; q += KC) {
#pragma GCC unroll 2
                    for (int e = 0; e < 2; e++) {
                        const int g = TP * b + 2 * q + e - 32 * Q;  // plane in this page
                        if (qn == 0) {
                            const sfpi::vFloat kk = sfpi::dst_reg[32 + g];
                            acc = acc + kk * kk;
                        } else if (qn == 1) {
                            const sfpi::vFloat kk = sfpi::dst_reg[32 + g];
                            const sfpi::vFloat r = sfpi::dst_reg[g];
                            const sfpi::vFloat kr = kk * r;
                            const sfpi::vFloat w = sfpi::dst_reg[64 + plg_wpl<RB, Q>(g)];
                            acc = acc + kr * w;
                        } else if (qn == 2) {
                            const sfpi::vFloat r = sfpi::dst_reg[g];
                            acc = acc + r * r;
                        } else {
                            const sfpi::vFloat vv = sfpi::dst_reg[96 + 2 * q + e];
                            acc = acc + vv * vv;
                        }
                    }
                }
                acc = plg_rowsum8(acc);
                // the rotation sums differ in order per lane: take lane 0's (exact broadcast of it, then lane v % 8)
                // for every vector, so every batch row gets the same bits
                const sfpi::vFloat m0 = sfpi::dst_reg[128];
                acc = plg_rowsum8(acc * m0);
                const sfpi::vFloat m = sfpi::dst_reg[128 + v % 8];
                const int o = 192 + qn * NP + v / 8;
                const sfpi::vFloat t = sfpi::dst_reg[o];
                sfpi::dst_reg[o] = t + acc * m;
            }
        }
    }
}

// inbox sum of cores [C0, C0 + NC) (their messages at slot 0 plane (s - C0) MP) + slot 4 (ACC). Out: slot 5 [0, MP)
template <int MP, int NC, int ACC>
inline void plg_total() {
#pragma GCC unroll 8
    for (int j = 0; j < MP; j++) {
        sfpi::vFloat t = sfpi::dst_reg[j];
#pragma GCC unroll 16
        for (int s = 1; s < NC; s++) {
            const sfpi::vFloat u = sfpi::dst_reg[s * MP + j];
            t = t + u;
        }
        if constexpr (ACC) {
            const sfpi::vFloat a = sfpi::dst_reg[128 + j];
            t = a + t;
        }
        sfpi::dst_reg[160 + j] = t;
    }
}

// gate from the totals (slot 5) and masks (slot 6): S vectors A, D -> slot 4 planes v, 16 + v; Q, V -> slot 3 planes
// v, 16 + v; then per v: slot 7 plane v = s, plane 16 + v = a; slot 6 plane v = the gate. Needs sigmoid_tile_init.
template <int RB, uint32_t INV_H_BITS, uint32_t EPS_BITS>
inline void plg_gate() {
    constexpr int KC = plg_kc<RB>(), NV = 4 * KC, NP = (NV + 7) / 8;
#pragma GCC unroll 16
    for (int v = 0; v < NV; v++) {
        constexpr int od[4] = {128, 128 + 16, 96, 96 + 16};  // A, D, Q, V
#pragma GCC unroll 4
        for (int qn = 0; qn < 4; qn++) {
            const sfpi::vFloat m = sfpi::dst_reg[192 + v % 8];
            const sfpi::vFloat x = sfpi::dst_reg[160 + qn * NP + v / 8];
            sfpi::dst_reg[od[qn] + v] = plg_fold<RB>(plg_rowsum8(x * m));
        }
    }
    const float inv_h = __builtin_bit_cast(float, INV_H_BITS);
    const float eps = __builtin_bit_cast(float, EPS_BITS);
#pragma GCC unroll 1
    for (int v = 0; v < NV; v++) {  // intermediates through DST (8 LREGs)
        sfpi::vFloat t = sfpi::dst_reg[128];
        sfpi::dst_reg[128] = plg_rsqrt(t * inv_h + eps);
        t = sfpi::dst_reg[96];
        sfpi::dst_reg[96] = plg_rsqrt(t * inv_h + eps);
        sfpi::vFloat g = sfpi::dst_reg[128 + 16];
        t = sfpi::dst_reg[128];
        g = g * t;
        t = sfpi::dst_reg[96];
        g = g * t * 0.022097086912079608f;
        sfpi::dst_reg[192] = g;
        const sfpi::vFloat ag = sfpi::abs(g);
        sfpi::vFloat sq = ag * plg_rsqrt(ag);
        v_if(ag < 1e-6f) { sq = 0.001f; }
        v_endif;
        g = sfpi::dst_reg[192];
        v_if(g < 0.0f) { sq = -sq; }
        v_endif;
        v_if(g == 0.0f) { sq = 0.0f; }
        v_endif;
        sfpi::dst_reg[192] = sq;
        const sfpi::vFloat sg = _sfpu_sigmoid_<true>(sq);
        sfpi::dst_reg[224] = sg;
        t = sfpi::dst_reg[96 + 16];
        t = sg * sg * t * inv_h + eps;
        t = plg_rsqrt(t);
        const sfpi::vFloat sg2 = sfpi::dst_reg[224];
        sfpi::dst_reg[224 + 16] = sg2 * t;
        sfpi::dst_reg++;
    }
}

// out of data page Q: slot 0 = r, 1 = value (half page 0), 2 = S (s planes v, a planes 16 + v), 3 = cv0, 4 = 1 + wc,
// 5 = w3 (their page of Q). Out: slot 0 = r + v s + silu(cv), slot 6 = gn. Slot 7: cv (scratch). Needs
// sigmoid_tile_init.
template <int RB, int T, int Q, int SIGF>
inline void plg_o2() {
    constexpr int TP = T * RB, KC = plg_kc<RB>();
    constexpr int NPL = 4 * TP - 32 * Q < 32 ? 4 * TP - 32 * Q : 32;
#pragma GCC unroll 32
    for (int p = 0; p < NPL; p++) {
        const int g = 32 * Q + p, b = g / TP, gp = g - TP * b, v = b * KC + (gp / 2) % KC;
        const int w = plg_wpl<RB, Q>(p);
        sfpi::vFloat val = sfpi::dst_reg[32 + gp];
        sfpi::vFloat t = sfpi::dst_reg[128 + w];
        t = val * t;
        sfpi::vFloat u = sfpi::dst_reg[64 + 16 + v];
        t = t * u;  // gn
        sfpi::dst_reg[192 + p] = t;
        u = sfpi::dst_reg[160 + w];
        t = u * t;
        u = sfpi::dst_reg[96 + p];
        sfpi::dst_reg[224 + p] = u + t;  // cv
        t = sfpi::dst_reg[64 + v];
        u = sfpi::dst_reg[p];
        sfpi::dst_reg[p] = u + val * t;
    }
#pragma GCC unroll 1
    for (int p = 0; p < NPL; p++) {
        const sfpi::vFloat cv = sfpi::dst_reg[224];
        const sfpi::vFloat r = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = r + cv * _sfpu_sigmoid_ < SIGF == 0 > (cv);  // SIGF: bf16-accurate exp, 1 Newton step
        sfpi::dst_reg++;
    }
}

}  // namespace ckernel::sfpu
#endif  // TRISC_MATH

#if defined(COMPILE_FOR_TRISC)
namespace plg {
ALWI void copy(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}
// every CB of this stage is fp32 [32, 32]: one unpacker init per acquire, then plain copies
ALWI void copy_first(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    copy_tile(cb, i, d);
}
ALWI void copy_more(uint32_t cb, uint32_t i, uint32_t d) { copy_tile(cb, i, d); }
ALWI void pack_to(uint32_t cb, uint32_t d) {
    pack_reconfig_data_format(cb);
    pack_tile(d, cb);
}
// into pool page i (the pool's write pointer sits at its base: reserved and pushed whole once)
ALWI void pack_at(uint32_t cb, uint32_t d, uint32_t i) {
    pack_reconfig_data_format(cb);
    pack_tile<true>(d, cb, i);
}
template <int RB>
constexpr uint32_t wpage(uint32_t q) {
    return RB >= 4 ? 4 * q / RB : q;
}
}  // namespace plg
#define PLG_SFPU(FN, TARGS) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, TARGS, 0, VectorMode::RC_custom)))

namespace plg {
template <class C, int Q>
ALWI void o1_pages(uint32_t v) {
    if constexpr (Q < C::NQ) {
        using PP = Pool<C>;
        constexpr uint32_t WP = wpage<C::RB>(Q);
        const uint32_t pg = v * C::NQ + Q, h = PP::H + 3 * (pg % 2);
        tile_regs_acquire();
        cb_wait_front(C::T_H, 1);
        copy_first(C::CB_P, h, 0);
        copy_more(C::CB_P, h + 1, 1);
        copy_more(C::CB_P, h + 2, 2);
        copy_more(wcb<C>(), woff<C>() + 2 * C::NWP + WP, 3);
        copy_more(wcb<C>(), woff<C>() + 3 * C::NWP + WP, 4);
        copy_more(wcb<C>(), woff<C>() + 4 * C::NWP + WP, 5);
        MATH((SFPU_UNARY_INIT(unused)));
        PLG_SFPU(plg_o1, (C::RB, C::T, Q));
        tile_regs_commit();
        cb_pop_front(C::T_H, 1);
        tile_regs_wait();
        pack_at(C::CB_P, 0, PP::CV + pg);
        tile_regs_release();
        o1_pages<C, Q + 1>(v);
    }
}
template <class C, int Q>
ALWI void part_pages(uint32_t v) {
    if constexpr (Q < C::NQ) {
        using PP = Pool<C>;
        constexpr uint32_t WP = wpage<C::RB>(Q);
        tile_regs_acquire();
        copy_first(C::CB_R, v * C::NQ + Q, 0);
        copy_more(C::CB_P, PP::K + v * C::NQ + Q, 1);
        copy_more(wcb<C>(), woff<C>() + WP, 2);
        copy_more(C::CB_P, PP::V + v, 3);
        copy_more(C::CB_MM, 0, 4);
        if constexpr (Q > 0) {
            cb_wait_front(C::CB_PA, 1);
            copy_more(C::CB_PA, 0, 5);
            cb_pop_front(C::CB_PA, 1);
        }
        MATH((SFPU_UNARY_INIT(unused)));
        PLG_SFPU(plg_part, (C::RB, C::T, Q, (Q > 0 ? 1 : 0)));
        tile_regs_commit();
        if constexpr (Q + 1 == C::NQ) {  // the message -> pool PT + v, token to the NCRISC
            cb_reserve_back(C::T_PT, 1);
            tile_regs_wait();
            pack_at(C::CB_P, 6, PP::PT + v);
            tile_regs_release();
            cb_push_back(C::T_PT, 1);
        } else {
            cb_reserve_back(C::CB_PA, 1);
            tile_regs_wait();
            pack_to(C::CB_PA, 6);
            tile_regs_release();
            cb_push_back(C::CB_PA, 1);
        }
        part_pages<C, Q + 1>(v);
    }
}
// inbox batches of 4 pages (cores C0 ..): the last one goes on to the gate
template <class C, int P0>
ALWI void gate_batches(uint32_t v) {
    using PP = Pool<C>;
    constexpr int NB = C::NI - P0 < 4 ? C::NI - P0 : 4, CPP = 32 / C::MP;
    constexpr bool LAST = P0 + NB == C::NI;
    tile_regs_acquire();
    reconfig_data_format_srca(C::CB_P);
    copy_init(C::CB_P);
    for (int i = 0; i < NB; i++) {
        copy_tile(C::CB_P, PP::INB + v * C::NI + P0 + i, i);
    }
    if constexpr (P0 > 0) {
        cb_wait_front(C::CB_TT, 1);
        copy_tile(C::CB_TT, 0, 4);
        cb_pop_front(C::CB_TT, 1);
    }
    MATH((SFPU_UNARY_INIT(unused)));
    PLG_SFPU(plg_total, (C::MP, NB * CPP, (P0 > 0 ? 1 : 0)));
    if constexpr (LAST) {
        copy(C::CB_MM, 0, 6);
        sigmoid_tile_init();
        PLG_SFPU(plg_gate, (C::RB, C::INV_H, C::EPS_BITS));
        tile_regs_commit();
        cb_reserve_back(C::CB_S, 1);
        if constexpr (C::GD_ON) {
            cb_reserve_back(C::CB_GD, 1);
        }
        tile_regs_wait();
        pack_to(C::CB_S, 7);
        if constexpr (C::GD_ON) {
            pack_to(C::CB_GD, 6);
        }
        tile_regs_release();
        cb_push_back(C::CB_S, 1);
        if constexpr (C::GD_ON) {
            cb_push_back(C::CB_GD, 1);
        }
    } else {
        tile_regs_commit();
        cb_reserve_back(C::CB_TT, 1);
        tile_regs_wait();
        pack_to(C::CB_TT, 5);
        tile_regs_release();
        cb_push_back(C::CB_TT, 1);
        gate_batches<C, P0 + 4>(v);
    }
}
template <class C, int Q>
ALWI void o2_pages(uint32_t v) {
    if constexpr (Q < C::NQ) {
        using PP = Pool<C>;
        constexpr uint32_t WP = wpage<C::RB>(Q);
        const uint32_t pg = v * C::NQ + Q;
        tile_regs_acquire();
        copy_first(C::CB_R, 0, 0);
        copy_more(C::CB_P, PP::V + v, 1);
        copy_more(C::CB_S, 0, 2);
        copy_more(C::CB_P, PP::CV + pg, 3);
        copy_more(wcb<C>(), woff<C>() + C::NWP + WP, 4);
        copy_more(wcb<C>(), woff<C>() + 5 * C::NWP + WP, 5);
        sigmoid_tile_init();
        PLG_SFPU(plg_o2, (C::RB, C::T, Q, C::SIGF));
        tile_regs_commit();
        cb_pop_front(C::CB_R, 1);
        cb_reserve_back(C::CB_R, 1);
        cb_reserve_back(C::T_GN, 1);  // the gn slot pg % 2 is free once the BRISC popped its token
        tile_regs_wait();
        pack_to(C::CB_R, 0);
        pack_at(C::CB_P, 6, PP::GN + pg % 2);
        tile_regs_release();
        cb_push_back(C::CB_R, 1);
        cb_push_back(C::T_GN, 1);
        o2_pages<C, Q + 1>(v);
    }
}
}  // namespace plg

// C: CB_R, CB_MM, CB_P (pool, PCAP pages), CB_PA, CB_TT, CB_S, CB_GD (GD_ON: the gate debug tensor bound), tokens
// T_W, T_H, T_K, T_V, T_PT, T_INB, T_GN, RB, T, NQ, HV, NWP, NI, MP, INV_H, EPS_BITS, SIGF, SUB
template <class C>
FORCE_INLINE void ple2_tr() {
    using namespace plg;
    constexpr uint32_t NR = C::HV * C::NQ;
    static_assert(Pool<C>::N <= C::PCAP, "pool");
    // the persistent CBs (r in place: this stage's own index on stream.r; GR's index keeps its own counters) and the
    // pool (addressed by page: its pointers stay at its base)
    cb_reserve_back(C::CB_R, NR);
    cb_push_back(C::CB_R, NR);
    if constexpr (!C::WT_DRAM) {
        cb_reserve_back(C::CB_W, 6 * C::NWP);
        cb_push_back(C::CB_W, 6 * C::NWP);
    }
    cb_reserve_back(C::CB_MM, 1);
    cb_push_back(C::CB_MM, 1);
    cb_reserve_back(C::CB_P, C::PCAP);
    cb_push_back(C::CB_P, C::PCAP);
    cb_wait_front(C::CB_R, NR);
    if constexpr (!C::WT_DRAM) {
        cb_wait_front(C::CB_W, 6 * C::NWP);
    }
    cb_wait_front(C::CB_MM, 1);
    cb_wait_front(C::CB_P, C::PCAP);
    // cv0 from the taps (before the projections land); the weights are in the pool once T_W arrives
    if constexpr (C::WT_DRAM) {
        cb_wait_front(C::T_W, 1);
        cb_pop_front(C::T_W, 1);
    }
    for (uint32_t v = 0; v < C::HV; v++) {
        o1_pages<C, 0>(v);
    }
    if constexpr (C::SUB) {
        qmk::mark(20);
    }
    // partials -> pool PT (one page per half; the NCRISC all-gathers them)
    cb_wait_front(C::T_K, 1);
    cb_wait_front(C::T_V, 1);
    for (uint32_t v = 0; v < C::HV; v++) {
        part_pages<C, 0>(v);
    }
    cb_pop_front(C::T_K, 1);
    if constexpr (C::SUB) {
        qmk::mark(21);
    }
    for (uint32_t v = 0; v < C::HV; v++) {
        cb_wait_front(C::T_INB, 1);
        gate_batches<C, 0>(v);
        cb_pop_front(C::T_INB, 1);
        if constexpr (C::SUB) {
            qmk::mark(22);
        }
        o2_pages<C, 0>(v);
        cb_pop_front(C::CB_S, 1);
        if constexpr (C::SUB) {
            qmk::mark(23);
        }
    }
    cb_pop_front(C::T_V, 1);
    qmk::mark(C::MARK);
}
#endif  // TRISC
