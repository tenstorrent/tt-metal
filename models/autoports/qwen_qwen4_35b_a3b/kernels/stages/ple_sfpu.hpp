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
// Weights (one tensor-backed CB, 6 x NWP pages, order wkq, 1 + wc, w0, w1, w2, w3) are flat with RW = min(RB, 4)
// replicated rows: for RB >= 4 a plane pair of data (4 rows of one (chunk, face)) maps to one weight plane pair.
#pragma once

#include <cstdint>

namespace plg {
constexpr uint32_t P32 = 4096;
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
// ring taps, landing tiles -> flat, gn -> ring, r final -> DONE_SEM, step counter. C: CB_H, CB_K, CB_V, CB_GN, NG, T,
// RB, NQ, HV, TR, K_SEM, V_SEM, DONE_SEM, CT (ring accessor). Runtime args at RT: s, ring, kland, vland, step word
// address, K target, V target
template <class C>
FORCE_INLINE void ple2_br() {
    using namespace plg;
    const uint32_t s = get_arg_val<uint32_t>(C::RT + 0);
    constexpr uint32_t ROW = C::HV * C::NQ * P32;  // one (slot, core) ring page
    constexpr auto rargs = TensorAccessorArgs<C::CT>();
    const auto ring = TensorAccessor(rargs, get_arg_val<uint32_t>(C::RT + 1), ROW);
    const uint32_t kland = get_arg_val<uint32_t>(C::RT + 2), vland = get_arg_val<uint32_t>(C::RT + 3);
    volatile tt_l1_ptr uint32_t* step =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(C::RT + 4));
    const uint32_t c = step[0] % 9;
    // taps h[t-9], h[t-6], h[t-3] = slots c, c + 3, c + 6
    // streamed per flat page (3 pages: the TRISC's o1 consumes them as they come)
    for (uint32_t pg = 0; pg < C::HV * C::NQ; pg++) {
        cb_reserve_back(C::CB_H, 3);
        const uint32_t h = get_write_ptr(C::CB_H);
        for (uint32_t i = 0; i < 3; i++) {
            noc_async_read(ring.get_noc_addr(((c + 3 * i) % 9) * C::NG + s, pg * P32), h + i * P32, P32);
        }
        noc_async_read_barrier();
        cb_push_back(C::CB_H, 3);
    }
    // key / value landing tiles ([TR, 32] fp32; half v = rows 16 v .. = faces 2 v, 2 v + 1) -> flat
    constexpr uint32_t TRB = C::HV == 1 ? C::TR : 16, STRIDE = 32 * C::TR * 4, HOFF = 16 * 32 * 4;
    qmk::sem_wait_ge(C::K_SEM, get_arg_val<uint32_t>(C::RT + 5));
    cb_reserve_back(C::CB_K, C::HV * C::NQ);
    const uint32_t kd = get_write_ptr(C::CB_K);
    for (uint32_t v = 0; v < C::HV; v++) {
        to_flat<TRB, C::RB, STRIDE>(kd + v * C::NQ * P32, kland + v * HOFF, 4 * C::T);
    }
    noc_async_read_barrier();
    cb_push_back(C::CB_K, C::HV * C::NQ);
    if constexpr (C::SUB) {
        qmk::mark(20);
    }
    qmk::sem_wait_ge(C::V_SEM, get_arg_val<uint32_t>(C::RT + 6));
    cb_reserve_back(C::CB_V, C::HV);
    const uint32_t vd = get_write_ptr(C::CB_V);
    for (uint32_t v = 0; v < C::HV; v++) {
        to_flat<TRB, C::RB, STRIDE>(vd + v * P32, vland + v * HOFF, C::T);
    }
    noc_async_read_barrier();
    cb_push_back(C::CB_V, C::HV);
    // gn pages (each pushed after its r page): the last one -> r is final -> DONE; each -> ring slot c
    for (uint32_t pg = 0; pg < C::HV * C::NQ; pg++) {
        cb_wait_front(C::CB_GN, 1);
        if (pg + 1 == C::HV * C::NQ) {
            noc_semaphore_inc(get_noc_addr(get_semaphore(C::DONE_SEM)), 1);
            if constexpr (C::SUB) {
                qmk::mark(21);
            }
        }
        noc_async_write(get_read_ptr(C::CB_GN), ring.get_noc_addr(c * C::NG + s, pg * P32), P32);
        noc_async_writes_flushed();
        cb_pop_front(C::CB_GN, 1);
    }
    noc_async_write_barrier();
    step[0] = (c + 1) % 9;
    qmk::mark(C::MARK);
}
#endif

#if defined(COMPILE_FOR_NCRISC)
// partials all-gather. C: CB_PT, CB_INB, NG, NI, MP, HV, SEM_P. Runtime args at RT: s, then NG x (noc x, y)
template <class C>
FORCE_INLINE void ple2_nc() {
    using namespace plg;
    const uint32_t s = get_arg_val<uint32_t>(C::RT + 0);
    constexpr uint32_t XY = C::RT + 1, MSG = C::MP * 128;
    for (uint32_t v = 0; v < C::HV; v++) {
        cb_wait_front(C::CB_PT, 1);
        const uint32_t src = get_read_ptr(C::CB_PT);
        const uint32_t inb = cb_base(C::CB_INB) + v * C::NI * P32 + s * MSG;
        for (uint32_t i = 0; i < C::NG; i++) {
            noc_async_write(
                src, get_noc_addr(get_arg_val<uint32_t>(XY + 2 * i), get_arg_val<uint32_t>(XY + 2 * i + 1), inb), MSG);
        }
        noc_async_write_barrier();
        for (uint32_t i = 0; i < C::NG; i++) {
            qmk::sem_inc(get_arg_val<uint32_t>(XY + 2 * i), get_arg_val<uint32_t>(XY + 2 * i + 1), C::SEM_P);
        }
        cb_pop_front(C::CB_PT, 1);
    }
    if constexpr (C::SUB) {
        qmk::mark(21);
    }
    for (uint32_t v = 0; v < C::HV; v++) {
        qmk::sem_wait_ge(C::SEM_P, (v + 1) * C::NG);
        cb_reserve_back(C::CB_INB, C::NI);
        cb_push_back(C::CB_INB, C::NI);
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
        constexpr uint32_t WP = wpage<C::RB>(Q);
        tile_regs_acquire();
        cb_wait_front(C::CB_H, 3);
        copy_first(C::CB_H, 0, 0);
        copy_more(C::CB_H, 1, 1);
        copy_more(C::CB_H, 2, 2);
        copy_more(C::CB_W, 2 * C::NWP + WP, 3);
        copy_more(C::CB_W, 3 * C::NWP + WP, 4);
        copy_more(C::CB_W, 4 * C::NWP + WP, 5);
        MATH((SFPU_UNARY_INIT(unused)));
        PLG_SFPU(plg_o1, (C::RB, C::T, Q));
        tile_regs_commit();
        cb_pop_front(C::CB_H, 3);
        cb_reserve_back(C::CB_CV, 1);
        tile_regs_wait();
        pack_to(C::CB_CV, 0);
        tile_regs_release();
        cb_push_back(C::CB_CV, 1);
        o1_pages<C, Q + 1>(v);
    }
}
template <class C, int Q>
ALWI void part_pages(uint32_t v) {
    if constexpr (Q < C::NQ) {
        constexpr uint32_t WP = wpage<C::RB>(Q);
        tile_regs_acquire();
        copy_first(C::CB_R, v * C::NQ + Q, 0);
        copy_more(C::CB_K, v * C::NQ + Q, 1);
        copy_more(C::CB_W, WP, 2);
        copy_more(C::CB_V, v, 3);
        copy_more(C::CB_MM, 0, 4);
        if constexpr (Q > 0) {
            cb_wait_front(C::CB_PA, 1);
            copy_more(C::CB_PA, 0, 5);
            cb_pop_front(C::CB_PA, 1);
        }
        MATH((SFPU_UNARY_INIT(unused)));
        PLG_SFPU(plg_part, (C::RB, C::T, Q, (Q > 0 ? 1 : 0)));
        tile_regs_commit();
        constexpr uint32_t out = Q + 1 == C::NQ ? C::CB_PT : C::CB_PA;
        cb_reserve_back(out, 1);
        tile_regs_wait();
        pack_to(out, 6);
        tile_regs_release();
        cb_push_back(out, 1);
        part_pages<C, Q + 1>(v);
    }
}
// inbox batches of 4 pages (cores C0 ..): the last one goes on to the gate
template <class C, int P0>
ALWI void gate_batches() {
    constexpr int NB = C::NI - P0 < 4 ? C::NI - P0 : 4, CPP = 32 / C::MP;
    constexpr bool LAST = P0 + NB == C::NI;
    tile_regs_acquire();
    reconfig_data_format_srca(C::CB_INB);
    copy_init(C::CB_INB);
    for (int i = 0; i < NB; i++) {
        copy_tile(C::CB_INB, P0 + i, i);
    }
    if constexpr (P0 > 0) {
        cb_wait_front(C::CB_TT, 1);
        copy(C::CB_TT, 0, 4);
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
        cb_reserve_back(C::CB_GD, 1);
        tile_regs_wait();
        pack_to(C::CB_S, 7);
        pack_to(C::CB_GD, 6);
        tile_regs_release();
        cb_push_back(C::CB_S, 1);
        cb_push_back(C::CB_GD, 1);
    } else {
        tile_regs_commit();
        cb_reserve_back(C::CB_TT, 1);
        tile_regs_wait();
        pack_to(C::CB_TT, 5);
        tile_regs_release();
        cb_push_back(C::CB_TT, 1);
        gate_batches<C, P0 + 4>();
    }
}
template <class C, int Q>
ALWI void o2_pages(uint32_t v) {
    if constexpr (Q < C::NQ) {
        constexpr uint32_t WP = wpage<C::RB>(Q);
        tile_regs_acquire();
        copy_first(C::CB_R, 0, 0);
        copy_more(C::CB_V, v, 1);
        copy_more(C::CB_S, 0, 2);
        copy_more(C::CB_CV, 0, 3);
        copy_more(C::CB_W, C::NWP + WP, 4);
        copy_more(C::CB_W, 5 * C::NWP + WP, 5);
        sigmoid_tile_init();
        PLG_SFPU(plg_o2, (C::RB, C::T, Q, C::SIGF));
        tile_regs_commit();
        cb_pop_front(C::CB_R, 1);
        cb_pop_front(C::CB_CV, 1);
        cb_reserve_back(C::CB_R, 1);
        cb_reserve_back(C::CB_GN, 1);
        tile_regs_wait();
        pack_to(C::CB_R, 0);
        pack_to(C::CB_GN, 6);
        tile_regs_release();
        cb_push_back(C::CB_R, 1);
        cb_push_back(C::CB_GN, 1);
        o2_pages<C, Q + 1>(v);
    }
}
}  // namespace plg

// C: CB_R, CB_W, CB_MM, CB_H, CB_K, CB_V, CB_CV, CB_PA, CB_PT, CB_INB, CB_TT, CB_S, CB_GD, CB_GN, RB, T, NQ, HV, NWP,
// NI, MP, INV_H, EPS_BITS
template <class C>
FORCE_INLINE void ple2_tr() {
    using namespace plg;
    constexpr uint32_t NR = C::HV * C::NQ;
    // the persistent CBs (r in place: this stage's own index on stream.r; GR's index keeps its own counters)
    cb_reserve_back(C::CB_R, NR);
    cb_push_back(C::CB_R, NR);
    cb_reserve_back(C::CB_W, 6 * C::NWP);
    cb_push_back(C::CB_W, 6 * C::NWP);
    cb_reserve_back(C::CB_MM, 1);
    cb_push_back(C::CB_MM, 1);
    cb_wait_front(C::CB_R, NR);
    cb_wait_front(C::CB_W, 6 * C::NWP);
    cb_wait_front(C::CB_MM, 1);
    // cv0 from the taps (before the projections land)
    for (uint32_t v = 0; v < C::HV; v++) {
        o1_pages<C, 0>(v);
    }
    if constexpr (C::SUB) {
        qmk::mark(20);
    }
    // partials -> CB_PT (one page per half; the NCRISC all-gathers them)
    cb_wait_front(C::CB_K, NR);
    cb_wait_front(C::CB_V, C::HV);
    for (uint32_t v = 0; v < C::HV; v++) {
        part_pages<C, 0>(v);
    }
    cb_pop_front(C::CB_K, NR);
    if constexpr (C::SUB) {
        qmk::mark(21);
    }
    for (uint32_t v = 0; v < C::HV; v++) {
        cb_wait_front(C::CB_INB, C::NI);
        gate_batches<C, 0>();
        cb_pop_front(C::CB_INB, C::NI);
        if constexpr (C::SUB) {
            qmk::mark(22);
        }
        cb_wait_front(C::CB_CV, C::NQ);
        o2_pages<C, 0>(v);
        cb_pop_front(C::CB_S, 1);
        if constexpr (C::SUB) {
            qmk::mark(23);
        }
    }
    cb_pop_front(C::CB_V, C::HV);
    qmk::mark(C::MARK);
}
#endif  // TRISC
