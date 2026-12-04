// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Gated residual (GR) glue stages of the fused decode layer (tt/mk/gr_stage.py; builder-only, uses qmk::).
// The residual stream r [B, 4 x 2048] fp32 lives in L1 on NG glue cores ("gr" role): core s owns, of every branch b
// (= 2048-column group), the T = 64 / NG column tiles s T .. s T + T - 1 (chunks j = b T + t), in the FLAT layout of
// gr_sfpu.hpp: RB = batch rows rounded up to a power of 2, chunk j = a tiny [RB, 32] tile (32 RB values), chunks back
// to back in NQ [32, 32] fp32 pages (CB_R, persistent tensor). All glue math is fp32 SFPU on the flat layout, so its
// cost scales with RB, not with 32 rows. The matvecs exchange [TRB, 32] tiles (TRB = the builder's tile rows >= RB):
// the data movers convert (to_flat / from_flat: two face-row copies per tile, one bulk copy when TRB == RB).
//
// One GR read + write (Qwen4MoeTextGatedResidual):
//   gr_norm   per-core sums of r^2 per (branch, batch row), packed into one plane per 8 values, all-gathered over the
//             NG cores (inbox slot s, semaphore SEM_P; every core sums them in the same order), rsqrt(. / 2048 + eps)
//             -> S vectors; n = r (1 + w) S (fp32 kept: CB_NF; bf16: CB_NB) -> multicast straight into the readers'
//             x landing buffer (tiles b 64 + s T + t); the leader (core 0) sets the x epoch once all NG are in (SEM_F)
//   [Matvec W_down | W_inj (8192 -> 256 + 4) -> core 0: d tiles 0..8; every other core: tile 8 (same offset)]
//   gr_mid    every core: c = 2 sigmoid(inj / 4) as S vectors (CB_C, kept for the write); cores s < 8 (has_h):
//             h chunk s = silu(d[:, 32 s : 32 s + 32] / 4) bf16 -> gathered on the leader -> x landing tiles 0..7
//   [Matvec W_up (256 -> 8192, columns core-major) -> core s gets its 4 T tiles, SEM_U]
//   gr_x      x = mean_b sigmoid(u_b) n_b -> multicast into x landing tiles s T + t; leader sets the epoch
//   gr_write  r_b += c_b * y (y: the all-reduce's packed result on this core: tile n at n V, B face-0 rows then B
//             face-1 rows (V = 64 B); this core's tiles s T + t)
// Every wait is on a cumulative semaphore target given by the builder (never reset).
#pragma once

#include <cstdint>

namespace gr {
constexpr uint32_t P32 = 4096, P16 = 2048;  // [32, 32] fp32 / bf16 pages
}  // namespace gr

// ------------------------------------------------------------------------------------------------- data movement
// Shared runtime args (every gr_* call, at C::RT): 0 s, 1 has_h, 2 leader x, 3 leader y, 4 .. 4 + 2 NG: the NG glue
// cores' NoC (x, y), then NRECT x (x0, y0, x1, y1, cores, risc) of the reader rectangles (NoC coordinates; risc 1:
// this core's NCRISC / NOC 1 multicasts to it (not east of the core), 0: BRISC / NOC 0 (east): each NoC's direct
// direction, as matvec.Bcast "split" - a NOC 1 multicast to the east wraps the torus through the readers' traffic).
// Feeds (gather to the leader): every glue core writes its rows of the feed (the RB valid rows of each landing
// tile, from its flat CB) into the leader's gather buffer CB_G (landing-tile layout, same address on every glue core),
// then incs the leader's SEM_F; the leader's NCRISC (NOC 1, west rectangles) and BRISC (NOC 0, east) each wait for
// all of them, multicast the buffer to their rectangles and set the x epoch there: one multicast per rectangle per
// feed (16 concurrent multicasters into the readers, which stream weights meanwhile, took 10-40 us per feed).
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
namespace gr {
FORCE_INLINE uint32_t cb_base(uint32_t cb) {
    return get_local_cb_interface(cb).fifo_limit - get_local_cb_interface(cb).fifo_size;
}
template <class C>
FORCE_INLINE uint32_t arg(uint32_t i) {
    return get_arg_val<uint32_t>(C::RT + i);
}
template <class C>
FORCE_INLINE uint64_t core_addr(uint32_t i, uint32_t addr) {
    return get_noc_addr(arg<C>(4 + 2 * i), arg<C>(5 + 2 * i), addr);
}
template <class C>
FORCE_INLINE uint64_t leader_addr(uint32_t addr) {
    return get_noc_addr(arg<C>(2), arg<C>(3), addr);
}
FORCE_INLINE void local_copy(uint32_t dst, uint32_t src, uint32_t bytes) {
    noc_async_read(get_noc_addr(src), dst, bytes);
}
// n tiles of [TRB, 32] (element bytes E) at src -> flat chunks of RB rows at dst (rows >= RB dropped)
template <uint32_t TRB, uint32_t RB, uint32_t E>
FORCE_INLINE void to_flat(uint32_t dst, uint32_t src, uint32_t n) {
    if constexpr (TRB == RB) {
        local_copy(dst, src, n * 32 * RB * E);
    } else {
        for (uint32_t i = 0; i < n; i++) {
            local_copy(dst + i * 32 * RB * E, src + i * 32 * TRB * E, 16 * RB * E);
            local_copy(dst + i * 32 * RB * E + 16 * RB * E, src + i * 32 * TRB * E + 16 * TRB * E, 16 * RB * E);
        }
    }
}
// flat chunks of RB rows at src -> n tiles of [TRB, 32] at dst (rows >= RB untouched)
template <uint32_t TRB, uint32_t RB, uint32_t E>
FORCE_INLINE void from_flat(uint32_t dst, uint32_t src, uint32_t n) {
    for (uint32_t i = 0; i < n; i++) {
        local_copy(dst + i * 32 * TRB * E, src + i * 32 * RB * E, 16 * RB * E);
        local_copy(dst + i * 32 * TRB * E + 16 * TRB * E, src + i * 32 * RB * E + 16 * RB * E, 16 * RB * E);
    }
}
#if defined(COMPILE_FOR_NCRISC)
constexpr uint32_t MY_RISC = 1;
#else
constexpr uint32_t MY_RISC = 0;
#endif
// multicast [src, src + bytes) to the x landing buffer + off on the reader rectangles of this RISC's direction
template <class C>
FORCE_INLINE void mcast_land(uint32_t src, uint32_t off, uint32_t bytes) {
    constexpr uint32_t R0 = 4 + 2 * C::NG;
    for (uint32_t r = 0; r < C::NRECT; r++) {
        if (arg<C>(R0 + 6 * r + 5) != MY_RISC) {
            continue;
        }
        const uint64_t dst = qmk::mcast_addr(
            arg<C>(R0 + 6 * r),
            arg<C>(R0 + 6 * r + 1),
            arg<C>(R0 + 6 * r + 2),
            arg<C>(R0 + 6 * r + 3),
            C::X_LAND + off);  // fmt: skip
        noc_async_write_multicast(src, dst, bytes, arg<C>(R0 + 6 * r + 4));
    }
}
// this core's n_chunks flat chunks at src (bf16, RB rows) -> the leader's gather buffer, landing tiles tile0 ..
template <class C>
FORCE_INLINE void gather(uint32_t src, uint32_t tile0, uint32_t n_chunks) {
    constexpr uint32_t TB = 32 * C::TRB * 2, CH = 32 * C::RB * 2;
    const uint32_t g = cb_base(C::CB_G) + tile0 * TB;
    if constexpr (C::TRB == C::RB) {
        noc_async_write(src, leader_addr<C>(g), n_chunks * TB);
    } else {
        for (uint32_t i = 0; i < n_chunks; i++) {
            noc_async_write(src + i * CH, leader_addr<C>(g + i * TB), CH / 2);
            noc_async_write(src + i * CH + CH / 2, leader_addr<C>(g + i * TB + TB / 2), CH / 2);
        }
    }
}
template <class C>
FORCE_INLINE void gather_done() {
    noc_async_write_barrier();
    noc_semaphore_inc(leader_addr<C>(get_semaphore(C::SEM_F)), 1);
}
template <class C>
FORCE_INLINE void epoch_set(uint32_t val_sem, uint32_t epoch);
// leader: wait for the gather, gather buffer tiles [0, ntiles) -> x landing on this RISC's rectangles, epoch there
template <class C>
FORCE_INLINE void leader_bcast(uint32_t ntiles, uint32_t val_sem) {
    constexpr uint32_t TB = 32 * C::TRB * 2;
    qmk::sem_wait_ge(C::SEM_F, C::TGT_F);
    mcast_land<C>(cb_base(C::CB_G), 0, ntiles * TB);
    noc_async_write_barrier();
    epoch_set<C>(val_sem, C::EPOCH);
}
// x epoch semaphore := epoch on the reader rectangle cores of this RISC (val_sem: a local semaphore word used as the
// source)
template <class C>
FORCE_INLINE void epoch_set(uint32_t val_sem, uint32_t epoch) {
    constexpr uint32_t R0 = 4 + 2 * C::NG;
    *qmk::sem_ptr(val_sem) = epoch;
    for (uint32_t r = 0; r < C::NRECT; r++) {
        if (arg<C>(R0 + 6 * r + 5) != MY_RISC) {
            continue;
        }
        const uint64_t dst = qmk::mcast_addr(
            arg<C>(R0 + 6 * r),
            arg<C>(R0 + 6 * r + 1),
            arg<C>(R0 + 6 * r + 2),
            arg<C>(R0 + 6 * r + 3),
            get_semaphore(C::X_SEM));  // fmt: skip
        noc_semaphore_set_multicast(get_semaphore(val_sem), dst, arg<C>(R0 + 6 * r + 4));
    }
    noc_async_write_barrier();
}
}  // namespace gr
#endif

#if defined(COMPILE_FOR_NCRISC)
// norm exchange + n feed. C: CB_PT, CB_INB, CB_NB, CB_G, NG, T, RB, TRB, NQ, NI, SEM_P, TGT_P,
// X_LAND, X_SEM, SEM_F, TGT_F, VAL_SEM, EPOCH, NRECT
template <class C>
FORCE_INLINE void gr_norm_nc() {
    using namespace gr;
    const uint32_t s = arg<C>(0);
    if constexpr (C::WAIT_ON) {  // add_gr_read(wait=): r is final once WAIT_SEM reaches WAIT_TGT -> gate the TRISC
        qmk::sem_wait_ge(C::WAIT_SEM, C::WAIT_TGT);
        cb_reserve_back(C::CB_GT, 1);
        cb_push_back(C::CB_GT, 1);
    }
    // packed partials (planes 0, 1 = the first 256 B of the page) -> slot s of every core's inbox
    cb_wait_front(C::CB_PT, 1);
    qmk::mark(24);
    const uint32_t src = get_read_ptr(C::CB_PT);
    const uint32_t inb = cb_base(C::CB_INB) + s * 256;
    for (uint32_t i = 0; i < C::NG; i++) {
        noc_async_write(src, core_addr<C>(i, inb), 256);
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < C::NG; i++) {
        noc_semaphore_inc(core_addr<C>(i, get_semaphore(C::SEM_P)), 1);
    }
    cb_pop_front(C::CB_PT, 1);
    qmk::sem_wait_ge(C::SEM_P, C::TGT_P);
    qmk::mark(25);
    cb_reserve_back(C::CB_INB, C::NI);
    cb_push_back(C::CB_INB, C::NI);
    // n (bf16, flat) -> gather buffer tiles b 64 + s T + t
    cb_wait_front(C::CB_NB, C::NQ);
    qmk::mark(26);
    const uint32_t nb = get_read_ptr(C::CB_NB);
    for (uint32_t b = 0; b < 4; b++) {
        gather<C>(nb + b * C::T * 32 * C::RB * 2, b * 64 + s * C::T, C::T);
    }
    gather_done<C>();
    qmk::mark(27);
    cb_pop_front(C::CB_NB, C::NQ);
    if (s == 0) {
        leader_bcast<C>(256, C::VAL_SEM);
        qmk::mark(31);
    }
    qmk::mark(C::MARK);
}

// h feed (cores s < 8: chunk s -> gather tile s; the leader: its west half). C: CB_HB, CB_G, RB, TRB, NH, X_LAND,
// X_SEM, SEM_F, TGT_F, VAL_SEM, EPOCH, NRECT, NG
template <class C>
FORCE_INLINE void gr_mid_nc() {
    using namespace gr;
    if (arg<C>(1)) {
        cb_wait_front(C::CB_HB, C::NH);
        gather<C>(get_read_ptr(C::CB_HB), arg<C>(0), 1);
        gather_done<C>();
        cb_pop_front(C::CB_HB, C::NH);
    }
    if (arg<C>(0) == 0) {
        leader_bcast<C>(8, C::VAL_SEM);
    }
    qmk::mark(C::MARK);
}

// x feed. C: CB_XB, CB_G, T, RB, TRB, X_LAND, X_SEM, SEM_F, TGT_F, VAL_SEM, EPOCH, NRECT, NG
template <class C>
FORCE_INLINE void gr_x_nc() {
    using namespace gr;
    const uint32_t s = arg<C>(0);
    cb_wait_front(C::CB_XB, 1);
    qmk::mark(29);
    gather<C>(get_read_ptr(C::CB_XB), s * C::T, C::T);
    gather_done<C>();
    qmk::mark(30);
    cb_pop_front(C::CB_XB, 1);
    if (s == 0) {
        leader_bcast<C>(64, C::VAL_SEM);
        qmk::mark(28);
    }
    qmk::mark(C::MARK);
}
#endif  // NCRISC

#if defined(COMPILE_FOR_BRISC)
// the leader's east half of a feed (see the data-movement notes above). C: FEED_KIND (0: n, 256 tiles; 1: h, 8; 2: x,
// 64), CB_G, TRB, X_LAND, X_SEM, SEM_F, TGT_F, VAL_SEM_BR, EPOCH, NRECT, NG
template <class C>
FORCE_INLINE void gr_feed_br() {
    using namespace gr;
    if (arg<C>(0) == 0) {
        leader_bcast<C>(C::FEED_KIND == 0 ? 256 : C::FEED_KIND == 1 ? 8 : 64, C::VAL_SEM_BR);
        qmk::mark(20 + C::FEED_KIND);  // 20 n, 21 h, 22 x: east half + epoch done
    }
    qmk::mark(C::MARK);
}

// d (OutL1 of W_down | W_inj: [TRB, 32] fp32 tiles at D_LAND; tile n at D_LAND + n TB; core s < 8 gets tiles s..8, the
// others tile 8)
// -> CB_DIN (flat). C: CB_DIN, RB, TRB, ND, SEM_D, TGT_D, D_LAND
template <class C>
FORCE_INLINE void gr_mid_br() {
    using namespace gr;
    qmk::sem_wait_ge(C::SEM_D, C::TGT_D);
    cb_reserve_back(C::CB_DIN, C::ND);
    const uint32_t w = get_write_ptr(C::CB_DIN);
    constexpr uint32_t TB = 32 * C::TRB * 4, CH = 32 * C::RB * 4;
    if (arg<C>(1)) {  // h core (s < 8): d chunk s (tile s of the landing) -> DIN chunk 0
        to_flat<C::TRB, C::RB, 4>(w, C::D_LAND + arg<C>(0) * TB, 1);
    }
    if constexpr (C::INJECT) {
        to_flat<C::TRB, C::RB, 4>(w + 8 * CH, C::D_LAND + 8 * TB, 1);
    }
    noc_async_read_barrier();
    cb_push_back(C::CB_DIN, C::ND);
    qmk::mark(C::MARK);
}

// u (OutL1 of W_up: this core's 4 T tiles [TRB, 32] fp32 at U_LAND) -> CB_UIN (flat). C: CB_UIN, T, RB, TRB, NQ,
// SEM_U, TGT_U, U_LAND
template <class C>
FORCE_INLINE void gr_x_br() {
    using namespace gr;
    cb_reserve_back(C::CB_UIN, C::NQ);
    const uint32_t w = get_write_ptr(C::CB_UIN);
    qmk::sem_wait_ge(C::SEM_U, C::TGT_U);
    to_flat<C::TRB, C::RB, 4>(w, C::U_LAND, 4 * C::T);
    noc_async_read_barrier();
    cb_push_back(C::CB_UIN, C::NQ);
    qmk::mark(C::MARK);
}

// y (packed, bf16: tile n at n V, B face-0 rows then B face-1 rows, V = 64 B) of this core's tiles s T + t ->
// CB_YIN (flat, RB rows; rows B .. RB-1 zero). Y_MODE 1: after SEM_Y >= TGT_Y (the all-reduce); 0: no wait (stub).
// C: CB_YIN, T, B, RB, Y_MODE, Y_ADDR, SEM_Y, TGT_Y
template <class C>
FORCE_INLINE void gr_write_br() {
    using namespace gr;
    const uint32_t s = arg<C>(0);
    cb_reserve_back(C::CB_YIN, 1);
    const uint32_t w = get_write_ptr(C::CB_YIN);
    if constexpr (C::Y_MODE == 1) {
        qmk::sem_wait_ge(C::SEM_Y, C::TGT_Y);
    }
    constexpr uint32_t V = 64 * C::B;
    const uint32_t src = C::Y_ADDR + s * C::T * V;
    if constexpr (C::B == C::RB) {
        local_copy(w, src, C::T * V);
    } else {
        for (uint32_t i = 0; i < C::T * 16 * C::RB; i++) {
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w)[i] = 0;
        }
        for (uint32_t t = 0; t < C::T; t++) {
            local_copy(w + t * 64 * C::RB, src + t * V, 32 * C::B);
            local_copy(w + t * 64 * C::RB + 32 * C::RB, src + t * V + 32 * C::B, 32 * C::B);
        }
    }
    noc_async_read_barrier();
    cb_push_back(C::CB_YIN, 1);
    qmk::mark(C::MARK);
}
#endif  // BRISC

// ------------------------------------------------------------------------------------------------------- compute
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/eltwise_unary/rsqrt.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gr_sfpu.hpp"
namespace gr {
ALWI void copy(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);  // copy_init does not set the unpacker format (CB_YIN / bf16 vs fp32)
    copy_init(cb);
    copy_tile(cb, i, d);
}
ALWI void copy_n(uint32_t cb, uint32_t n, uint32_t d0) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t i = 0; i < n; i++) {
        copy_tile(cb, i, d0 + i);
    }
}
ALWI void pack_from(uint32_t cb, uint32_t d0, uint32_t n) {
    pack_reconfig_data_format(cb);
    for (uint32_t j = 0; j < n; j++) {
        pack_tile(d0 + j, cb);
    }
}
}  // namespace gr
#define GR_SFPU(FN, TARGS) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, TARGS, 0, VectorMode::RC_custom)))
// debug (C::DBG): copies of DST tiles into CB_DBG (a tensor-backed dump, filled in order, never popped)
#define GR_DBG(d)                             \
    if constexpr (C::DBG) {                   \
        pack_reconfig_data_format(C::CB_DBG); \
        cb_reserve_back(C::CB_DBG, 1);        \
        pack_tile(d, C::CB_DBG);              \
        cb_push_back(C::CB_DBG, 1);           \
    }

namespace gr {
template <class C, int Q>
ALWI void norm_apply_tile() {
    if constexpr (Q < C::NQ) {
        tile_regs_acquire();
        copy(C::CB_R, Q, 0);
        copy(C::CB_W, Q, 1);
        copy(C::CB_SB, 0, 2);
        MATH((SFPU_UNARY_INIT(unused)));
        GR_SFPU(gr2_apply, (C::RB, C::T, Q));
        tile_regs_commit();
        tile_regs_wait();
        pack_from(C::CB_NF, 0, 1);
        pack_from(C::CB_NB, 0, 1);
        if constexpr (Q == 0) {
            GR_DBG(0);
        }
        tile_regs_release();
        norm_apply_tile<C, Q + 1>();
    }
}
}  // namespace gr

// C: CB_R, CB_W, CB_MM, CB_PT, CB_INB, CB_SB, CB_NF, CB_NB, NG, T, RB, NQ, NI, FIRST, INV_H, EPS_BITS
template <class C>
FORCE_INLINE void gr_norm_tr() {
    using namespace gr;
    if constexpr (C::FIRST) {  // the persistent CBs: the pack thread owns their counters (r is updated in place)
        cb_reserve_back(C::CB_R, C::NQ);
        cb_push_back(C::CB_R, C::NQ);
        cb_reserve_back(C::CB_MM, 1);
        cb_push_back(C::CB_MM, 1);
    }
    if constexpr (C::WAIT_ON) {
        cb_wait_front(C::CB_GT, 1);
        cb_pop_front(C::CB_GT, 1);
    }
    cb_reserve_back(C::CB_W, C::NQ);  // this GR's (1 + w) (its own tensor-backed CB, used once)
    cb_push_back(C::CB_W, C::NQ);
    cb_wait_front(C::CB_R, C::NQ);
    cb_wait_front(C::CB_W, C::NQ);
    cb_wait_front(C::CB_MM, 1);
    // packed partial sums of r^2 -> CB_PT
    cb_reserve_back(C::CB_PT, 1);
    tile_regs_acquire();
    copy_n(C::CB_R, C::NQ, 0);
    copy(C::CB_MM, 0, 6);
    MATH((SFPU_UNARY_INIT(unused)));
    GR_SFPU(gr2_partials, (C::RB, C::T, 6, 7));
    tile_regs_commit();
    tile_regs_wait();
    pack_from(C::CB_PT, 7, 1);
    GR_DBG(7);
    tile_regs_release();
    cb_push_back(C::CB_PT, 1);
    qmk::mark(24);
    // total over the NG cores -> S = rsqrt(sum / 2048 + eps) -> CB_SB
    cb_wait_front(C::CB_INB, C::NI);
    cb_reserve_back(C::CB_SB, 1);
    tile_regs_acquire();
    copy_n(C::CB_INB, C::NI, 0);
    copy(C::CB_MM, 0, 6);
    MATH((SFPU_UNARY_INIT(unused)));
    GR_SFPU(gr2_total, (C::RB, C::NG, 6, 7, C::INV_H, C::EPS_BITS));
    rsqrt_tile_init();
    rsqrt_tile(7);
    tile_regs_commit();
    tile_regs_wait();
    pack_from(C::CB_SB, 7, 1);
    GR_DBG(7);
    tile_regs_release();
    cb_push_back(C::CB_SB, 1);
    qmk::mark(25);
    cb_pop_front(C::CB_INB, C::NI);
    // n = r (1 + w) S -> CB_NF (fp32, kept for gr_x) and CB_NB (bf16, the feed)
    cb_wait_front(C::CB_SB, 1);
    cb_reserve_back(C::CB_NF, C::NQ);
    cb_reserve_back(C::CB_NB, C::NQ);
    norm_apply_tile<C, 0>();
    cb_push_back(C::CB_NF, C::NQ);
    cb_push_back(C::CB_NB, C::NQ);
    cb_pop_front(C::CB_SB, 1);
    cb_pop_front(C::CB_W, C::NQ);
    qmk::mark(C::MARK);
}

// C: CB_DIN, CB_C, CB_HB, CB_MM, RB, ND, NH, INJECT; runtime has_h
template <class C>
FORCE_INLINE void gr_mid_tr() {
    using namespace gr;
    const bool has_h = get_arg_val<uint32_t>(C::RT + 1) != 0;
    cb_wait_front(C::CB_DIN, C::ND);
    if constexpr (C::INJECT) {
        cb_reserve_back(C::CB_C, 1);
    }
    if (has_h) {
        cb_reserve_back(C::CB_HB, C::NH);
    }
    tile_regs_acquire();
    copy_n(C::CB_DIN, C::ND, 0);
    copy(C::CB_MM, 0, 6);
    sigmoid_tile_init();  // + the reciprocal's constant (_sfpu_sigmoid_)
    if constexpr (C::INJECT) {
        GR_SFPU(gr2_c, (C::RB, 6, 7));
    }
    if (has_h) {
        GR_SFPU(gr2_h, (C::RB < 2 ? 2 : C::RB));  // one chunk = 2 RB rows of 16 = RB planes, >= 1 plane pair
    }
    tile_regs_commit();
    tile_regs_wait();
    if constexpr (C::INJECT) {
        pack_from(C::CB_C, 7, 1);
    }
    if (has_h) {
        pack_from(C::CB_HB, 0, C::NH);
    }
    tile_regs_release();
    if constexpr (C::INJECT) {
        cb_push_back(C::CB_C, 1);
    }
    if (has_h) {
        cb_push_back(C::CB_HB, C::NH);
    }
    cb_pop_front(C::CB_DIN, C::ND);
    qmk::mark(C::MARK);
}

// C: CB_UIN, CB_NF, CB_XB, T, RB, NQ
template <class C>
FORCE_INLINE void gr_x_tr() {
    using namespace gr;
    cb_wait_front(C::CB_UIN, C::NQ);
    cb_wait_front(C::CB_NF, C::NQ);
    cb_reserve_back(C::CB_XB, 1);
    tile_regs_acquire();
    copy_n(C::CB_UIN, C::NQ, 0);
    copy_n(C::CB_NF, C::NQ, C::NQ);
    sigmoid_tile_init();
    GR_SFPU(gr2_x, (C::RB, C::T, C::NQ));
    tile_regs_commit();
    tile_regs_wait();
    pack_from(C::CB_XB, 0, 1);
    tile_regs_release();
    cb_push_back(C::CB_XB, 1);
    cb_pop_front(C::CB_UIN, C::NQ);
    cb_pop_front(C::CB_NF, C::NQ);
    qmk::mark(C::MARK);
}

// r_b += c_b * y, in place in CB_R (pop NQ, re-reserve the same pages). C: CB_R, CB_YIN, CB_C, T, RB, NQ
template <class C>
FORCE_INLINE void gr_write_tr() {
    using namespace gr;
    cb_wait_front(C::CB_YIN, 1);
    cb_wait_front(C::CB_C, 1);
    tile_regs_acquire();
    copy_n(C::CB_R, C::NQ, 0);
    copy(C::CB_YIN, 0, C::NQ);
    copy(C::CB_C, 0, C::NQ + 1);
    MATH((SFPU_UNARY_INIT(unused)));
    GR_SFPU(gr2_write, (C::RB, C::T, C::NQ));
    tile_regs_commit();
    cb_pop_front(C::CB_R, C::NQ);
    cb_reserve_back(C::CB_R, C::NQ);
    tile_regs_wait();
    pack_from(C::CB_R, 0, C::NQ);
    tile_regs_release();
    cb_push_back(C::CB_R, C::NQ);
    cb_pop_front(C::CB_YIN, 1);
    cb_pop_front(C::CB_C, 1);
    qmk::mark(C::MARK);
}
#endif  // TRISC
