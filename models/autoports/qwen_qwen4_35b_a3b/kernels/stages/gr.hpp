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
// Runtime args (at C::RT): 0 s, 1 has_h, 2 leader x, 3 leader y, then NRECT x (x0, y0, x1, y1, cores, risc) of the
// reader rectangles, then (gr_norm_nc only) the NG glue cores' NoC (x, y); the data-movement copies get args 0-1 only
// (program runtime-arg budget). Rectangles: NoC coordinates; risc 1:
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
    return get_noc_addr(arg<C>(4 + 6 * C::NRECT + 2 * i), arg<C>(5 + 6 * C::NRECT + 2 * i), addr);
}
template <class C>
FORCE_INLINE uint64_t leader_addr(uint32_t addr) {
    return get_noc_addr(arg<C>(2), arg<C>(3), addr);
}
FORCE_INLINE void local_copy(uint32_t dst, uint32_t src, uint32_t bytes) {
    noc_async_read(get_noc_addr(src), dst, bytes);
}
// n tiles of [TRB, 32] (element bytes E, STRIDE bytes apart) at src -> flat chunks of RB rows at dst (rows >= RB
// dropped). Two glue halves (HV 2): a half of a [32, 32] tile is a [16, 32] tile at + 512 E (faces 2-3), so the
// callers pass TRB = 16 and STRIDE = the [32, 32] tile.
template <uint32_t TRB, uint32_t RB, uint32_t E, uint32_t STRIDE = 32 * TRB * E>
FORCE_INLINE void to_flat(uint32_t dst, uint32_t src, uint32_t n) {
    constexpr uint32_t CH = 32 * RB * E;
    if constexpr (TRB == RB && STRIDE == CH) {
        local_copy(dst, src, n * CH);
    } else {
        for (uint32_t i = 0; i < n; i++) {
            if constexpr (TRB == RB) {
                local_copy(dst + i * CH, src + i * STRIDE, CH);
            } else {
                local_copy(dst + i * CH, src + i * STRIDE, CH / 2);
                local_copy(dst + i * CH + CH / 2, src + i * STRIDE + 16 * TRB * E, CH / 2);
            }
        }
    }
}
// landing-tile geometry of C (element bytes E): tile stride, rows of a half, offset of half v
template <class C>
constexpr uint32_t trh() {
    return C::TRB / C::HV;
}
template <class C, uint32_t E>
constexpr uint32_t ltb() {
    return 32 * C::TRB * E;
}
template <class C, uint32_t E>
FORCE_INLINE uint32_t half_off(uint32_t v) {
    return v * 32 * trh<C>() * E;
}
#if defined(COMPILE_FOR_NCRISC)
constexpr uint32_t MY_RISC = 1;
#else
constexpr uint32_t MY_RISC = 0;
#endif
// multicast [src, src + bytes) to the x landing buffer + off on the reader rectangles of this RISC's direction
template <class C>
FORCE_INLINE void mcast_land(uint32_t src, uint32_t off, uint32_t bytes) {
    constexpr uint32_t R0 = 4;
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
// this core's n_chunks flat chunks at src (bf16, RB rows of half v) -> the leader's gather buffer, landing tiles
// tile0 .. (half v: rows 16 v ..)
template <class C>
FORCE_INLINE void gather(uint32_t src, uint32_t tile0, uint32_t n_chunks, uint32_t v) {
    constexpr uint32_t TB = ltb<C, 2>(), CH = 32 * C::RB * 2, TRH = trh<C>();
    const uint32_t g = cb_base(C::CB_G) + tile0 * TB + half_off<C, 2>(v);
    if constexpr (C::TRB == C::RB) {
        noc_async_write(src, leader_addr<C>(g), n_chunks * TB);
    } else {
        for (uint32_t i = 0; i < n_chunks; i++) {
            if constexpr (TRH == C::RB) {
                noc_async_write(src + i * CH, leader_addr<C>(g + i * TB), CH);
            } else {
                noc_async_write(src + i * CH, leader_addr<C>(g + i * TB), CH / 2);
                noc_async_write(src + i * CH + CH / 2, leader_addr<C>(g + i * TB + 16 * TRH * 2), CH / 2);
            }
        }
    }
}
template <class C>
FORCE_INLINE void gather_done() {  // after every half's writes (barrier + CB pop per half by the caller)
    noc_semaphore_inc(leader_addr<C>(get_semaphore(C::SEM_F)), 1);
}
// branch-sharded GR (SH): this core's part of an all-reduce partial -> the lanes' CB_OWN (stages/far_mk.hpp; host
// far_stage.FabricAllReduceStage(producers=...).producer_consts with prefix A1_ / A2_). Lane NoC xy: LX0, LY0, LX1,
// LY1. Packed tile n -> lane (n % S) / QT at CB_OWN + (n / S) SEG + (n % S % QT) V (SEG: segment bytes, QT V unless
// the fp32 mode pads the segment to whole pages).
template <uint32_t S, uint32_t QT, uint32_t V, uint32_t SEG>
struct LanePos {
    static FORCE_INLINE uint32_t lane(uint32_t n) { return (n % S) / QT; }
    static FORCE_INLINE uint32_t off(uint32_t n) { return (n / S) * SEG + (n % S % QT) * V; }
};
template <class C>
FORCE_INLINE uint64_t lane_addr(uint32_t h, uint32_t addr) {
    return h == 0 ? get_noc_addr(C::LX0, C::LY0, addr) : get_noc_addr(C::LX1, C::LY1, addr);
}
FORCE_INLINE uint32_t far_own_addr(uint32_t addr_sem) {  // the lanes publish CB_OWN's address (nonzero) once per launch
    volatile tt_l1_ptr uint32_t* a = qmk::sem_ptr(addr_sem);
    while (*a == 0) {
        invalidate_l1_cache();
    }
    return *a;
}
template <class C>
FORCE_INLINE void far_signal(uint32_t own_sem, uint32_t lanes) {  // + 1 on every lane's far_own (after a barrier)
    for (uint32_t h = 0; h < lanes; h++) {
        noc_semaphore_inc(lane_addr<C>(h, get_semaphore(own_sem)), 1);
    }
}
// x_c chunks (bf16 flat, RB rows of half v) of tiles tile0 .. -> the lanes (packed tile = the landing tile image,
// same as gather into the leader's buffer); the n_chunks tiles are contiguous in one lane
template <class C>
FORCE_INLINE void put_x(uint32_t src, uint32_t tile0, uint32_t n_chunks, uint32_t v, uint32_t own) {
    using P = LanePos<C::A2_S, C::A2_QT, C::A2_V, C::A2_SEG>;
    constexpr uint32_t TB = ltb<C, 2>(), CH = 32 * C::RB * 2, TRH = trh<C>();
    static_assert(TB == C::A2_V, "x all-reduce: packed tile = landing tile");
    const uint64_t g = lane_addr<C>(P::lane(tile0), own + P::off(tile0) + half_off<C, 2>(v));
    if constexpr (C::TRB == C::RB) {
        noc_async_write(src, g, n_chunks * TB);
    } else {
        for (uint32_t i = 0; i < n_chunks; i++) {
            if constexpr (TRH == C::RB) {
                noc_async_write(src + i * CH, g + i * TB, CH);
            } else {
                noc_async_write(src + i * CH, g + i * TB, CH / 2);
                noc_async_write(src + i * CH + CH / 2, g + i * TB + 16 * TRH * 2, CH / 2);
            }
        }
    }
}
// experiment (QMK_GR_XCHG_MC): the glue cores' rectangles as compile-time words GLR<i> / GLN<i> (gr_stage.py)
template <class C, class F>
FORCE_INLINE void xchg_mc_each(F&& f) {
    static_assert(C::GL_NRECT <= 8, "XCHG_MC: at most 8 glue rectangles");
#define GR_GLR(I)                                                                        \
    if constexpr (I < C::GL_NRECT) {                                                     \
        constexpr uint32_t P = C::GLR##I;                                                \
        f(P & 0xFFu, (P >> 8) & 0xFFu, (P >> 16) & 0xFFu, P >> 24, (uint32_t)C::GLN##I); \
    }
    GR_GLR(0) GR_GLR(1) GR_GLR(2) GR_GLR(3) GR_GLR(4) GR_GLR(5) GR_GLR(6) GR_GLR(7)
#undef GR_GLR
}
// experiment (QMK_GR_XDIRECT): [src, src + bytes) -> x landing + off on EVERY reader rectangle from this RISC (both
// directions on its own NoC)
template <class C>
FORCE_INLINE void mcast_land_all(uint32_t src, uint32_t off, uint32_t bytes) {
    constexpr uint32_t R0 = 4;
    for (uint32_t r = 0; r < C::NRECT; r++) {
        const uint64_t dst = qmk::mcast_addr(
            arg<C>(R0 + 6 * r),
            arg<C>(R0 + 6 * r + 1),
            arg<C>(R0 + 6 * r + 2),
            arg<C>(R0 + 6 * r + 3),
            C::X_LAND + off);
        noc_async_write_multicast(src, dst, bytes, arg<C>(R0 + 6 * r + 4));
    }
}
template <class C>
FORCE_INLINE void epoch_set(uint32_t val_sem, uint32_t epoch);
// leader, round r of nr: wait for the round's gather, gather buffer tiles [0, ntiles) -> x landing tiles r ntiles ..
// on this RISC's rectangles; after the last round the epoch there
template <class C>
FORCE_INLINE void leader_round(uint32_t r, uint32_t nr, uint32_t ntiles, uint32_t val_sem) {
    constexpr uint32_t TB = 32 * C::TRB * 2;
    qmk::sem_wait_ge(C::SEM_F, C::TGT_F - (nr - 1 - r) * (C::TGT_F_STEP));
    if (ntiles) {  // 0: the data is there already (branch-sharded x: the all-reduce lanes multicast it)
        mcast_land<C>(cb_base(C::CB_G), r * ntiles * TB, ntiles * TB);
        noc_async_write_barrier();
    }
    if (r == nr - 1) {
        epoch_set<C>(val_sem, C::EPOCH);
    }
}
template <class C>
FORCE_INLINE void leader_bcast(uint32_t ntiles, uint32_t val_sem) {
    leader_round<C>(0, 1, ntiles, val_sem);
}
// x_local (XL, matvec.x_local of W_down): the reader rectangles of K group g as compile-time words XLR<i> (NoC x0 | y0
// << 8 | x1 << 16 | y1 << 24) and XLN<i> (cores | g << 16 | RISC << 24); f(x0, y0, x1, y1, n) on this RISC's rects of g
template <class C, class F>
FORCE_INLINE void xl_each(uint32_t g, F&& f) {
    static_assert(C::XL_NRECT <= 16, "XL: at most 16 group rectangles");
#define GR_XLR(I)                                                                    \
    if constexpr (I < C::XL_NRECT) {                                                 \
        constexpr uint32_t P = C::XLR##I, Q = C::XLN##I;                             \
        if (((Q >> 16) & 0xFFu) == g && (Q >> 24) == MY_RISC) {                      \
            f(P & 0xFFu, (P >> 8) & 0xFFu, (P >> 16) & 0xFFu, P >> 24, Q & 0xFFFFu); \
        }                                                                            \
    }
    GR_XLR(0)
    GR_XLR(1)
    GR_XLR(2)
    GR_XLR(3)
    GR_XLR(4)
    GR_XLR(5) GR_XLR(6) GR_XLR(7) GR_XLR(8) GR_XLR(9) GR_XLR(10) GR_XLR(11) GR_XLR(12) GR_XLR(13) GR_XLR(14) GR_XLR(15)
#undef GR_XLR
}
// n feed, leader, round r of nr (gather buffer = the round's 256 / nr tiles). XL: K group g = tiles [64 g, 64 g + 64)
// lands at x landing tile 0 of group g's rectangles only, whose epoch is set right after (they start on their group)
template <class C>
FORCE_INLINE void leader_round_n(uint32_t r, uint32_t nr, uint32_t val_sem) {
    if constexpr (!C::XL) {
        leader_round<C>(r, nr, (C::ABL & 2) ? 0 : 64 * C::NBR / nr, val_sem);
    } else {
        constexpr uint32_t TB = 32 * C::TRB * 2, GT = 256 / C::XL_G;
        qmk::sem_wait_ge(C::SEM_F, C::TGT_F - (nr - 1 - r) * (C::TGT_F_STEP));
        const uint32_t gpr = C::XL_G / nr;
        for (uint32_t g = r * gpr; g < (r + 1) * gpr; g++) {
            const uint32_t src = cb_base(C::CB_G) + (g - r * gpr) * GT * TB;
            if constexpr (!(C::ABL & 2)) {
                xl_each<C>(g, [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t n) {
                    noc_async_write_multicast(src, qmk::mcast_addr(x0, y0, x1, y1, C::X_LAND), GT * TB, n);
                });
            }
        }
        noc_async_write_barrier();
        *qmk::sem_ptr(val_sem) = C::EPOCH;
        for (uint32_t g = r * gpr; g < (r + 1) * gpr; g++) {
            xl_each<C>(g, [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t n) {
                noc_semaphore_set_multicast(
                    get_semaphore(val_sem), qmk::mcast_addr(x0, y0, x1, y1, get_semaphore(C::X_SEM)), n);
            });
        }
        noc_async_write_barrier();
    }
}
// x epoch semaphore := epoch on the reader rectangle cores of this RISC (val_sem: a local semaphore word used as the
// source)
template <class C>
FORCE_INLINE void epoch_set(uint32_t val_sem, uint32_t epoch) {
    constexpr uint32_t R0 = 4;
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
    {  // this core's (1 + w) chunks from DRAM (W_ADDR: interleaved, page = chunk b 64 + column tile of the chip's
        // branches in the flat layout of RBW = min(RB, 4) rows: batch-independent, gr_stage.w_dram) -> CB_W, local
        // chunk b T + t (both halves use the same pages)
        constexpr uint32_t RBW = C::RB < 4 ? C::RB : 4, CHW = 32 * RBW * 4;
        const auto wacc = TensorAccessor(tensor_accessor::make_interleaved_dspec<true>(), C::W_ADDR, CHW);
        cb_reserve_back(C::CB_W, C::NWP);
        const uint32_t wl = get_write_ptr(C::CB_W);
        for (uint32_t b = 0; b < C::NBR; b++) {
            for (uint32_t t = 0; t < C::T; t++) {
                noc_async_read(wacc.get_noc_addr(b * 64 + s * C::T + t), wl + (b * C::T + t) * CHW, CHW);
            }
        }
        noc_async_read_barrier();
        cb_push_back(C::CB_W, C::NWP);
    }
    if constexpr (C::WAIT_ON) {  // add_gr_read(wait=): r is final once WAIT_SEM reaches WAIT_TGT -> gate the TRISC
        qmk::sem_wait_ge(C::WAIT_SEM, C::WAIT_TGT);
        cb_reserve_back(C::CB_GT, 1);
        cb_push_back(C::CB_GT, 1);
    }
    // QMK_GR_NOFF: the (unscaled) n feed first, the norm reduction behind it (gr_mid applies S)
    auto xchg = [&]() {
        // per half: packed partials (planes 0, 1 = the first 256 B of the page) -> slot s of every core's inbox (half
        // v: inbox pages v NI ..)
        for (uint32_t v = 0; v < C::HV; v++) {
            cb_wait_front(C::CB_PT, 1);
            qmk::mark(24);
            const uint32_t src = get_read_ptr(C::CB_PT);
            const uint32_t inb = cb_base(C::CB_INB) + v * C::NI * P32 + s * 256;
            if constexpr (C::XCHG_MC) {
                // experiment (QMK_GR_XCHG_MC): one multicast + one multicast semaphore inc per glue rectangle
                // (GLR<i>: NoC x0 | y0 << 8 | x1 << 16 | y1 << 24, GLN<i>: cores) that does not hold this core; the
                // cores of the rectangle holding it get unicasts (a multicast sender cannot be a destination)
                const uint32_t mx = my_x[0], my = my_y[0];  // NoC 0 coordinates, as the GLR words
                xchg_mc_each<C>([&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t n) {
                    if (mx >= x0 && mx <= x1 && my >= y0 && my <= y1) {
                        for (uint32_t i = 0; i < C::NG; i++) {
                            const uint32_t cx = arg<C>(4 + 6 * C::NRECT + 2 * i), cy = arg<C>(5 + 6 * C::NRECT + 2 * i);
                            if (cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1) {
                                noc_async_write(src, get_noc_addr(cx, cy, inb), 256);
                            }
                        }
                    } else {
                        noc_async_write_multicast(src, qmk::mcast_addr(x0, y0, x1, y1, inb), 256, n);
                    }
                });
                noc_async_write_barrier();
                xchg_mc_each<C>([&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t n) {
                    if (mx >= x0 && mx <= x1 && my >= y0 && my <= y1) {
                        for (uint32_t i = 0; i < C::NG; i++) {
                            const uint32_t cx = arg<C>(4 + 6 * C::NRECT + 2 * i), cy = arg<C>(5 + 6 * C::NRECT + 2 * i);
                            if (cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1) {
                                noc_semaphore_inc(get_noc_addr(cx, cy, get_semaphore(C::SEM_P)), 1);
                            }
                        }
                    } else {
                        noc_semaphore_inc_multicast(qmk::mcast_addr(x0, y0, x1, y1, get_semaphore(C::SEM_P)), 1, n);
                    }
                });
            } else {
                for (uint32_t i = 0; i < C::NG && !(C::ABL & 4); i++) {  // ABL 4: exchange payload skipped
                    noc_async_write(src, core_addr<C>(i, inb), 256);
                }
                noc_async_write_barrier();
                for (uint32_t i = 0; i < C::NG; i++) {
                    noc_semaphore_inc(core_addr<C>(i, get_semaphore(C::SEM_P)), 1);
                }
            }
            cb_pop_front(C::CB_PT, 1);
        }
        // every half waits for ALL the incs of the read (HV NG): the senders' half-0 and half-1 incs share SEM_P, so
        // "tgt - NG" could be reached by fast senders' half-1 incs while a slow sender's half-0 partial is still in
        // flight (HV 2: half 0 then summed a stale inbox slot -> rows 0-15 off, sporadic; B 32 rows race)
        for (uint32_t v = 0; v < C::HV; v++) {
            qmk::sem_wait_ge(C::SEM_P, C::TGT_P);
            qmk::mark(25);
            cb_reserve_back(C::CB_INB, C::NI);
            cb_push_back(C::CB_INB, C::NI);
        }
    };
    auto feed = [&]() {
        // n (bf16, flat; both halves) -> gather buffer tiles b 64 + s T + t, in NRN rounds of 256 / NRN tiles (the
        // gather buffer holds one round: B > 16): round r = branches [4 r / NRN, 4 (r + 1) / NRN); the leader frees the
        // buffer for the next round (GFREE_SEM on every glue core) once both its RISCs multicast it
        constexpr uint32_t NRN = C::NRN, GT = 64 * C::NBR / NRN, BPR = C::NBR / NRN;
        cb_wait_front(C::CB_NB, C::HV * C::NQ);
        qmk::mark(26);
        const uint32_t nb = get_read_ptr(C::CB_NB);
        for (uint32_t r = 0; r < NRN; r++) {
            if (r > 0) {
                qmk::sem_wait_ge(C::GFREE_SEM, C::TGT_GFREE - (NRN - 1) + r);
            }
            for (uint32_t v = 0; v < C::HV; v++) {
                for (uint32_t b = r * BPR; b < (r + 1) * BPR; b++) {
                    if constexpr (!(C::ABL & 2)) {  // timing ablation: n feed payload skipped (sync kept)
                        gather<C>(
                            nb + v * C::NQ * P16 + b * C::T * 32 * C::RB * 2, b * 64 + s * C::T - r * GT, C::T, v);
                    }
                }
            }
            noc_async_write_barrier();
            gather_done<C>();
            if (s == 0) {
                leader_round_n<C>(r, NRN, C::VAL_SEM);
                if (r < NRN - 1) {
                    qmk::sem_wait_ge(C::LDONE_SEM, C::TGT_LDONE - (NRN - 1) + r + 1);  // the BRISC's east half
                    for (uint32_t i = 0; i < C::NG; i++) {
                        noc_semaphore_inc(core_addr<C>(i, get_semaphore(C::GFREE_SEM)), 1);
                    }
                }
            }
        }
        cb_pop_front(C::CB_NB, C::HV * C::NQ);
    };
    if constexpr (C::NOFF) {
        feed();
        xchg();
    } else {
        xchg();
        feed();
    }
    qmk::mark(27);
    if (s == 0) {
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
        for (uint32_t v = 0; v < C::HV; v++) {
            cb_wait_front(C::CB_HB, C::NH);
            if constexpr (!(C::ABL & 8)) {  // timing ablation: h feed payload skipped
                gather<C>(get_read_ptr(C::CB_HB), arg<C>(0), 1, v);
            }
            noc_async_write_barrier();
            cb_pop_front(C::CB_HB, C::NH);
        }
        gather_done<C>();
    }
    if (arg<C>(0) == 0) {
        leader_bcast<C>((C::ABL & 8) ? 0 : 8, C::VAL_SEM);
    }
    qmk::mark(C::MARK);
}

// x feed. C: CB_XB, CB_G, T, RB, TRB, X_LAND, X_SEM, SEM_F, TGT_F, VAL_SEM, EPOCH, NRECT, NG
template <class C>
FORCE_INLINE void gr_x_nc() {
    using namespace gr;
    const uint32_t s = arg<C>(0);
    if constexpr (C::SH) {  // x_c -> the all-reduce lanes; the leader sets the epoch once the lanes delivered x
        const uint32_t own = far_own_addr(C::A2_ADDR_SEM);
        for (uint32_t v = 0; v < C::HV; v++) {
            cb_wait_front(C::CB_XB, 1);
            qmk::mark(29);
            put_x<C>(get_read_ptr(C::CB_XB), s * C::T, C::T, v, own);
            noc_async_write_barrier();
            cb_pop_front(C::CB_XB, 1);
        }
        far_signal<C>(C::A2_OWN_SEM, C::A2_LANES);
    } else {
        for (uint32_t v = 0; v < C::HV; v++) {
            cb_wait_front(C::CB_XB, 1);
            qmk::mark(29);
            if constexpr (C::XDIRECT) {  // experiment: this core's x tiles straight into every reader rectangle
                static_assert(C::TRB == C::RB && C::HV == 1, "XDIRECT: tiny tiles, one half");
                mcast_land_all<C>(get_read_ptr(C::CB_XB), s * C::T * ltb<C, 2>(), C::T * ltb<C, 2>());
            } else {
                if constexpr (!(C::ABL & 1)) {  // timing ablation: x feed payload skipped
                    gather<C>(get_read_ptr(C::CB_XB), s * C::T, C::T, v);
                }
            }
            noc_async_write_barrier();
            cb_pop_front(C::CB_XB, 1);
        }
        gather_done<C>();  // XDIRECT: the leader only counts the writers, then sets the epoch
    }
    qmk::mark(30);
    if (s == 0) {
        leader_bcast<C>(C::SH || C::XDIRECT || (C::ABL & 1) ? 0 : 64, C::VAL_SEM);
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
        if constexpr (C::FEED_KIND == 0) {
            for (uint32_t r = 0; r < C::NRN; r++) {
                leader_round_n<C>(r, C::NRN, C::VAL_SEM_BR);
                if (r < C::NRN - 1) {
                    noc_semaphore_inc(leader_addr<C>(get_semaphore(C::LDONE_SEM)), 1);
                }
            }
        } else {
            leader_bcast<C>(
                C::FEED_KIND == 1 ? ((C::ABL & 8) ? 0 : 8) : (C::SH || C::XDIRECT || (C::ABL & 1) ? 0 : 64),
                C::VAL_SEM_BR);
        }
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
    constexpr uint32_t TB = ltb<C, 4>(), CH = 32 * C::RB * 4;
    if constexpr (C::SH) {  // this chip's d partial: glue core s < A1_NP sends landing tile s to the fp32 all-reduce,
        // whose result replaces the landing tiles on every glue core (SEM_D >= TGT_D)
        const uint32_t s = arg<C>(0);
        if (s < C::A1_NP) {
            using P = LanePos<C::A1_S, C::A1_QT, C::A1_V, C::A1_SEG>;
            static_assert(TB == C::A1_V, "d all-reduce: packed tile = landing tile");
            qmk::sem_wait_ge(C::SEM_D, C::TGT_DP);
            const uint32_t own = far_own_addr(C::A1_ADDR_SEM);
            noc_async_write(C::D_LAND + s * TB, lane_addr<C>(P::lane(s), own + P::off(s)), TB);
            noc_async_write_barrier();
            far_signal<C>(C::A1_OWN_SEM, C::A1_LANES);
        }
    }
    qmk::sem_wait_ge(C::SEM_D, C::TGT_D);
    for (uint32_t v = 0; v < C::HV; v++) {
        cb_reserve_back(C::CB_DIN, C::ND);
        const uint32_t w = get_write_ptr(C::CB_DIN);
        const uint32_t d = C::D_LAND + half_off<C, 4>(v);
        // D_G K-group partials (W_down x_local: group g's tile n at landing tile g D_NT + n) -> DIN chunks g / 8 + g
        for (uint32_t g = 0; g < C::D_G; g++) {
            if (arg<C>(1)) {  // h core (s < 8): d chunk s (tile s of the landing) -> DIN chunk g
                to_flat<trh<C>(), C::RB, 4, TB>(w + g * CH, d + (g * C::D_NT + arg<C>(0)) * TB, 1);
            }
            if constexpr (C::INJECT) {
                to_flat<trh<C>(), C::RB, 4, TB>(w + (8 + g) * CH, d + (g * C::D_NT + 8) * TB, 1);
            }
        }
        noc_async_read_barrier();
        cb_push_back(C::CB_DIN, C::ND);
    }
    qmk::mark(C::MARK);
}

// u (OutL1 of W_up: this core's 4 T tiles [TRB, 32] fp32 at U_LAND) -> CB_UIN (flat). C: CB_UIN, T, RB, TRB, NQ,
// SEM_U, TGT_U, U_LAND
template <class C>
FORCE_INLINE void gr_x_br() {
    using namespace gr;
    qmk::sem_wait_ge(C::SEM_U, C::TGT_U);
    for (uint32_t v = 0; v < C::HV; v++) {
        cb_reserve_back(C::CB_UIN, C::NQ);
        const uint32_t w = get_write_ptr(C::CB_UIN);
        to_flat<trh<C>(), C::RB, 4, ltb<C, 4>()>(w, C::U_LAND + half_off<C, 4>(v), C::NBR * C::T);
        noc_async_read_barrier();
        cb_push_back(C::CB_UIN, C::NQ);
    }
    qmk::mark(C::MARK);
}

// y (packed, bf16: tile n at n V, B face-0 rows then B face-1 rows, V = 64 B) of this core's tiles s T + t ->
// CB_YIN (flat, RB rows; rows B .. RB-1 zero). Y_MODE 1: after SEM_Y >= TGT_Y (the all-reduce); 0: no wait (stub).
// C: CB_YIN, T, B, RB, Y_MODE, Y_ADDR, SEM_Y, TGT_Y
template <class C>
FORCE_INLINE void gr_write_br() {
    using namespace gr;
    const uint32_t s = arg<C>(0);
    if constexpr (C::Y_MODE == 1) {
        qmk::sem_wait_ge(C::SEM_Y, C::TGT_Y);
    }
    constexpr uint32_t V = 64 * C::B;
    const uint32_t src = C::Y_ADDR + s * C::T * V;
    for (uint32_t v = 0; v < C::HV; v++) {
        cb_reserve_back(C::CB_YIN, 1);
        const uint32_t w = get_write_ptr(C::CB_YIN);
        const uint32_t bh = C::B - v * C::RB < C::RB ? C::B - v * C::RB : C::RB;  // valid rows of this half
        if (C::HV == 1 && C::B == C::RB) {
            local_copy(w, src, C::T * V);
        } else {
            if (bh < C::RB) {
                for (uint32_t i = 0; i < C::T * 16 * C::RB; i++) {
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(w)[i] = 0;
                }
            }
            // the all-reduce's packed tile (ArOut): B <= 16: B face-0 rows then B face-1 rows; B > 16: the whole
            // [32, 32] tile (faces 0 1 = rows 0-15, faces 2 3 = rows 16-31): half v's left / right 16 columns
            const uint32_t lo = C::B > 16 ? v * 1024 : v * 32 * C::RB;
            const uint32_t ro = C::B > 16 ? 512 + v * 1024 : 32 * C::B + v * 32 * C::RB;
            for (uint32_t t = 0; t < C::T; t++) {
                local_copy(w + t * 64 * C::RB, src + t * V + lo, 32 * bh);
                local_copy(w + t * 64 * C::RB + 32 * C::RB, src + t * V + ro, 32 * bh);
            }
        }
        noc_async_read_barrier();
        cb_push_back(C::CB_YIN, 1);
    }
    qmk::mark(C::MARK);
}
#endif  // BRISC

// ------------------------------------------------------------------------------------------------------- compute
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/eltwise_unary/rsqrt.h"
// gr_sfpu.hpp: inlined by the builder before this header (_Glue.headers: a frozen export compiles its own copy)
namespace gr {
ALWI void copy(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);  // copy_init does not set the unpacker format (CB_YIN / bf16 vs fp32)
    copy_init(cb);
    copy_tile(cb, i, d);
}
ALWI void copy_n(uint32_t cb, uint32_t n, uint32_t d0, uint32_t i0 = 0) {
    reconfig_data_format_srca(cb);
    copy_init(cb);
    for (uint32_t i = 0; i < n; i++) {
        copy_tile(cb, i0 + i, d0 + i);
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
// M (QMK_GR_NOFF): 0 n = r (1 + w) S -> NF and NB; 1 r (1 + w) (no S) -> NB only (the feed, before the norm
// reduction); 2 r (1 + w) S -> NF only (after it)
template <class C, int Q, int M = 0>
ALWI void norm_apply_tile(uint32_t v) {
    if constexpr (Q < C::NQ) {
        tile_regs_acquire();
        copy(C::CB_R, v * C::NQ + Q, 0);
        copy(C::CB_W, C::RB <= 4 ? Q : Q * 4 / C::RB, 1);  // the W chunks of RBW = min(RB, 4) rows (gr2_apply)
        if constexpr (M != 1) {
            copy(C::CB_SB, 0, 2);
        }
        MATH((SFPU_UNARY_INIT(unused)));
        GR_SFPU(gr2_apply, (C::RB, C::T, Q, C::NBR, M != 1));
        tile_regs_commit();
        tile_regs_wait();
        if constexpr (M != 1) {
            pack_from(C::CB_NF, 0, 1);
        }
        if constexpr (M != 2) {
            pack_from(C::CB_NB, 0, 1);
        }
        if constexpr (Q == 0 && M != 1) {
            if (v == 0) {
                GR_DBG(0);
            }
        }
        tile_regs_release();
        norm_apply_tile<C, Q + 1, M>(v);
    }
}
}  // namespace gr

// C: CB_R, CB_W, CB_MM, CB_PT, CB_INB, CB_SB, CB_NF, CB_NB, NG, T, RB, NQ, NI, FIRST, INV_H, EPS_BITS
template <class C>
FORCE_INLINE void gr_norm_tr() {
    using namespace gr;
    constexpr uint32_t NR = C::HV * C::NQ;  // r / (1 + w) pages: both halves
    if constexpr (C::FIRST) {  // the persistent CBs: the pack thread owns their counters (r is updated in place)
        cb_reserve_back(C::CB_R, NR);
        cb_push_back(C::CB_R, NR);
        cb_reserve_back(C::CB_MM, 1);
        cb_push_back(C::CB_MM, 1);
    }
    if constexpr (C::WAIT_ON) {
        cb_wait_front(C::CB_GT, 1);
        cb_pop_front(C::CB_GT, 1);
    }
    cb_wait_front(C::CB_R, NR);
    cb_wait_front(C::CB_W, C::NWP);
    cb_wait_front(C::CB_MM, 1);
    if constexpr (C::NOFF) {  // QMK_GR_NOFF (HV 1, x_local): the unscaled feed r (1 + w) first; S goes to gr_mid
        cb_reserve_back(C::CB_NB, C::NQ);
        norm_apply_tile<C, 0, 1>(0);
        cb_push_back(C::CB_NB, C::NQ);
    }
    // packed partial sums of r^2 -> CB_PT (one page per half)
    for (uint32_t v = 0; v < C::HV; v++) {
        cb_reserve_back(C::CB_PT, 1);
        tile_regs_acquire();
        copy_n(C::CB_R, C::NQ, 0, v * C::NQ);
        copy(C::CB_MM, 0, 6);
        MATH((SFPU_UNARY_INIT(unused)));
        GR_SFPU(gr2_partials, (C::RB, C::T, 6, 7, C::NBR));
        tile_regs_commit();
        tile_regs_wait();
        pack_from(C::CB_PT, 7, 1);
        if (v == 0) {
            GR_DBG(7);
        }
        tile_regs_release();
        cb_push_back(C::CB_PT, 1);
    }
    qmk::mark(24);
    for (uint32_t v = 0; v < C::HV; v++) {
        // total over the NG cores -> S = rsqrt(sum / 2048 + eps) -> CB_SB
        cb_wait_front(C::CB_INB, C::NI);
        cb_reserve_back(C::CB_SB, 1);
        tile_regs_acquire();
        copy_n(C::CB_INB, C::NI, 0);
        copy(C::CB_MM, 0, 6);
        MATH((SFPU_UNARY_INIT(unused)));
        GR_SFPU(gr2_total, (C::RB, C::NG, 6, 7, C::INV_H, C::EPS_BITS, C::NBR));
        rsqrt_tile_init();
        rsqrt_tile(7);
        tile_regs_commit();
        tile_regs_wait();
        pack_from(C::CB_SB, 7, 1);
        if (v == 0) {
            GR_DBG(7);
        }
        tile_regs_release();
        cb_push_back(C::CB_SB, 1);
        qmk::mark(25);
        cb_pop_front(C::CB_INB, C::NI);
        // n = r (1 + w) S -> CB_NF (fp32, kept for gr_x) and CB_NB (bf16, the feed)
        cb_wait_front(C::CB_SB, 1);
        cb_reserve_back(C::CB_NF, C::NQ);
        if constexpr (C::NOFF) {  // NB went out unscaled; S stays in CB_SB for gr_mid (gr2_gsum_s), which pops it
            norm_apply_tile<C, 0, 2>(v);
            cb_push_back(C::CB_NF, C::NQ);
        } else {
            cb_reserve_back(C::CB_NB, C::NQ);
            norm_apply_tile<C, 0>(v);
            cb_push_back(C::CB_NF, C::NQ);
            cb_push_back(C::CB_NB, C::NQ);
            cb_pop_front(C::CB_SB, 1);
        }
    }
    cb_pop_front(C::CB_W, C::NWP);
    qmk::mark(C::MARK);
}

// C: CB_DIN, CB_C, CB_HB, CB_MM, RB, ND, NH, INJECT; runtime has_h
template <class C>
FORCE_INLINE void gr_mid_tr() {
    using namespace gr;
    const bool has_h = get_arg_val<uint32_t>(C::RT + 1) != 0;
    for (uint32_t v = 0; v < C::HV; v++) {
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
        if constexpr (C::NOFF) {  // the K-group partials of the unscaled n, scaled by the norm's S -> chunks 0 / 8
            static_assert(C::D_G == 4 && C::HV == 1, "QMK_GR_NOFF: x_local, one glue half");
            cb_wait_front(C::CB_SB, 1);
            copy(C::CB_SB, 0, 7);
            MATH((SFPU_UNARY_INIT(unused)));
            GR_SFPU(gr2_gsum_s, (C::RB, C::D_G, C::INJECT, 7));
            cb_pop_front(C::CB_SB, 1);
        } else if constexpr (C::D_G > 1) {  // the K-group partials -> chunks 0 / 8
            MATH((SFPU_UNARY_INIT(unused)));
            GR_SFPU(gr2_gsum, (C::RB, C::D_G, C::INJECT));
        }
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
    }
    qmk::mark(C::MARK);
}

// C: CB_UIN, CB_NF, CB_XB, T, RB, NQ
template <class C>
FORCE_INLINE void gr_x_tr() {
    using namespace gr;
    for (uint32_t v = 0; v < C::HV; v++) {
        cb_wait_front(C::CB_UIN, C::NQ);
        cb_wait_front(C::CB_NF, C::NQ);
        cb_reserve_back(C::CB_XB, 1);
        tile_regs_acquire();
        copy_n(C::CB_UIN, C::NQ, 0);
        copy_n(C::CB_NF, C::NQ, C::NQ);
        sigmoid_tile_init();
        GR_SFPU(gr2_x, (C::RB, C::T, C::NQ, C::NBR));
        tile_regs_commit();
        tile_regs_wait();
        pack_from(C::CB_XB, 0, 1);
        tile_regs_release();
        cb_push_back(C::CB_XB, 1);
        cb_pop_front(C::CB_UIN, C::NQ);
        cb_pop_front(C::CB_NF, C::NQ);
    }
    qmk::mark(C::MARK);
}

// r_b += c_b * y, in place in CB_R (pop NQ, re-reserve the same pages). C: CB_R, CB_YIN, CB_C, T, RB, NQ
template <class C>
FORCE_INLINE void gr_write_tr() {
    using namespace gr;
    for (uint32_t v = 0; v < C::HV; v++) {  // half v = the front NQ pages of CB_R (FIFO: pop, re-reserve in place)
        cb_wait_front(C::CB_YIN, 1);
        cb_wait_front(C::CB_C, 1);
        tile_regs_acquire();
        copy_n(C::CB_R, C::NQ, 0);
        copy(C::CB_YIN, 0, C::NQ);
        copy(C::CB_C, 0, C::NQ + 1);
        MATH((SFPU_UNARY_INIT(unused)));
        if constexpr (C::SH) {  // one branch: c of this chip's branch (one-hot selector in the mask page)
            copy(C::CB_MM, 0, C::NQ + 2);
            MATH((SFPU_UNARY_INIT(unused)));
            GR_SFPU(gr2_write_sel, (C::RB, C::T, C::NQ));
        } else {
            GR_SFPU(gr2_write, (C::RB, C::T, C::NQ));
        }
        tile_regs_commit();
        cb_pop_front(C::CB_R, C::NQ);
        cb_reserve_back(C::CB_R, C::NQ);
        tile_regs_wait();
        pack_from(C::CB_R, 0, C::NQ);
        tile_regs_release();
        cb_push_back(C::CB_R, C::NQ);
        cb_pop_front(C::CB_YIN, 1);
        cb_pop_front(C::CB_C, 1);
    }
    qmk::mark(C::MARK);
}
#endif  // TRISC
