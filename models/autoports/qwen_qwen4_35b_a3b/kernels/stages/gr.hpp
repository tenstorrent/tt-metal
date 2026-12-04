// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Gated residual (GR) glue stages of the fused decode layer (tt/mk/gr_stage.py; builder-only, uses qmk::).
// The residual stream r [B, 4 x 2048] fp32 lives in L1 on NG glue cores ("gr" role): core s owns, of every branch b
// (= 2048-column group), the T = 64 / NG column tiles s T .. s T + T - 1, i.e. r tiles j = b T + t (CB_R, persistent
// tensor, [32, 32] fp32 tiles; rows >= B are zero and stay zero). All glue math is on full [32, 32] tiles in DST (fp32,
// full sync): an [TR, 32] activation tile (TR 16 / 32) is byte-identical to the first TR rows of a [32, 32] tile, so
// inputs land in the first half of a page and outputs send the first TR rows.
//
// One GR read + write (Qwen4MoeTextGatedResidual):
//   gr_norm   n = r * rsqrt(mean_branch(r^2) + eps) * (1 + w): per-core sums of r^2 per branch, SFPU row sums packed
//             into one tile (gr_sfpu.hpp), all-gathered over the NG cores (CB_INB slot s, semaphore SEM_P, summed in
//             the same order everywhere), rsqrt, per-branch broadcast tiles, SFPU products (all fp32, no FPU).
//             n bf16 -> n buffer on the producer P (tile b 64 + s T + t) + SEM_N; n fp32 kept (CB_NF).
//   [Matvec W_down | W_inj (8192 -> 256 + 4) -> OutL1 on every glue core: d tiles 0..8, SEM_D]
//   gr_mid    c = 2 sigmoid(d[:, 256 + b] / 4) -> per-branch broadcast tiles (CB_C, kept for the write); core 0
//   (HAS_H):
//             h = silu(d[:, :256] / 4) bf16 -> h buffer on P + SEM_H
//   [Matvec W_up (256 -> 8192, columns permuted core-major) -> OutL1, core s gets its 4T tiles, SEM_U]
//   gr_x      x = mean_b sigmoid(u_b) n_b over this core's T column tiles -> x buffer on P (tile s T + t) + SEM_X
//   gr_write  r_b += c_b * y (y [B, 2048] bf16: the all-reduced block output, this core's tiles s T + t)
// Every wait is on a cumulative semaphore target given by the builder (never reset).
#pragma once

#include <cstdint>

namespace gr {
constexpr uint32_t P32 = 4096, P16 = 2048;  // [32, 32] fp32 / bf16 pages
}  // namespace gr

#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
namespace gr {
// base of a CB's ring (same address on every core of the role)
FORCE_INLINE uint32_t cb_base(uint32_t cb) {
    return get_local_cb_interface(cb).fifo_limit - get_local_cb_interface(cb).fifo_size;
}
// wait until the semaphore `sem` of core (x, y) reaches target (polled over the NoC, trid 3; scratch: 16 B at tmp)
FORCE_INLINE void remote_wait(uint32_t x, uint32_t y, uint32_t sem, uint32_t target, uint32_t tmp) {
    const uint64_t ra = get_noc_addr(x, y, get_semaphore(sem));
    volatile tt_l1_ptr uint32_t* p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tmp);
    while (true) {
        noc_async_read(ra, tmp, 4);
        noc_async_read_barrier();
        invalidate_l1_cache();
        if (*p >= target) {
            return;
        }
        for (volatile uint32_t d = 0; d < 32; d++) {
        }
    }
}
FORCE_INLINE void zero(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    for (uint32_t o = 0; o < bytes; o += MEM_ZEROS_SIZE) {
        noc_async_read(z, dst + o, MEM_ZEROS_SIZE);
    }
}
}  // namespace gr
#endif

// ------------------------------------------------------------------------------------------------- data movement
// Shared runtime args (every gr_* call, at C::RT): 0 s, 1 has_h, 2 P x, 3 P y, 4 holder x, 5 holder y,
// 6 .. 6 + 2 NG: the NG glue cores' NoC (x, y) in core order. Stage-specific args follow at C::RT + 6 + 2 NG.
#if defined(COMPILE_FOR_NCRISC)
// C: CB_PT, CB_INB, CB_NB, NG, T, TR, SEM_P, TGT_P, SEM_N, N_ADDR
template <class C>
FORCE_INLINE void gr_norm_nc() {
    using namespace gr;
    const uint32_t r = C::RT;
    const uint32_t s = get_arg_val<uint32_t>(r + 0);
    const uint32_t px = get_arg_val<uint32_t>(r + 2), py = get_arg_val<uint32_t>(r + 3);
    // partial row sums -> slot s of every core's inbox
    cb_wait_front(C::CB_PT, 1);
    const uint32_t src = get_read_ptr(C::CB_PT);
    const uint32_t inb = cb_base(C::CB_INB) + s * P32;
    for (uint32_t i = 0; i < C::NG; i++) {
        noc_async_write(
            src,
            get_noc_addr(get_arg_val<uint32_t>(r + 6 + 2 * i), get_arg_val<uint32_t>(r + 7 + 2 * i), inb),
            P32);  // fmt: skip
    }
    noc_async_write_barrier();
    for (uint32_t i = 0; i < C::NG; i++) {
        noc_semaphore_inc(
            get_noc_addr(
                get_arg_val<uint32_t>(r + 6 + 2 * i), get_arg_val<uint32_t>(r + 7 + 2 * i), get_semaphore(C::SEM_P)),
            1);  // fmt: skip
    }
    cb_pop_front(C::CB_PT, 1);
    qmk::sem_wait_ge(C::SEM_P, C::TGT_P);
    cb_reserve_back(C::CB_INB, C::NG);
    cb_push_back(C::CB_INB, C::NG);
    // n (bf16) -> the producer's n buffer [TR, 8192]
    constexpr uint32_t NT = 4 * C::T, TB = C::TR * 64;
    cb_wait_front(C::CB_NB, NT);
    const uint32_t nb = get_read_ptr(C::CB_NB);
    for (uint32_t b = 0; b < 4; b++) {
        for (uint32_t t = 0; t < C::T; t++) {
            noc_async_write(
                nb + (b * C::T + t) * P16, get_noc_addr(px, py, C::N_ADDR + (b * 64 + s * C::T + t) * TB), TB);
        }
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(C::SEM_N)), 1);
    cb_pop_front(C::CB_NB, NT);
    qmk::mark(C::MARK);
}

// C: CB_HB, TR, SEM_H, H_ADDR
template <class C>
FORCE_INLINE void gr_mid_nc() {
    using namespace gr;
    const uint32_t r = C::RT;
    if (get_arg_val<uint32_t>(r + 1)) {
        const uint32_t px = get_arg_val<uint32_t>(r + 2), py = get_arg_val<uint32_t>(r + 3);
        constexpr uint32_t TB = C::TR * 64;
        cb_wait_front(C::CB_HB, 8);
        const uint32_t hb = get_read_ptr(C::CB_HB);
        for (uint32_t j = 0; j < 8; j++) {
            noc_async_write(hb + j * P16, get_noc_addr(px, py, C::H_ADDR + j * TB), TB);
        }
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(C::SEM_H)), 1);
        cb_pop_front(C::CB_HB, 8);
    }
    qmk::mark(C::MARK);
}

// C: CB_XB, T, TR, SEM_X, X_ADDR
template <class C>
FORCE_INLINE void gr_x_nc() {
    using namespace gr;
    const uint32_t r = C::RT;
    const uint32_t s = get_arg_val<uint32_t>(r + 0);
    const uint32_t px = get_arg_val<uint32_t>(r + 2), py = get_arg_val<uint32_t>(r + 3);
    constexpr uint32_t TB = C::TR * 64;
    cb_wait_front(C::CB_XB, C::T);
    const uint32_t xb = get_read_ptr(C::CB_XB);
    for (uint32_t t = 0; t < C::T; t++) {
        noc_async_write(xb + t * P16, get_noc_addr(px, py, C::X_ADDR + (s * C::T + t) * TB), TB);
    }
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(px, py, get_semaphore(C::SEM_X)), 1);
    cb_pop_front(C::CB_XB, C::T);
    qmk::mark(C::MARK);
}
#endif  // NCRISC

#if defined(COMPILE_FOR_BRISC)
// d tiles (OutL1 of the W_down | W_inj matvec, [TR, 32] fp32 at D_ADDR) -> CB_DIN pages. C: CB_DIN, TR, SEM_D, TGT_D,
// D_ADDR, ND
template <class C>
FORCE_INLINE void gr_mid_br() {
    using namespace gr;
    qmk::sem_wait_ge(C::SEM_D, C::TGT_D);
    constexpr uint32_t TB = C::TR * 128;
    cb_reserve_back(C::CB_DIN, C::ND);
    const uint32_t w = get_write_ptr(C::CB_DIN);
    for (uint32_t j = 0; j < C::ND; j++) {
        noc_async_read(get_noc_addr(C::D_ADDR + j * TB), w + j * P32, TB);
    }
    noc_async_read_barrier();
    cb_push_back(C::CB_DIN, C::ND);
    qmk::mark(C::MARK);
}

// this core's u tiles (W_up OutL1, per-destination range: tile j = b T + t at U_ADDR + j TB) -> CB_UIN.
// C: CB_UIN, T, TR, U_FP32, SEM_U, TGT_U, U_ADDR
template <class C>
FORCE_INLINE void gr_x_br() {
    using namespace gr;
    constexpr uint32_t NT = 4 * C::T, TB = C::TR * (C::U_FP32 ? 128 : 64), PG = C::U_FP32 ? P32 : P16;
    cb_reserve_back(C::CB_UIN, NT);
    const uint32_t w = get_write_ptr(C::CB_UIN);
    qmk::sem_wait_ge(C::SEM_U, C::TGT_U);
    for (uint32_t j = 0; j < NT; j++) {
        noc_async_read(get_noc_addr(C::U_ADDR + j * TB), w + j * PG, TB);
    }
    noc_async_read_barrier();
    cb_push_back(C::CB_UIN, NT);
    qmk::mark(C::MARK);
}

// y tiles s T + t -> CB_YIN (bf16 pages; rows >= B zero). Y_MODE 0: [TR, 2048] bf16 TILE tensor (interleaved, Y_DRAM),
// no wait; 1: the all-reduce's packed result at Y_ADDR on this core (tile n at n V; B <= 16: B face-0 rows then B
// face-1 rows, V = 64 B; else whole [32, 32] tiles), after SEM_Y >= TGT_Y. C: CB_YIN, T, TR, B, Y_MODE, Y_DRAM, Y_ADDR,
// SEM_Y, TGT_Y
template <class C>
FORCE_INLINE void gr_write_br() {
    using namespace gr;
    const uint32_t s = get_arg_val<uint32_t>(C::RT + 0);
    cb_reserve_back(C::CB_YIN, C::T);
    const uint32_t w = get_write_ptr(C::CB_YIN);
    if constexpr (C::Y_MODE == 0) {
        constexpr uint32_t TB = C::TR * 64;
        const auto acc = TensorAccessor(tensor_accessor::make_interleaved_dspec<C::Y_DRAM != 0>(), C::Y_ADDR, TB);
        if constexpr (C::TR < 32) {
            zero(w, C::T * P16);
            noc_async_read_barrier();
        }
        for (uint32_t t = 0; t < C::T; t++) {
            noc_async_read(acc.get_noc_addr(s * C::T + t), w + t * P16, TB);
        }
    } else {
        qmk::sem_wait_ge(C::SEM_Y, C::TGT_Y);
        if constexpr (C::B <= 16) {
            zero(w, C::T * P16);
            noc_async_read_barrier();
            constexpr uint32_t V = 64 * C::B, H = 32 * C::B;
            for (uint32_t t = 0; t < C::T; t++) {
                const uint32_t src = C::Y_ADDR + (s * C::T + t) * V;
                noc_async_read(get_noc_addr(src), w + t * P16, H);
                noc_async_read(get_noc_addr(src + H), w + t * P16 + 512, H);
            }
        } else {
            for (uint32_t t = 0; t < C::T; t++) {
                noc_async_read(get_noc_addr(C::Y_ADDR + (s * C::T + t) * P16), w + t * P16, P16);
            }
        }
    }
    noc_async_read_barrier();
    cb_push_back(C::CB_YIN, C::T);
    qmk::mark(C::MARK);
}
#endif  // BRISC

// ------------------------------------------------------------------------------------------------------- compute
#if defined(COMPILE_FOR_TRISC)
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "models/autoports/qwen_qwen4_35b_a3b/kernels/stages/gr_sfpu.hpp"
namespace gr {
ALWI void copy(uint32_t cb, uint32_t i, uint32_t d) {
    reconfig_data_format_srca(cb);  // copy_init does not set the unpacker format (CB_YIN is bf16, the rest fp32)
    copy_init(cb);
    copy_tile(cb, i, d);
}
ALWI void scale(uint32_t d, uint32_t bits, VectorMode vm = VectorMode::RC) {
    binop_with_scalar_tile_init();
    mul_unary_tile(d, bits, vm);
}
// rows >= 16 of every glue tile are padding when TR <= 16 (B <= 16): elementwise SFPU work on faces 0, 1 only
template <class C>
constexpr VectorMode vm_of() {
    return C::TR <= 16 ? VectorMode::R : VectorMode::RC;
}
ALWI void pack_from(uint32_t cb, uint32_t d0, uint32_t n) {
    pack_reconfig_data_format(cb);
    for (uint32_t j = 0; j < n; j++) {
        pack_tile(d0 + j, cb);
    }
}
ALWI void pack_n(uint32_t cb, uint32_t n) { pack_from(cb, 0, n); }
constexpr uint32_t F_QUARTER = 0x3E800000u, F_TWO = 0x40000000u;
}  // namespace gr
#define GR_SFPU(FN, TARGS) MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, FN, TARGS, 0, VectorMode::RC_custom)))
// debug (C::DBG): copies of intermediate DST tiles into CB_DBG (a tensor-backed dump, filled in order, never popped)
#define GR_DBG(d)                             \
    if constexpr (C::DBG) {                   \
        pack_reconfig_data_format(C::CB_DBG); \
        cb_reserve_back(C::CB_DBG, 1);        \
        pack_tile(d, C::CB_DBG);              \
        cb_push_back(C::CB_DBG, 1);           \
    }

// C: CB_R, CB_W, CB_MM, CB_PT, CB_INB, CB_RSB, CB_NF, CB_NB, NG, T (= 4), FIRST, INV_H, EPS_BITS
// (CB_MM: 2 lane-mask tiles, used by gr_mid_tr)
template <class C>
FORCE_INLINE void gr_norm_tr() {
    using namespace gr;
    static_assert(C::T == 4, "GR glue: 4 column tiles per branch per core");
    constexpr uint32_t NT = 4 * C::T;
    constexpr VectorMode VM = vm_of<C>();
    if constexpr (C::FIRST) {  // the persistent CBs: the pack thread owns their counters (r is updated in place)
        cb_reserve_back(C::CB_R, NT);
        cb_push_back(C::CB_R, NT);
        cb_reserve_back(C::CB_MM, 2);
        cb_push_back(C::CB_MM, 2);
    }
    cb_reserve_back(C::CB_W, NT);  // this GR's (1 + w) tiles (its own tensor-backed CB, used once)
    cb_push_back(C::CB_W, NT);
    cb_wait_front(C::CB_R, NT);
    cb_wait_front(C::CB_W, NT);
    // per-branch sums of r^2 over this core's tiles (slots 0..3) -> packed row sums (slot 5) -> CB_PT
    cb_reserve_back(C::CB_PT, 1);
    tile_regs_acquire();
    for (uint32_t b = 0; b < 4; b++) {
        copy(C::CB_R, b * C::T, b);
        mul_binary_tile_init();
        mul_binary_tile(b, b, b, VM);
        for (uint32_t t = 1; t < C::T; t++) {
            copy(C::CB_R, b * C::T + t, 4);
            mul_binary_tile_init();
            mul_binary_tile(4, 4, 4, VM);
            add_binary_tile_init();
            add_binary_tile(b, 4, b, VM);
        }
    }
    MATH((SFPU_UNARY_INIT(unused)));
    GR_SFPU(gr_rowsum4, (5));
    tile_regs_commit();
    tile_regs_wait();
    pack_from(C::CB_PT, 5, 1);
    GR_DBG(5);
    tile_regs_release();
    cb_push_back(C::CB_PT, 1);
    // total over the NG cores (same order everywhere) -> rs = rsqrt(sum / 2048 + eps) -> per-branch tiles (CB_RSB)
    cb_wait_front(C::CB_INB, C::NG);
    cb_reserve_back(C::CB_RSB, 4);
    tile_regs_acquire();
    copy(C::CB_INB, 0, 0);
    for (uint32_t i = 1; i < C::NG; i++) {
        copy(C::CB_INB, i, 1);
        add_binary_tile_init();
        add_binary_tile(0, 1, 0);
    }
    binop_with_scalar_tile_init();
    mul_unary_tile(0, C::INV_H);
    add_unary_tile(0, C::EPS_BITS);
    rsqrt_tile_init();
    rsqrt_tile(0);
    MATH((SFPU_UNARY_INIT(unused)));
    GR_SFPU(gr_unpack_value, (0, 1, 0));
    GR_SFPU(gr_unpack_value, (0, 2, 1));
    GR_SFPU(gr_unpack_value, (0, 3, 2));
    GR_SFPU(gr_unpack_value, (0, 4, 3));
    tile_regs_commit();
    tile_regs_wait();
    pack_from(C::CB_RSB, 1, 4);
    GR_DBG(0);
    GR_DBG(1);
    tile_regs_release();
    cb_push_back(C::CB_RSB, 4);
    cb_pop_front(C::CB_INB, C::NG);
    // n = r * rs_b * (1 + w) -> CB_NF (fp32, kept for gr_x) and CB_NB (bf16, sent)
    cb_wait_front(C::CB_RSB, 4);
    cb_reserve_back(C::CB_NF, NT);
    cb_reserve_back(C::CB_NB, NT);
    for (uint32_t b = 0; b < 4; b++) {
        tile_regs_acquire();
        copy(C::CB_RSB, b, 4);
        for (uint32_t t = 0; t < C::T; t++) {
            copy(C::CB_R, b * C::T + t, t);
            mul_binary_tile_init();
            mul_binary_tile(t, 4, t, VM);
            copy(C::CB_W, b * C::T + t, 5);
            mul_binary_tile_init();
            mul_binary_tile(t, 5, t, VM);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_n(C::CB_NF, C::T);
        pack_n(C::CB_NB, C::T);
        if (b == 0) {
            GR_DBG(0);
        }
        tile_regs_release();
    }
    cb_push_back(C::CB_NF, NT);
    cb_push_back(C::CB_NB, NT);
    cb_pop_front(C::CB_RSB, 4);
    cb_pop_front(C::CB_W, NT);
    qmk::mark(C::MARK);
}

// C: CB_DIN, CB_C, CB_HB, CB_MM, ND, INJECT; runtime has_h
template <class C>
FORCE_INLINE void gr_mid_tr() {
    using namespace gr;
    const bool has_h = get_arg_val<uint32_t>(C::RT + 1) != 0;
    constexpr VectorMode VM = vm_of<C>();
    cb_wait_front(C::CB_DIN, C::ND);
    if constexpr (C::INJECT) {  // c = 2 sigmoid(inj / 4) (d tile 8, columns 0..3) -> per-branch broadcast tiles
        cb_wait_front(C::CB_MM, 2);
        cb_reserve_back(C::CB_C, 4);
        tile_regs_acquire();
        copy(C::CB_DIN, 8, 0);
        scale(0, F_QUARTER);
        sigmoid_tile_init();
        sigmoid_tile(0);
        scale(0, F_TWO);
        copy(C::CB_MM, 0, 5);
        copy(C::CB_MM, 1, 6);
        MATH((SFPU_UNARY_INIT(unused)));
        GR_SFPU(gr_col_bcast, (0, 1, 0, 5));
        GR_SFPU(gr_col_bcast, (0, 2, 1, 5));
        GR_SFPU(gr_col_bcast, (0, 3, 2, 6));
        GR_SFPU(gr_col_bcast, (0, 4, 3, 6));
        tile_regs_commit();
        tile_regs_wait();
        pack_from(C::CB_C, 1, 4);
        tile_regs_release();
        cb_push_back(C::CB_C, 4);
    }
    if (has_h) {
        cb_reserve_back(C::CB_HB, 8);
        tile_regs_acquire();
        copy_init(C::CB_DIN);
        for (uint32_t j = 0; j < 8; j++) {
            copy_tile(C::CB_DIN, j, j);
        }
        binop_with_scalar_tile_init();
        for (uint32_t j = 0; j < 8; j++) {
            mul_unary_tile(j, F_QUARTER, VM);
        }
        silu_tile_init();
        for (uint32_t j = 0; j < 8; j++) {
            MATH((SFPU_UNARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_silu, (DST_ACCUM_MODE, 8), j, VM)));
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_n(C::CB_HB, 8);
        tile_regs_release();
        cb_push_back(C::CB_HB, 8);
    }
    cb_pop_front(C::CB_DIN, C::ND);
    qmk::mark(C::MARK);
}

// C: CB_UIN, CB_NF, CB_XB, T
template <class C>
FORCE_INLINE void gr_x_tr() {
    using namespace gr;
    constexpr uint32_t NT = 4 * C::T;
    cb_wait_front(C::CB_UIN, NT);
    cb_wait_front(C::CB_NF, NT);
    cb_reserve_back(C::CB_XB, C::T);
    constexpr VectorMode VM = vm_of<C>();
    for (uint32_t t = 0; t < C::T; t++) {
        tile_regs_acquire();
        for (uint32_t b = 0; b < 4; b++) {
            const uint32_t d = b == 0 ? 0 : 1;
            copy(C::CB_UIN, b * C::T + t, d);
            sigmoid_tile_init();
            sigmoid_tile<VM>(d);
            copy(C::CB_NF, b * C::T + t, 2);
            mul_binary_tile_init();
            mul_binary_tile(d, 2, d, VM);
            if (b) {
                add_binary_tile_init();
                add_binary_tile(0, 1, 0, VM);
            }
        }
        scale(0, F_QUARTER, VM);
        tile_regs_commit();
        tile_regs_wait();
        pack_reconfig_data_format(C::CB_XB);
        pack_tile(0, C::CB_XB);
        tile_regs_release();
    }
    cb_push_back(C::CB_XB, C::T);
    cb_pop_front(C::CB_UIN, NT);
    cb_pop_front(C::CB_NF, NT);
    qmk::mark(C::MARK);
}

// r_b += c_b * y, in place in CB_R (pop T, re-reserve the same pages). C: CB_R, CB_YIN, CB_C, T
template <class C>
FORCE_INLINE void gr_write_tr() {
    using namespace gr;
    cb_wait_front(C::CB_YIN, C::T);
    cb_wait_front(C::CB_C, 4);
    constexpr VectorMode VM = vm_of<C>();
    for (uint32_t b = 0; b < 4; b++) {
        tile_regs_acquire();
        copy(C::CB_C, b, 4);
        for (uint32_t t = 0; t < C::T; t++) {
            copy(C::CB_R, t, t);
            copy(C::CB_YIN, t, 5);
            mul_binary_tile_init();
            mul_binary_tile(5, 4, 5, VM);
            add_binary_tile_init();
            add_binary_tile(t, 5, t, VM);
        }
        tile_regs_commit();
        cb_pop_front(C::CB_R, C::T);
        cb_reserve_back(C::CB_R, C::T);
        tile_regs_wait();
        pack_n(C::CB_R, C::T);
        tile_regs_release();
        cb_push_back(C::CB_R, C::T);
    }
    cb_pop_front(C::CB_YIN, C::T);
    cb_pop_front(C::CB_C, 4);
    qmk::mark(C::MARK);
}
#endif  // TRISC
