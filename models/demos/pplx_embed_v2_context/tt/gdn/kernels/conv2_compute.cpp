// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN conv2, compute, per unit (head block hb, row tile r), Dt = 4 column tiles:
//   A: y_i = silu(sum_d act[i*4+d] @ diag(w_d))    (the reader supplies act[i*4+d] = x[t-d]; taps accumulate in dest)
//      v head blocks: y -> cb_out. q / k: y -> cb_y
//   B: Gram diagonal G = sum_i y_i y_i^T (4 matmuls; its diagonal holds the row sums of y^2); the pack thread builds the
//      diagonal scaling tile D = I o rsqrt(|G| * cs + eps) (q: cs = 1/scale^2, eps_s = eps*cs -> scale*rsqrt(sum+eps))
//   C: out_i = D @ y_i -> cb_out
// The q/k stages are software-pipelined: iteration j runs A(j), C(j-2), B(j-1), so no stage waits on the pack of the
// stage just before it. v units flush the pipeline first (the writer expects unit order).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/matmul.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/compute_kernel_hw_startup.h"
#ifdef TRISC_PACK
#include "ckernel_sfpu_rsqrt.h"
#include "ckernel_sfpu_binop_with_unary.h"
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_softplus.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#include "conv2_silut.hpp"
#endif

// Every SFPU op (SiLU, rsqrt) runs on the PACK thread, on the DEST half the math thread just committed, so it
// overlaps the math thread's FPU work (tap matmuls, Gram matmuls, scaling). Nothing SFPU is left on the math thread:
// the SFPU's LRegs and programmable constants are shared, so the two threads must not both use it.
// SiLU and rsqrt both program Prgm0/1: the pack thread
// reloads the constants it needs before each (a few SFPLOADIs, no counter resets mid-flight).
#ifdef TRISC_PACK
inline void p_silu_consts() {
    ckernel::sfpu::sfpu_reciprocal_init<false>();
    ckernel::sfpu::_init_exp_hoisted_prgm_consts_();
}
inline void p_rsqrt_consts() {  // = sqrt_init<false> without its counter reset
    sfpi::vConstIntPrgm0 = 0x5f1110a0;
    sfpi::vConstFloatPrgm1 = 2.2825186f;
    sfpi::vConstFloatPrgm2 = 2.2533049f;
}
#endif
#ifdef TRISC_PACK
namespace ckernel::sfpu {
// dest tile 0 holds G = sum_i y_i y_i^T (its diagonal = the row sums of y^2), tile 1 the
// identity. D = I o rsqrt(|G| * cs + eps): the diagonal scaling matrix (out_i = D @ y_i). |G| keeps the off-diagonal
// lanes finite (they are zeroed by I; rsqrt of a negative would be NaN and NaN * 0 = NaN).
inline void gram_inv(uint32_t cs_bits, uint32_t eps_bits) {
    const sfpi::vFloat cs = Converter::as_float(cs_bits);
    const sfpi::vFloat eps = Converter::as_float(eps_bits);
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat gv = sfpi::dst_reg[0];
        sfpi::vFloat v = sfpi::abs(gv) * cs + eps;
        sfpi::vFloat r = _calculate_sqrt_body_<false, true, false>(v);
        sfpi::dst_reg[0] = r * sfpi::dst_reg[32];
        sfpi::dst_reg++;
    }
}
// G's diagonal lies in faces 0 and 3 only, and faces 1 / 2 of D = I o r are exactly 0 (r finite): the rsqrt runs on
// faces 0 / 3 and faces 1 / 2 are stored as 0 (same result, half the SFPU rows)
inline void gram_inv_diag(uint32_t cs_bits, uint32_t eps_bits, uint32_t* face) {
    const uint32_t f = (*face)++;
    if (f == 1 || f == 2) {
        const sfpi::vFloat zero = 0.0f;
#pragma GCC unroll 0
        for (int d = 0; d < 8; d++) {
            sfpi::dst_reg[0] = zero;
            sfpi::dst_reg++;
        }
        return;
    }
    gram_inv(cs_bits, eps_bits);
}
}  // namespace ckernel::sfpu
#endif
inline void p_sfpu_begin() {
    PACK(TTI_SEMWAIT(
        p_stall::STALL_TDMA | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO));
    PACK(TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ckernel::packer::get_packer_dest_offset()));
}
inline void p_sfpu_end() { PACK(TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)); }

namespace {
constexpr uint32_t Dt = 4, T = 4;
constexpr uint32_t cb_act = 0, cb_w = 1, cb_c = 2, cb_y = 4, cb_inv = 6, cb_out = 16;
}  // namespace

void kernel_main() {
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t eps_q = get_compile_time_arg_val(1);
    constexpr uint32_t eps_k = get_compile_time_arg_val(2);
    constexpr uint32_t HBQ = get_compile_time_arg_val(3);  // q head blocks [0, HBQ), k [HBQ, 2*HBQ), v after
    constexpr uint32_t CS_Q = get_compile_time_arg_val(4);  // 1/scale^2 (fp32 bits), q only; k uses 1.0
    const uint32_t s0 = get_arg_val<uint32_t>(0), n0 = get_arg_val<uint32_t>(1);
    const uint32_t s1 = get_arg_val<uint32_t>(2), n1 = get_arg_val<uint32_t>(3);
    const uint32_t s2 = get_arg_val<uint32_t>(4), n2 = get_arg_val<uint32_t>(5);
    const uint32_t u_count = n0 + n1 + n2;
    auto unit_of = [&](uint32_t j) { return j < n0 ? s0 + j : (j < n0 + n1 ? s1 + (j - n0) : s2 + (j - n0 - n1)); };
    auto is_qk = [&](uint32_t u) { return u / R < 2 * HBQ; };

    // conditional reconfigs (only the sources / packer whose format changes; most hand-offs are bf16 -> bf16)
    uint32_t last_a = cb_act, last_b = cb_w, last_p = cb_out;  // as compute_kernel_hw_startup leaves them
    auto rcfg = [&](uint32_t a, uint32_t b) {
        reconfig_data_format(last_a, a, last_b, b);
        last_a = a;
        last_b = b;
    };
    auto pcfg = [&](uint32_t c) {
        pack_reconfig_data_format(last_p, c);
        last_p = c;
    };
    auto stage_a = [&](bool qk) {
        const uint32_t cb_conv = qk ? cb_y : cb_out;
        cb_wait_front(cb_act, Dt * T);
        cb_reserve_back(cb_conv, Dt);
        rcfg(cb_w, cb_act);  // matmul(in0=act, in1=w): in1 -> srcA, in0 -> srcB
        pcfg(cb_conv);
        matmul_init(cb_act, cb_w);
        tile_regs_acquire();
        for (uint32_t i = 0; i < Dt; i++) {
            for (uint32_t d = 0; d < T; d++) {
                matmul_tiles(cb_act, cb_w, i * T + d, d * Dt + i, i);
            }
        }
        tile_regs_commit();
        p_sfpu_begin();
        PACK((p_silu_consts()));
        PACK((sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2));
        for (uint32_t i = 0; i < Dt; i++) {
            // bf16-grade SiLU (y is bf16 anyway), two rows interleaved (conv2_silut.hpp)
            PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, silu_tti_face2, i, VectorMode::RC)));
        }
        p_sfpu_end();
        for (uint32_t i = 0; i < Dt; i++) {
            pack_tile(i, cb_conv, i);
        }
        tile_regs_release();
        cb_push_back(cb_conv, Dt);
        cb_pop_front(cb_act, Dt * T);
    };

    // B for the unit whose y is at tile offset y_off of cb_y's front
    auto stage_b = [&](uint32_t u, uint32_t y_off) {
        const bool isq = (u / R) < HBQ;
        cb_wait_front(cb_y, y_off + Dt);
        cb_reserve_back(cb_inv, 1);
        rcfg(cb_y, cb_y);
        pcfg(cb_inv);
        matmul_init(cb_y, cb_y, 1);  // in1 transposed: y_i @ y_i^T
        tile_regs_acquire();
        for (uint32_t i = 0; i < Dt; i++) {
            matmul_tiles(cb_y, cb_y, y_off + i, y_off + i, 0);
        }
        copy_init(cb_c);
        copy_tile(cb_c, 2, 1);  // identity
        tile_regs_commit();
        p_sfpu_begin();
        PACK((p_rsqrt_consts()));
        uint32_t gface = 0;
        PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, gram_inv_diag, 0, VectorMode::RC,
                                               isq ? CS_Q : 0x3f800000u, isq ? eps_q : eps_k, &gface)));
        p_sfpu_end();
        pack_tile(0, cb_inv, 0);
        tile_regs_release();
        cb_push_back(cb_inv, 1);
    };

    // C for the unit at cb_y's front (pops it) with the inv at cb_inv's front
    auto stage_c = [&]() {
        cb_wait_front(cb_y, Dt);
        cb_wait_front(cb_inv, 1);
        cb_reserve_back(cb_out, Dt);
        rcfg(cb_y, cb_inv);
        pcfg(cb_out);
        matmul_init(cb_inv, cb_y);  // in0 = D (srcB), in1 = y_i (srcA): D @ y_i scales row r by D[r, r]
        tile_regs_acquire();
        for (uint32_t i = 0; i < Dt; i++) {
            matmul_tiles(cb_inv, cb_y, 0, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < Dt; i++) {
            pack_tile(i, cb_out, i);
        }
        tile_regs_release();
        cb_push_back(cb_out, Dt);
        cb_pop_front(cb_inv, 1);
        cb_pop_front(cb_y, Dt);
    };

    compute_kernel_hw_startup(cb_act, cb_w, cb_out);
    silu_tile_init_pack();  // the pack thread's one-time SFPU setup (config reg, addr mods) + SiLU constants
    cb_wait_front(cb_c, 3);
    uint32_t cur_hb = 0xFFFFFFFF;
    // pending q/k units: pc = units with A done and B done (awaiting C, at most 1), pb = with A done only (at most 1)
    uint32_t pc = 0, pb = 0, ub = 0;  // ub = the unit awaiting B
    for (uint32_t j = 0; j < u_count; j++) {
        const uint32_t u = unit_of(j);
        const uint32_t hb = u / R;
        const bool qk = is_qk(u);
        if (!qk) {  // flush: the writer expects unit order (C first: tile offsets into cb_y must not wrap)
            while (pc) {
                stage_c();
                pc--;
            }
            if (pb) {
                stage_b(ub, 0);
                stage_c();
                pb = 0;
            }
        }
        if (hb != cur_hb) {
            if (cur_hb != 0xFFFFFFFF) {
                cb_pop_front(cb_w, T * Dt);
            }
            cb_wait_front(cb_w, T * Dt);
            cur_hb = hb;
        }
        stage_a(qk);
        if (!qk) {
            continue;
        }
        if (pc) {  // C(j-2)
            stage_c();
            pc--;
        }
        if (pb) {  // B(j-1): its y is at cb_y's front now (C(j-2) popped)
            stage_b(ub, 0);
            pc++;
        }
        pb = 1;
        ub = u;
    }
    while (pc) {
        stage_c();
        pc--;
    }
    if (pb) {
        stage_b(ub, 0);
        stage_c();
    }
}
