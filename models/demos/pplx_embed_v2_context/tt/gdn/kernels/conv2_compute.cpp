// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
// pplx GDN conv2, compute, per unit (head block hb, row tile r), Dt = 4 column tiles:
//   A: y_i = silu(sum_d act[i*4+d] @ diag(w_d))    (the reader supplies act[i*4+d] = x[t-d]; taps accumulate in dest)
//      v head blocks: y -> cb_out. q / k: y -> cb_y (+ y^2 -> cb_sq when FUSED_SQ: SFPU squares in dest slots 4..7)
//   B: [sq = y * y (FPU pass) unless FUSED_SQ]; inv = rsqrt(rowsum_128(sq) * cs + eps_s) (row sum through a matmul with
//      a constant tile, so every column holds the row value; q: cs = 1/scale^2, eps_s = eps*cs -> scale*rsqrt(sum+eps))
//   C: out_i = y_i * inv -> cb_out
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
#include "conv2_prof.hpp"
#ifdef TRISC_PACK
#include "ckernel_sfpu_rsqrt.h"
#include "ckernel_sfpu_binop_with_unary.h"
#include "ckernel_sfpu_sigmoid.h"
#include "ckernel_sfpu_softplus.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"
#endif
#ifdef CONV2_SILUP
#include "conv2_silup.hpp"
#endif

// PSFPU = 1: every SFPU op (SiLU, eps add, rsqrt) runs on the PACK thread, on the DEST half the math thread just
// committed (kda conv's / minimal_matmul's pack_sfpu pattern), so it overlaps the math thread's FPU work (tap
// matmuls, squares, row sums, scaling). Nothing SFPU is left on the math thread: the SFPU's LRegs and programmable
// constants are shared, so the two threads must not both use it. SiLU and rsqrt both program Prgm0/1: the pack thread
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
// GRAM norm (gdn-pre): dest tile 0 holds G = sum_i y_i y_i^T (its diagonal = the row sums of y^2), tile 1 the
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
// GDIAG (define CONV2_GDIAG): G's diagonal lies in faces 0 and 3 only, and faces 1 / 2 of D = I o r are
// exactly 0 (r finite), so the rsqrt runs on 2 faces and faces 1 / 2 are stored as 0. Bit-identical, half the SFPU rows.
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
// SILU2 (define CONV2_SILU2): calculate_silu<false> (bf16-grade: exp_21f + 1-Newton reciprocal + bf16 RNE)
// on TWO rows per loop step: the same ops on independent rows, so the compiler can fill each chain's SFPMAD latency
// slots with the other chain's work (one chain alone: 26 instructions + ~9 stall cycles per row, 35 cycles measured).
inline void silu_pair() {
    sfpi::vFloat c0 = EXP_21F_C0, c1 = EXP_21F_C1;
#pragma GCC unroll 4
    for (int d = 0; d < 4; d++) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::vFloat s0 = _sfpu_sigmoid_prgm_<false>(x0, c0, c1, sfpi::vConstFloatPrgm2, EXP_FP32_NEG_LN2_HI,
                                                      EXP_FP32_P0, EXP_FP32_P1);
        sfpi::vFloat s1 = _sfpu_sigmoid_prgm_<false>(x1, c0, c1, sfpi::vConstFloatPrgm2, EXP_FP32_NEG_LN2_HI,
                                                      EXP_FP32_P0, EXP_FP32_P1);
        sfpi::dst_reg[0] = sfpi::convert<sfpi::vFloat16b>(x0 * s0, sfpi::RoundMode::Nearest);
        sfpi::dst_reg[1] = sfpi::convert<sfpi::vFloat16b>(x1 * s1, sfpi::RoundMode::Nearest);
        sfpi::dst_reg += 2;
    }
}
// SILUT (define CONV2_SILUT): calculate_silu<false> (bf16-grade) as hand-issued instructions, TWO rows
// interleaved. The per-row ops are the exact instruction words the SFPI compiler emits for silu_tile_pack<false>
// (objdump of the shipped kernel,: 26 per row incl. a 2-cycle-latency MAD chain = 35 cycles/row
// measured), with registers renamed so rows A (dest +0) and B (dest +2) are independent: each dependent op then has the
// other row's op in its latency slot. x is re-loaded from dest before the final multiply (frees its LReg).
// Regs A: P=L0 E=L5 T=L6, B: P=L1 E=L3 T=L7; c0 = L2, c1 = L4, c2 = Prgm2 (L14); L9 = 0, L10 = 1, L12 = 2 (Prgm0),
// L13 = 1/ln2 (Prgm1). Bit-identical to calculate_silu<false> (same ops on the same values).
inline void silu_tti_face() {
    TTI_SFPLOADI(2, 2, 0x3885);  // c0 = 1.0017248 (0x3f803885)
    TTI_SFPLOADI(2, 8, 0x3f80);
    TTI_SFPLOADI(4, 2, 0x5ada);  // c1 = 7.8396e-08 (0x33a85ada)
    TTI_SFPLOADI(4, 8, 0x33a8);
#pragma GCC unroll 0
    for (int p = 0; p < 4; p++) {
        TTI_SFPLOAD(6, 0, 7, 0);
        TTI_SFPLOAD(7, 0, 7, 2);
        TTI_SFPLOADI(0, 0, 0x42fe);  // 127
        TTI_SFPLOADI(1, 0, 0x42fe);
        TTI_SFPMAD(6, 13, 0, 0, 1);  // P = -x / ln2 + 127
        TTI_SFPMAD(7, 13, 1, 1, 1);
#if CONV2_SILUT >= 2
        // v2: upper clamp 254 instead of 255 keeps E = 1 + exp(-x) finite (<= ~2^128), so t = E * P - 2 is never NaN
        // and the guard v_if (t < 0) is always true: the Newton step runs unconditionally (no SFPGT / SFPENCC) with
        // its -0.0 addend as -L9 (NEGATE_VC). For xlog2 in [254, 255] both forms give P = arecip(E >= 2^126) = 0.
        TTI_SFPLOADI(5, 0, 0x437e);  // 254
        TTI_SFPLOADI(3, 0, 0x437e);
#else
        TTI_SFPLOADI(5, 0, 0x437f);  // 255
        TTI_SFPLOADI(3, 0, 0x437f);
#endif
        TTI_SFPSWAP(0, 0, 9, 1);  // P = max(P, 0)
        TTI_SFPSWAP(0, 1, 9, 1);
        TTI_SFPSWAP(0, 5, 0, 1);  // P = min(P, 255)
        TTI_SFPSWAP(0, 3, 1, 1);
        TTI_SFPEXEXP(0, 0, 5, 0);
        TTI_SFPEXEXP(0, 1, 3, 0);
        TTI_SFPEXMAN(0, 0, 0, 0);
        TTI_SFPEXMAN(0, 1, 1, 0);
        TTI_SFPSHFT(0, 5, 0, 0);
        TTI_SFPSHFT(0, 3, 1, 0);
        TTI_SFPEXEXP(0, 0, 5, 1);
        TTI_SFPEXEXP(0, 1, 3, 1);
        TTI_SFPEXMAN(0, 0, 0, 1);
        TTI_SFPEXMAN(0, 1, 1, 1);
        TTI_SFPCAST(0, 0, 0);
        TTI_SFPCAST(1, 1, 0);
        TTI_SFPMAD(0, 14, 4, 6, 0);  // T = f * c2 + c1
        TTI_SFPMAD(1, 14, 4, 7, 0);
        TTI_SFPMAD(0, 6, 2, 0, 0);  // P = f * T + c0
        TTI_SFPMAD(1, 7, 2, 1, 0);
        TTI_SFPSETEXP(0, 0, 5, 0);  // E = exp(-x)
        TTI_SFPSETEXP(0, 1, 3, 0);
        TTI_SFPADD(10, 5, 10, 5, 0);  // E = 1 + exp(-x)
        TTI_SFPADD(10, 3, 10, 3, 0);
        TTI_SFPARECIP(0, 5, 0, 0);  // P = ~1 / E
        TTI_SFPARECIP(0, 3, 1, 0);
#if CONV2_SILUT >= 3
        // v3 (PRECISION TRADE, not bit-identical): no Newton step, sigmoid = arecip(1 + exp(-x)) directly
#else
        TTI_SFPMAD(5, 0, 12, 5, 2);  // E = E * P - 2
        TTI_SFPMAD(3, 1, 12, 3, 2);
#endif
#if CONV2_SILUT >= 3
#elif CONV2_SILUT >= 2
        TTI_SFPMAD(5, 0, 9, 0, 3);  // P = -E * P - 0
        TTI_SFPMAD(3, 1, 9, 1, 3);
#else
        TTI_SFPLOADI(6, 0, 0x8000);  // -0.0
        TTI_SFPLOADI(7, 0, 0x8000);
        TTI_SFPGT(0, 5, 9, 1);  // where E < 0: P = -E * P - 0
        TTI_SFPMAD(5, 0, 6, 0, 1);
        TTI_SFPENCC(3, 0, 0, 10);
        TTI_SFPGT(0, 3, 9, 1);
        TTI_SFPMAD(3, 1, 7, 1, 1);
        TTI_SFPENCC(3, 0, 0, 10);
#endif
        TTI_SFPLOAD(6, 0, 7, 0);  // x again
        TTI_SFPLOAD(7, 0, 7, 2);
        TTI_SFPMUL(6, 0, 9, 6, 0);  // x * sigmoid(x)
        TTI_SFPMUL(7, 1, 9, 7, 0);
        TTI_SFP_STOCH_RND(0, 0, 9, 6, 6, 1);  // -> bf16 (RNE)
        TTI_SFP_STOCH_RND(0, 0, 9, 7, 7, 1);
        TTI_SFPSTORE(6, 0, 7, 0);
        TTI_SFPSTORE(7, 0, 7, 2);
        TTI_INCRWC(0, 4, 0, 0);
    }
}
// GATES: g = dst0 (softplus(a + dt)) * dst1 (-exp(A)) [+ dst2 (reset row)], as the gates kernel's mul / add binary
inline void gate_g(uint32_t rst) {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0] * sfpi::dst_reg[32];
        if (rst) {
            v = v + sfpi::dst_reg[64];
        }
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}
inline void p_softplus_consts() {  // = softplus_init (bf16 path) without its counter reset
    sfpi::vConstFloatPrgm0 = SOFTPLUS_BF16_NEG_ONE_LN2;
    sfpi::vConstFloatPrgm1 = SOFTPLUS_BF16_P1;
    sfpi::vConstFloatPrgm2 = SOFTPLUS_BF16_H1;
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
constexpr uint32_t cb_act = 0, cb_w = 1, cb_c = 2, cb_y = 4, cb_sq = 5, cb_inv = 6, cb_out = 16;
}  // namespace

void kernel_main() {
    C2INIT();
    constexpr uint32_t R = get_compile_time_arg_val(0);
    constexpr uint32_t eps_q = get_compile_time_arg_val(1);
    constexpr uint32_t eps_k = get_compile_time_arg_val(2);
    constexpr uint32_t HBQ = get_compile_time_arg_val(3);  // q head blocks [0, HBQ), k [HBQ, 2*HBQ), v after
    constexpr uint32_t MODE = get_compile_time_arg_val(4);  // debug: bit2 skip the norm, bit3 one tap, bit4 no SiLU
    constexpr uint32_t FUSED_SQ = get_compile_time_arg_val(5);  // needs bf16 dest (8 tiles per half)
    const uint32_t s0 = get_arg_val<uint32_t>(0), n0 = get_arg_val<uint32_t>(1);
    const uint32_t s1 = get_arg_val<uint32_t>(2), n1 = get_arg_val<uint32_t>(3);
    const uint32_t s2 = get_arg_val<uint32_t>(4), n2 = get_arg_val<uint32_t>(5);
    const uint32_t u_count = n0 + n1 + n2;
    auto unit_of = [&](uint32_t j) { return j < n0 ? s0 + j : (j < n0 + n1 ? s1 + (j - n0) : s2 + (j - n0 - n1)); };

    // QNORM = 0 (debug): q written un-normalized. o_t is linear in q_t, but the gated RMSNorm's eps is not negligible
    // at our o magnitudes: measured layer cos mean 0.968 -> production uses QNORM = 1.
    constexpr uint32_t QNORM = get_compile_time_arg_val(6);
    constexpr uint32_t PSFPU = get_compile_time_arg_val(7);  // SFPU on the pack thread (excludes FUSED_SQ)
    constexpr bool SILU32 = get_compile_time_arg_val(8);     // pack-thread SiLU: fp32-grade (1) or bf16-grade (0)
    // GRAM (gdn-pre): q/k norm via the Gram diagonal: B = 4 matmuls y_i y_i^T from cb_y (no y^2 packs) + the
    // pack thread's rsqrt into a diagonal tile D; C = out_i = D @ y_i (matmul). 9 packs per q/k unit instead of 13.
    constexpr uint32_t GRAM = get_compile_time_arg_val(9);
    constexpr uint32_t CS_Q = get_compile_time_arg_val(10);  // 1/scale^2 (fp32 bits), q only; k uses 1.0
    // GATES (gdn-pre): beta / g of gate row tiles [gs, gs + gn), interleaved: gate gi before conv unit
    // gi * u_count / gn (the reader / writer use the same schedule). x @ [W_a | W_b] on the math thread, sigmoid /
    // softplus / the g products on the pack thread (the SFPU belongs to the pack thread here)
    constexpr uint32_t GT = get_compile_time_arg_val(11);
    constexpr uint32_t GKt = get_compile_time_arg_val(12);
    constexpr uint32_t MT = get_compile_time_arg_val(13);    // row tiles per sequence
    constexpr uint32_t FOLD = get_compile_time_arg_val(14);  // rows folded per recurrence sequence
    static_assert(!GRAM || (PSFPU && !FUSED_SQ));
    static_assert(!(PSFPU && FUSED_SQ));
    auto is_qk = [&](uint32_t u) {
        const uint32_t hb = u / R;
        return (MODE & 4) ? false : (hb < 2 * HBQ && (QNORM || hb >= HBQ));
    };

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
        C2T(0, cb_wait_front(cb_act, Dt * T));
        C2T(2, cb_reserve_back(cb_conv, Dt));
        if (FUSED_SQ && qk) {
            cb_reserve_back(cb_sq, Dt);
        }
        rcfg(cb_w, cb_act);  // matmul(in0=act, in1=w): in1 -> srcA, in0 -> srcB
        pcfg(cb_conv);
        matmul_init(cb_act, cb_w);
        tile_regs_acquire();
        for (uint32_t i = 0; i < Dt; i++) {
            for (uint32_t d = 0; d < ((MODE & 8) ? 1 : T); d++) {
                matmul_tiles(cb_act, cb_w, i * T + d, d * Dt + i, i);
            }
        }
        if constexpr (!(MODE & 16) && !PSFPU) {  // debug bit4: skip the SiLU
            silu_tile_init();
            for (uint32_t i = 0; i < Dt; i++) {
                silu_tile(i);
            }
        }
        if (FUSED_SQ && qk) {
            mul_binary_tile_init();
            for (uint32_t i = 0; i < Dt; i++) {
                mul_binary_tile(i, i, Dt + i);
            }
        }
        tile_regs_commit();
#if defined(CONV2_PROF) && defined(TRISC_PACK)
        uint32_t c2p = 0;
#endif
        if constexpr (PSFPU) {
#if defined(CONV2_PROF) && defined(TRISC_PACK)
            // pack-thread split (profile builds only): RISC-visible wait for the math commit, SiLU, packs
            c2p = c2clk();
            while (ckernel::semaphore_read(ckernel::semaphore::MATH_PACK) == 0) {
            }
            c2acc[0] += c2clk() - c2p;
            c2p = c2clk();
#endif
            p_sfpu_begin();
            if constexpr (MODE & 256) {  // debug: a one-MAD SFPU pass instead of SiLU (prices the SiLU)
                for (uint32_t i = 0; i < Dt; i++) {
                    PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_add, (false, 8, true), i, VectorMode::RC, 0u)));
                }
            } else if constexpr (!(MODE & 16)) {
                PACK((p_silu_consts()));
#if defined(CONV2_SILUP)
                // (PPLX_CONV2_SILUP=1): polynomial SiLU, 16 instr/row (conv2_silup.hpp), not bit-identical
                PACK((ckernel::sfpu::silu_poly_init()));
                for (uint32_t i = 0; i < Dt; i++) {
                    PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, silu_poly_face2, i, VectorMode::RC)));
                }
                PACK((ckernel::sfpu::silu_poly_done()));
#elif defined(CONV2_SILUT)
                PACK((sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2));
                for (uint32_t i = 0; i < Dt; i++) {
                    PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, silu_tti_face, i, VectorMode::RC)));
                }
#elif defined(CONV2_SILU2)
                PACK((sfpi::vConstFloatPrgm2 = ckernel::sfpu::EXP_21F_C2));
                for (uint32_t i = 0; i < Dt; i++) {
                    PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, silu_pair, i, VectorMode::RC)));
                }
#else
                for (uint32_t i = 0; i < Dt; i++) {
                    silu_tile_pack<SILU32>(i);
                }
#endif
            }
            p_sfpu_end();
#if defined(CONV2_PROF) && defined(TRISC_PACK)
            ckernel::tensix_sync();
            c2acc[1] += c2clk() - c2p;
            c2p = c2clk();
#endif
        } else {
            tile_regs_wait();
        }
        for (uint32_t i = 0; i < Dt; i++) {
            pack_tile(i, cb_conv, i);
        }
#if defined(CONV2_PROF) && defined(TRISC_PACK)
        if constexpr (PSFPU) {
            ckernel::tensix_sync();
            c2acc[7] += c2clk() - c2p;
        }
#endif
        if (FUSED_SQ && qk) {
            pcfg(cb_sq);
            for (uint32_t i = 0; i < Dt; i++) {
                pack_tile(Dt + i, cb_sq, i);
            }
        }
        tile_regs_release();
        cb_push_back(cb_conv, Dt);
        if (FUSED_SQ && qk) {
            cb_push_back(cb_sq, Dt);
        }
        cb_pop_front(cb_act, Dt * T);
    };

    // B for the unit whose y is at tile offset y_off of cb_y's front (FPU squares) / at the front of cb_sq
    auto stage_b = [&](uint32_t u, uint32_t y_off) {
        const bool isq = (u / R) < HBQ;
        if constexpr (GRAM) {
            C2T(1, cb_wait_front(cb_y, y_off + Dt));
            C2T(2, cb_reserve_back(cb_inv, 1));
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
#ifdef CONV2_GDIAG
            uint32_t gface = 0;
            PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, gram_inv_diag, 0, VectorMode::RC,
                                                   isq ? CS_Q : 0x3f800000u, isq ? eps_q : eps_k, &gface)));
#else
            PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, gram_inv, 0, VectorMode::RC,
                                                   isq ? CS_Q : 0x3f800000u, isq ? eps_q : eps_k)));
#endif
            p_sfpu_end();
            pack_tile(0, cb_inv, 0);
            tile_regs_release();
            cb_push_back(cb_inv, 1);
            return;
        }
        if (!FUSED_SQ) {
            cb_wait_front(cb_y, y_off + Dt);
            cb_reserve_back(cb_sq, Dt);
            rcfg(cb_y, cb_y);
            pcfg(cb_sq);
            mul_init(cb_y, cb_y, false);
            tile_regs_acquire();
            for (uint32_t i = 0; i < Dt; i++) {
                mul_tiles(cb_y, cb_y, y_off + i, y_off + i, i);
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < Dt; i++) {
                pack_tile(i, cb_sq, i);
            }
            tile_regs_release();
            cb_push_back(cb_sq, Dt);
        }
        cb_wait_front(cb_sq, Dt);
        cb_reserve_back(cb_inv, 1);
        rcfg(cb_c, cb_sq);
        pcfg(cb_inv);
        matmul_init(cb_sq, cb_c);
        tile_regs_acquire();
        for (uint32_t i = 0; i < Dt; i++) {
            matmul_tiles(cb_sq, cb_c, i, isq ? 0 : 1, 0);
        }
        if constexpr (PSFPU) {
            tile_regs_commit();
            p_sfpu_begin();
            PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_add, (false, 8, DST_ACCUM_MODE), 0, VectorMode::RC, isq ? eps_q : eps_k)));
            PACK((p_rsqrt_consts()));
            PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_rsqrt, (false, 8, DST_ACCUM_MODE, false), 0, VectorMode::RC)));
            p_sfpu_end();
        } else {
            binop_with_scalar_tile_init();
            add_unary_tile(0, isq ? eps_q : eps_k);
            rsqrt_tile_init();
            rsqrt_tile(0);
            tile_regs_commit();
            tile_regs_wait();
        }
        pack_tile(0, cb_inv, 0);
        tile_regs_release();
        cb_push_back(cb_inv, 1);
        cb_pop_front(cb_sq, Dt);
    };

    // C for the unit at cb_y's front (pops it) with the inv at cb_inv's front
    auto stage_c = [&]() {
        C2T(1, cb_wait_front(cb_y, Dt));
        C2T(1, cb_wait_front(cb_inv, 1));
        C2T(2, cb_reserve_back(cb_out, Dt));
        rcfg(cb_y, cb_inv);
        pcfg(cb_out);
        if constexpr (GRAM) {
            matmul_init(cb_inv, cb_y);  // in0 = D (srcB), in1 = y_i (srcA): D @ y_i scales row r by D[r, r]
        } else {
            mul_init(cb_y, cb_inv, false);
        }
        tile_regs_acquire();
        for (uint32_t i = 0; i < Dt; i++) {
            if constexpr (GRAM) {
                matmul_tiles(cb_inv, cb_y, 0, i, i);
            } else {
                mul_tiles(cb_y, cb_inv, i, 0, i);
            }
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

    constexpr uint32_t cb_gw = 7, cb_gx = 8, cb_dt = 9, cb_na = 10, cb_rs = 11, cb_ga = 12, cb_be = 17, cb_g = 18;
    const uint32_t gs = GT ? get_arg_val<uint32_t>(6) : 0, gn = GT ? get_arg_val<uint32_t>(7) : 1;  // (1: no division by a constant 0 when GATES is off)
    auto gate_due = [&](uint32_t i) { return (i * u_count) / gn; };
    auto gate = [&](uint32_t i) {
        const uint32_t r = gs + i;
        // beta = sigmoid(x @ W_ab) (b in columns 16..31)
        cb_wait_front(cb_gx, GKt);
        cb_reserve_back(cb_be, 1);
        rcfg(cb_gw, cb_gx);  // matmul(in0 = x, in1 = W): in1 -> srcA, in0 -> srcB
        pcfg(cb_be);
        matmul_init(cb_gx, cb_gw);
        tile_regs_acquire();
        for (uint32_t k = 0; k < GKt; k++) {
            matmul_tiles(cb_gx, cb_gw, k, k, 0);
        }
        tile_regs_commit();
        p_sfpu_begin();
        PACK((p_silu_consts()));  // sigmoid: Prgm0 = 2.0 (reciprocal), Prgm1 = 1/ln2 (exp), as SiLU
        PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_sigmoid, (false, true, 8), 0, VectorMode::RC)));
        p_sfpu_end();
        pack_tile(0, cb_be, 0);
        tile_regs_release();
        cb_push_back(cb_be, 1);
        // a = x @ W_ab (a in columns 0..15)
        cb_reserve_back(cb_ga, 1);
        pcfg(cb_ga);
        matmul_init(cb_gx, cb_gw);
        tile_regs_acquire();
        for (uint32_t k = 0; k < GKt; k++) {
            matmul_tiles(cb_gx, cb_gw, k, k, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_ga, 0);
        tile_regs_release();
        cb_push_back(cb_ga, 1);
        cb_pop_front(cb_gx, GKt);
        // g = -exp(A) * softplus(a + dt) [+ G_RESET at a folded-in sequence's first token]
        const bool rst = FOLD > 1 && r % MT == 0 && (r / MT) % FOLD != 0;
        cb_wait_front(cb_ga, 1);
        cb_reserve_back(cb_g, 1);
        rcfg(cb_ga, cb_dt);
        pcfg(cb_g);
        add_init(cb_ga, cb_dt);
        tile_regs_acquire();
        add_tiles(cb_ga, cb_dt, 0, 0, 0);
        rcfg(cb_na, cb_dt);
        copy_init(cb_na);
        copy_tile(cb_na, 0, 1);
        if (rst) {
            rcfg(cb_rs, cb_dt);
            copy_init(cb_rs);
            copy_tile(cb_rs, 0, 2);
        }
        tile_regs_commit();
        p_sfpu_begin();
        PACK((ckernel::sfpu::p_softplus_consts()));
        PACK((SFPU_UNARY_CALL(DST_SYNC_MODE, true, calculate_softplus, (false, true), 0, VectorMode::RC, 0x3f800000u,
                              0x3f800000u, 0x41a00000u)));
        PACK((SFPU_UNARY_CALL_NO_TEMPLATE_ARGS(DST_SYNC_MODE, true, gate_g, 0, VectorMode::RC, rst ? 1u : 0u)));
        p_sfpu_end();
        pack_tile(0, cb_g, 0);
        tile_regs_release();
        cb_push_back(cb_g, 1);
        cb_pop_front(cb_ga, 1);
    };

    compute_kernel_hw_startup(cb_act, cb_w, cb_out);
    if constexpr (PSFPU) {
        silu_tile_init_pack();  // the pack thread's one-time SFPU setup (config reg, addr mods) + SiLU constants
    }
    cb_wait_front(cb_c, 3);
    uint32_t gi = 0;
    if constexpr (GT) {
        if (gn > 0) {
            cb_wait_front(cb_gw, GKt);
            cb_wait_front(cb_dt, 1);
            cb_wait_front(cb_na, 1);
            cb_wait_front(cb_rs, 1);
        }
    }
#ifdef CONV2_PROF
    const uint32_t c2_t0 = c2clk();
#endif
    uint32_t cur_hb = 0xFFFFFFFF;
    // pending q/k units: pc = units with A done and B done (awaiting C, at most 1), pb = with A done only (at most 1)
    uint32_t pc = 0, pb = 0, ub = 0;  // ub = the unit awaiting B
    for (uint32_t j = 0; j < u_count; j++) {
        if constexpr (GT) {
            while (gi < gn && gate_due(gi) == j) {
                gate(gi++);
            }
        }
        const uint32_t u = unit_of(j);
        const uint32_t hb = u / R;
        const bool qk = is_qk(u);
        if (!qk) {  // flush: the writer expects unit order (C first: tile offsets into cb_y must not wrap)
            while (pc) {
                C2T(5, stage_c());
                pc--;
            }
            if (pb) {
                C2T(4, stage_b(ub, 0));
                C2T(5, stage_c());
                pb = 0;
            }
        }
        // MODE bit 1024 (TIMING PROBE ONLY): the reader loads the tap weights once; keep them (lockstep)
        if (hb != cur_hb && !((MODE & 1024) && cur_hb != 0xFFFFFFFF)) {
            if (cur_hb != 0xFFFFFFFF) {
                cb_pop_front(cb_w, T * Dt);
            }
            cb_wait_front(cb_w, T * Dt);
            cur_hb = hb;
        }
        C2T(3, stage_a(qk));
        if (!qk) {
            continue;
        }
        if (pc) {  // C(j-2)
            C2T(5, stage_c());
            pc--;
        }
        if (pb) {  // B(j-1): its y is at cb_y's front now (C(j-2) popped)
            C2T(4, stage_b(ub, 0));
            pc++;
        }
        pb = 1;
        ub = u;
    }
    while (pc) {
        C2T(5, stage_c());
        pc--;
    }
    if (pb) {
        C2T(4, stage_b(ub, 0));
        C2T(5, stage_c());
    }
    if constexpr (GT) {
        while (gi < gn) {
            gate(gi++);
        }
    }
#ifdef CONV2_PROF
    c2acc[6] = c2clk() - c2_t0;
#endif
    C2DUMP();
}
