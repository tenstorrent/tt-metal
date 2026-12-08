// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// swa_halo_attention: P = exp(scale * x) in ONE SFPU pass, for the softmax exp of the window attention, at the op's
// fixed precision (fp32 DEST, math_approx_mode = False, scale fp32-exact). Graduated in Perf 1 from the
// `exp_fast_accurate` experiment (perf_experiments/exp_fast_accurate/, variant J6).
//
// RAW LLK JUSTIFICATION (bypassed helpers: compute_kernel_lib::MulUnary + compute_kernel_lib::Exp<Approx::Exact>, i.e.
// mul_unary_tile + exp_tile<false> -> _sfpu_exp_fp32_accurate_tti_). Do not "fix" this back to the helpers:
//   * exp_tile's SCALE_EN multiplies by an fp16b immediate (SFPMULI), i.e. a bf16-truncated scale; the op needs the
//     fp32 scale (192^-0.5), so with the helpers it runs a separate MulUnary SFPU pass, and the chain's two different
//     SFPU inits (mul + exp) are re-run on every tile. No helper/LLK takes an fp32 scale inside the exp.
//   * The op guarantees the argument is scale * (s - rowmax) <= 0 (the sink is in the max) or -inf (masked), so the
//     general exp's overflow guard (y *= inf, e < 255 lane test) is dead, and the underflow / -inf handling can be
//     branch-free: j saturates (FP32 -> SMAG8 rounding, |j| <= 127), 2^j is built as the bits of (j + 2^23 + 127) <<
//     23, which is exactly +0.0 at the saturation point, and the reduced argument is clamped (f >= -ln2) so -inf yields
//     a finite polynomial value times +0.0 = exactly 0. No helper / LLK exposes an exp restricted to x <= 0. (Measured
//     also correct for 0 < x <= 88.5; only x > 88.7, where the true result overflows, gives a finite value instead of
//     +inf -- unreachable with scale > 0.)
//   * Same polynomial as the stock fp32 exp (Juffa degree 6), one-part Cody-Waite reduction: max relative error vs
//     fp64 9.1e-8 (~1.5 ulp) on results > 1e-6 (stock: 6.8e-8); op PCC 0.999998 (= stock).
//   * Measured win (Blackhole p150, the op's chain Sub(bcast col) -> exp -> fp32 pack, one core, ns per fp32 tile):
//     stock MulUnary + Exp 913, this 661. In the op (LOOSE_CASES[0], math-thread C-EXP zone per [4 x 6] block):
//     21.9 us -> 15.8 us; whole op 198.1 -> 184.3 us (max over chips).
// Register plan: LREG12 = fl(scale log2(e)), LREG13 = -ln2, LREG14 = scale (fp32), LREG4..7 polynomial coefficients
// (loaded in init(): the chain hoists the init of a single-SFPU-op chain to its start, and between tiles only the FPU
// (sub) and the packer run, which never write LREGs; if the init is not hoisted it runs per tile, equally correct),
// LREG11 = 2^23 + 127 (set at the start of every tile, restored to -1.0 = vConstNeg1 at its end).

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp"

#ifdef TRISC_MATH
#include "ckernel_sfpu_exp.h"
#include "sfpu/ckernel_sfpu_load_config.h"

namespace swa_exp {
using namespace ckernel;

constexpr uint32_t LOG2E_BITS = 0x3FB8AA3Bu;    // 1.44269502f
constexpr uint32_t NEG_LN2_BITS = 0xBF317218u;  // -0.693147182f
constexpr uint32_t NEG_ONE_BITS = 0xBF800000u;  // LREG11 default (vConstNeg1)
constexpr uint32_t BIAS_BITS = 0x4B00007Fu;     // 2^23 + 127
// Juffa p1..c4
constexpr uint32_t J6_C[4] = {0x3C092F6Eu /*8.37312452e-3*/, 0x3D2AADADu, 0x3E2AAA28u, 0x3EFFFFFBu};

constexpr uint32_t scale_log2e_bits(uint32_t scale_bits) {
    return __builtin_bit_cast(
        uint32_t, static_cast<float>(static_cast<double>(__builtin_bit_cast(float, scale_bits)) * 1.4426950408889634));
}

template <uint32_t LREG, uint32_t BITS>
inline void load_imm32() {
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_LOWER, BITS & 0xFFFFu);
    TTI_SFPLOADI(LREG, sfpi::SFPLOADI_MOD0_UPPER, BITS >> 16);
}

template <uint32_t CREG, uint32_t BITS>
inline void load_const32() {
    sfpu::_sfpu_load_config32_(CREG, BITS >> 16, BITS & 0xFFFFu);
}

template <uint32_t SCALE_BITS>
inline void init() {
    sfpu::_init_sfpu_config_reg();
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
    math::reset_counters(p_setrwc::SET_ABD_F);
    load_const32<p_sfpu::LREG12, scale_log2e_bits(SCALE_BITS)>();
    load_const32<p_sfpu::LREG13, NEG_LN2_BITS>();
    load_const32<p_sfpu::LREG14, SCALE_BITS>();
    load_imm32<p_sfpu::LREG4, J6_C[0]>();
    load_imm32<p_sfpu::LREG5, J6_C[1]>();
    load_imm32<p_sfpu::LREG6, J6_C[2]>();
    load_imm32<p_sfpu::LREG7, J6_C[3]>();
}

// Branch-free front, scheduled so that no SFPSWAP / SFP_STOCH_RND reads an SFPMAD-class result the very next slot
// (measured: SFPSWAP right after the SFPMAD that writes its operand compares a stale value):
//   LREG3 = a * (scale log2e); LREG1 = x = a * scale; LREG3 = j = sat_smag8(rne(LREG3)); LREG2 = float(j);
//   LREG1 = f = fma(j, -ln2, x); LREG3 = j + 2^23 + 127 (float, exact); LREG1 = max(f, -ln2).
// j from a * fl(scale log2e) instead of fl(x) * log2e only moves the rounding boundary by ~1 ulp: |f| <= ln2/2 + 1e-6.
// The integer route to 2^j (SFPCAST INT32_TO_SM32 on the rounded j) is avoided: FP32_TO_SMAG8 yields sign-magnitude
// -0 for j in (-0.5, 0) and the BH cast maps that to the most negative int; the float bias route is exact.
#define SWA_EXP_FRONT_REDUCE()                                                      \
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);          \
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG12, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);  \
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG14, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);  \
    TTI_SFP_STOCH_RND(                                                              \
        sfpi::SFPSTOCHRND_RND_NEAREST,                                              \
        0,                                                                          \
        p_sfpu::LCONST_0,                                                           \
        p_sfpu::LREG3,                                                              \
        p_sfpu::LREG3,                                                              \
        sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG8);                                      \
    TTI_SFPCAST(p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE); \
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG13, p_sfpu::LREG1, p_sfpu::LREG1, 0);     \
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG11, p_sfpu::LREG3, 0);  \
    TTI_SFPSWAP(0, p_sfpu::LREG13, p_sfpu::LREG1, sfpi::SFPSWAP_MOD1_VEC_MAX_MIN);

// as_float((j + 127) << 23): the shift drops 0x4B000000's bits; j + 127 == 0 at saturation -> +0.0
#define SWA_EXP_SHIFT() TTI_SFPSHFT(23, 0, p_sfpu::LREG3, 1);

// y = r f + 1; r = y f + 1; out = r * 2^j
#define SWA_EXP_FINISH()                                                          \
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG0, 0); \
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);

#define SWA_EXP_SCALE2() TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG3, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);

#define SWA_EXP_STORE() TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_6, 0);

// 18 instructions: 16 replayed + 2 inline
struct Body {
    static constexpr uint32_t HEAD = 16;
    static inline void head() {
        SWA_EXP_FRONT_REDUCE()
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATA, sfpu::EXP_FP32_R0_FP16A);
        SWA_EXP_SHIFT()
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG6, p_sfpu::LREG0, 0);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG0, 0);
        SWA_EXP_FINISH()
    }
    static inline void tail() {
        SWA_EXP_SCALE2()
        SWA_EXP_STORE()
    }
};

template <uint32_t SCALE_BITS>
inline void tile(uint32_t idst) {
    using B = Body;
    static_assert(B::HEAD <= ckernel::math::replay_buf_offset, "head must fit the SFPU replay slots");
    _llk_math_eltwise_sfpu_start_(idst);
    load_const32<p_sfpu::LREG11, BIAS_BITS>();
    load_replay_buf<Exec>(0, B::HEAD, [] { B::head(); });
    B::tail();
#pragma GCC unroll 8
    for (int d = 1; d < 8; d++) {
        TTI_REPLAY(0, B::HEAD, 0, 0);
        B::tail();
    }
    for (int face = 1; face < 4; face++) {
        _llk_math_eltwise_sfpu_inc_dst_face_addr_();
#pragma GCC unroll 8
        for (int d = 0; d < 8; d++) {
            TTI_REPLAY(0, B::HEAD, 0, 0);
            B::tail();
        }
    }
    {
        load_const32<p_sfpu::LREG11, NEG_ONE_BITS>();  // restore vConstNeg1 for every other SFPU op
    }
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace swa_exp
#endif  // TRISC_MATH

namespace compute_kernel_lib {
// Chain element: DEST slot <- exp(scale * DEST slot), argument <= 0 or -inf (see the file head).
template <uint32_t SCALE_BITS, Dst Slot = Dst::D0>
struct ScaledExpNonPos : UnaryOp<ScaledExpNonPos<SCALE_BITS, Slot>, Slot> {
    static ALWI void init() { MATH((swa_exp::init<SCALE_BITS>())); }
    static ALWI void exec_impl(uint32_t slot_offset) { MATH((swa_exp::tile<SCALE_BITS>(to_u32(Slot) + slot_offset))); }
};
}  // namespace compute_kernel_lib
