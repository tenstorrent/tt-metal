// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The routed experts' GLU activation on the SFPU, fp32 dest (gate tile, up tile -> out tile), on the PACK or MATH
// thread. SWIGLU_OAI: (clamp(up, +-7) + 1) * g * sigmoid(1.702 g), g = clamp(gate, -50, 7); otherwise SiLU-GLU with the
// sigmoid's argument clamped to [-50, 80]. The clamps keep 1 + 2^a finite and >= 1, so its reciprocal needs no special
// cases. EXP_DEG 5 / NEWTON 2 is fp32-accurate; the default 3 / 1 moves ~0.8 % of the bf16 outputs by one ulp.

#pragma once

#if defined(TRISC_PACK) || defined(TRISC_MATH)
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {

// 2^f ~ 1 + f (c[0] + f (c[1] + ...)) on [-1/2, 1/2], minimax in relative error with the constant term 1.
template <int DEG>
struct RoutedExpertExp2Poly;
template <>
struct RoutedExpertExp2Poly<5> {
    static constexpr float c[5] = {
        6.931470036506653e-1f,
        2.4022242426872253e-1f,
        5.550733581185341e-2f,
        9.671512991189957e-3f,
        1.326472731307149e-3f};
};
template <>
struct RoutedExpertExp2Poly<4> {
    static constexpr float c[4] = {6.931241751e-01f, 2.402409911e-01f, 5.590642616e-02f, 9.582852945e-03f};
};
template <>
struct RoutedExpertExp2Poly<3> {
    static constexpr float c[3] = {6.932829022e-01f, 2.422109693e-01f, 5.500892922e-02f};
};
template <>
struct RoutedExpertExp2Poly<2> {
    static constexpr float c[2] = {7.029418349e-01f, 2.398640513e-01f};
};

template <int DEG>
sfpi_inline sfpi::vFloat routed_expert_exp2_poly(const sfpi::vFloat f) {
    using P = RoutedExpertExp2Poly<DEG>;
    sfpi::vFloat r = f * P::c[DEG - 1] + P::c[DEG - 2];
    if constexpr (DEG >= 5) {
        r = r * f + P::c[2];
    }
    if constexpr (DEG >= 4) {
        r = r * f + P::c[1];
    }
    if constexpr (DEG >= 3) {
        r = r * f + P::c[0];
    }
    return r * f + 1.0f;
}

template <int ITERATIONS, bool SWIGLU_OAI, int EXP_DEG, int NEWTON>
inline void calculate_routed_expert_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    static_assert(EXP_DEG >= 2 && EXP_DEG <= 5 && NEWTON >= 1 && NEWTON <= 2);
    constexpr uint dst_tile_size = 32;
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat a;
        if constexpr (SWIGLU_OAI) {
            gate = sfpi::clamp(gate, -50.0f, 7.0f);
            a = gate * sfpi::vConstFloatPrgm1;  // -1.702 / ln2
        } else {
            a = sfpi::clamp(gate, -50.0f, 80.0f) * sfpi::vConstFloatPrgm1;  // -1 / ln2
        }
        // 2^a = 2^j * 2^f, j = round(a)
        sfpi::vSMag16 sm = sfpi::convert<sfpi::vSMag16>(a, sfpi::RoundMode::Nearest);
        sfpi::vFloat j = sfpi::convert<sfpi::vFloat>(sm, sfpi::RoundMode::Nearest);
        sfpi::vFloat r = routed_expert_exp2_poly<EXP_DEG>(a - j);
        sfpi::vInt i = sfpi::abs(sfpi::as<sfpi::vInt>(sm));
        i = sfpi::as<sfpi::vInt>(sfpi::copysgn(sfpi::as<sfpi::vFloat>(i), j));
        sfpi::vFloat den = sfpi::setexp(r, sfpi::exexp(r, sfpi::ExponentMode::Biased) + i) + 1.0f;
        sfpi::vFloat sig = sfpu_reciprocal_iter<NEWTON, true>(den);
        sfpi::vFloat up = sfpi::dst_reg[up_tile_idx * dst_tile_size];  // loaded late: fewer live registers
        if constexpr (SWIGLU_OAI) {
            up = sfpi::clamp(up, -7.0f, 7.0f) + 1.0f;
        }
        sfpi::dst_reg[out_tile_idx * dst_tile_size] = up * (gate * sig);
        sfpi::dst_reg++;
    }
}

template <bool SWIGLU_OAI>
inline void routed_expert_glu_init_constants() {
    recip_init<false, false>();
    sfpi::vConstFloatPrgm1 = SWIGLU_OAI ? -2.4554669857025146f : -1.4426950216293335f;
}

// SwiGLU-OAI at degree 3 / 1 Newton step: the operations of calculate_routed_expert_glu<., true, 3, 1> in the same
// order, so the same bits. The clamp bounds sit in LReg[12] / LReg[14], which SFPSWAP cannot overwrite. clamp(up, +-7)
// is |up| clamped to 7 with up's sign; 2^j is an integer add of j << 23 to r's bits.
// Registers: L0 gate -> gate * y -> out; L1 a -> f, then up; L2 round(a) -> j << 23, then |up|, y; L3 j -> r -> den ->
// t.
constexpr uint32_t GLU_REPLAY_START = 0;
constexpr uint32_t GLU_REPLAY_LEN = 26;

inline void routed_expert_glu_record_slice(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 64;  // Dst rows per tile (fp32)
    const uint gate_addr = gate_tile_idx * dst_tile_size;
    const uint up_addr = up_tile_idx * dst_tile_size;
    const uint out_addr = out_tile_idx * dst_tile_size;
    load_replay_buf(GLU_REPLAY_START, GLU_REPLAY_LEN, [gate_addr, up_addr, out_addr] {
        // g = clamp(gate, -50, 7)
        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, gate_addr);
        TTI_SFPSWAP(0, p_sfpu::LREG12, p_sfpu::LREG0, 9);  // L0 = max(L0, -50)
        TTI_SFPSWAP(0, p_sfpu::LREG14, p_sfpu::LREG0, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);  // L0 = min(L0, 7)
        // a = g * -1.702 / ln2; j = round(a) (ties away); f = a - j
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG13, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
        TTI_SFP_STOCH_RND(sfpi::SFPSTOCHRND_RND_NEAREST, 0, 9, p_sfpu::LREG1, p_sfpu::LREG2,
                          sfpi::SFPSTOCHRND_MOD1_FP32_TO_SMAG16);
        TTI_SFPCAST(p_sfpu::LREG2, p_sfpu::LREG3, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
        TTI_SFPCAST(p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPCAST_MOD1_INT32_TO_SM32);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG1, 1);  // f = -j + a
        TTI_SFPSHFT(23, p_sfpu::LREG2, p_sfpu::LREG2, 5);  // j << 23
        // r = 2^f = 1 + f (c0 + f (c1 + f c2))
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG5, p_sfpu::LREG6, p_sfpu::LREG3, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG3, 0);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG3, 0);
        TT_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, up_addr);
        // den = r 2^j + 1 (SFPIADD reads its VD without an automatic stall: one instruction after the MAD above)
        TTI_SFPIADD(0, p_sfpu::LREG2, p_sfpu::LREG3, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LCONST_1, p_sfpu::LREG3, 0);
        // up = clamp(up, -7, 7) + 1, as |up| clamped to 7 with up's sign
        TTI_SFPABS(0, p_sfpu::LREG1, p_sfpu::LREG2, 1);
        TTI_SFPSWAP(0, p_sfpu::LREG14, p_sfpu::LREG2, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);
        TTI_SFPSETSGN(0, p_sfpu::LREG2, p_sfpu::LREG1, 0);
        // y = 1 / den: SFPARECIP's estimate, one Newton step (t = den y - 2, y = -t y)
        TTI_SFPARECIP(0, p_sfpu::LREG3, p_sfpu::LREG2, sfpi::SFPARECIP_MOD1_RECIP);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);  // up + 1
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG4, p_sfpu::LREG3, 2);
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG2, 1);
        // out = up * (g * y)
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, out_addr);
        TTI_INCRWC(0, 2, 0, 0);
    });
}

template <int ITERATIONS>
inline void calculate_routed_expert_glu_replayed() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TTI_REPLAY(GLU_REPLAY_START, GLU_REPLAY_LEN, 0, 0);
    }
}

// LReg[12] is vConstFloatPrgm0 (2.0 for the SFPI reciprocal): restored after each tile.
inline void routed_expert_glu_load_constants() {
    using P = RoutedExpertExp2Poly<3>;
    constexpr uint32_t c0 = __builtin_bit_cast(uint32_t, P::c[0]);
    constexpr uint32_t c1 = __builtin_bit_cast(uint32_t, P::c[1]);
    constexpr uint32_t c2 = __builtin_bit_cast(uint32_t, P::c[2]);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0xc248);  // -50
    TTI_SFPCONFIG(0, 12, 0);
    TTI_SFPNOP;
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0x40e0);  // 7
    TTI_SFPCONFIG(0, 14, 0);
    TTI_SFPNOP;
    TTI_SFPLOADI(p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);  // 2
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_LOWER, c2 & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_UPPER, c2 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, c1 & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, c1 >> 16);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, c0 & 0xffff);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, c0 >> 16);
}

inline void routed_expert_glu_restore_constants() {
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0x4000);  // 2
    TTI_SFPCONFIG(0, 12, 0);
    TTI_SFPNOP;
}

}  // namespace ckernel::sfpu

namespace ckernel {

template <bool SWIGLU_OAI>
inline void routed_expert_glu_init() {
    llk_math_eltwise_binary_sfpu_init<SfpuType::unused>(ckernel::sfpu::routed_expert_glu_init_constants<SWIGLU_OAI>);
}

// The C4 wait orders the pack thread's SETC16 of the dest offset before the first SFPLOAD; without it the first loads
// can read the other half of dest.
template <typename Face>
inline void routed_expert_glu_faces(Face&& face, uint32_t base_tile = 0) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(base_tile);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
#pragma GCC unroll 0
    for (int f = 0; f < 4; f++) {
        face();
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    math::clear_dst_reg_addr();
}

// out = act(gate, up) on whole tiles in dest. EXP_DEG / NEWTON 0: degree 3, one Newton step.
template <bool SWIGLU_OAI, int EXP_DEG = 0, int NEWTON = 0>
inline void routed_expert_glu_tile(uint32_t gate, uint32_t up, uint32_t out) {
    if constexpr (SWIGLU_OAI && EXP_DEG == 0 && NEWTON == 0) {
        sfpu::routed_expert_glu_load_constants();
        sfpu::routed_expert_glu_record_slice(gate, up, out);
        routed_expert_glu_faces([] { sfpu::calculate_routed_expert_glu_replayed<8>(); });
        sfpu::routed_expert_glu_restore_constants();
    } else {
        constexpr int deg = EXP_DEG == 0 ? 3 : EXP_DEG, newton = NEWTON == 0 ? 1 : NEWTON;
        SFPU_BINARY_CALL(
            DST_SYNC_MODE,
            DST_ACCUM_MODE,
            calculate_routed_expert_glu,
            (8, SWIGLU_OAI, deg, newton),
            gate,
            up,
            out,
            ckernel::VectorMode::RC);
    }
}

// The default SwiGLU-OAI on pairs of tiles: out tile 2 p = act(gate 2 p, up 2 p + 1) for p < pairs (dest holds
// [gate, up, gate, up, ...]). The constants are loaded and the slice recorded once for all pairs (addresses relative to
// the pair's base tile); the same instructions per slice as routed_expert_glu_tile, so the same bits.
inline void routed_expert_glu_pairs(uint32_t pairs) {
    sfpu::routed_expert_glu_load_constants();
    sfpu::routed_expert_glu_record_slice(0, 1, 0);
    for (uint32_t p = 0; p < pairs; ++p) {
        routed_expert_glu_faces([] { sfpu::calculate_routed_expert_glu_replayed<8>(); }, 2 * p);
    }
    sfpu::routed_expert_glu_restore_constants();
}

// The default SwiGLU-OAI split for a pipelined caller: begin() loads the constants and records the slice (addresses
// relative to a pair's base tile) once for many pairs, pair<WAIT>(base) runs one pair (out tile base = act(gate base,
// up base + 1)) on the dest half the caller's SETC16 selected, end() restores LReg[12]. WAIT: the C4 wait before the
// first SFPLOAD, needed after a SETC16 of the dest offset; without it the pair does not wait for this thread's
// Matrix Unit instructions (e.g. a ZEROACC of the other half) or, conservatively, the math thread's. Same instructions
// per slice as routed_expert_glu_tile, so the same bits.
inline void routed_expert_glu_block_begin() {
    sfpu::routed_expert_glu_load_constants();
    sfpu::routed_expert_glu_record_slice(0, 1, 0);
}

template <bool WAIT>
inline void routed_expert_glu_pair(uint32_t base_tile) {
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(base_tile);
    if constexpr (WAIT) {
        TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    }
#pragma GCC unroll 0
    for (int f = 0; f < 4; f++) {
        sfpu::calculate_routed_expert_glu_replayed<8>();
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    math::clear_dst_reg_addr();
}

inline void routed_expert_glu_block_end() { sfpu::routed_expert_glu_restore_constants(); }

}  // namespace ckernel
#endif
