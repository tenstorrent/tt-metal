// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The routed experts' SwiGLU-OAI on the PACK thread's SFPU, fp32 dest, as a replayed instruction slice (the other
// activations: common/kernels/expert_activation.hpp). (clamp(up, +-7) + 1) * g * sigmoid(1.702 g),
// g = clamp(gate, -50, 7): the clamps keep 1 + 2^a finite and >= 1, so its reciprocal needs no special cases. 2^a is a
// degree-3 polynomial and the reciprocal one Newton step: this moves ~0.8 % of the bf16 outputs by one ulp against an
// fp32-accurate exp.

#pragma once

#ifdef TRISC_PACK
#include "ckernel_sfpu_recip.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {

// 2^f ~ 1 + f (c[0] + f (c[1] + f c[2])) on [-1/2, 1/2], minimax in relative error with the constant term 1.
constexpr float ROUTED_EXPERT_EXP2_C[3] = {6.932829022e-01f, 2.422109693e-01f, 5.500892922e-02f};

inline void routed_expert_glu_init_constants() {
    recip_init<false, false>();
    sfpi::vConstFloatPrgm1 = -2.4554669857025146f;  // -1.702 / ln2
}

// The clamp bounds sit in LReg[12] / LReg[14], which SFPSWAP cannot overwrite. clamp(up, +-7) is |up| clamped to 7 with
// up's sign; 2^j is an integer add of j << 23 to r's bits.
// Registers: L0 gate -> gate * y -> out; L1 a -> f, then up; L2 round(a) -> j << 23, then |up|, y; L3 j -> r -> den ->
// t.
constexpr uint32_t GLU_REPLAY_START = 0;
// APPROX: the reciprocal is SFPARECIP's estimate without the Newton step (2 instructions fewer; a lower-precision
// option, changes the outputs)
template <bool APPROX>
constexpr uint32_t GLU_REPLAY_LEN = APPROX ? 24 : 26;

template <bool APPROX>
inline void routed_expert_glu_record_slice(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 64;  // Dst rows per tile (fp32)
    const uint gate_addr = gate_tile_idx * dst_tile_size;
    const uint up_addr = up_tile_idx * dst_tile_size;
    const uint out_addr = out_tile_idx * dst_tile_size;
    load_replay_buf(GLU_REPLAY_START, GLU_REPLAY_LEN<APPROX>, [gate_addr, up_addr, out_addr] {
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
        if constexpr (!APPROX) {
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LREG4, p_sfpu::LREG3, 2);
            TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG2, 1);
        }
        // out = up * (g * y)
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG0, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, out_addr);
        TTI_INCRWC(0, 2, 0, 0);
    });
}

inline void routed_expert_glu_load_constants() {
    constexpr uint32_t c0 = __builtin_bit_cast(uint32_t, ROUTED_EXPERT_EXP2_C[0]);
    constexpr uint32_t c1 = __builtin_bit_cast(uint32_t, ROUTED_EXPERT_EXP2_C[1]);
    constexpr uint32_t c2 = __builtin_bit_cast(uint32_t, ROUTED_EXPERT_EXP2_C[2]);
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

}  // namespace ckernel::sfpu

namespace ckernel {

inline void routed_expert_glu_init() {
    llk_math_eltwise_binary_sfpu_init<SfpuType::unused>(ckernel::sfpu::routed_expert_glu_init_constants);
}

// gate <- act(gate, up) on whole tiles in dest. The C4 wait orders the pack thread's SETC16 of the dest offset before
// the first SFPLOAD; without it the first loads can read the other half of dest.
template <bool APPROX = false>
inline void routed_expert_glu_tile(uint32_t gate, uint32_t up) {
    sfpu::routed_expert_glu_load_constants();
    sfpu::routed_expert_glu_record_slice<APPROX>(gate, up, gate);
    math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(0);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
#pragma GCC unroll 0
    for (int f = 0; f < 4; f++) {
#pragma GCC unroll 8
        for (int d = 0; d < 8; d++) {
            TTI_REPLAY(sfpu::GLU_REPLAY_START, sfpu::GLU_REPLAY_LEN<APPROX>, 0, 0);
        }
        math::inc_dst_addr<8>();
        math::inc_dst_addr<8>();
    }
    math::clear_dst_reg_addr();
}

}  // namespace ckernel
#endif
