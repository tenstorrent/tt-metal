// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Accurate exp for the streaming SDPA softmax with fp32 dest-accumulate (exp_approx_mode=False). It runs on the pack
// thread, where the streaming kernel runs its approximate exp, so the FPU keeps doing Q@K^T and P@V meanwhile.
//
//   exp(x * scale) = 2^n * p(f),  t = x * scale * log2(e),  n = round(t),  f = t - n in [-0.5, 0.5]
//
// - n comes from the 1.5 * 2^23 magic number: SFPMAD rounds to nearest even, so x * k + 1.5 * 2^23 holds n in its
//   low mantissa bits, and subtracting the magic number gives n exactly; f = x * k - n is one fused SFPMAD.
// - p is a degree-3 minimax polynomial of 2^f with p(0) = 1 (max relative error 1.0e-4, ~13 bits; bf16 keeps 8).
// - 2^n goes into the exponent with an integer add of n << 23 (the magic number's bits shift out).
// - x is clamped first so that t >= -125: one SFPSWAP against LREG11 (an SFPSWAP min/max whose VD is a constant
//   register only writes VC). The clamp maps the -inf of masked scores to ~2^-125, and keeps every result normal.
//   LREG11 is the SFPI compiler's -1.0: uninit() restores it.
// - Two DEST row groups per step hide the 2-cycle SFPMAD latency: 22 instructions (24 cycles with the two SFPSWAP
//   bubbles) per 64 datums, recorded once per init in the pack thread's replay buffer and replayed 16 times per tile.
//
// x is the score minus the row max (<= 0), in DEST as fp32; the result replaces it.

#include <cstdint>

#ifdef TRISC_PACK
#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "sfpu/ckernel_sfpu_load_config.h"
#endif

namespace sdpa_exp_fp32 {

constexpr uint32_t kC1 = 0x3f317afb;     // 0.69328278
constexpr uint32_t kC2 = 0x3e780580;     // 0.24220848
constexpr uint32_t kC3 = 0x3d614fdf;     // 0.05500781
constexpr uint32_t kMagic = 0x4b400000;  // 1.5 * 2^23
constexpr uint32_t kReplayStart = 0;
constexpr uint32_t kReplayLen = 22;

constexpr uint32_t f32_bits(float x) { return __builtin_bit_cast(uint32_t, x); }
constexpr uint16_t hi16(uint32_t b) { return static_cast<uint16_t>(b >> 16); }
constexpr uint16_t lo16(uint32_t b) { return static_cast<uint16_t>(b & 0xFFFF); }

// k = scale * log2(e) and the clamp bound -125 / k, both rounded once from double.
template <uint32_t scale_fp32>
constexpr uint32_t k_bits() {
    return f32_bits(static_cast<float>(static_cast<double>(__builtin_bit_cast(float, scale_fp32)) * 1.4426950408889634));
}
template <uint32_t scale_fp32>
constexpr uint32_t xmin_bits() {
    return f32_bits(static_cast<float>(
        -125.0 / (static_cast<double>(__builtin_bit_cast(float, scale_fp32)) * 1.4426950408889634)));
}

#ifdef TRISC_PACK
using namespace ckernel;

// One step: DEST row groups at addr offsets a and b (rows a/b of the SFPLOAD addressing), A in LREG0-2, B in LREG3-5.
// The second store takes addr_mod_b (the tile body advances DEST by 4 there; the first-column body does not).
#define SDPA_EXP_FP32_STEP(a, b, addr_mod_b)                                                                  \
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_7, a);                                       \
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG11, 1); /* x = max(x, xmin) */                                  \
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::FP32, ADDR_MOD_7, b);                                       \
    TTI_SFPSWAP(0, p_sfpu::LREG3, p_sfpu::LREG11, 1);                                                         \
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG13, p_sfpu::LREG1, 0); /* r = x * k + magic */      \
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG12, p_sfpu::LREG13, p_sfpu::LREG4, 0);                              \
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG13, p_sfpu::LREG2, 2); /* n = r - magic */        \
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG13, p_sfpu::LREG5, 2);                            \
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG2, p_sfpu::LREG2, 2); /* f = x * k - n */           \
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG12, p_sfpu::LREG5, p_sfpu::LREG5, 2);                               \
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG14, p_sfpu::LREG6, p_sfpu::LREG0, 0); /* p = f * c3 + c2 */         \
    TTI_SFPMAD(p_sfpu::LREG5, p_sfpu::LREG14, p_sfpu::LREG6, p_sfpu::LREG3, 0);                               \
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LREG7, p_sfpu::LREG0, 0); /* p = p * f + c1 */           \
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG5, p_sfpu::LREG7, p_sfpu::LREG3, 0);                                \
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG0, 0); /* p = p * f + 1 */         \
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG3, 0);                             \
    TTI_SFPSHFT(23, p_sfpu::LREG1, p_sfpu::LREG1, 1); /* n << 23 (the magic number's bits shift out) */       \
    TTI_SFPSHFT(23, p_sfpu::LREG4, p_sfpu::LREG4, 1);                                                         \
    /* SFPIADD's read of VD escapes the auto-stall: the SFPSHFTs above give the last SFPMADs their 2nd cycle */ \
    TTI_SFPIADD(0, p_sfpu::LREG1, p_sfpu::LREG0, 4); /* p * 2^n: exponent += n */                             \
    TTI_SFPIADD(0, p_sfpu::LREG4, p_sfpu::LREG3, 4);                                                          \
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::FP32, ADDR_MOD_7, a);                                      \
    TTI_SFPSTORE(p_sfpu::LREG3, InstrModLoadStore::FP32, addr_mod_b, b)

// Constants, address modifiers and the recorded tile step. Call before tile()/first_column(), once per batch of tiles
// (other SFPU code between calls reuses LREG0-7, LREG11-14 and the replay buffer).
template <uint32_t scale_fp32>
ALWI void init() {
    sfpu::_init_sfpu_config_reg();
    sfpu::_sfpu_load_config32_(11, hi16(xmin_bits<scale_fp32>()), lo16(xmin_bits<scale_fp32>()));
    sfpu::_sfpu_load_config32_(12, hi16(k_bits<scale_fp32>()), lo16(k_bits<scale_fp32>()));
    sfpu::_sfpu_load_config32_(13, hi16(kMagic), lo16(kMagic));
    sfpu::_sfpu_load_config32_(14, hi16(kC3), lo16(kC3));
    TTI_SFPLOADI(p_sfpu::LREG6, 10, lo16(kC2));
    TTI_SFPLOADI(p_sfpu::LREG6, 8, hi16(kC2));
    TTI_SFPLOADI(p_sfpu::LREG7, 10, lo16(kC1));
    TTI_SFPLOADI(p_sfpu::LREG7, 8, hi16(kC1));
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_6);
    load_replay_buf(kReplayStart, kReplayLen, [] { SDPA_EXP_FP32_STEP(0, 2, ADDR_MOD_6); });
}

ALWI void uninit() { sfpu::_restore_lconst_neg1_(); }

// The whole tile (VectorMode::None): 16 steps of two row groups (even and odd columns of 4 DEST rows each).
inline void tile_body() {
#pragma GCC unroll 4
    for (uint32_t i = 0; i < 16; ++i) {
        lltt::replay(kReplayStart, kReplayLen);
    }
}

// Column 0 of a face (VectorMode::C runs it on faces 0 and 2): the even columns of the face's four row groups.
inline void first_column_body() {
    SDPA_EXP_FP32_STEP(0, 4, ADDR_MOD_7);
    SDPA_EXP_FP32_STEP(8, 12, ADDR_MOD_7);
}

ALWI void tile(uint32_t idst) { _llk_math_eltwise_unary_sfpu_params_(tile_body, idst, VectorMode::None); }

ALWI void first_column(uint32_t idst) { _llk_math_eltwise_unary_sfpu_params_(first_column_body, idst, VectorMode::C); }

#undef SDPA_EXP_FP32_STEP
#endif  // TRISC_PACK

}  // namespace sdpa_exp_fp32
