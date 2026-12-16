// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// SwiGLU silu(g) * u as one SFPU pass over a (gate, up) DST tile pair, result in the gate tile (the stock path takes
// two: silu over the gate tile, then a binary multiply). Runs on the PACK thread (as expert_activation.hpp does).
// Used by stream_compute.cpp (MODE 2) and shared_compute.cpp (MODE WC_GLU - 1).
//
// MODE picks the sigmoid's exp and reciprocal:
//   0: fp32-accurate exp + 2 reciprocal Newton steps (what silu_tile does with fp32 DEST);
//   1: exp_21f (~1 bf16 ULP) + 1 Newton step, constants reloaded every row (as _sfpu_sigmoid_ does);
//   2: as 1, with the constants in the programmable registers (~17% fewer SFPU cycles, same results);
//   3: as 2 without the Newton step (approximate reciprocal, ~0.4% error: a speed reference only).
// h is packed to bf16 / bfp8, so exp_21f's accuracy is enough.
#pragma once

#ifdef TRISC_PACK
#include "ckernel_sfpu_sigmoid.h"
#include "llk_math_eltwise_binary_sfpu_macros.h"

namespace ckernel::sfpu {
template <bool is_fp32_dest_acc_en, int ITERATIONS, int MODE>
inline void calculate_ws_glu(const uint gate_tile_idx, const uint up_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 32;
    if constexpr (MODE <= 1) {
#pragma GCC unroll 4
        for (int d = 0; d < ITERATIONS; d++) {
            sfpi::vFloat g = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
            sfpi::vFloat u = sfpi::dst_reg[up_tile_idx * dst_tile_size];
            sfpi::vFloat r = g * _sfpu_sigmoid_ < MODE == 0 > (g)*u;
            sfpi::dst_reg[out_tile_idx * dst_tile_size] = r;
            sfpi::dst_reg++;
        }
    } else {
        // sigmoid(g) = 1 / (1 + exp(-g)): exp_21f of -g with c0 / c1 / (1/ln2) in the programmable constant registers
        // (ws_glu::init<2>), the biased exponent clamped to [0, 254] (finite, so the Newton step never sees inf * 0)
#pragma GCC unroll 1
        for (int d = 0; d < ITERATIONS; d++) {
            const sfpi::vFloat g = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
            const sfpi::vFloat gu = g * sfpi::dst_reg[up_tile_idx * dst_tile_size];
            sfpi::vFloat biased_exp = -g * sfpi::vConstFloatPrgm1 + 127.0f;
            biased_exp = sfpi::clamp(biased_exp, 0.0f, 254.0f);
            const sfpi::vFloat z = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(biased_exp));
            const sfpi::vInt exponent = sfpi::exexp(z, sfpi::ExponentMode::Biased);
            sfpi::vFloat f = sfpi::convert<sfpi::vFloat>(sfpi::exman(z), sfpi::RoundMode::Nearest);
            f = (f * EXP_21F_C2 + sfpi::vConstFloatPrgm2) * f + sfpi::vConstFloatPrgm0;
            const sfpi::vFloat denom = sfpi::setexp(f, exponent) + 1.0f;
            sfpi::vFloat y = sfpi::approx_recip(denom);
            if constexpr (MODE == 2) {
                y = y * (2.0f - denom * y);
            }
            sfpi::dst_reg[out_tile_idx * dst_tile_size] = gu * y;
            sfpi::dst_reg++;
        }
    }
}
// MODE >= 2: exp_21f's constants in the programmable registers
inline void ws_glu_prgm_init() {
    sfpi::vConstFloatPrgm0 = EXP_21F_C0;
    sfpi::vConstFloatPrgm1 = EXP_21F_ONE_LN2;
    sfpi::vConstFloatPrgm2 = EXP_21F_C1;
}
}  // namespace ckernel::sfpu
#endif

namespace ws_glu {
// once at kernel start (MODE <= 1: sigmoid_init<false>, through clamped_silu_glu_init: Prgm0 = 2.0f, Prgm1 = 1/ln2)
template <int MODE>
ALWI void init() {
    if constexpr (MODE >= 2) {
        PACK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::ws_glu_prgm_init)));
    } else {
        PACK((SFPU_BINARY_INIT_FN_NO_ARGS(unused, sfpu::clamped_silu_glu_init)));
    }
}

// SwiGLU of DST tiles gate_tile (gate) and gate_tile + 1 (up), into gate_tile
template <int MODE>
ALWI void tile_pair(uint32_t gate_tile) {
    PACK((SFPU_BINARY_CALL(
        DST_SYNC_MODE,
        DST_ACCUM_MODE,
        calculate_ws_glu,
        (DST_ACCUM_MODE, 8, MODE),
        gate_tile,
        gate_tile + 1,
        gate_tile,
        VectorMode::RC)));
}
}  // namespace ws_glu
