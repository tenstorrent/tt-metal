// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The streaming SDPA's exact rescale (SDPA_EXACT_RESCALE): DEST tiles 0 .. n-1 times DEST tile `kFactorSlot`, lanewise
// in fp32 on the SFPU of the pack thread (where the softmax exp runs, so the matrix unit keeps doing Q@K^T and P@V).
// The factor tile holds each row's correction factor in every column (the FPU's column broadcast), so the product is a
// plain lanewise multiply: per step of 4 DEST rows the factors are loaded once (even and odd columns see the same
// factor) and every data tile's even and odd columns are multiplied by them.
//
// SFPMUL is fp32 with round-to-nearest-even (denormals flushed): the rescaled accumulators keep 24 mantissa bits, where
// the matrix unit's eltwise multiply read them through its TF32 inputs (10 bits, truncated).

#include <cstdint>

#ifdef TRISC_PACK
#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#endif

namespace sdpa_mul_fp32 {

// The factor tile's DEST slot (the last of a batch of four fp32 tiles); the data tiles are 0 .. n-1 (n <= 3).
constexpr uint32_t kFactorSlot = 3;
constexpr uint32_t kTileRows = 64;  // DEST rows (of 16 datums) per 32x32 tile, the SFPU's address units

#ifdef TRISC_PACK
using namespace ckernel;

// One data tile `j`: even columns into LREG(2j), odd into LREG(2j + 1), times the factors in LREG7.
#define SDPA_MUL_FP32_LOAD_MUL(j)                                                       \
    TTI_SFPLOAD(2 * (j), InstrModLoadStore::FP32, ADDR_MOD_7, (j) * kTileRows + 0);     \
    TTI_SFPLOAD(2 * (j) + 1, InstrModLoadStore::FP32, ADDR_MOD_7, (j) * kTileRows + 2); \
    TTI_SFPMUL(2 * (j), p_sfpu::LREG7, p_sfpu::LCONST_0, 2 * (j), 0);                   \
    TTI_SFPMUL(2 * (j) + 1, p_sfpu::LREG7, p_sfpu::LCONST_0, 2 * (j) + 1, 0)

#define SDPA_MUL_FP32_STORE(j, addr_mod_last)                                        \
    TTI_SFPSTORE(2 * (j), InstrModLoadStore::FP32, ADDR_MOD_7, (j) * kTileRows + 0); \
    TTI_SFPSTORE(2 * (j) + 1, InstrModLoadStore::FP32, addr_mod_last, (j) * kTileRows + 2)

// 16 steps of 4 DEST rows (64 rows: the whole tile); the last store of a step advances DEST by 4 (ADDR_MOD_6).
template <uint32_t n>
inline void body() {
    static_assert(n >= 1 && n <= 3, "one to three data tiles beside the factor tile");
#pragma GCC unroll 0
    for (uint32_t s = 0; s < 16; ++s) {
        TTI_SFPLOAD(p_sfpu::LREG7, InstrModLoadStore::FP32, ADDR_MOD_7, kFactorSlot * kTileRows);
        SDPA_MUL_FP32_LOAD_MUL(0);
        if constexpr (n > 1) {
            SDPA_MUL_FP32_LOAD_MUL(1);
        }
        if constexpr (n > 2) {
            SDPA_MUL_FP32_LOAD_MUL(2);
        }
        // (the stores follow every multiply: two instructions or more after their SFPMUL, its latency)
        if constexpr (n == 1) {
            SDPA_MUL_FP32_STORE(0, ADDR_MOD_6);
        } else if constexpr (n == 2) {
            SDPA_MUL_FP32_STORE(0, ADDR_MOD_7);
            SDPA_MUL_FP32_STORE(1, ADDR_MOD_6);
        } else {
            SDPA_MUL_FP32_STORE(0, ADDR_MOD_7);
            SDPA_MUL_FP32_STORE(1, ADDR_MOD_7);
            SDPA_MUL_FP32_STORE(2, ADDR_MOD_6);
        }
    }
}

#undef SDPA_MUL_FP32_LOAD_MUL
#undef SDPA_MUL_FP32_STORE

// DEST tiles 0 .. n-1 *= DEST tile kFactorSlot (n in 1..3), on the pack thread after its tile_regs_wait(); the caller
// waits for the SFPU (STALLWAIT) before packing. Clobbers LREG0-7 and ADDR_MOD_6/7: the exp's init() restores what it
// uses (it runs once per batch of tiles).
ALWI void tiles(uint32_t n) {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 4}}.set(ADDR_MOD_6);
    if (n == 1) {
        _llk_math_eltwise_unary_sfpu_params_(body<1>, 0, VectorMode::None);
    } else if (n == 2) {
        _llk_math_eltwise_unary_sfpu_params_(body<2>, 0, VectorMode::None);
    } else {
        _llk_math_eltwise_unary_sfpu_params_(body<3>, 0, VectorMode::None);
    }
}
#endif  // TRISC_PACK

}  // namespace sdpa_mul_fp32
