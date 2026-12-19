// SPDX-License-Identifier: Apache-2.0
// fp32 DEST -> nearest bf16 value before a bf16 pack. The packer truncates fp32 to bf16 (toward zero): a value packed
// that way and used as a value (not inside a ratio that cancels it) shrinks by 2^-9 on average, e.g. the combiner's
// normalized chip partials gave the stage output a gain of 0.9975. Rounded first, the pack is exact.
#pragma once

#include "llk_math_eltwise_unary_sfpu_init.h"
#include "llk_math_eltwise_unary_sfpu_macros.h"

namespace mqa_sfpu {

// nearest value with 7 explicit mantissa bits (ties away from zero; carries into the exponent correctly)
FORCE_INLINE sfpi::vFloat round_bf16(sfpi::vFloat v) {
    sfpi::vInt u = sfpi::as<sfpi::vInt>(v);
    u = u + 0x8000;
    u = u & sfpi::vInt(0xFFFF0000u);
    return sfpi::as<sfpi::vFloat>(u);
}

inline void calculate_round_bf16() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = round_bf16(x);
        sfpi::dst_reg++;
    }
}

inline void round_bf16_init() { ::ckernel::llk_math_eltwise_unary_sfpu_init<::SfpuType::unused>([]() {}); }

// rows 0..15 of a tile (faces 0, 1): the head rows
inline void round_bf16_rows16(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_round_bf16, dst_index, VectorMode::R);
}

// a whole tile
inline void round_bf16_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_round_bf16, dst_index, VectorMode::RC);
}

// fp32 -> 1+6 mantissa bits (the wo matvec's LoFi srcB), via the nearest bf16 and then ties to even. The mesh combine's
// out = (U x o) / (U x ONES) of bf16 partials o: with one chip holding all keys it is o x w x tf32(1/w) = o (1 +- 2^-11),
// and half of the bf16 o sit exactly on a 1+6-bit tie; rounded ties-away straight from fp32, the sign of that 2^-11
// decided every tie of a head: per-head gains -0.28% / +0.30% at t < 32 (mqa_meshdbg). Snapped to bf16 first, the tie
// is exact and goes to even (unbiased); a mixed (multi-chip) value is a plain double rounding.
FORCE_INLINE sfpi::vFloat round_r7_even(sfpi::vFloat v) {
    sfpi::vInt u = sfpi::as<sfpi::vInt>(v);
    u = u + 0x8000;
    u = u & sfpi::vInt(0xFFFF0000u);
    sfpi::vInt lsb = sfpi::as<sfpi::vInt>(sfpi::as<sfpi::vUInt>(u) >> 17) & 1;
    u = u + 0xFFFF;
    u = u + lsb;
    u = u & sfpi::vInt(0xFFFE0000u);
    return sfpi::as<sfpi::vFloat>(u);
}

inline void calculate_round_r7_even() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::dst_reg[0] = round_r7_even(x);
        sfpi::dst_reg++;
    }
}

// sel24: x -> hi (13 low mantissa bits cleared: exact in a tf32 source register) in place, lo = x - hi (exact in fp32)
// into the next DEST tile
inline void calculate_split_tf32() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat h = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(x) & sfpi::vInt(0xFFFFE000u));
        sfpi::dst_reg[32] = x - h;
        sfpi::dst_reg[0] = h;
        sfpi::dst_reg++;
    }
}

// klnx: per face (0, 1), rows [0, 2K) -> hi in place (exact in tf32), lo = x - hi into rows [2O, 2O + 2K) (zero
// there before): a row-sum matmul over the tile then adds hi and lo, i.e. sums the fp32 values
template <int K, int O>
inline void calculate_split_rows() {
    static_assert(K <= O && K + O <= 8, "inside the face");
    // the face's 8 rows (2 face rows each) stepped through like every 8-iteration SFPU function; rows d < K split
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        if (d < K) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat h = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(x) & sfpi::vInt(0xFFFFE000u));
            sfpi::dst_reg[O] = x - h;
            sfpi::dst_reg[0] = h;
        }
        sfpi::dst_reg++;
    }
}

template <int K, int O>
inline void split_rows_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_split_rows<K, O>, dst_index, VectorMode::R);
}

// klnx3: per face (0, 1), FOLD: rows [0, 2K) = their sum with rows [2K, 4K) and [4K, 6K) first (a row-sum matmul's
// outputs of the 3 parts); then rows [0, 2K) -> 3 bf16 parts (low 16 bits cleared: exact in any source register at
// any fidelity phase split): hi in place, mid into rows [2K, 4K), lo (the remaining 8 bits, exact) into [4K, 6K)
// (zero there before when !FOLD). A matmul over the tile then sums the 3 parts exactly in fp32.
template <int K, bool FOLD>
inline void calculate_split3_rows() {
    static_assert(3 * K <= 8, "inside the face");
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        if (d < K) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            if constexpr (FOLD) {
                x = x + sfpi::dst_reg[K] + sfpi::dst_reg[2 * K];
            }
            sfpi::vFloat h = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(x) & sfpi::vInt(0xFFFF0000u));
            sfpi::vFloat r = x - h;
            sfpi::vFloat m = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(r) & sfpi::vInt(0xFFFF0000u));
            sfpi::dst_reg[0] = h;
            sfpi::dst_reg[K] = m;
            sfpi::dst_reg[2 * K] = r - m;
        }
        sfpi::dst_reg++;
    }
}

template <int K, bool FOLD>
inline void split3_rows_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_split3_rows<K, FOLD>, dst_index, VectorMode::R);
}

// qlnx: x -> bf16 hi (low 16 bits cleared) in place, lo = x - hi into the next DEST tile. For a product of two bf16
// values (<= 16 significant bits) both parts are exact bf16 values: a bf16 pack of each is exact
inline void calculate_split_bf16() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat h = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(x) & sfpi::vInt(0xFFFF0000u));
        sfpi::dst_reg[32] = x - h;
        sfpi::dst_reg[0] = h;
        sfpi::dst_reg++;
    }
}

inline void split_bf16_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_split_bf16, dst_index, VectorMode::RC);
}

// qlnx: per face (0, 1), rows [0, 2K) = their sum with rows [2O, 2O + 2K) (a row-sum matmul's outputs of hi and lo
// rows), then split again: hi (exact in tf32) in place, lo into rows [2O, 2O + 2K)
template <int K, int O>
inline void calculate_split_rows_fold() {
    static_assert(K <= O && K + O <= 8, "inside the face");
#pragma GCC unroll 8
    for (int d = 0; d < 8; d++) {
        if (d < K) {
            sfpi::vFloat x = sfpi::dst_reg[0];
            sfpi::vFloat y = sfpi::dst_reg[O];
            x = x + y;
            sfpi::vFloat h = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(x) & sfpi::vInt(0xFFFFE000u));
            sfpi::dst_reg[O] = x - h;
            sfpi::dst_reg[0] = h;
        }
        sfpi::dst_reg++;
    }
}

template <int K, int O>
inline void split_rows_fold_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_split_rows_fold<K, O>, dst_index, VectorMode::R);
}

// qlnx: rows 0..15 += rows 16..31 (faces 0, 1 += faces 2, 3: a bf16 hi / lo constant pair), rows 16..31 -> 0
inline void calculate_fold_half() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat y = sfpi::dst_reg[16];
        sfpi::dst_reg[0] = x + y;
        sfpi::dst_reg[16] = sfpi::vFloat(0.0f);
        sfpi::dst_reg++;
    }
}

inline void fold_half_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_fold_half, dst_index, VectorMode::R);
}

// qlnx: rows 0..15 -> hi (exact in tf32) in place, rows 16..31 = x - hi of rows 0..15 (a value read back through
// srcA from an fp32 CB keeps tf32 bits only; fold_half_tile after the copy restores the fp32 value)
inline void calculate_split_half() {
#pragma GCC unroll 0
    for (int d = 0; d < 8; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        sfpi::vFloat h = sfpi::as<sfpi::vFloat>(sfpi::as<sfpi::vInt>(x) & sfpi::vInt(0xFFFFE000u));
        sfpi::dst_reg[16] = x - h;
        sfpi::dst_reg[0] = h;
        sfpi::dst_reg++;
    }
}

inline void split_half_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_split_half, dst_index, VectorMode::R);
}

// tile dst_index -> hi, tile dst_index + 1 -> lo
inline void split_tf32_tile(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_split_tf32, dst_index, VectorMode::RC);
}

// rows 0..15 of a tile (faces 0, 1)
inline void round_r7_even_rows16(uint32_t dst_index) {
    _llk_math_eltwise_unary_sfpu_params_(calculate_round_r7_even, dst_index, VectorMode::R);
}

}  // namespace mqa_sfpu
