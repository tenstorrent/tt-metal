// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_exp2_bf16_replay_window.h"
// The exponent-ALU form one row at a time; every constant is held in L3..L7, so the setup sets nothing.
namespace ckernel::sfpu::bf16::exp2 {
constexpr uint32_t kExpHeldHold = ADDR_MOD_7;

template <uint32_t Lreg, uint32_t Bits>
inline void exp2_held_load() {
    TTI_SFPLOADI(Lreg, sfpi::SFPLOADI_MOD0_UPPER, Bits >> 16);
    TTI_SFPLOADI(Lreg, sfpi::SFPLOADI_MOD0_LOWER, Bits & 0xffffu);
}

// L0 is the row, L1 its fraction, L2 the upper clamp and then the accumulator.
// An SFPMAD or SFPSWAP result is read after an SFPNOP: it is ready two cycles after issue.
inline void exp2_held_scale() {
    TTI_SFPLOAD(p_sfpu::LREG0, 0, kExpHeldHold, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG5, p_sfpu::LREG0, 0);
    // SWAP destroys the clamp operand; loading it here also covers the SFPMAD latency.
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATB, 0x437f);
}

// The reduction's first 13 slots, whatever the degree: with the scale, the 16 a short window records.
constexpr uint32_t kExp2HeldReduceHeadSlots = 13u;
template <uint32_t Degree>
inline void exp2_held_reduce_head() {
    static_assert(Degree == 2u || Degree == 3u);
    TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG0, 9);
    TTI_SFPNOP;
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG0, 1);
    TTI_SFPNOP;
    TTI_SFPEXEXP(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
    TTI_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    TTI_SFPSHFT(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
    TTI_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPEXMAN_MOD1_PAD9);
    TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG2, 0);
    TTI_SFPNOP;
    TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, (Degree == 3) ? p_sfpu::LREG2 : p_sfpu::LREG1, 0);
    TTI_SFPNOP;
}
template <uint32_t Degree>
inline void exp2_held_reduce_tail() {
    if constexpr (Degree == 3) {
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LCONST_1, p_sfpu::LREG1, 0);
        TTI_SFPNOP;
    }
    TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, 2);
    TTI_SFP_STOCH_RND(
        sfpi::SFPSTOCHRND_RND_EVEN,
        0,
        p_sfpu::LCONST_0,
        p_sfpu::LREG0,
        p_sfpu::LREG0,
        sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
    TTI_SFPSTORE(p_sfpu::LREG0, 0, kExpHeldHold, 0);
}

// The degree-2 row with a multiplier of 1.0, overlapped with the next row.
//
// The multiplier is the constant register LCONST_1, so L3 holds no constant and takes the next row: it is loaded
// and scaled in the two slots behind the polynomial's SFPMADs, where the row above issues an SFPNOP to wait for
// the SFPMAD result. A load reads no LReg and the scale reads only L3 and constants, so neither waits for the
// SFPMAD before it, and each puts one instruction between an SFPMAD and the reader of its result.
//
// L3 is the row until its mantissa is taken, L2 the upper clamp and then the row, L1 the fraction, L0 the
// accumulator. The instructions and their operand values are those of the row above; only the registers differ.
// The store steps Dest (ADDR_MOD_6: dest += 2), so the next row is at offset 2 until then.
template <typename Config>
inline constexpr bool exp2_held_overlaps_rows = Config::kDegree == 2u && Config::kMultiplierBits == 0x3f800000u;
constexpr uint32_t kExp2HeldOverlapHeadSlots = 16u;
constexpr uint32_t kExp2HeldNextRow = 2u;

// Loads a row into L3 and scales it: the two instructions a row issues for the row after it.
inline void exp2_held_overlap_scale(const uint32_t dest_offset) {
    TTI_SFPLOAD(p_sfpu::LREG3, 0, kExpHeldHold, dest_offset);
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG3, 0);
}

// All of a row but its store: 16 slots, a whole replay window. NextRow false is the last row of a call, which has
// no row to load: it waits with an SFPNOP as the row above does.
template <bool NextRow>
inline void exp2_held_overlap_head() {
    // SWAP destroys the clamp operand, so it is loaded in every row.
    TTI_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATB, 0x437f);
    TTI_SFPSWAP(0, p_sfpu::LCONST_0, p_sfpu::LREG3, 9);
    TTI_SFPNOP;
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, 1);
    TTI_SFPNOP;
    TTI_SFPEXEXP(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
    // The mantissa goes to L2; L3 is free from here.
    TTI_SFPEXMAN(0, p_sfpu::LREG3, p_sfpu::LREG2, 0);
    TTI_SFPSHFT(0, p_sfpu::LREG1, p_sfpu::LREG2, 0);
    TTI_SFPEXMAN(0, p_sfpu::LREG2, p_sfpu::LREG1, sfpi::SFPEXMAN_MOD1_PAD9);
    TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LREG6, p_sfpu::LREG0, 0);
    if constexpr (NextRow) {
        TTI_SFPLOAD(p_sfpu::LREG3, 0, kExpHeldHold, kExp2HeldNextRow);
    } else {
        TTI_SFPNOP;
    }
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG1, 0);
    if constexpr (NextRow) {
        TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG3, 0);
    } else {
        TTI_SFPNOP;
    }
    TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG2, 2);
    TTI_SFP_STOCH_RND(
        sfpi::SFPSTOCHRND_RND_EVEN,
        0,
        p_sfpu::LCONST_0,
        p_sfpu::LREG2,
        p_sfpu::LREG2,
        sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
}
inline void exp2_held_overlap_store() { TTI_SFPSTORE(p_sfpu::LREG2, 0, ADDR_MOD_6, 0); }

template <typename Config, int Iterations>
inline void calculate_exp2_held_overlap() {
    static_assert(exp2_held_overlaps_rows<Config>);
    constexpr uint32_t row_slots = kExp2HeldOverlapHeadSlots + 1;
    exp2_held_load<p_sfpu::LREG4, Config::kScaledCoefficientBits[2]>();
    exp2_held_load<p_sfpu::LREG6, Config::kScaledCoefficientBits[1]>();
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);
    exp2_held_load<p_sfpu::LREG7, Config::kScaledCoefficientBits[0]>();
    // The first row. The clamp load that starts every row is the instruction between this SFPMAD and the SFPSWAP
    // that reads its result.
    TTI_SFPLOAD(p_sfpu::LREG3, 0, kExpHeldHold, 0);
    TTI_SFPMAD(p_sfpu::LREG3, p_sfpu::LCONST_1, p_sfpu::LREG5, p_sfpu::LREG3, 0);
    if constexpr (Iterations > 1) {
        auto row_head = [&] { exp2_held_overlap_head<true>(); };
        auto row_tail = [&] { exp2_held_overlap_store(); };
        record_split<0, row_slots, kExp2HeldOverlapHeadSlots>(row_head, row_tail);
#pragma GCC unroll 4
        for (int row = 1; row < Iterations - 1; ++row) {
            replay_split<0, row_slots, kExp2HeldOverlapHeadSlots>(row_head, row_tail);
        }
    }
    exp2_held_overlap_head<false>();
    exp2_held_overlap_store();
}

template <typename Config, int Iterations = 8>
inline void calculate_exp2_held() {
    static_assert(Iterations > 0);
    static_assert(Config::kDegree == 2u || Config::kDegree == 3u);
    static_assert(Config::kBodySlots == 2 * (10 + Config::kDegree) + 4);
    static_assert(Config::kDegree != 3 || Config::kScaledCoefficientBits[0] == 0x3f800000u);
    if constexpr (exp2_held_overlaps_rows<Config>) {
        calculate_exp2_held_overlap<Config, Iterations>();
        return;
    }
    constexpr uint32_t scale_slots = 3;
    constexpr uint32_t replay_slots = scale_slots + 12 + 2 * Config::kDegree;
    exp2_held_load<p_sfpu::LREG3, Config::kMultiplierBits>();
    exp2_held_load<p_sfpu::LREG4, Config::kScaledCoefficientBits[Config::kDegree]>();
    exp2_held_load<p_sfpu::LREG6, Config::kScaledCoefficientBits[Config::kDegree - 1]>();
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);
    exp2_held_load<p_sfpu::LREG7, Config::kScaledCoefficientBits[Config::kDegree == 3 ? 1 : 0]>();
    auto row_head = [&] {
        exp2_held_scale();
        exp2_held_reduce_head<Config::kDegree>();
    };
    auto row_tail = [&] { exp2_held_reduce_tail<Config::kDegree>(); };
    record_split<0, replay_slots, scale_slots + kExp2HeldReduceHeadSlots>(row_head, row_tail);
    TTI_INCRWC(0, 2, 0, 0);
#pragma GCC unroll 4
    for (int row = 1; row < Iterations; ++row) {
        replay_split<0, replay_slots, scale_slots + kExp2HeldReduceHeadSlots>(row_head, row_tail);
        TTI_INCRWC(0, 2, 0, 0);
    }
}
}  // namespace ckernel::sfpu::bf16::exp2
