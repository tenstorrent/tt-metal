// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifndef WELFORD_SFPU_DST_ADDR_MOD
#error "WELFORD_SFPU_DST_ADDR_MOD must select the architecture-specific destination address modifier"
#endif

#ifndef WELFORD_SFPU_ONLINE_HAZARD_NOP
#error "WELFORD_SFPU_ONLINE_HAZARD_NOP must encode the architecture-specific online Welford hazard"
#endif

#ifndef WELFORD_SFPU_INDEPENDENT_SHFT2_NOP
#error "WELFORD_SFPU_INDEPENDENT_SHFT2_NOP must encode the architecture-specific SFPSHFT2 spacing"
#endif

#ifndef WELFORD_SFPU_INSTR_PER_ROW
#error "WELFORD_SFPU_INSTR_PER_ROW must match the architecture-specific online Welford replay body"
#endif

#if defined(WELFORD_SFPU_IN_PLACE_MEAN_ROW) && WELFORD_SFPU_INSTR_PER_ROW != 4
#error "WELFORD_SFPU_IN_PLACE_MEAN_ROW is a four-instruction row, so WELFORD_SFPU_INSTR_PER_ROW must be 4"
#endif

#include <array>
#include <cstdint>

#include "api/numeric/bfloat16.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"

#ifdef WELFORD_SFPU_EXACT_RECIP
sfpi_inline void _welford_sfpu_load_u32_(const std::uint32_t lreg, const std::uint32_t value)
{
    if (value < 0x10000)
    {
        TT_SFPLOADI(lreg, sfpi::SFPLOADI_MOD0_USHORT, value);
    }
    else
    {
        TT_SFPLOADI(lreg, sfpi::SFPLOADI_MOD0_UPPER, value >> 16);
        TT_SFPLOADI(lreg, sfpi::SFPLOADI_MOD0_LOWER, value & 0xFFFF);
    }
}

// LREG7 = 1.0f / static_cast<float>(count) bit for bit, for every count >= 1. Overwrites LREG0, LREG6.
sfpi_inline void _welford_sfpu_recip_(const std::uint32_t count)
{
    constexpr std::uint32_t shift_right_31 = (-31) & 0xFFF;
    if (count < 0x80000000u)
    {
        _welford_sfpu_load_u32_(ckernel::p_sfpu::LREG0, count);
        TTI_SFPCAST(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG0, sfpi::SFPCAST_MOD1_SM32_TO_FP32_RNE);
    }
    else
    {
        // SFPCAST reads sign-magnitude, so a count of 2^31 or more is rounded to float on the RISC.
        const std::uint32_t low      = count & 0xFF;
        const std::uint32_t mantissa = (count >> 8) + ((low > 0x80) || ((low == 0x80) && ((count >> 8) & 1)));
        _welford_sfpu_load_u32_(ckernel::p_sfpu::LREG0, ((158u - 1) << 23) + mantissa);
    }
    TTI_SFPARECIP(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, sfpi::SFPARECIP_MOD1_RECIP);
    TTI_SFPMAD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG7, 1);
    TTI_SFPMAD(ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG7, 1);
    TTI_SFPMAD(ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG7, 1);
    // Below 2^22, bit 22 of count * (2M + 1) mod 2^23, M the significand of y - sign(e), gives the side of the midpoint.
    if (count < (1u << 22))
    {
        _welford_sfpu_load_u32_(ckernel::p_sfpu::LREG0, count);
        TTI_SFPSHFT(shift_right_31, 0, ckernel::p_sfpu::LREG7, 1);
        TTI_SFPIADD(0, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG7, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPSHFT(1, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG6, 1 | 4);
        TTI_SFPIADD(1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMUL24(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG0, sfpi::SFPMUL24_MOD1_LOWER);
        TTI_SFPNOP;
        TTI_SFPSHFT((-22) & 0xFFF, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG0, 1 | 4);
        TTI_SFPIADD(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG7, sfpi::SFPIADD_MOD1_CC_NONE);
    }
    else
    {
        TTI_SFPEXMAN(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG0, sfpi::SFPEXMAN_MOD1_PAD8);
        TTI_SFPSHFT(shift_right_31, 0, ckernel::p_sfpu::LREG7, 1);
        TTI_SFPIADD(0, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG7, sfpi::SFPIADD_MOD1_ARG_2SCOMP_LREG_DST | sfpi::SFPIADD_MOD1_CC_NONE);
        // Above 2^22 the midpoint test needs full significands: LREG6 = Mc * (2M + 1) mod 2^32 from partial products.
        TTI_SFPMUL24(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG6, sfpi::SFPMUL24_MOD1_UPPER);
        TTI_SFPNOP;
        TTI_SFPIADD(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG6, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPSHFT(24, 0, ckernel::p_sfpu::LREG6, 1);
        TTI_SFPIADD(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPMUL24(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG0, sfpi::SFPMUL24_MOD1_LOWER);
        TTI_SFPNOP;
        TTI_SFPIADD(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPIADD(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, sfpi::SFPIADD_MOD1_CC_NONE);
        TTI_SFPSHFT(shift_right_31, 0, ckernel::p_sfpu::LREG6, 1);
        TTI_SFPIADD(0, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG7, sfpi::SFPIADD_MOD1_CC_NONE);
    }
}
#endif

// Row 0's SFPU reciprocal overwrites LREG0, so it runs before the block load, whose transposes restore LREG7.
template <std::size_t reciprocal_size>
constexpr bool _welford_recip_before_load_()
{
#ifdef WELFORD_SFPU_EXACT_RECIP
    return reciprocal_size == 0;
#else
    return false;
#endif
}

/**
 * @brief Loads the reciprocal of (idx + 1) into LREG7, using a lookup table if available.
 *
 * This function either loads a precomputed reciprocal value from the provided lookup table
 * (reciprocal_lut) into the LREG7 register, or, if the lookup table entry is not available,
 * computes the reciprocal at runtime as 1.0f/(idx + 1) and loads its bit representation
 * into the register.
 *
 * @tparam reciprocal_size The number of entries in the reciprocal lookup table.
 * @param idx The (zero-based) index (in the reciprocal lookup table) of the value to load.
 * @param reciprocal_lut Lookup table containing precomputed reciprocals packed as uint32_t.
 *
 * @note The reciprocal is written to ckernel::p_sfpu::LREG7; without a table it also overwrites LREG0 and LREG6.
 */
sfpi_inline void _load_recip_value_(const std::uint32_t reciprocal)
{
    TT_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, reciprocal >> 16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, reciprocal & 0xFFFF);
}

template <std::size_t reciprocal_size>
sfpi_inline void _load_recip_of_idx_(const std::uint32_t idx, const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut)
{
    if constexpr (reciprocal_size > 0)
    {
        _load_recip_value_(reciprocal_lut[idx]);
        return;
    }

#ifdef WELFORD_SFPU_EXACT_RECIP
    _welford_sfpu_recip_(idx + 1 /*count*/);
#else
    // Fallback to float division
    const float reciprocal = 1.0f / static_cast<float>(idx + 1);
    const FloatBits reciprocal_bits(reciprocal);
    TT_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, reciprocal_bits.high16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, reciprocal_bits.low16);
#endif
}

/*
 * @brief Loads the current input at row (I * 4) + J from the current tile in dst reg at offset 0.
 *
 * @tparam I
 * @tparam J
 * 4 inputs each from 32 columns at the current offset are loaded into the LREG0-3 registers
 * respectively from the current tile in dst 0.
 */
template <std::uint32_t I, std::uint32_t J>
sfpi_inline void _welfords_load_block_()
{
    constexpr std::uint32_t tile_offset    = 0; // offset for tile 0 in dst
    constexpr std::uint32_t dst_reg_offset = tile_offset + (I * 32) + (4 * J);
    constexpr std::uint32_t offset0        = dst_reg_offset;
    constexpr std::uint32_t offset1        = dst_reg_offset + 2;
    constexpr std::uint32_t offset2        = dst_reg_offset + 16;
    constexpr std::uint32_t offset3        = dst_reg_offset + 18;

    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPLOAD(ckernel::p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, offset0);
    TTI_SFPLOAD(ckernel::p_sfpu::LREG1, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, offset1);
    TTI_SFPLOAD(ckernel::p_sfpu::LREG2, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, offset2);
    TTI_SFPLOAD(ckernel::p_sfpu::LREG3, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, offset3);
    TTI_SFPTRANSP(0, 0, 0, 0);
}

/**
 * @brief Computes a step of Welford's online algorithm for calculating the mean and m2.
 *
 * This function applies Welford's algorithm for a new sample. It updates the running mean and the
 * running (uncorrected) m2 based on the input value in the given LREG and the previous mean
 * and the running (uncorrected) m2.
 * The new input value, previous mean, running "population m2" (i.e., M2 sum), and the
 * reciprocal (1/N) for the sample count are assumed to be already loaded into their corresponding
 * LREGs as tabulated below.
 *
 * - input_lreg: Input value (new sample x_{N+1}) (Either LREG0, LREG1, LREG2, or LREG3)
 * - LREG4: Mean of previous samples (mean_{N})
 * - LREG5: Running sum of squared differences from the current mean (M2_{N})
 * - LREG6: Placeholder for the new mean (mean_{N+1}), or x_{N+1} - mean_{N} in the in-place row
 * - LREG7: Reciprocal of sample count (1/(N+1))
 *
 * The computation proceeds as:
 *   1. mean_{N+1} = mean_{N} + ((1/(N+1)) * (x_{N+1} - mean_{N}))
 *   2. M2_{N+1} = M2_{N} + (x_{N+1} - mean_{N}) * (x_{N+1} - mean_{N+1})
 *
 * The updated mean and M2 are left in LREG4 and LREG5, respectively.
 *
 * @tparam input_lreg The input to use for the computation. Either LREG0, LREG1, LREG2, or LREG3.
 * @return None. The updated mean and M2 are left in LREG4 and LREG5, respectively.
 */
template <std::uint32_t input_lreg>
sfpi_inline void _compute_welfords_row_()
{
#ifdef WELFORD_SFPU_IN_PLACE_MEAN_ROW
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /*-1*/, ckernel::p_sfpu::LREG4, input_lreg, ckernel::p_sfpu::LREG6, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG4, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /*-1*/, ckernel::p_sfpu::LREG4, input_lreg, input_lreg, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG6, input_lreg, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);
#else
    // mean calculation
    // ----------------
    // mean_{N_+1} = mean_{N} + ((1/N+1) * (x_{N+1} - mean_{N}))
    // Let α = x_{N+1} - mean_{N} and β = 1/N+1
    // Then mean_{N+1} = mean_{N} + α * β

    // 1. Calculate α = x_{N+1} - mean_{N}
    // LREG6 = -1 * LREG4 + input_lreg
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /*-1*/, ckernel::p_sfpu::LREG4, input_lreg, ckernel::p_sfpu::LREG6, 0);
    // Wormhole needs a dependency-hazard NOP here; Blackhole does not.
    WELFORD_SFPU_ONLINE_HAZARD_NOP();

    // 2. Calculate α * β + mean_{N}
    // LREG6 = LREG6 * LREG7 + LREG4
    TTI_SFPMAD(ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG6, 0);

    // m2 calculation
    // ---------------
    // m2_{N+1} = m2_{N} + (x_{N+1} - mean_{N}) * (x_{N+1} - mean_{N+1})
    // Let α = x_{N+1} - mean_{N} and β = x_{N+1} - mean_{N+1}
    // Then m2_{N+1} = m2_{N} + α * β

    // 1. Re-calculate α in lREG4 since LREG6 now contains the new mean
    // LREG4 = -1 * LREG4 + input_lreg
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /*-1*/, ckernel::p_sfpu::LREG4, input_lreg, ckernel::p_sfpu::LREG4, 0);

    // 2. Calculate β = x_{N+1} - mean_{N+1}
    // input_lreg = -1 * LREG6 + input_lreg
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /*-1*/, ckernel::p_sfpu::LREG6, input_lreg, input_lreg, 0);
    // Wormhole needs a dependency-hazard NOP here; Blackhole does not.
    WELFORD_SFPU_ONLINE_HAZARD_NOP();

    // 3. Calculate m2_{N+1} = α * β + m2_{N}
    // LREG5 = LREG4 * input_lreg + LREG5
    TTI_SFPMAD(ckernel::p_sfpu::LREG4, input_lreg, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);

    // Moves mean to LREG4 from LREG6 since it now is considered the past mean
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG4, 0);
#endif
}

/**
 * @brief The number of instructions required to calculate the running mean and m2 for a single
 * row of 32 columns. If _compute_welfords_row_ is modified, this value must be updated.
 */
constexpr std::uint32_t WELFORD_INSTR_PER_ROW = WELFORD_SFPU_INSTR_PER_ROW;

/**
 * @brief Programs the replay buffer for the Welford's algorithm.
 *
 * This function programs the replay buffer for the Welford's algorithm. It places the
 * _compute_welfords_row_ tailored for each input LREG in the replay buffer.
 */
sfpi_inline void _program_welfords_replay_buffer_()
{
#if defined(ARCH_BLACKHOLE)
    // Blackhole records through ckernel::load_replay_buf, which brackets the record window with
    // disable_gathering()/enable_gathering() when the kernel is built with instruction gathering on
    // (ENABLE_GATHERING). Wormhole has no gathering and records directly.
    ckernel::load_replay_buf(
        0 /*start*/,
        WELFORD_INSTR_PER_ROW * 4,
        []
        {
            _compute_welfords_row_<ckernel::p_sfpu::LREG0>();
            _compute_welfords_row_<ckernel::p_sfpu::LREG1>();
            _compute_welfords_row_<ckernel::p_sfpu::LREG2>();
            _compute_welfords_row_<ckernel::p_sfpu::LREG3>();
        });
#else
    TTI_REPLAY(0, WELFORD_INSTR_PER_ROW * 4, 0, 1);

    _compute_welfords_row_<ckernel::p_sfpu::LREG0>();
    _compute_welfords_row_<ckernel::p_sfpu::LREG1>();
    _compute_welfords_row_<ckernel::p_sfpu::LREG2>();
    _compute_welfords_row_<ckernel::p_sfpu::LREG3>();
#endif
}

/**
 * @brief Executes the replay buffer for the Welford's algorithm.
 *
 * This function replays the instructions in the buffer for the input LREG.
 *
 * @tparam input_lreg The index of the input LREG to replay. LREG0-3.
 */
template <std::uint32_t input_lreg>
sfpi_inline void _execute_welfords_row_replay_buffer_()
{
    TTI_REPLAY(WELFORD_INSTR_PER_ROW * input_lreg, WELFORD_INSTR_PER_ROW, 0, 0);
}

// Reads a table entry ahead of its use, so its L1 latency passes while earlier rows issue.
template <std::size_t reciprocal_size>
sfpi_inline std::uint32_t _read_recip_ahead_(const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut, const std::uint32_t idx)
{
    std::uint32_t reciprocal = reciprocal_lut[idx];
    asm volatile("" : "+r"(reciprocal));
    return reciprocal;
}

// A table block after a tile's first: row 0's reciprocal, read from L1 one block ahead, is loaded before the block load,
// where its two loads fill the first transpose's wait on the previous row's M2; rows 1 to 3 are read at the block's start.
template <std::size_t reciprocal_size, std::uint32_t I, std::uint32_t J>
sfpi_inline void _calculate_welfords_table_block_(
    std::uint32_t start_idx, const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut, const std::uint32_t row0_reciprocal)
{
    const std::uint32_t row1_reciprocal = _read_recip_ahead_(reciprocal_lut, start_idx + 1);
    const std::uint32_t row2_reciprocal = _read_recip_ahead_(reciprocal_lut, start_idx + 2);
    const std::uint32_t row3_reciprocal = _read_recip_ahead_(reciprocal_lut, start_idx + 3);
    _load_recip_value_(row0_reciprocal);
    _welfords_load_block_<I, J>();
    _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG0>();

    _load_recip_value_(row1_reciprocal);
    _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG1>();

    _load_recip_value_(row2_reciprocal);
    _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG2>();

    _load_recip_value_(row3_reciprocal);
    _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG3>();
}

/**
 * @brief Calculates running mean and m2 for a single block of 4 rows and 32 columns.
 *
 * @tparam I
 * @tparam J
 * @param start_idx The index of the first element in the block; used to index the reciprocal lookup table.
 * @param reciprocal_lut The lookup table containing the reciprocals of the sample counts.
 *
 * This is a helper function that performs all three steps for a single block:
 * load inputs, load reciprocal and compute running mean and m2. Each block has 4 rows of 32 columns.
 */
template <std::size_t reciprocal_size, std::uint32_t I, std::uint32_t J>
sfpi_inline void _calculate_welfords_block_(std::uint32_t start_idx, const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut)
{
    if constexpr (_welford_recip_before_load_<reciprocal_size>())
    {
        _load_recip_of_idx_<reciprocal_size>(start_idx, reciprocal_lut);
        _welfords_load_block_<I, J>();
    }
    else
    {
        _welfords_load_block_<I, J>();
        _load_recip_of_idx_<reciprocal_size>(start_idx, reciprocal_lut);
    }
    _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG0>();

    _load_recip_of_idx_<reciprocal_size>(start_idx + 1, reciprocal_lut);
    _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG1>();

    _load_recip_of_idx_<reciprocal_size>(start_idx + 2, reciprocal_lut);
    _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG2>();

    _load_recip_of_idx_<reciprocal_size>(start_idx + 3, reciprocal_lut);
    _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG3>();
}

/**
 * @brief Calculates running mean and m2 for a single block of 4 rows and 32 columns on a subset of
 *        rows starting from start_row.
 *
 * @tparam I
 * @tparam J
 * @param start_idx The index of the first element in the block; used to index the reciprocal lookup table.
 * @param start_row The offset of the row to start from. Only rows starting from this offset are
 *                   processed in the block. Should be 0 <= start_row < 4.
 * @param end_row The offset of the row to end at. Only rows up to this offset are
 *                processed in the block (not including the row at this offset).
 *                Should comply with the condition: start_row <= end_row <= 4.
 * @param reciprocal_lut The lookup table containing the reciprocals of the sample counts.
 *
 * This is a helper function that performs all three steps for a single block:
 * load inputs, load reciprocal and compute running mean and m2. Each block has 4 rows of 32 columns.
 */
template <std::size_t reciprocal_size, std::uint32_t I, std::uint32_t J>
sfpi_inline void _calculate_welfords_block_w_offset_(
    std::uint32_t& start_idx, std::uint32_t start_row, std::uint32_t end_row, const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut)
{
    // These are the row indices of the block in the tile.
    constexpr std::uint32_t block_min_row_idx = I * 16 + J * 4;
    constexpr std::uint32_t block_max_row_idx = block_min_row_idx + 4;

    // If the start_row and end_row don't intersect with this block, we don't need to process this.
    if (((start_row >= block_max_row_idx) || (end_row <= block_min_row_idx)))
    {
        return;
    }

    // Trim the start_row and end_row so we only look at rows in this window
    const std::uint32_t block_start_row = std::max(block_min_row_idx, start_row);
    const std::uint32_t block_end_row   = std::min(block_max_row_idx, end_row);

    // Make the start_row and end_row relative to this block
    start_row = block_start_row - block_min_row_idx;
    end_row   = block_end_row - block_min_row_idx;

    const auto has_row0 = [&] { return (start_row == 0) && (end_row > 0); };
    if constexpr (_welford_recip_before_load_<reciprocal_size>())
    {
        if (has_row0())
        {
            _load_recip_of_idx_<reciprocal_size>(start_idx, reciprocal_lut);
        }
    }

    _welfords_load_block_<I, J>();

    if (has_row0())
    {
        if constexpr (!_welford_recip_before_load_<reciprocal_size>())
        {
            _load_recip_of_idx_<reciprocal_size>(start_idx, reciprocal_lut);
        }
        _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG0>();
        ++start_idx;
    }
    if ((start_row <= 1) && (end_row > 1))
    {
        _load_recip_of_idx_<reciprocal_size>(start_idx, reciprocal_lut);
        _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG1>();
        ++start_idx;
    }
    if ((start_row <= 2) && (end_row > 2))
    {
        _load_recip_of_idx_<reciprocal_size>(start_idx, reciprocal_lut);
        _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG2>();
        ++start_idx;
    }
    if ((start_row <= 3) && (end_row > 3))
    {
        _load_recip_of_idx_<reciprocal_size>(start_idx, reciprocal_lut);
        _execute_welfords_row_replay_buffer_<ckernel::p_sfpu::LREG3>();
        ++start_idx;
    }
}

namespace ckernel
{
namespace sfpu
{
constexpr std::uint32_t WELFORD_SFPU_MEAN_TILE_OFFSET = 0;
constexpr std::uint32_t WELFORD_SFPU_M2_TILE_OFFSET   = 64;

/**
 * @brief Clears the previous Welford's mean and m2 stored in registers LREG4 and LREG5.
 *
 * This function zeroes out the registers LREG4 and LREG5 used for storing the previous Welford's
 * values, preparing for a new calculation cycle. Typically invoked at the beginning of the
 * calculation for a new group of tiles over which the mean and m2 are calculated.
 */
sfpi_inline void _clear_previous_mean_and_m2_()
{
    TTI_SFPLOADI(ckernel::p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
}

/**
 * @brief Internal register protocol for shifted two-pass statistics.
 *
 * Input tiles are transposed before these helpers run, so tile rows select
 * channels and the 32 spatial samples occupy vector lanes. Pass one keeps a
 * common anchor in LREG4 and accumulates `(x - anchor)` in LREG5, optionally
 * alternating with LREG6. `_two_pass_finish_shifted_mean_` replaces LREG4 with
 * the mean and clears LREG5/LREG6. Pass two accumulates `(x - mean)^2` in
 * LREG5/LREG6. LREG11 must retain its boot-time -1.0 value; callers must not
 * leave programmable constant register 11 clobbered before entering these helpers.
 *
 * State spill helpers use two consecutive DST tiles: mean at raw offset 0 and
 * M2 at raw offset 64. The optional retained anchor uses the otherwise-unused
 * vector at mean-tile offset 4. Helpers that finalise to row or raw-face layout
 * consume reciprocal values as FP32 bit patterns to avoid runtime division.
 */

/** Accumulate one shifted input vector into the selected sum register. */
template <std::uint32_t input_lreg, std::uint32_t accumulator_lreg>
sfpi_inline void _two_pass_accumulate_shifted_sum_row_()
{
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, input_lreg, input_lreg, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TTI_SFPADD(accumulator_lreg, ckernel::p_sfpu::LCONST_1, input_lreg, accumulator_lreg, 0);
}

/** Accumulate four shifted input vectors through two independent dependency chains. */
sfpi_inline void _two_pass_accumulate_shifted_sum_block_()
{
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG0, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG1, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG2, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG3, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG5, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG6, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG5, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG6, 0);
    TTI_SFPNOP;
}

/**
 * Accumulate the selected rows of an already-loaded four-row block.
 * @tparam dual_sum Whether odd rows use LREG6 instead of sharing LREG5.
 * @param first First selected row within the block.
 * @param last One-past-last selected row within the block.
 */
template <bool dual_sum>
sfpi_inline void _two_pass_accumulate_shifted_sum_loaded_block_(std::uint32_t first, std::uint32_t last)
{
    if constexpr (dual_sum)
    {
        if (first == 0 && last == 4)
        {
            _two_pass_accumulate_shifted_sum_block_();
            return;
        }
    }
#define TWO_PASS_SHIFTED_SUM_ROW(N, R)                                                                             \
    if (first <= N && last > N)                                                                                    \
    {                                                                                                              \
        constexpr auto accumulator = dual_sum && ((N & 1) != 0) ? ckernel::p_sfpu::LREG6 : ckernel::p_sfpu::LREG5; \
        _two_pass_accumulate_shifted_sum_row_<R, accumulator>();                                                   \
    }
    TWO_PASS_SHIFTED_SUM_ROW(0, ckernel::p_sfpu::LREG0)
    TWO_PASS_SHIFTED_SUM_ROW(1, ckernel::p_sfpu::LREG1)
    TWO_PASS_SHIFTED_SUM_ROW(2, ckernel::p_sfpu::LREG2)
    TWO_PASS_SHIFTED_SUM_ROW(3, ckernel::p_sfpu::LREG3)
#undef TWO_PASS_SHIFTED_SUM_ROW
    TTI_SFPNOP;
}

// Keep this hot prologue as a macro: equivalent sfpi_inline helpers alter register
// allocation in partial-row GroupNorm kernels.
#define TWO_PASS_BLOCK_ROW_BOUNDS(I, J)                 \
    constexpr std::uint32_t block_min = I * 16 + J * 4; \
    constexpr std::uint32_t block_max = block_min + 4
#define TWO_PASS_BLOCK_ROW_INTERSECTION(I, J)                               \
    TWO_PASS_BLOCK_ROW_BOUNDS(I, J);                                        \
    if (start_row >= block_max || end_row <= block_min)                     \
    {                                                                       \
        return;                                                             \
    }                                                                       \
    const std::uint32_t first = std::max(start_row, block_min) - block_min; \
    const std::uint32_t last  = std::min(end_row, block_max) - block_min

/**
 * Initialise the shift anchor from the first selected row, then accumulate the block.
 * @tparam dual_sum Whether to use two shifted-sum accumulators.
 * @tparam I Tile face-row index.
 * @tparam J Four-row block index within the face row.
 */
template <bool dual_sum, std::uint32_t I, std::uint32_t J>
sfpi_inline void _two_pass_initialize_anchor_and_accumulate_block_(std::uint32_t start_row, std::uint32_t end_row)
{
    TWO_PASS_BLOCK_ROW_INTERSECTION(I, J);
    _welfords_load_block_<I, J>();
    if (first == 0)
    {
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG4, 0);
    }
    else if (first == 1)
    {
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG4, 0);
    }
    else if (first == 2)
    {
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG4, 0);
    }
    else
    {
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG4, 0);
    }
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    if constexpr (dual_sum)
    {
        TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    }
    _two_pass_accumulate_shifted_sum_loaded_block_<dual_sum>(first, last);
}

/** Accumulate one centred square into the serial LREG5 M2 chain. */
template <std::uint32_t input_lreg>
sfpi_inline void _two_pass_accumulate_m2_single_()
{
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, input_lreg, ckernel::p_sfpu::LREG6, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TTI_SFPMAD(ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);
}

/** Accumulate four centred squares in row order while pipelining residual formation. */
sfpi_inline void _two_pass_accumulate_m2_block_()
{
    // Alternate residuals between LREG6 and the now-dead first input in LREG0.
    // This preserves a retained shift anchor in LREG7 without changing the
    // producer/consumer spacing or the row order of serial M2 updates.
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG0, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG6, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG0, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TTI_SFPMAD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);
    // Protect the following block's transpose, which reads LREG5.
    TTI_SFPNOP;
}

/** Accumulate one centred square into the selected dual-M2 dependency chain. */
template <std::uint32_t input_lreg, std::uint32_t accumulator_lreg>
sfpi_inline void _two_pass_accumulate_m2_dual_single_()
{
    // The input is dead after this update, so form the residual in place and
    // reserve LREG5/6 for two independent M2 dependency chains.
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, input_lreg, input_lreg, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TTI_SFPMAD(input_lreg, input_lreg, accumulator_lreg, accumulator_lreg, 0);
}

/** Accumulate four centred squares by alternating the LREG5/LREG6 M2 chains. */
sfpi_inline void _two_pass_accumulate_m2_dual_block_()
{
    // Form all four residuals in place, then alternate two M2 accumulators.
    // This keeps the MAD pipe busy while respecting its two-cycle dependency
    // latency and needs only one drain NOP before the following transpose.
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG0, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG1, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG2, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG3, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG6, 0);
    TTI_SFPNOP;
}

/**
 * Load and process the intersection of a tile row range with one four-row block.
 * @tparam accumulate_m2 Selects centred-M2 rather than shifted-sum accumulation.
 * @tparam dual_accumulator Enables the second sum or M2 dependency chain.
 * @tparam shifted_mean Marks the only supported pass-one mode.
 * @tparam I Tile face-row index.
 * @tparam J Four-row block index within the face row.
 */
template <bool accumulate_m2, bool dual_accumulator, bool shifted_mean, std::uint32_t I, std::uint32_t J>
sfpi_inline void _two_pass_block_rows_(std::uint32_t start_row, std::uint32_t end_row)
{
    static_assert(accumulate_m2 || shifted_mean, "plain-sum accumulation is not a supported two-pass state");
    TWO_PASS_BLOCK_ROW_INTERSECTION(I, J);
    _welfords_load_block_<I, J>();
    if constexpr (accumulate_m2)
    {
        if (first == 0 && last == 4)
        {
            if constexpr (dual_accumulator)
            {
                _two_pass_accumulate_m2_dual_block_();
            }
            else
            {
                _two_pass_accumulate_m2_block_();
            }
            return;
        }
#define TWO_PASS_M2_ROW(N, R, A)                          \
    if (first <= N && last > N)                           \
    {                                                     \
        if constexpr (dual_accumulator)                   \
        {                                                 \
            _two_pass_accumulate_m2_dual_single_<R, A>(); \
        }                                                 \
        else                                              \
        {                                                 \
            _two_pass_accumulate_m2_single_<R>();         \
        }                                                 \
    }
        TWO_PASS_M2_ROW(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG5)
        TWO_PASS_M2_ROW(1, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG6)
        TWO_PASS_M2_ROW(2, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG5)
        TWO_PASS_M2_ROW(3, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG6)
#undef TWO_PASS_M2_ROW
        // The last selected row just updated an accumulator which the next
        // block's SFPTRANSP reads.
        TTI_SFPNOP;
    }
    else
    {
        _two_pass_accumulate_shifted_sum_loaded_block_<dual_accumulator>(first, last);
    }
}

/** Dispatch one pass-one block, optionally initialising the shift anchor in that block. */
template <bool initialize_anchor, bool dual_sum, std::uint32_t I, std::uint32_t J>
sfpi_inline void _two_pass_shifted_block_rows_(std::uint32_t start_row, std::uint32_t end_row)
{
    TWO_PASS_BLOCK_ROW_BOUNDS(I, J);
    if constexpr (initialize_anchor)
    {
        if (start_row >= block_min && start_row < block_max)
        {
            _two_pass_initialize_anchor_and_accumulate_block_<dual_sum, I, J>(start_row, end_row);
            return;
        }
    }
    _two_pass_block_rows_<false, dual_sum, true, I, J>(start_row, end_row);
}

#undef TWO_PASS_BLOCK_ROW_INTERSECTION
#undef TWO_PASS_BLOCK_ROW_BOUNDS

/**
 * Accumulate centred M2 over a contiguous range of rows in the current input tile.
 * @tparam dual_m2 Whether odd rows use the independent LREG6 M2 accumulator.
 */
template <bool dual_m2>
sfpi_inline void _two_pass_update_rows_(std::uint32_t start_row, std::uint32_t num_rows)
{
    if (num_rows == 0)
    {
        return;
    }
    if (start_row == 0 && num_rows == 32)
    {
        // Constant row bounds let the compiler remove the intersection and
        // per-row predicates from this common full-tile path.
        _two_pass_block_rows_<true, dual_m2, false, 0, 0>(0, 32);
        _two_pass_block_rows_<true, dual_m2, false, 0, 1>(0, 32);
        _two_pass_block_rows_<true, dual_m2, false, 0, 2>(0, 32);
        _two_pass_block_rows_<true, dual_m2, false, 0, 3>(0, 32);
        _two_pass_block_rows_<true, dual_m2, false, 1, 0>(0, 32);
        _two_pass_block_rows_<true, dual_m2, false, 1, 1>(0, 32);
        _two_pass_block_rows_<true, dual_m2, false, 1, 2>(0, 32);
        _two_pass_block_rows_<true, dual_m2, false, 1, 3>(0, 32);
        return;
    }
    const std::uint32_t end_row = start_row + num_rows;
    _two_pass_block_rows_<true, dual_m2, false, 0, 0>(start_row, end_row);
    _two_pass_block_rows_<true, dual_m2, false, 0, 1>(start_row, end_row);
    _two_pass_block_rows_<true, dual_m2, false, 0, 2>(start_row, end_row);
    _two_pass_block_rows_<true, dual_m2, false, 0, 3>(start_row, end_row);
    _two_pass_block_rows_<true, dual_m2, false, 1, 0>(start_row, end_row);
    _two_pass_block_rows_<true, dual_m2, false, 1, 1>(start_row, end_row);
    _two_pass_block_rows_<true, dual_m2, false, 1, 2>(start_row, end_row);
    _two_pass_block_rows_<true, dual_m2, false, 1, 3>(start_row, end_row);
}

/**
 * Accumulate shifted pass-one sums or dispatch to centred-M2 pass two.
 * @tparam accumulate_m2 Selects pass two when true.
 * @tparam initialize_anchor Initialises LREG4 from the first selected input.
 * @tparam dual_accumulator Enables the independent LREG6 dependency chain.
 */
template <bool accumulate_m2, bool initialize_anchor, bool dual_accumulator>
sfpi_inline void _two_pass_update_shifted_rows_(std::uint32_t start_row, std::uint32_t num_rows)
{
    if constexpr (accumulate_m2)
    {
        _two_pass_update_rows_<dual_accumulator>(start_row, num_rows);
        return;
    }
    if (num_rows == 0)
    {
        return;
    }
    if (start_row == 0 && num_rows == 32)
    {
        if constexpr (initialize_anchor)
        {
            _two_pass_initialize_anchor_and_accumulate_block_<dual_accumulator, 0, 0>(0, 32);
        }
        else
        {
            _two_pass_block_rows_<false, dual_accumulator, true, 0, 0>(0, 32);
        }
        _two_pass_block_rows_<false, dual_accumulator, true, 0, 1>(0, 32);
        _two_pass_block_rows_<false, dual_accumulator, true, 0, 2>(0, 32);
        _two_pass_block_rows_<false, dual_accumulator, true, 0, 3>(0, 32);
        _two_pass_block_rows_<false, dual_accumulator, true, 1, 0>(0, 32);
        _two_pass_block_rows_<false, dual_accumulator, true, 1, 1>(0, 32);
        _two_pass_block_rows_<false, dual_accumulator, true, 1, 2>(0, 32);
        _two_pass_block_rows_<false, dual_accumulator, true, 1, 3>(0, 32);
        return;
    }
    const std::uint32_t end_row = start_row + num_rows;
    _two_pass_shifted_block_rows_<initialize_anchor, dual_accumulator, 0, 0>(start_row, end_row);
    _two_pass_shifted_block_rows_<initialize_anchor, dual_accumulator, 0, 1>(start_row, end_row);
    _two_pass_shifted_block_rows_<initialize_anchor, dual_accumulator, 0, 2>(start_row, end_row);
    _two_pass_shifted_block_rows_<initialize_anchor, dual_accumulator, 0, 3>(start_row, end_row);
    _two_pass_shifted_block_rows_<initialize_anchor, dual_accumulator, 1, 0>(start_row, end_row);
    _two_pass_shifted_block_rows_<initialize_anchor, dual_accumulator, 1, 1>(start_row, end_row);
    _two_pass_shifted_block_rows_<initialize_anchor, dual_accumulator, 1, 2>(start_row, end_row);
    _two_pass_shifted_block_rows_<initialize_anchor, dual_accumulator, 1, 3>(start_row, end_row);
}

/**
 * Convert shifted sums into the mean and clear the pass-two M2 accumulators.
 * @tparam dual_sum Whether LREG6 must be folded into LREG5 first.
 * @tparam retain_anchor Whether to preserve the original anchor in LREG7 for compensated finalisation.
 * @param reciprocal_bits FP32 bit pattern for the reciprocal population count.
 */
template <bool dual_sum, bool retain_anchor = false>
sfpi_inline void _two_pass_finish_shifted_mean_(std::uint32_t reciprocal_bits)
{
    static_assert(!retain_anchor || dual_sum, "anchor retention requires the dual-accumulator statistics path");
    if constexpr (retain_anchor)
    {
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG0, 0);
    }
    TT_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, reciprocal_bits >> 16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, reciprocal_bits & 0xffff);
    if constexpr (dual_sum)
    {
        TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, 0);
        WELFORD_SFPU_ONLINE_HAZARD_NOP();
    }
    TTI_SFPMAD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG4, 0);
    if constexpr (retain_anchor)
    {
        // LREG7 is otherwise unused by the dual-M2 pass. The paired
        // SFPTRANSP operations in each input load preserve it.
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG7, 0);
    }
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
}

/**
 * Store a retained anchor, anchor-minus-mean correction, and variance for the compensated FPU finaliser.
 * The consumer reads the input and anchor through TF32 Src registers, so this layout improves cancellation only
 * when the input mantissa is representable in TF32. FP32 inputs requiring full mantissa preservation must use an
 * SFPU finaliser instead.
 * @tparam dual_m2 Whether LREG6 must be folded into LREG5 first.
 * @param reciprocal_bits FP32 bit pattern for the reciprocal population count.
 */
template <bool dual_m2>
sfpi_inline void _two_pass_store_split_mean_var_to_dst_row_(std::uint32_t reciprocal_bits)
{
    if constexpr (dual_m2)
    {
        TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, 0);
    }

    // Form anchor - mean so the fused FPU finalizer can seed DEST with the
    // correction and accumulate x - anchor into it.
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG0, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG4, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG1, 0);
    TT_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, reciprocal_bits >> 16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, reciprocal_bits & 0xffff);
    TTI_SFPMUL(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG4, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();

    constexpr std::uint32_t offset0                = 0;
    constexpr std::uint32_t offset1                = 2;
    constexpr std::uint32_t offset2                = 16;
    constexpr std::uint32_t offset3                = 18;

    // Save variance while the two transpose groups form row 0 (anchor) and
    // row 16 (anchor - mean) of one split-mean tile.
    TTI_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET);
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG4, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);

    TTI_SFPSTORE(ckernel::p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset0);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG1, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset1);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG2, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset2);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG3, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset3);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + 32 + offset0);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + 32 + offset1);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG6, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + 32 + offset2);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG7, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + 32 + offset3);

    // Expand the saved variance vector into its own row tile.
    TTI_SFPLOAD(ckernel::p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset0);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset1);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG6, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset2);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG7, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset3);
}

/** Store the retained LREG7 anchor at raw offset zero of the current DST tile. */
sfpi_inline void _two_pass_store_anchor_to_dst_()
{
    TTI_SFPSTORE(ckernel::p_sfpu::LREG7, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, 0);
}

/** Restore LREG7 from raw offset zero of the current DST tile. */
sfpi_inline void _two_pass_load_anchor_from_dst_()
{
    TTI_SFPLOAD(ckernel::p_sfpu::LREG7, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, 0);
}

/**
 * Store the retained LREG7 anchor in the mean-state tile's unused vector slot.
 * The mean vector occupies raw offset 0; offset 4 survives state spill/reload
 * and block combines without requiring another tile.
 */
sfpi_inline void _two_pass_store_anchor_to_state_dst_()
{
    TTI_SFPSTORE(ckernel::p_sfpu::LREG7, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, 4);
}

/** Restore LREG7 from the mean-state tile's raw offset 4 anchor slot. */
sfpi_inline void _two_pass_load_anchor_from_state_dst_()
{
    TTI_SFPLOAD(ckernel::p_sfpu::LREG7, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, 4);
}

/** Clear the mean/shifted-sum/M2 state in LREG4-LREG6. */
sfpi_inline void _two_pass_clear_stats_()
{
    TTI_SFPLOADI(ckernel::p_sfpu::LREG4, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
}

/**
 * Spill the current mean/M2 state to two consecutive DST tiles.
 * @tparam dual_m2 Whether LREG6 must be folded into LREG5 before the spill.
 */
template <bool dual_m2>
sfpi_inline void _two_pass_store_mean_m2_to_dst_()
{
    if constexpr (dual_m2)
    {
        TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, 0);
        WELFORD_SFPU_ONLINE_HAZARD_NOP();
    }
    TTI_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
}

/**
 * Merge the current block's mean/M2 with state stored in two consecutive DST tiles.
 *
 * Uses the parallel-Welford cross term. Runtime division is avoided by passing
 * compile-time FP32 constants for `1/(n_a+n_b)` and `n_b`.
 * @tparam dual_m2 Whether LREG6 must be folded into LREG5 before the merge.
 * @param total_reciprocal_bits FP32 bits for `1/(n_a+n_b)`.
 * @param block_n_bits FP32 bits for the current block population `n_b`.
 */
template <bool dual_m2>
sfpi_inline void _two_pass_combine_block_to_dst_(std::uint32_t total_reciprocal_bits, std::uint32_t block_n_bits)
{
    if constexpr (dual_m2)
    {
        TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, 0);
    }

    // Form n_b/(n_a+n_b) and n_a*n_b/(n_a+n_b) without control-core
    // floating-point division. LREG2 becomes the mean ratio, and LREG3
    // becomes n_b * (1 - mean_ratio), which is the M2 correction weight.
    TT_SFPLOADI(ckernel::p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, total_reciprocal_bits >> 16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_LOWER, total_reciprocal_bits & 0xffff);
    TT_SFPLOADI(ckernel::p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_UPPER, block_n_bits >> 16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_LOWER, block_n_bits & 0xffff);
    TTI_SFPMUL(ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG2, 0);
    constexpr std::uint32_t fp32_sign_bit = 0x80000000;
    TT_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, (block_n_bits ^ fp32_sign_bit) >> 16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, block_n_bits & 0xffff);
    TTI_SFPMAD(ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG3, 0);

    // Load the preceding blocks' raw (mean, M2) pair from DST while the
    // current block's pair remains in LREG4/5.
    TTI_SFPLOAD(ckernel::p_sfpu::LREG0, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET);
    TTI_SFPLOAD(ckernel::p_sfpu::LREG1, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET);

    // Chan combine:
    //   mean = mean_a + delta * n_b/(n_a+n_b)
    //   M2   = M2_a + M2_b + delta^2 * n_a*n_b/(n_a+n_b)
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG7, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG4, 0);
    TTI_SFPMAD(ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG7, 0);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET);
    TTI_SFPMUL(ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG7, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG5, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TTI_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET);
}

/**
 * Finalise variance and optionally the mean into row-zero vectors of consecutive DST tiles.
 * @tparam dual_m2 Whether LREG6 must be folded into LREG5 before scaling.
 * @tparam store_mean Whether to write the mean tile as well as the following variance tile.
 * @param reciprocal_bits FP32 bits for the reciprocal population count.
 */
template <bool dual_m2, bool store_mean = true>
sfpi_inline void _two_pass_store_mean_var_to_dst_row_(std::uint32_t reciprocal_bits)
{
    if constexpr (dual_m2)
    {
        TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, 0);
    }

    if constexpr (store_mean)
    {
        // Save the mean before LREG4 is reused for variance.
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG0, 0);
    }
    TT_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, reciprocal_bits >> 16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, reciprocal_bits & 0xffff);
    TTI_SFPMUL(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG4, 0);

    if constexpr (store_mean)
    {
        TTI_SFPLOADI(ckernel::p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0);
        TTI_SFPLOADI(ckernel::p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATB, 0);
        TTI_SFPLOADI(ckernel::p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    }
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, 0);

    TTI_SFPTRANSP(0, 0, 0, 0);

    constexpr std::uint32_t offset0 = 0;
    constexpr std::uint32_t offset1 = 2;
    constexpr std::uint32_t offset2 = 16;
    constexpr std::uint32_t offset3 = 18;

    if constexpr (store_mean)
    {
        TTI_SFPSTORE(ckernel::p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset0);
        TTI_SFPSTORE(ckernel::p_sfpu::LREG1, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset1);
        TTI_SFPSTORE(ckernel::p_sfpu::LREG2, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset2);
        TTI_SFPSTORE(ckernel::p_sfpu::LREG3, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset3);
    }
    TTI_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset0);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset1);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG6, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset2);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG7, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset3);
}

/**
 * Finalise one group's mean and variance into compact raw-face slots.
 * @tparam dual_m2 Whether LREG6 must be folded into LREG5 before scaling.
 * @param group_id Four-lane group slot within the output vectors.
 * @param reciprocal_bits FP32 bits for the reciprocal population count.
 */
template <bool dual_m2>
sfpi_inline void _two_pass_store_mean_var_to_dst_raw_group_(std::uint32_t group_id, std::uint32_t reciprocal_bits)
{
    if constexpr (dual_m2)
    {
        TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, 0);
        WELFORD_SFPU_ONLINE_HAZARD_NOP();
    }
    TT_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, reciprocal_bits >> 16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, reciprocal_bits & 0xffff);
    TTI_SFPMUL(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG5, 0);

    TT_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + (group_id << 2));
    TT_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + (group_id << 2));
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
}

/**
 * Horizontally reduce the paired mean and variance vectors in LREG0 and LREG4.
 * @tparam broadcast_result Whether to broadcast each final sum to every lane.
 */
template <bool broadcast_result>
sfpi_inline void _two_pass_horizontal_sum_pair_()
{
    // Reduce the eight columns in each 4x8 lane sub-vector. Interleave the
    // mean and variance reductions to cover Wormhole's SFPSHFT2 dependency
    // latency. Blackhole additionally needs the unconditional spacing below.
#define TWO_PASS_REDUCE_ROTATE_PAIR()                                                                     \
    TTI_SFPSHFT2(0, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1); \
    WELFORD_SFPU_INDEPENDENT_SHFT2_NOP();                                                                 \
    TTI_SFPSHFT2(0, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG5, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1); \
    WELFORD_SFPU_INDEPENDENT_SHFT2_NOP()
#define TWO_PASS_REDUCE_ADD_PAIR()                                                                                    \
    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG0, 0); \
    TTI_SFPADD(ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG4, 0)

    TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG5, 0);
    TWO_PASS_REDUCE_ROTATE_PAIR();
    TWO_PASS_REDUCE_ROTATE_PAIR();
    TWO_PASS_REDUCE_ROTATE_PAIR();
    TWO_PASS_REDUCE_ROTATE_PAIR();
    TWO_PASS_REDUCE_ADD_PAIR();

    TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG5, 0);
    TWO_PASS_REDUCE_ROTATE_PAIR();
    TWO_PASS_REDUCE_ROTATE_PAIR();
    TWO_PASS_REDUCE_ADD_PAIR();

    TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG5, 0);
    TWO_PASS_REDUCE_ROTATE_PAIR();
    TWO_PASS_REDUCE_ADD_PAIR();

#undef TWO_PASS_REDUCE_ADD_PAIR
#undef TWO_PASS_REDUCE_ROTATE_PAIR

    // Transpose the four sub-vector sums into separate LREGs, then fold them.
    TTI_SFPLOADI(ckernel::p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG0, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG4, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG0, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG4, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG0, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG4, 0);

    if constexpr (broadcast_result)
    {
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, 0);
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG5, 0);
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG2, 0);
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG6, 0);
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG3, 0);
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG7, 0);
        TTI_SFPTRANSP(0, 0, 0, 0);
    }
}

/**
 * Horizontally reduce LREG0 without rebroadcasting the result.
 *
 * The final transpose leaves the sum in sub-row 0 (lanes 0-7). It also reduces
 * the previously broadcast value in LREG4 to the same sub-row-only layout.
 */
sfpi_inline void _two_pass_horizontal_sum_mean_()
{
    // This single reduction has no independent shuffle chain to fill the
    // SFPSHFT2 latency slots, so every dependent rotate needs an explicit NOP.
#define TWO_PASS_REDUCE_ROTATE_MEAN()                                                                     \
    TTI_SFPSHFT2(0, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1); \
    TTI_SFPNOP
#define TWO_PASS_REDUCE_ADD_MEAN()    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG0, 0)

    TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, 0);
    TWO_PASS_REDUCE_ROTATE_MEAN();
    TWO_PASS_REDUCE_ROTATE_MEAN();
    TWO_PASS_REDUCE_ROTATE_MEAN();
    TWO_PASS_REDUCE_ROTATE_MEAN();
    TWO_PASS_REDUCE_ADD_MEAN();
    // The next stage copies the updated sum. Unlike the paired reduction,
    // no independent add separates this SFPADD from its dependent SFPMOV.
    WELFORD_SFPU_ONLINE_HAZARD_NOP();

    TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, 0);
    TWO_PASS_REDUCE_ROTATE_MEAN();
    TWO_PASS_REDUCE_ROTATE_MEAN();
    TWO_PASS_REDUCE_ADD_MEAN();
    WELFORD_SFPU_ONLINE_HAZARD_NOP();

    TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, 0);
    TWO_PASS_REDUCE_ROTATE_MEAN();
    TWO_PASS_REDUCE_ADD_MEAN();

#undef TWO_PASS_REDUCE_ADD_MEAN
#undef TWO_PASS_REDUCE_ROTATE_MEAN

    TTI_SFPLOADI(ckernel::p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG0, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG2, ckernel::p_sfpu::LREG0, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG3, ckernel::p_sfpu::LREG0, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
}

/**
 * Broadcast lane zero of LREG0, preserving LREG4-7 and programmable constants.
 */
sfpi_inline void _two_pass_broadcast_first_lane_()
{
    // Retain column zero of each eight-lane sub-vector without multiplying
    // unselected values by zero. LTILEID's low four bits contain 2 * column.
    TTI_SFPMOV(0, ckernel::p_sfpu::LTILEID, ckernel::p_sfpu::LREG1, 0);
    TTI_SFPSHFT(28, 0, ckernel::p_sfpu::LREG1, 1 /* immediate shift */);
    TTI_SFPSETCC(0, ckernel::p_sfpu::LREG1, 0, sfpi::SFPSETCC_MOD1_LREG_NE0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPENCC(0, 0, 0, 0);

    // The first transpose isolates sub-row zero in LREG0. Replicate that
    // sub-row before transposing back; the second transpose restores LREG4-7.
    TTI_SFPLOADI(ckernel::p_sfpu::LREG1, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG3, sfpi::SFPLOADI_MOD0_FLOATB, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG2, 0);
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG3, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);

    // Spread the anchor to disjoint columns: no addition combines two
    // nonzero anchors, so the broadcast itself cannot overflow.
#pragma GCC unroll 3
    for (std::uint32_t stage = 0; stage < 3; ++stage)
    {
        TTI_SFPMOV(0, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, 0);
#pragma GCC unroll 4
        for (std::uint32_t rotation = 0; rotation < (1U << stage); ++rotation)
        {
            TTI_SFPSHFT2(0, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
            TTI_SFPNOP;
        }
        TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG0, 0);
        WELFORD_SFPU_ONLINE_HAZARD_NOP();
    }
}

/**
 * Finalise lane-local statistics, combine 32 equal lane populations, and store one group.
 *
 * Uses total variance: average lane variance plus variance of lane means.
 * The third consecutive DST tile is clobbered as scratch while the first two
 * receive compact mean and variance vectors. The stored mean is broadcast to
 * all 32 lanes, while the stored variance is valid only in sub-row 0 (lanes
 * 0-7); current consumers read one value from that sub-row for each group.
 * @tparam dual_m2 Whether LREG6 must be folded into LREG5 before scaling.
 * @tparam average_variance Whether to average the combined lane variance; otherwise store its sum.
 * @param group_id Four-lane group slot within the output vectors.
 * @param reciprocal_bits FP32 bits for the reciprocal lane population count.
 */
template <bool dual_m2, bool average_variance = true>
sfpi_inline void _two_pass_store_combined_mean_var_to_dst_raw_group_(std::uint32_t group_id, std::uint32_t reciprocal_bits)
{
    if constexpr (dual_m2)
    {
        TTI_SFPADD(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LREG5, 0);
    }

    // Convert each lane's M2 to variance, then centre its mean on lane zero.
    TT_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, reciprocal_bits >> 16);
    TT_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, reciprocal_bits & 0xffff);
    TTI_SFPMUL(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG5, 0);
    constexpr std::uint32_t scratch_tile_offset = 128;
    constexpr std::uint32_t scratch_anchor_offset = scratch_tile_offset + 4;

    TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG0, 0);
    _two_pass_broadcast_first_lane_();
    // ZEROACC invalidates rows rather than filling them with zeros. Define both
    // column parities before reading or packing a row, even for scalar consumers.
    TTI_SFPSTORE(ckernel::p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, scratch_anchor_offset);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, scratch_anchor_offset + 2);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG0, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TTI_SFPSTORE(ckernel::p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, scratch_tile_offset);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, scratch_tile_offset + 2);
    // Keep the lane-variance sum unscaled so the final reciprocal applies once to both variance terms.
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG4, 0);
    _two_pass_horizontal_sum_pair_<true /*broadcast_result*/>();

    constexpr std::uint32_t lane_reciprocal_bf16 = 0x3d00; // 1/32
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, lane_reciprocal_bf16);
    TTI_SFPMUL(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG0, 0);

    // Compute variance of centred means before restoring the absolute mean.
    TTI_SFPLOAD(ckernel::p_sfpu::LREG1, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, scratch_tile_offset);
    TTI_SFPLOAD(ckernel::p_sfpu::LREG7, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, scratch_anchor_offset);
    TTI_SFPMAD(ckernel::p_sfpu::LREG11 /* -1 */, ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG1, 0);
    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG7, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    const std::uint32_t group_offset = group_id << 2;
    TT_SFPSTORE(ckernel::p_sfpu::LREG7, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + group_offset);
    TT_SFPSTORE(ckernel::p_sfpu::LREG7, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + group_offset + 2);
    TTI_SFPMAD(ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LREG1, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG0, 0);
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    _two_pass_horizontal_sum_mean_();

    TTI_SFPADD(ckernel::p_sfpu::LREG0, ckernel::p_sfpu::LCONST_1, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG5, 0);
    if constexpr (average_variance)
    {
        TTI_SFPLOADI(ckernel::p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_FLOATB, lane_reciprocal_bf16);
        TTI_SFPMUL(ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LREG6, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG5, 0);
    }
    WELFORD_SFPU_ONLINE_HAZARD_NOP();
    TT_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + group_offset);
    TT_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + group_offset + 2);
}

/*
 * @brief Calculates the Welford's online algorithm for a tile in the dst reg.
 *
 * This function calculates the Welford's online algorithm for a tile in the dst reg.
 * It assumes that the current mean and m2 values are placed in LREG4 and LREG5, respectively.
 * It operates on 32 inputs each from 32 columns, present in a 32x32 tile in dst 0. At the end,
 * the updated mean and m2 values are stored in LREG4 and LREG5, respectively.
 * @tparam reciprocal_size The size of the reciprocal lookup table.
 * @param start_idx The index of the first element in the tile; used to index the reciprocal lookup table.
 * @param reciprocal_lut The lookup table containing the reciprocals of the sample counts.
 */
template <std::size_t reciprocal_size>
sfpi_inline void _calculate_welfords_tile_(std::uint32_t start_idx, const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut)
{
    // We load 4 rows of a tile (with 32 columns each) at a time and process them.
    // To finish the entire tile, we need to repeat this process 8 times.

#ifdef WELFORD_SFPU_EXACT_RECIP
    if constexpr (reciprocal_size > 0)
    {
        std::uint32_t row0 = _read_recip_ahead_(reciprocal_lut, start_idx + 4);
        _calculate_welfords_block_<reciprocal_size, 0, 0>(start_idx, reciprocal_lut);
        std::uint32_t next = _read_recip_ahead_(reciprocal_lut, start_idx + 8);
        _calculate_welfords_table_block_<reciprocal_size, 0, 1>(start_idx + 4, reciprocal_lut, row0);
        row0 = next;
        next = _read_recip_ahead_(reciprocal_lut, start_idx + 12);
        _calculate_welfords_table_block_<reciprocal_size, 0, 2>(start_idx + 8, reciprocal_lut, row0);
        row0 = next;
        next = _read_recip_ahead_(reciprocal_lut, start_idx + 16);
        _calculate_welfords_table_block_<reciprocal_size, 0, 3>(start_idx + 12, reciprocal_lut, row0);
        row0 = next;
        next = _read_recip_ahead_(reciprocal_lut, start_idx + 20);
        _calculate_welfords_table_block_<reciprocal_size, 1, 0>(start_idx + 16, reciprocal_lut, row0);
        row0 = next;
        next = _read_recip_ahead_(reciprocal_lut, start_idx + 24);
        _calculate_welfords_table_block_<reciprocal_size, 1, 1>(start_idx + 20, reciprocal_lut, row0);
        row0 = next;
        next = _read_recip_ahead_(reciprocal_lut, start_idx + 28);
        _calculate_welfords_table_block_<reciprocal_size, 1, 2>(start_idx + 24, reciprocal_lut, row0);
        _calculate_welfords_table_block_<reciprocal_size, 1, 3>(start_idx + 28, reciprocal_lut, next);
        return;
    }
#endif
    // Process the first block (4 rows of 32 columns)
    _calculate_welfords_block_<reciprocal_size, 0, 0>(start_idx, reciprocal_lut);

    // Repeat this 7 more times to process the remaining blocks
    _calculate_welfords_block_<reciprocal_size, 0, 1>(start_idx + 4, reciprocal_lut);
    _calculate_welfords_block_<reciprocal_size, 0, 2>(start_idx + 8, reciprocal_lut);
    _calculate_welfords_block_<reciprocal_size, 0, 3>(start_idx + 12, reciprocal_lut);

    _calculate_welfords_block_<reciprocal_size, 1, 0>(start_idx + 16, reciprocal_lut);
    _calculate_welfords_block_<reciprocal_size, 1, 1>(start_idx + 20, reciprocal_lut);
    _calculate_welfords_block_<reciprocal_size, 1, 2>(start_idx + 24, reciprocal_lut);
    _calculate_welfords_block_<reciprocal_size, 1, 3>(start_idx + 28, reciprocal_lut);
}

/*
 * @brief Calculates the Welford's online algorithm for a tile in the dst reg on a subset of rows.
 *
 * This function calculates the Welford's online algorithm for a tile in the dst reg.
 * It assumes that the current mean and m2 values are placed in LREG4 and LREG5, respectively.
 * It operates on 32 inputs each from 32 columns, present in a 32x32 tile in dst 0. At the end,
 * the updated mean and m2 values are stored in LREG4 and LREG5, respectively.
 * @tparam reciprocal_size The size of the reciprocal lookup table.
 * @param start_idx The index of the first element in the tile; used to index the reciprocal lookup
 *                  table.
 * @param start_row The offset of the row to start from. Only rows starting from this offset are
 *                   processed in the tile. Should be 0 <= start_row <= 31.
 * @param num_rows The number of rows to process. Should be 0 <= num_rows <= 32. Also,
 *                 0 <= start_row + num_rows <= 32.
 * @param reciprocal_lut The lookup table containing the reciprocals of the sample counts.
 */
template <std::size_t reciprocal_size>
sfpi_inline void _calculate_welfords_partial_tile_(
    std::uint32_t start_idx, std::uint32_t start_row, std::uint32_t num_rows, const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut)
{
    if (num_rows == 0)
    {
        return;
    }

    const std::uint32_t end_row = start_row + num_rows;

    // We load 4 rows of a tile (with 32 columns each) at a time and process them.
    // To finish the entire tile, we need to repeat this process 8 times.
    _calculate_welfords_block_w_offset_<reciprocal_size, 0, 0>(start_idx, start_row, end_row, reciprocal_lut);
    _calculate_welfords_block_w_offset_<reciprocal_size, 0, 1>(start_idx, start_row, end_row, reciprocal_lut);
    _calculate_welfords_block_w_offset_<reciprocal_size, 0, 2>(start_idx, start_row, end_row, reciprocal_lut);
    _calculate_welfords_block_w_offset_<reciprocal_size, 0, 3>(start_idx, start_row, end_row, reciprocal_lut);

    _calculate_welfords_block_w_offset_<reciprocal_size, 1, 0>(start_idx, start_row, end_row, reciprocal_lut);
    _calculate_welfords_block_w_offset_<reciprocal_size, 1, 1>(start_idx, start_row, end_row, reciprocal_lut);
    _calculate_welfords_block_w_offset_<reciprocal_size, 1, 2>(start_idx, start_row, end_row, reciprocal_lut);
    _calculate_welfords_block_w_offset_<reciprocal_size, 1, 3>(start_idx, start_row, end_row, reciprocal_lut);
}

/*
 * @brief Stores the mean and m2 values to the tile in the dst reg at offset 0 and 1 respectively.
 *
 * This function stores the mean and m2 values to the tile in the dst reg at offset 0 and 1
 * respectively. The values are stored in "raw" format. i.e. a total of 32 mean values are stored in
 * the first face of the tile in dst at offset 0. These values are stored at even indices only.
 * Thus, the values take up 4 rows in the first face with 8 values per row. The m2 values are stored
 * in the same way but at tile offset 1.
 */
sfpi_inline void _store_mean_m2_to_dst_()
{
    TTI_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET);
}

/*
 * @brief Stores the mean and m2 values to the tile in the dst reg at offset 0 and 1 respectively
 *        for a given group.
 *
 * This function does the same as _store_mean_m2_to_dst_ but allows for the data to be stored at an
 * offset that is dependent on the group id. This allows for data of multiple groups to be stored in
 * the same tile.
 * @note Since group_id is known at runtime, we use TT_SFPSTORE instead of TTI_SFPSTORE.
 * @param group_id The group id to store the data for.
 */
sfpi_inline void _store_mean_m2_to_dst_group_(std::uint32_t group_id)
{
    TT_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + (group_id << 2));
    TT_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + (group_id << 2));
}

/*
 * @brief Loads the mean and m2 values from the tile in the dst reg into LREGs.
 *
 * This function loads the mean and m2 values from the tiles in the dst reg into LREGs.
 * The mean is loaded into LREG4, and the m2 is loaded into LREG5.
 * It assumes that the mean and m2 values were stored by _store_mean_m2_to_dst_
 * (i.e., they are each stored in the "raw" format).
 */
sfpi_inline void _load_mean_m2_from_dst_()
{
    TTI_SFPLOAD(ckernel::p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET);
    TTI_SFPLOAD(ckernel::p_sfpu::LREG5, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET);
}

/*
 * @brief Loads the mean and m2 values from the tile in the dst reg into LREGs for a given group.
 *
 * This function does the same as _load_mean_m2_from_dst_ but allows for the data to be loaded from
 * an offset that is dependent on the group id. This allows for data of multiple groups to be loaded
 * from the same tile.
 * @note Since group_id is known at runtime, we use TT_SFPLOAD instead of TTI_SFPLOAD.
 * @param group_id The group id to load the data for.
 */
sfpi_inline void _load_mean_m2_from_dst_group_(std::uint32_t group_id)
{
    TT_SFPLOAD(ckernel::p_sfpu::LREG4, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + (group_id << 2));
    TT_SFPLOAD(ckernel::p_sfpu::LREG5, sfpi::SFPLOAD_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + (group_id << 2));
}

/**
 * Save one compact group state and restore another in LREG4/LREG5.
 * @tparam dual_accumulator Must be false because LREG6 and retained LREG7 state are not preserved.
 * @param save_group_id Group slot that receives the active state.
 * @param restore_group_id Group slot restored into the active registers.
 */
template <bool dual_accumulator>
sfpi_inline void _two_pass_switch_group_(std::uint32_t save_group_id, std::uint32_t restore_group_id)
{
    static_assert(!dual_accumulator, "group switching only preserves the single-accumulator LREG4/LREG5 state");
    _store_mean_m2_to_dst_group_(save_group_id);
    _load_mean_m2_from_dst_group_(restore_group_id);
}

/*
 * @brief Stores the mean and variance values to the tile in the dst reg.
 *
 * This function stores the mean and variance values to the tile in the dst reg.
 * It assumes that the mean and m2 values are placed in LREG4 and LREG5, respectively.
 * These values are placed in the first row of the tile in dst. The reciprocal LUT, if provided,
 * is used to load the reciprocal of the sample count.
 * @tparam reciprocal_size The size of the reciprocal lookup table.
 * @param scale_idx The index of the scale value to use for the variance calculation.
 * @param reciprocal_lut The lookup table containing the reciprocals of the sample counts.
 */
template <std::size_t reciprocal_size>
sfpi_inline void _store_mean_var_to_dst_row_(std::uint32_t scale_idx, const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut)
{
    _load_recip_of_idx_<reciprocal_size>(scale_idx, reciprocal_lut);
    // Move mean to LREG0
    TTI_SFPMOV(0, ckernel::p_sfpu::LREG4, ckernel::p_sfpu::LREG0, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG1, 0, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG2, 0, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG3, 0, 0);
    // Convert M2 to variance and move to LREG4
    TTI_SFPMAD(ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG4, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG5, 0, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG6, 0, 0);
    TTI_SFPLOADI(ckernel::p_sfpu::LREG7, 0, 0);

    // Move all the values to a single row
    TTI_SFPTRANSP(0, 0, 0, 0);

    constexpr std::uint32_t offset0 = 0;
    constexpr std::uint32_t offset1 = 2;
    constexpr std::uint32_t offset2 = 16;
    constexpr std::uint32_t offset3 = 18;

    TTI_SFPSTORE(ckernel::p_sfpu::LREG0, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset0);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG1, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset1);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG2, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset2);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG3, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + offset3);

    TTI_SFPSTORE(ckernel::p_sfpu::LREG4, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset0);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG5, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset1);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG6, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset2);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG7, sfpi::SFPSTORE_MOD0_FMT_SRCB, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + offset3);
}

/*
 * @brief Stores the mean and variance values to the tile in the dst reg.
 *
 * This function stores the mean and variance values to the tile in the dst reg.
 * It assumes that the mean and m2 values are placed in LREG4 and LREG5, respectively.
 * These values are placed in the first face of the tile in dst. The reciprocal LUT, if provided,
 * is used to load the reciprocal of the sample count.
 * @tparam reciprocal_size The size of the reciprocal lookup table.
 * @param scale_idx The index of the scale value to use for the variance calculation.
 * @param reciprocal_lut The lookup table containing the reciprocals of the sample counts.
 */
template <std::size_t reciprocal_size>
sfpi_inline void _store_mean_var_to_dst_raw_(std::uint32_t scale_idx, const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut)
{
    _load_recip_of_idx_<reciprocal_size>(scale_idx, reciprocal_lut);

    // Convert M2 to variance in LREG5
    TTI_SFPMAD(ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG5, 0);

    TTI_SFPSTORE(ckernel::p_sfpu::LREG4, 0, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET);
    TTI_SFPSTORE(ckernel::p_sfpu::LREG5, 0, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET);
}

/*
 * @brief Stores the mean and variance values to the tile in the dst reg for a given group.
 *
 * This function does the same as _store_mean_var_to_dst_raw_ but allows for the data to be stored
 * at an offset that is dependent on the group id.
 * @note Since group_id is known at runtime, we use TT_SFPSTORE instead of TTI_SFPSTORE.
 * @tparam reciprocal_size The size of the reciprocal lookup table.
 * @param group_id The group id to store the data for.
 * @param scale_idx The index of the scale value to use for the variance calculation.
 * @param reciprocal_lut The lookup table containing the reciprocals of the sample counts.
 */
template <std::size_t reciprocal_size>
sfpi_inline void _store_mean_var_to_dst_raw_group_(
    std::uint32_t group_id, std::uint32_t scale_idx, const std::array<std::uint32_t, reciprocal_size>& reciprocal_lut)
{
    _load_recip_of_idx_<reciprocal_size>(scale_idx, reciprocal_lut);

    // Convert M2 to variance in LREG5
    TTI_SFPMAD(ckernel::p_sfpu::LREG7, ckernel::p_sfpu::LREG5, ckernel::p_sfpu::LCONST_0, ckernel::p_sfpu::LREG5, 0);

    TT_SFPSTORE(ckernel::p_sfpu::LREG4, 0, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_MEAN_TILE_OFFSET + (group_id << 2));
    TT_SFPSTORE(ckernel::p_sfpu::LREG5, 0, WELFORD_SFPU_DST_ADDR_MOD, WELFORD_SFPU_M2_TILE_OFFSET + (group_id << 2));
}
} // namespace sfpu
} // namespace ckernel
