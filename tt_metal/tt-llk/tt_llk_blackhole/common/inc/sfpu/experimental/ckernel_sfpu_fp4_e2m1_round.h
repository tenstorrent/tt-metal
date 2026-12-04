// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Runs on whichever thread owns the SFPU, MATH or PACK.
// FP4 (E2M1) block rounding in DEST, as DeepSeek-V4.1's indexer applies it to its keys and queries.
//
// Each block of 32 values takes the power-of-two scale s = 2^ceil(log2(amax / 6)), amax at least 6 * 2^-126;
// a value becomes clamp(x / s, -6, 6) rounded to the E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}, nearest even,
// times s, and a zero result is +0.
//
// DEST layout: a 32-wide tile row is face 0 row r (columns 0-15) followed by face 1 row r (columns 16-31).
// An SFPU vector at raw address a holds rows 0-3 of one face, even columns at a and odd columns at a + 2;
// raw 16 starts face 1. Loads and stores use the DEST format (16- or 32-bit).

#pragma once

#if defined(TRISC_MATH) || defined(TRISC_PACK)
#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "sfpi.h"

namespace ckernel::sfpu
{

// Round FP32 v to one mantissa bit, nearest even (the float32_to_bf16_rne trick at a 22-bit shift).
sfpi_inline sfpi::vFloat fp4_round_to_one_mantissa_bit(sfpi::vFloat v)
{
    sfpi::vUInt bits = sfpi::as<sfpi::vUInt>(v);
    bits             = bits + ((bits >> 22) & 1) + 0x1FFFFF;
    return sfpi::as<sfpi::vFloat>(bits & 0xFFC00000u);
}

// Round the DEST vector at slot `value` (a raw address / 2) with the block maxima at slot `amax_slot`, lane for
// lane. Below 1 the E2M1 step is 0.5: |y| / 2 + 0.5 lies in [0.5, 1), where one mantissa bit is that step.
sfpi_inline void fp4_round_vector(std::uint32_t value, std::uint32_t amax_slot)
{
    sfpi::vFloat amax = sfpi::dst_reg[amax_slot];
    v_if (amax < 6.0f * 1.17549435e-38f)
    {
        amax = 6.0f * 1.17549435e-38f;
    }
    v_endif;
    // s = 2^ceil(log2(amax / 6)): the exponent of amax / 6, plus one unless that is a power of two.
    const sfpi::vUInt quotient = sfpi::as<sfpi::vUInt>(amax * sfpi::vFloat(1.0f / 6.0f));
    sfpi::vUInt exponent       = (quotient >> 23) & 0xFF;
    v_if ((quotient & 0x7FFFFF) != 0)
    {
        exponent = exponent + 1;
    }
    v_endif;
    const sfpi::vFloat scale     = sfpi::as<sfpi::vFloat>(exponent << 23);
    const sfpi::vFloat inv_scale = sfpi::as<sfpi::vFloat>((sfpi::vUInt(254) - exponent) << 23);

    const sfpi::vFloat y = sfpi::vFloat(sfpi::dst_reg[value]) * inv_scale;
    sfpi::vFloat a       = sfpi::abs(y);
    v_if (a > 6.0f)
    {
        a = 6.0f;
    }
    v_endif;
    sfpi::vFloat r;
    v_if (a < 1.0f)
    {
        r = (fp4_round_to_one_mantissa_bit(a * 0.5f + 0.5f) - 0.5f) * 2.0f;
    }
    v_else
    {
        r = fp4_round_to_one_mantissa_bit(a);
    }
    v_endif;
    sfpi::vFloat out = sfpi::copysgn(r * scale, y);
    v_if (r == 0.0f)
    {
        out = 0.0f;
    }
    v_endif;
    sfpi::dst_reg[value] = out;
}

// Butterfly row max over LREG0's 8 columns: rotate by 4, 2, 1 and keep the larger value. Clobbers LREG1.
template <std::uint32_t shift>
inline void fp4_rotate_max_8col()
{
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
#pragma GCC unroll 4
    for (std::uint32_t i = 0; i < shift; ++i)
    {
        TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, 3); // SUBVEC_SHFLROR1
    }
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
}

// LREG0 = per-row max |x| over the 32 columns of rows 0-3 of a tile (both faces, even and odd columns),
// broadcast across each row's 8 lanes. Clobbers LREG1..LREG3.
inline void fp4_row_abs_max_32()
{
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
    TTI_SFPLOAD(p_sfpu::LREG2, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 16);
    TTI_SFPLOAD(p_sfpu::LREG3, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 18);
    TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG0, 1);
    TTI_SFPABS(0, p_sfpu::LREG1, p_sfpu::LREG1, 1);
    TTI_SFPABS(0, p_sfpu::LREG2, p_sfpu::LREG2, 1);
    TTI_SFPABS(0, p_sfpu::LREG3, p_sfpu::LREG3, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG2, p_sfpswap::ALL_ROWS_MAX);
    fp4_rotate_max_8col<4>();
    fp4_rotate_max_8col<2>();
    fp4_rotate_max_8col<1>();
}

// Slots (raw address / 2) of DEST rows that hold staged block maxima: face 2 of the tile, which a 32-wide
// tile of at most 16 rows leaves unused.
constexpr std::uint32_t kFp4AmaxSlot       = 16;
constexpr std::uint32_t kFp4SecondAmaxSlot = 17;

// Each tile row of 32 values is one block (rows 0-3 of a tile at most four rows tall, e.g. [1, 32] tiles).
inline void fp4_round_rows_32()
{
    fp4_row_abs_max_32();
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * kFp4AmaxSlot);
    fp4_round_vector(0, kFp4AmaxSlot);
    fp4_round_vector(1, kFp4AmaxSlot);
    fp4_round_vector(8, kFp4AmaxSlot);
    fp4_round_vector(9, kFp4AmaxSlot);
}

// A 128-value key in a two-face 4x32 page: face 0 row r holds key[16r, 16r + 16) and face 1 row r
// key[64 + 16r, 64 + 16r + 16), so the 32-value blocks are rows {0, 1} and {2, 3} of each face.
inline void fp4_round_key_4x32()
{
    // Per-row maxima of each face: face 0 into LREG3 (kept), then face 1 in LREG0.
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2);
    TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG0, 1);
    TTI_SFPABS(0, p_sfpu::LREG1, p_sfpu::LREG1, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    fp4_rotate_max_8col<4>();
    fp4_rotate_max_8col<2>();
    fp4_rotate_max_8col<1>();
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG3, 0);
    TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 16);
    TTI_SFPLOAD(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 18);
    TTI_SFPABS(0, p_sfpu::LREG0, p_sfpu::LREG0, 1);
    TTI_SFPABS(0, p_sfpu::LREG1, p_sfpu::LREG1, 1);
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    fp4_rotate_max_8col<4>();
    fp4_rotate_max_8col<2>();
    fp4_rotate_max_8col<1>();
    // LREG0 = face 0 row maxima, LREG1 = face 1 row maxima; the transpose puts row r of both faces in LREG r.
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, p_sfpu::LREG3, p_sfpu::LREG0, 0);
    TTI_SFPLOADI(p_sfpu::LREG2, 0, 0);
    TTI_SFPLOADI(p_sfpu::LREG3, 0, 0);
    TTI_SFPTRANSP(0, 0, 0, 0);
    // Rows {0, 1} and {2, 3}: LREG0 = (block 0, block 2), LREG2 = (block 1, block 3) in their first two rows.
    TTI_SFPSWAP(0, p_sfpu::LREG0, p_sfpu::LREG1, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPSWAP(0, p_sfpu::LREG2, p_sfpu::LREG3, p_sfpswap::ALL_ROWS_MAX);
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG1, 0);
    TTI_SFPMOV(0, p_sfpu::LREG2, p_sfpu::LREG3, 0);
    // Back: LREG0 rows = (block 0, block 0, block 1, block 1), LREG1 rows = (block 2, block 2, block 3, block 3).
    TTI_SFPTRANSP(0, 0, 0, 0);
    TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * kFp4AmaxSlot);
    TTI_SFPSTORE(p_sfpu::LREG1, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 2 * kFp4SecondAmaxSlot);
    fp4_round_vector(0, kFp4AmaxSlot);
    fp4_round_vector(1, kFp4AmaxSlot);
    fp4_round_vector(8, kFp4SecondAmaxSlot);
    fp4_round_vector(9, kFp4SecondAmaxSlot);
}

} // namespace ckernel::sfpu
#endif
