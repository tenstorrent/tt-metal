// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// SFPU body of the DSv4 mHC 4x4 Sinkhorn, MATH thread: the comb per-row max-subtract and the row/col normalization
// iterations over 4x4 sub-matrices in DEST. The caller owns the DEST layout, the LREG budget and the Blackhole-only
// scheduling, and wraps these in its LLK calls.

#pragma once

#ifdef TRISC_MATH
#include <cstdint>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "sfpi.h"

namespace ckernel
{

namespace sfpu
{

template <std::uint32_t VALID_H, std::uint32_t VALID_W, std::uint32_t ADDR = 0>
inline void _sinkhorn_zero_rect_padding_addrs_()
{
    constexpr std::uint32_t face     = ADDR / 16;
    constexpr std::uint32_t face_row = (face / 2) * 16;
    constexpr std::uint32_t face_col = (face % 2) * 16;
    constexpr std::uint32_t row_base = face_row + ((ADDR % 16) & ~3u);
    constexpr std::uint32_t parity   = (ADDR & 2) ? 1 : 0;

    constexpr std::uint32_t valid_rows          = VALID_H <= row_base ? 0 : VALID_H >= row_base + 4 ? 4 : VALID_H - row_base;
    constexpr std::uint32_t valid_width_in_face = VALID_W <= face_col ? 0 : VALID_W >= face_col + 16 ? 16 : VALID_W - face_col;
    constexpr std::uint32_t valid_cols          = valid_width_in_face <= parity ? 0 : (valid_width_in_face - parity + 1) / 2;

    if constexpr (valid_rows == 0 || valid_cols == 0)
    {
        TTI_SFPSTORE(p_sfpu::LCONST_0, 0, ADDR_MOD_7, ADDR);
    }
    else if constexpr (valid_rows < 4 || valid_cols < 8)
    {
        sfpi::vFloat value = sfpi::dst_reg[ADDR / 2];
        if constexpr (valid_cols < 8)
        {
            sfpi::vUInt local_col = sfpi::vConstTileId & sfpi::vUInt(0xE);
            v_if (local_col >= 2 * valid_cols)
            {
                value = 0.0f;
            }
            v_endif;
        }
        if constexpr (valid_rows < 4)
        {
            v_if (sfpi::vConstTileId >= static_cast<std::int32_t>(16 * valid_rows))
            {
                value = 0.0f;
            }
            v_endif;
        }
        sfpi::dst_reg[ADDR / 2] = value;
    }

    if constexpr (ADDR < 62)
    {
        _sinkhorn_zero_rect_padding_addrs_<VALID_H, VALID_W, ADDR + 2>();
    }
}

// After elementwise exp, zero everything outside the compile-time logical
// rectangle before any row/column reduction.
template <std::uint32_t VALID_H, std::uint32_t VALID_W>
inline void _sinkhorn_zero_rect_padding_()
{
    static_assert(VALID_H >= 1 && VALID_H <= 32);
    static_assert(VALID_W >= 1 && VALID_W <= 32);
    if constexpr (VALID_H < 32 || VALID_W < 32)
    {
        _sinkhorn_zero_rect_padding_addrs_<VALID_H, VALID_W>();
    }
}

// Lane-parity mask register for the row-norm pair fold. Not LREG11 (see header).
constexpr std::uint32_t SINKHORN_PARITY_MASK_LREG = p_sfpu::LREG14;

// Program SINKHORN_PARITY_MASK_LREG = lane-parity mask: lane k -> (2k & 2),
// i.e. 2 at odd lanes, 0 at even. Used by the row-norm 2-lane pair fold
// (persistent across iters). Comb row-max builds a throwaway copy in a scratch
// LREG instead.
//
// SFPCONFIG with a lane-masked LREG target copies LReg[0][lane & 7] into
// LREG[dest][lane] (per-column values, vertically broadcast across the 4
// row-groups); imm16 bit (2c) gates column c, so 0x5555 selects all columns.
inline void _sinkhorn_program_parity_mask_()
{
    // Parity mask: LREG0 lane k -> 2k & 2 = (2 at odd lanes, 0 at even).
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_USHORT, 2);
    // SFPAND with Mod1=0 does VD = VD & VC; VC=15 is the read-only lane-id
    // register (LReg[15][k] = 2k).
    TTI_SFPAND(0, /*VC=*/15, p_sfpu::LREG0, 0);
    static_assert(SINKHORN_PARITY_MASK_LREG == 14, "SFPCONFIG dest below must match SINKHORN_PARITY_MASK_LREG");
    TTI_SFPCONFIG(0x5555, /*LREG14=*/14, /*MOD1_IMM16_IS_LANE_MASK=*/8);
}

// Program the persistent constants (see file header): LREG14 = lane-parity
// mask, LREG13 = eps. Called once per tile (exp_tile_init reprograms LREG12/13
// every tile, so this must run after exp, inside the tile loop).
// EPS_BITS is the fp32 bit pattern of the eps constant.
template <std::uint32_t EPS_BITS>
inline void _sinkhorn_program_constants_()
{
    _sinkhorn_program_parity_mask_();

    // eps fp32 bits -> LREG13 (two 16-bit halves, then the config copy).
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, (EPS_BITS >> 16) & 0xFFFF);
    TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, EPS_BITS & 0xFFFF);
    TTI_SFPCONFIG(0x5555, /*LREG13=*/13, /*MOD1_IMM16_IS_LANE_MASK=*/8);
}

// Per-row max-sub for the comb 4x4 at face-0 top-left (rows 0..3, cols 0..3).
// Must run after copy_tile and before exp_tile so exp(logit - row_max) cannot
// overflow on large comb logits. Softmax is shift-invariant per row.
//
// Same 2-lane pair geometry as row-norm: each 4-col chunk occupies lanes
// {2i, 2i+1} of the even/odd pair-max. Pair 0 is the comb 4x4; pairs 1..3
// are padding and are left alone (zeroed after exp). Does not touch
// LREG12..14 (exp_tile_init constants) or LREG11 (LCONST_neg1).
inline void _sinkhorn_row_max_sub_4x4_()
{
    TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, 0);
    TTI_SFPLOAD(p_sfpu::LREG1, 0, ADDR_MOD_7, 2);

    // Lanewise max(even, odd): lane 0 of each row = max(c0,c1), lane 1 = max(c2,c3).
    TTI_SFPMOV(0, p_sfpu::LREG0, p_sfpu::LREG4, 0);
    TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG5, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG5, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);

    // LREG5 (pair-min) is dead. Build throwaway parity there; interleave with
    // the odd-lane fold.
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_USHORT, 2);
    TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPAND(0, /*VC=*/15, p_sfpu::LREG5, 0);
    TTI_SFPSWAP(0, p_sfpu::LREG4, p_sfpu::LREG6, sfpi::SFPSWAP_MOD1_VEC_MIN_MAX);

    // Even-lane fold: LREG6 = ROL1(LREG4). ROL1 within an 8-lane group ==
    // 7xROR1; puts the odd-lane row max at even lanes.
    TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);

    // Merge even lanes from the ROL result. SETCC EQ0 on scratch parity
    // flags even lanes; SHFT2/SWAP/MOV do not disturb LaneFlags.
    TTI_SFPSETCC(0, p_sfpu::LREG5, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPMOV(0, p_sfpu::LREG6, p_sfpu::LREG4, 0);
    TTI_SFPENCC(0, 0, 0, 0);

    // LREG0/1 -= row_max.
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_neg1, p_sfpu::LREG0, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG4, p_sfpu::LCONST_neg1, p_sfpu::LREG1, p_sfpu::LREG1, 0);

    TTI_SFPSTORE(p_sfpu::LREG0, 0, ADDR_MOD_7, 0);
    TTI_SFPSTORE(p_sfpu::LREG1, 0, ADDR_MOD_7, 2);
}

// Add the softmax floor only to logical entries. LREG4/5 are scratch;
// padding must remain zero throughout subsequent row/column normalization.
template <std::uint32_t ADDR, std::uint32_t REG, std::uint32_t VALID_H, std::uint32_t VALID_W>
inline void _sinkhorn_add_softmax_eps_()
{
    constexpr std::uint32_t face   = ADDR / 16;
    constexpr std::uint32_t row    = (face / 2) * 16 + (ADDR % 16 / 4) * 4;
    constexpr std::uint32_t col    = (face % 2) * 16;
    constexpr std::uint32_t parity = (ADDR / 2) % 2;
    constexpr std::uint32_t rows   = VALID_H <= row ? 0 : (VALID_H >= row + 4 ? 4 : VALID_H - row);
    constexpr std::uint32_t width  = VALID_W <= col ? 0 : (VALID_W >= col + 16 ? 16 : VALID_W - col);
    constexpr std::uint32_t cols   = width <= parity ? 0 : (width - parity + 1) / 2;
    if constexpr (rows > 0 && cols > 0)
    {
        TTI_SFPMOV(0, p_sfpu::LREG13, p_sfpu::LREG4, 0);
        if constexpr (cols < 8)
        {
            TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_USHORT, 14);
            TTI_SFPAND(0, p_sfpu::LTILEID, p_sfpu::LREG5, 0);
            TTI_SFPIADD((-2 * cols) & 0xfff, p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
            TTI_SFPENCC(0, 0, 0, 0);
        }
        if constexpr (rows < 4)
        {
            TTI_SFPIADD((-16 * rows) & 0xfff, p_sfpu::LTILEID, p_sfpu::LREG5, sfpi::SFPIADD_MOD1_ARG_IMM | sfpi::SFPIADD_MOD1_CC_GTE0);
            TTI_SFPMOV(0, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
            TTI_SFPENCC(0, 0, 0, 0);
        }
        TTI_SFPADD(REG, p_sfpu::LCONST_1, p_sfpu::LREG4, REG, 0);
    }
}

// One iter of row-norm + col-norm on a strip-pair already loaded in LREG0..3
// (two adjacent 4-row strips of a face, one LREG per strip per col parity).
// LREG4..7 are scratch; LREG14 holds the lane-parity mask and LREG13 the eps
// constant (both programmed per tile and untouched by SFPTRANSP, so nothing
// is reloaded per iteration).
template <bool FIRST, std::uint32_t ADDR, std::uint32_t VALID_H, std::uint32_t VALID_W>
inline void _sinkhorn_strip_pair_body_()
{
    // ── Row-norm: pair_sum + per-pair sum + recip + multiply. ──────────
    //
    // For 2D dense packing (multiple sub-mats horizontally per face row),
    // the row sum must be PER (4-col chunk) — not across all 16 cols of
    // the face. Each sub-mat occupies a 4-col chunk = 2 lanes of pair_sum.
    //
    // The fold broadcasts per-pair sums to BOTH lanes of each pair, so that
    // LREG_X[2i] = LREG_X[2i+1] = pair_sum[2i] + pair_sum[2i+1] = sub-mat
    // i's row sum.
    //
    // For vertical-only layouts (logical_w=4, cols 4..15 zero-padded),
    // sub-mats B,C,D have row-sum = 0 → recip(0+eps) = 1/eps = huge, but
    // the data at those lanes is also 0, so 0 × huge = 0 (preserved).
    //
    // Strip 0 pair sums into LREG4; strip 1 into LREG5.
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG4, 0);
    TTI_SFPADD(p_sfpu::LREG2, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG5, 0);

    // Odd-lane fold: S = PS + ROR1(PS) is the sub-mat row sum at odd lanes
    // (lane 2i+1 <- PS[2i+1] + PS[2i]); even lanes stay garbage for now.
    TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG6, p_sfpu::LREG4, 0);
    TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG7, p_sfpu::LREG5, 0);

    // Even-lane fold: LREG6 = ROL1(LREG4), LREG7 = ROL1(LREG5). ROL1 within
    // an 8-lane group == 7xROR1; correct (sum_odd[2i+1]) at even lanes 2i.
    TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG6, p_sfpu::LREG6, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG7, p_sfpu::LREG7, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);

    // Merge even lanes from the ROL results. SETCC EQ0 on the parity mask
    // flags even lanes; SHFT2/ADD/MOV do not disturb LaneFlags, so both
    // gated MOVs share one SETCC.
    TTI_SFPSETCC(0, SINKHORN_PARITY_MASK_LREG, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
    TTI_SFPMOV(0, p_sfpu::LREG6, p_sfpu::LREG4, 0);
    TTI_SFPMOV(0, p_sfpu::LREG7, p_sfpu::LREG5, 0);
    TTI_SFPENCC(0, 0, 0, 0);

    if constexpr (FIRST)
    {
        // Softmax uses the unmodified row sum. Only empty padding rows need
        // a nonzero denominator; their numerators remain zero.
        TTI_SFPSETCC(0, p_sfpu::LREG4, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPMOV(0, p_sfpu::LCONST_1, p_sfpu::LREG4, 0);
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSETCC(0, p_sfpu::LREG5, 0, sfpi::SFPSETCC_MOD1_LREG_EQ0);
        TTI_SFPMOV(0, p_sfpu::LCONST_1, p_sfpu::LREG5, 0);
        TTI_SFPENCC(0, 0, 0, 0);
    }
    else
    {
        TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG13, p_sfpu::LREG4, 0);
        TTI_SFPADD(p_sfpu::LREG5, p_sfpu::LCONST_1, p_sfpu::LREG13, p_sfpu::LREG5, 0);
    }

    // Reciprocal: LREG4 = 1 / strip0_row_sum, LREG5 = 1 / strip1_row_sum.
    TTI_SFPARECIP(0, p_sfpu::LREG4, p_sfpu::LREG4, sfpi::SFPARECIP_MOD1_RECIP);
    TTI_SFPARECIP(0, p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPARECIP_MOD1_RECIP);

    // Apply row recip to each strip's data LREGs.
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG5, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);

    if constexpr (FIRST)
    {
        // The model starts with softmax(logits) + eps, then column norm.
        // Denominator guards alone do not supply this entry-wise floor.
        _sinkhorn_add_softmax_eps_<ADDR, p_sfpu::LREG0, VALID_H, VALID_W>();
        _sinkhorn_add_softmax_eps_<ADDR + 2, p_sfpu::LREG1, VALID_H, VALID_W>();
        _sinkhorn_add_softmax_eps_<ADDR + 4, p_sfpu::LREG2, VALID_H, VALID_W>();
        _sinkhorn_add_softmax_eps_<ADDR + 6, p_sfpu::LREG3, VALID_H, VALID_W>();
    }

    // ── Col-norm via SFPTRANSP. ────────────────────────────────────────
    //
    // After SFPTRANSP: new[i][j*8+c] = old[j][i*8+c]. SFPTRANSP permutes
    // both LREG[0..3] and LREG[4..7]; LREG13/LREG14 are outside both groups
    // and survive untouched.
    //
    // LREG mapping post-TRANSP for our load:
    //   new LREG0 = (strip0 row 0 across 16 cols, strip1 row 4 across 16 cols)
    //   new LREG1 = (strip0 row 1 ..., strip1 row 5 ...)
    //   new LREG2 = (strip0 row 2 ..., strip1 row 6 ...)
    //   new LREG3 = (strip0 row 3 ..., strip1 row 7 ...)
    // Lanes 0..15 = strip 0; lanes 16..31 = strip 1.
    //
    // Col sum per (strip, col) = lanewise SFPADD across LREG0..3.
    TTI_SFPTRANSP(0, 0, 0, 0);

    // col_sum into LREG4: LREG4 = LREG0 + LREG1 + LREG2 + LREG3 lanewise.
    TTI_SFPADD(p_sfpu::LREG0, p_sfpu::LCONST_1, p_sfpu::LREG1, p_sfpu::LREG4, 0);
    TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG2, p_sfpu::LREG4, 0);
    TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG3, p_sfpu::LREG4, 0);

    // Add eps to col_sum, then reciprocal: LREG4 = 1 / (col_sum + eps).
    TTI_SFPADD(p_sfpu::LREG4, p_sfpu::LCONST_1, p_sfpu::LREG13, p_sfpu::LREG4, 0);
    TTI_SFPARECIP(0, p_sfpu::LREG4, p_sfpu::LREG4, sfpi::SFPARECIP_MOD1_RECIP);

    // Apply col recip to each LREG (which now holds one row across cols).
    TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMUL(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMUL(p_sfpu::LREG2, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMUL(p_sfpu::LREG3, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);

    // TRANSP back to restore the original (row-strip, parity) layout.
    TTI_SFPTRANSP(0, 0, 0, 0);
}

// Multi-iter strip-pair: load LREG0..3 once, run ``iters`` row+col norm passes
// entirely in fp32 lregs, then RNE-round and store once at the end — one bf16
// conversion per strip-pair, so no compounded per-iter truncation loss.
//
// addrs are face-relative offsets:
//   strip 0 even cols at addr_e0, strip 0 odd cols at addr_o0 (= addr_e0 + 2),
//   strip 1 even cols at addr_e1, strip 1 odd cols at addr_o1 (= addr_e1 + 2).
template <std::uint32_t addr_e0, std::uint32_t addr_o0, std::uint32_t addr_e1, std::uint32_t addr_o1, std::uint32_t VALID_H, std::uint32_t VALID_W>
inline void _sinkhorn_strip_pair_multi_(std::uint32_t iters)
{
    // ── Load 4 LREGs (2 strips × 2 parities). ──────────────────────────
    TTI_SFPLOAD(p_sfpu::LREG0, 0, ADDR_MOD_7, addr_e0);
    TTI_SFPLOAD(p_sfpu::LREG1, 0, ADDR_MOD_7, addr_o0);
    TTI_SFPLOAD(p_sfpu::LREG2, 0, ADDR_MOD_7, addr_e1);
    TTI_SFPLOAD(p_sfpu::LREG3, 0, ADDR_MOD_7, addr_o1);

    _sinkhorn_strip_pair_body_<true, addr_e0, VALID_H, VALID_W>();
    for (std::uint32_t i = 1; i < iters; ++i)
    {
        _sinkhorn_strip_pair_body_<false, addr_e0, VALID_H, VALID_W>();
    }

    // ── Round LREG0..3 (fp32) → bf16 (RNE) before store. ───────────────
    // SFPSTORE → bf16 dst defaults to TRUNCATION (round-toward-zero).
    // Apply RNE here so the one-and-only bf16 conversion per strip-pair
    // is unbiased.
    TTI_SFP_STOCH_RND(0, 0, 0, p_sfpu::LREG0, p_sfpu::LREG0, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
    TTI_SFP_STOCH_RND(0, 0, 0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
    TTI_SFP_STOCH_RND(0, 0, 0, p_sfpu::LREG2, p_sfpu::LREG2, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
    TTI_SFP_STOCH_RND(0, 0, 0, p_sfpu::LREG3, p_sfpu::LREG3, sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B);
    TTI_SFPNOP;

    // ── Store. ─────────────────────────────────────────────────────────
    TTI_SFPSTORE(p_sfpu::LREG0, 0, ADDR_MOD_7, addr_e0);
    TTI_SFPSTORE(p_sfpu::LREG1, 0, ADDR_MOD_7, addr_o0);
    TTI_SFPSTORE(p_sfpu::LREG2, 0, ADDR_MOD_7, addr_e1);
    TTI_SFPSTORE(p_sfpu::LREG3, 0, ADDR_MOD_7, addr_o1);
}

template <std::uint32_t NUM_FACES_USED, std::uint32_t ITERS, std::uint32_t EPS_BITS, bool SINGLE_SUBMAT, std::uint32_t VALID_H, std::uint32_t VALID_W>
inline void _sinkhorn_4x4_()
{
    // Row-norm + col-norm in SFPU, configurable over 1..4 faces.
    //
    // Each face has 4 row strips of 4 rows × 16 cols each. We process them
    // as 2 strip-pairs (LREG0..3 hold one pair, LREG4..7 are scratch; the
    // lane-parity mask and eps live in the config registers LREG14/LREG13).
    //
    // Face 0 base addrs: e0=0, o0=2, e1=4, o1=6, e2=8, o2=10, e3=12, o3=14.
    // Face 1 base addrs: face 0 + 16.
    // Face 2 base addrs: face 0 + 32.
    // Face 3 base addrs: face 0 + 48.
    //
    // NUM_FACES_USED controls which faces to process:
    //   1 = only face 0 (hc <= 16)
    //   2 = faces 0, 1
    //   4 = faces 0, 1, 2, 3 (full pack-64)
    //
    // ITERS is threaded into each strip-pair so the row+col norm runs
    // ITERS times in fp32 lregs without bf16 round-tripping between iters.

    _sinkhorn_zero_rect_padding_<VALID_H, VALID_W>();

    // Program LREG14 (parity mask) and LREG13 (eps) for this tile. Must run
    // after exp_tile (exp_tile_init reprograms LREG12/13 each tile).
    _sinkhorn_program_constants_<EPS_BITS>();

    // Face 0, strips 0+1 (rows 0..7).
    _sinkhorn_strip_pair_multi_<0, 2, 4, 6, VALID_H, VALID_W>(ITERS);
    // comb_from_mixes packs exactly one 4x4 matrix at the top-left of face 0.
    // Its remaining strips are padding, so avoid normalizing rows 8..15.
    if constexpr (!SINGLE_SUBMAT)
    {
        // Face 0, strips 2+3 (rows 8..15).
        _sinkhorn_strip_pair_multi_<8, 10, 12, 14, VALID_H, VALID_W>(ITERS);
    }

    if constexpr (NUM_FACES_USED >= 2)
    {
        // Face 1, strips 0+1 (rows 0..7, cols 16..31).
        _sinkhorn_strip_pair_multi_<16, 18, 20, 22, VALID_H, VALID_W>(ITERS);
        // Face 1, strips 2+3.
        _sinkhorn_strip_pair_multi_<24, 26, 28, 30, VALID_H, VALID_W>(ITERS);
    }

    if constexpr (NUM_FACES_USED >= 3)
    {
        // Face 2, strips 0+1 (rows 16..23, cols 0..15).
        _sinkhorn_strip_pair_multi_<32, 34, 36, 38, VALID_H, VALID_W>(ITERS);
        // Face 2, strips 2+3.
        _sinkhorn_strip_pair_multi_<40, 42, 44, 46, VALID_H, VALID_W>(ITERS);
    }

    if constexpr (NUM_FACES_USED >= 4)
    {
        // Face 3, strips 0+1 (rows 16..23, cols 16..31).
        _sinkhorn_strip_pair_multi_<48, 50, 52, 54, VALID_H, VALID_W>(ITERS);
        // Face 3, strips 2+3.
        _sinkhorn_strip_pair_multi_<56, 58, 60, 62, VALID_H, VALID_W>(ITERS);
    }
}

} // namespace sfpu

} // namespace ckernel
#endif // TRISC_MATH
