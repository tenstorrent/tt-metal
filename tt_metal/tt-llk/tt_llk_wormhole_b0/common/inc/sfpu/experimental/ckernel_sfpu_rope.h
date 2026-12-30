// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// SFPU RoPE for [1, 32] tiny tiles.
//
// Addressing (SFPLOAD, same on Wormhole and Blackhole; tt-isa-documentation
// TensixTile/TensixCoprocessor/SFPLOAD.md):
//     Row    = (Addr & ~3) + Lane/8
//     Column = (Lane & 7) * 2 + (Addr & 2 ? 1 : 0)
// so one vector is 4 rows x 8 columns of ONE column parity, Addr>>2 selects the
// row group, and bit 1 selects even/odd columns.  For a [1, 32] tile only DEST
// row 0 of each face is live, so lanes 0..7 carry the data and lanes 8..31 read
// whatever the op that wrote the tile left in rows 1..3.  Those lanes are computed
// and stored back too, but a [1, 32] tile only ever packs row 0, so they are inert.
//
// cos/sin are in the interleaved (Meta) layout, each angle duplicated across
// the two slots of its pair: cos = (c0,c0,c1,c1,...).  A single even-parity
// load therefore serves BOTH x_even and x_odd.

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_instr_params.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel
{
namespace sfpu
{

namespace rope
{
// DEST rows per Tile32x32 slot (copy_tile / pack_tile addressing) and per face.
constexpr std::uint32_t TILE_ROWS = 64;
constexpr std::uint32_t FACE_ROWS = 16;
// Mod1 bit that flips the sign of SFPMOV's source (VD = -VC).
constexpr std::uint32_t SFPMOV_NEGATE = 1;

// WH AddrMod is 2 bits: with the addr mod base set, ADDR_MOD_3 selects ADDR_MOD_7.
constexpr std::uint8_t ZERO_ADDR_MOD = ADDR_MOD_3;

// DEST rows in one half-DEST section for the given Dest mode.
template <bool is_fp32_dest_acc_en>
constexpr std::uint32_t half_dest_rows()
{
    return get_dest_max_tiles<DstSync::SyncHalf, is_fp32_dest_acc_en, DstTileShape::Tile32x32>() * TILE_ROWS;
}

// One past the last DEST row of an operand: tile i starts at ``base + i * stride`` and the kernel
// touches the first ``rows_spanned_per_tile`` rows of it (may be less than ``stride``).
constexpr std::uint32_t operand_end_row_index(std::uint32_t base, std::uint32_t num_tiles, std::uint32_t stride, std::uint32_t rows_spanned_per_tile)
{
    return base + (num_tiles - 1) * stride + rows_spanned_per_tile;
}
} // namespace rope

inline void sfpu_rope_dest_setup()
{
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, get_dest_buffer_base());
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::MATH);
    TTI_SETRWC(p_setrwc::CLR_NONE, 0, 0, 0, 0, p_setrwc::SET_D);
}

/**
 * Sets the addr mod base, so rope::ZERO_ADDR_MOD selects ADDR_MOD_7.
 */
inline void sfpu_rope_addr_mod_base_set()
{
    math::set_addr_mod_base();
}

/**
 * Clears the addr mod base, once the SFPU has drained, so the next op gets
 * ADDR_MOD_0..3 back.
 */
inline void sfpu_rope_addr_mod_base_clear()
{
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    math::clear_addr_mod_base();
}

/**
 * cos/sin for one face into LREG0/LREG1, and -sin into LREG6.  Every head shares
 * them at a given width tile, so the load is hoisted out of the head loop.  A single
 * even-parity load serves both x parities (see the layout note at the top).
 *
 * is_fp32_dest_acc_en is required, not defaulted: a 16-bit view of an FP32 DEST
 * loads the wrong rows, silently.
 */
template <bool is_fp32_dest_acc_en>
inline void sfpu_rope_load_cos_sin(const std::uint32_t cos_addr, const std::uint32_t sin_addr)
{
    // BF16 inputs can be unpacked into FP32 DEST: use the register representation.
    constexpr std::uint32_t FMT = static_cast<std::uint32_t>(is_fp32_dest_acc_en ? InstrModLoadStore::FP32 : InstrModLoadStore::FP16B);
    TT_SFPLOAD(p_sfpu::LREG0, FMT, rope::ZERO_ADDR_MOD, cos_addr);
    TT_SFPLOAD(p_sfpu::LREG1, FMT, rope::ZERO_ADDR_MOD, sin_addr);
    // WH SFPMAD has no NEGATE_VA, so sfpu_rope_face reads -sin from LREG6 instead.
    TTI_SFPMOV(0, p_sfpu::LREG1, p_sfpu::LREG6, rope::SFPMOV_NEGATE);
}

/**
 * Scales the cos/sin/-sin in LREG0/LREG1/LREG6 by ``scale_fp32``, an fp32 bit pattern.
 */
inline void sfpu_rope_scale_cos_sin(const std::uint32_t scale_fp32)
{
    TT_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_LOWER, scale_fp32 & 0xFFFFu);
    TT_SFPLOADI(p_sfpu::LREG2, sfpi::SFPLOADI_MOD0_UPPER, scale_fp32 >> 16);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG0, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG1, 0);
    TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG2, p_sfpu::LCONST_0, p_sfpu::LREG6, 0);
}

/**
 * One face: 8 complex pairs of a [1, 32] tile, rotated by the cos/sin/-sin already in
 * LREG0/LREG1/LREG6.
 *
 *   x'_even = cos*x_even - sin*x_odd
 *   x'_odd  = sin*x_even + cos*x_odd
 *
 * x_addr is the absolute DEST row of the face's first row, and must be 4-row aligned
 * (the caller's x_base/x_stride asserts guarantee it).  Only the address-bearing
 * instructions take the runtime TT_ form; the multiplies keep their inline encoding.
 *
 * is_fp32_dest_acc_en is required, not defaulted: a 16-bit view of an FP32 DEST
 * stores half datums, silently.
 */
template <bool is_fp32_dest_acc_en>
inline void sfpu_rope_face(const std::uint32_t x_addr)
{
    constexpr std::uint32_t FMT = static_cast<std::uint32_t>(is_fp32_dest_acc_en ? InstrModLoadStore::FP32 : InstrModLoadStore::FP16B);
    constexpr std::uint8_t AM   = rope::ZERO_ADDR_MOD;

    TT_SFPLOAD(p_sfpu::LREG4, FMT, AM, x_addr);     // x_even
    TT_SFPLOAD(p_sfpu::LREG5, FMT, AM, x_addr + 2); // x_odd

    // No SFPNOPs: WH does not stall a dependent SFPMAD read, but every SFPMAD result
    // below is read two instructions after it is written, which leaves the cycle WH needs.
    // LREG2 = cos*x_even ; LREG3 = sin*x_even
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG2, 0);
    TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG3, 0);
    // LREG2 = LREG2 - sin*x_odd ; LREG7 = LREG3 + cos*x_odd
    TTI_SFPMAD(p_sfpu::LREG6, p_sfpu::LREG5, p_sfpu::LREG2, p_sfpu::LREG2, 0);
    TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG5, p_sfpu::LREG3, p_sfpu::LREG7, 0);

    TT_SFPSTORE(p_sfpu::LREG2, FMT, AM, x_addr);
    TT_SFPSTORE(p_sfpu::LREG7, FMT, AM, x_addr + 2);
}

/**
 * Ht*Wt x-tiles starting at DEST row ``x_base``, ``x_stride`` rows apart, against
 * Wt cos tiles at ``cos_base`` and Wt sin tiles at ``sin_base`` (``cs_stride``
 * apart). cos/sin are shared by every head — decode rotates all heads at one
 * position — so the nesting is (width tile, face) outer and head inner, and each
 * cos/sin pair is loaded once rather than per tile.
 *
 * x_stride is 64 when x came from copy_tile (Tile32x32 slots) and 32 when x is
 * packed two tiles per slot (dense layout, e.g. a dense matmul result in DEST).
 *
 * scale_fp32 is required rather than defaulted: under has_scale a missing value
 * would scale cos/sin by zero and silently zero every output. Callers with
 * has_scale=false pass 0.
 *
 * is_fp32_dest_acc_en selects the Dest representation the loads and stores use,
 * as in sfpu_rope_fused_all_rows: BF16 inputs unpacked into FP32 DEST need it set.
 */
template <
    std::uint32_t Ht,
    std::uint32_t Wt,
    std::uint32_t x_base,
    std::uint32_t x_stride,
    std::uint32_t cos_base,
    std::uint32_t sin_base,
    std::uint32_t cs_stride,
    bool has_scale,
    // TODO(tt-metal#61096): drop this default once the shared callers pass the Dest mode.
    bool is_fp32_dest_acc_en = false>
inline void sfpu_rope_all_rows(const std::uint32_t scale_fp32)
{
    constexpr std::uint32_t F = rope::FACE_ROWS;

    static_assert((F & 3) == 0, "face stride must keep rows 4-row aligned");
    static_assert(Wt == 1 || Wt == 2, "rope_sfpu: Wt must be 1 or 2 (decode rotary head_dim <= 64)");
    static_assert((x_base & 3) == 0 && (x_stride & 3) == 0, "x rows must be 4-row aligned");
    static_assert((cos_base & 3) == 0 && (sin_base & 3) == 0 && (cs_stride & 3) == 0, "cos/sin rows must be 4-row aligned");

    // Rows touched per tile: both faces, 4 rows each (only row 0 is live, but a vector is 4 rows).
    constexpr std::uint32_t rows_spanned_per_tile = F + 4;
    constexpr std::uint32_t half_rows             = rope::half_dest_rows<is_fp32_dest_acc_en>();
    static_assert(rope::operand_end_row_index(x_base, Ht * Wt, x_stride, rows_spanned_per_tile) <= half_rows, "rope_sfpu: x rows exceed half DEST");
    static_assert(rope::operand_end_row_index(cos_base, Wt, cs_stride, rows_spanned_per_tile) <= half_rows, "rope_sfpu: cos rows exceed half DEST");
    static_assert(rope::operand_end_row_index(sin_base, Wt, cs_stride, rows_spanned_per_tile) <= half_rows, "rope_sfpu: sin rows exceed half DEST");

    constexpr std::uint32_t head_stride = Wt * x_stride;

    sfpu_rope_addr_mod_base_set();
    for (std::uint32_t w = 0; w < Wt; w++)
    {
        for (std::uint32_t f = 0; f < 2; f++)
        {
            const std::uint32_t cs_off = w * cs_stride + f * F;
            sfpu_rope_load_cos_sin<is_fp32_dest_acc_en>(cos_base + cs_off, sin_base + cs_off);
            if constexpr (has_scale)
            {
                // Amortized over the Ht heads that reuse this cos/sin pair.
                sfpu_rope_scale_cos_sin(scale_fp32);
            }
            std::uint32_t x_addr = x_base + w * x_stride + f * F;
            for (std::uint32_t h = 0; h < Ht; h++)
            {
                sfpu_rope_face<is_fp32_dest_acc_en>(x_addr);
                x_addr += head_stride;
            }
        }
    }
    sfpu_rope_addr_mod_base_clear();
}

/**
 * Ht*Wt x-tiles starting at DEST row ``x_base``, ``x_stride`` rows apart, against
 * Wt fused cos/sin tiles at ``cs_base`` (``cs_stride`` apart). The fused tiles
 * are shared by every head — decode rotates all heads at one position — so the
 * nesting is (width tile, column-face) outer and head inner, and each fused
 * tile is loaded once rather than per tile.
 *
 * ``tile_h`` is the live row count of each x tile (1, 2, 4, 8, 16, or 32).
 * When ``cos_sin_per_row`` is false (single-token decode) one fused row is
 * reused for every row-group of that column-face; the fused tile must then
 * have that row replicated across live rows if ``tile_h > 1``.  When true
 * (block decode) each 4-row group loads its matching fused rows.
 *
 * ``is_fp32_dest_acc_en`` selects the DEST register representation for both
 * x and fused phases, independently of their original input memory format.
 * No template parameter is defaulted: a caller that omits the Dest mode fails to
 * compile instead of reading a 16-bit view of an FP32 DEST.
 *
 * x_stride is 64 when x came from copy_tile (Tile32x32 slots) and 32 when x is
 * packed two tiles per slot (dense layout, e.g. a dense matmul result in DEST).
 */
template <
    std::uint32_t Ht,
    std::uint32_t Wt,
    std::uint32_t x_base,
    std::uint32_t x_stride,
    std::uint32_t cs_base,
    std::uint32_t cs_stride,
    bool has_scale,
    std::uint32_t tile_h,
    bool cos_sin_per_row,
    bool is_fp32_dest_acc_en>
inline void sfpu_rope_fused_all_rows(const std::uint32_t scale_fp32)
{
    constexpr std::uint32_t F = rope::FACE_ROWS;

    static_assert(tile_h == 1 || tile_h == 2 || tile_h == 4 || tile_h == 8 || tile_h == 16 || tile_h == 32, "rope_sfpu: tile_h must be 1, 2, 4, 8, 16, or 32");
    static_assert((F & 3) == 0, "face stride must keep rows 4-row aligned");
    static_assert(Wt == 1 || Wt == 2, "rope_sfpu: Wt must be 1 or 2 (decode rotary head_dim <= 64)");
    static_assert((x_base & 3) == 0 && (x_stride & 3) == 0, "x rows must be 4-row aligned");
    static_assert((cs_base & 3) == 0 && (cs_stride & 3) == 0, "cos/sin rows must be 4-row aligned");

    constexpr std::uint32_t head_stride        = Wt * x_stride;
    constexpr std::uint32_t num_row_halves     = (tile_h > 16) ? 2 : 1;
    constexpr std::uint32_t live_rows_per_half = (tile_h > 16) ? 16 : tile_h;
    constexpr std::uint32_t num_row_groups     = (live_rows_per_half + 3) / 4;

    // Rows touched per x tile: up to the last row group of the last face.  Shared cos/sin
    // (cos_sin_per_row false) only reads the first row group of each column-face.
    constexpr std::uint32_t x_rows_spanned  = (num_row_halves - 1) * 32 + F + num_row_groups * 4;
    constexpr std::uint32_t cs_rows_spanned = cos_sin_per_row ? x_rows_spanned : F + 4;
    constexpr std::uint32_t half_rows       = rope::half_dest_rows<is_fp32_dest_acc_en>();
    static_assert(rope::operand_end_row_index(x_base, Ht * Wt, x_stride, x_rows_spanned) <= half_rows, "rope_sfpu: x rows exceed half DEST");
    static_assert(rope::operand_end_row_index(cs_base, Wt, cs_stride, cs_rows_spanned) <= half_rows, "rope_sfpu: fused cos/sin rows exceed half DEST");

    sfpu_rope_addr_mod_base_set();
    for (std::uint32_t w = 0; w < Wt; w++)
    {
        for (std::uint32_t f = 0; f < 2; f++)
        {
            if constexpr (!cos_sin_per_row)
            {
                // One shared phase per column-face; reused for every row-group
                // and (for tile_h==32) the matching bottom face.
                const std::uint32_t cs_off = w * cs_stride + f * F;
                sfpu_rope_load_cos_sin<is_fp32_dest_acc_en>(cs_base + cs_off, cs_base + cs_off + 2);
                if constexpr (has_scale)
                {
                    sfpu_rope_scale_cos_sin(scale_fp32);
                }
            }
            for (std::uint32_t half = 0; half < num_row_halves; half++)
            {
                for (std::uint32_t rg = 0; rg < num_row_groups; rg++)
                {
                    const std::uint32_t face_base = half * 32 + f * F;
                    const std::uint32_t rg_off    = rg * 4;
                    if constexpr (cos_sin_per_row)
                    {
                        const std::uint32_t cs_off = w * cs_stride + face_base + rg_off;
                        sfpu_rope_load_cos_sin<is_fp32_dest_acc_en>(cs_base + cs_off, cs_base + cs_off + 2);
                        if constexpr (has_scale)
                        {
                            sfpu_rope_scale_cos_sin(scale_fp32);
                        }
                    }
                    std::uint32_t x_addr = x_base + w * x_stride + face_base + rg_off;
                    for (std::uint32_t h = 0; h < Ht; h++)
                    {
                        sfpu_rope_face<is_fp32_dest_acc_en>(x_addr);
                        x_addr += head_stride;
                    }
                }
            }
        }
    }
    sfpu_rope_addr_mod_base_clear();
}

} // namespace sfpu
} // namespace ckernel
