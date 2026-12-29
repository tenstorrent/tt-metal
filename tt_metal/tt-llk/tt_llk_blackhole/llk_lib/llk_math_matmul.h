// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_include.h"
#include "ckernel_ops.h"
#include "cmath_common.h" // ckernel::math globals (src_zero_flag_*, replay_buf_offset) and pure helpers only
#include "hal/counters/rwc.h"
#include "hal/fpu.h"
#include "hal/mop.h"
#include "hal/nop.h"
#include "hal/replay.h"
#include "llk_assert.h"
#include "llk_math_common.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

#ifndef HF
#define HF 0
#endif

using namespace ckernel;

namespace hal_lib
{

template <hal::AddressModifier AddrMode, hal::fpu::SourceRelease Release = hal::fpu::SourceRelease::None, std::uint16_t DestRow = 0>
inline constexpr std::uint32_t matmul_mvmul_op =
    hal::fpu::MatrixUnit.operation().matmul<hal::fpu::Matmul {.address_modifier = AddrMode, .dest_row_offset = DestRow, .release = Release}>();

template <hal::AddressModifier AddrMode, hal::fpu::SourceRelease Release = hal::fpu::SourceRelease::None, std::uint16_t DestRow = 0>
inline __attribute__((always_inline)) void matmul_mvmul()
{
    hal::fpu::MatrixUnit.matmul<hal::fpu::Matmul {.address_modifier = AddrMode, .dest_row_offset = DestRow, .release = Release}>();
}

// Reset SrcA/SrcB/Dest and the fidelity phase, releasing one source.
template <rwc::Src Flip>
inline constexpr rwc::MathCounter matmul_reset_abd_f_release {
    .src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = Flip, .clear_fidelity = true};

// Reset SrcA/SrcB and the fidelity phase, releasing one source, preserving Dest counter and CR.
template <rwc::Src Flip>
inline constexpr rwc::MathCounter matmul_reset_ab_f_release {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .flip = Flip, .clear_fidelity = true};

} // namespace hal_lib

/** @brief Whether in0 and in1 are full 32x32 tiles. */
inline constexpr bool matmul_full_tiles(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    return (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM) &&
           !partial_face;
}

inline constexpr bool matmul_linear_dst_supports_tile(
    const std::uint32_t in0_tile_r_dim, const std::uint32_t in0_tile_c_dim, const std::uint32_t in1_tile_r_dim, const std::uint32_t in1_tile_c_dim)
{
    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    // Only 32x32 x 32x16 (!is_in0_16x32 && is_in1_32x16) advances dest.cr mid-tile (+16 in AddrMod4);
    // every other supported matmul tile shape keeps dest.cr pinned to the active tile base.
    return !is_in1_32x16 || is_in0_16x32;
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL, bool ROW_MOP, DstSync Dst = DstSync::SyncHalf>
inline constexpr bool matmul_use_linear_dst(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face,
    const std::uint32_t dest_tile_stride,
    const std::uint32_t srca_fmt)
{
    if constexpr (ROW_MOP || THROTTLE_LEVEL != 0)
    {
        return false;
    }
    const std::uint32_t num_tiles = ct_dim * rt_dim;
    if (num_tiles <= 1 || !matmul_linear_dst_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim) || dest_tile_stride > DEST_INCR_MASK)
    {
        return false;
    }
    // Full tiles above LoFi borrow ADDR_MOD_6 in each call (~5 cycles), which costs more than blocks of 2 tiles save and
    // about what 3 save.
    if (is_high_fidelity(math_fidelity) && num_tiles < 4 && matmul_full_tiles(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
    {
        return false;
    }
    if constexpr (Dst == DstSync::SyncFull)
    {
        return true;
    }
    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    // On DestSync::SyncHalf with k=1 and Float32 output, eliminating per-tile set_dst_write_addr (SETC16)
    // removes the 1-cycle inter-tile FPU gap that eases MVMUL/Packer Dest-bank contention when Math runs at
    // <= 32 MVMUL cycles/tile (matching the 32-cycle Float32 Packer):
    // - HiFi4 (64 cyc/tile): always Math-bound; enable for all supported tiles.
    // - HiFi3 (48 cyc/tile full, 12 cyc/tile partial_face): skip only 2-face 16x32 (24 cyc/tile).
    // - HiFi2 (32 cyc/tile full): enable for > 8 tiles, <= 16x32 tiles, and ct_dim >= 3 on <=1-byte SrcA formats.
    // - LoFi (16 cyc/tile): enable for ct_dim >= 3 or > 8 tiles.
    if constexpr (math_fidelity == MathFidelity::HiFi4)
    {
        return true;
    }
    else if constexpr (math_fidelity == MathFidelity::HiFi3)
    {
        return !(is_in0_16x32 && !partial_face);
    }
    else if constexpr (math_fidelity == MathFidelity::HiFi2)
    {
        const bool is_narrow_srca = (srca_fmt != 0xffu) && ((srca_fmt & 0x3u) >= 2u);
        return (num_tiles > 8) || is_in0_16x32 || ((ct_dim >= 3) && is_narrow_srca);
    }
    else
    {
        return (ct_dim >= 3) || (num_tiles > 8);
    }
}

/**
 * @brief Address mod that steps DEST to the next tile in linear-dest mode, for full 32x32 tiles.
 *
 * @ref matmul_full_tile_mvmuls uses slots 0 to 4. LoFi has no fidelity phase to end, so 5 is free; above LoFi 6 is borrowed
 * for the duration of a call. Other tiles use slot 3.
 */
template <MathFidelity math_fidelity>
inline constexpr hal::AddressModifier MATMUL_LINEAR_DST_FULL_TILE_STEP_MOD =
    is_high_fidelity(math_fidelity) ? hal::AddressModifier::AddrMod6 : hal::AddressModifier::AddrMod5;

/** @brief Program the linear-dest step to the next tile: reset srca/srcb/fidelity, step dest and dest cr by dest_tile_stride. */
template <MathFidelity math_fidelity>
inline void matmul_linear_dst_set_next_tile_addrmod(const std::uint32_t dest_tile_stride, const bool full_tiles)
{
    LLK_ASSERT(dest_tile_stride <= DEST_INCR_MASK, "matmul linear dst: DEST step to next tile does not fit dest increment");
    constexpr std::uint32_t fidelity_clr = is_high_fidelity(math_fidelity) ? 1 : 0;
    constexpr hal_lib::addr_mod::Math rewind_src_dest_step_reset_fidelity {
        .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.clr = fidelity_clr}};
    if (full_tiles)
    {
        hal_lib::addr_mod::set<MATMUL_LINEAR_DST_FULL_TILE_STEP_MOD<math_fidelity>, rewind_src_dest_step_reset_fidelity>(dest_tile_stride);
    }
    else
    {
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod3, rewind_src_dest_step_reset_fidelity>(dest_tile_stride);
    }
}

// The ct_dim / rt_dim the row MOP was built for by _llk_math_matmul_init_, which every _llk_math_matmul_ must pass.
// Only written through LLK_ASSERT_BLOCK and read inside LLK_ASSERT (see llk_assert_fp32_dest_acc_en).
#ifdef ENABLE_LLK_ASSERT
inline std::uint32_t llk_assert_matmul_row_mop_ct_dim = 0;
inline std::uint32_t llk_assert_matmul_row_mop_rt_dim = 0;
#else
extern std::uint32_t llk_assert_matmul_row_mop_ct_dim;
extern std::uint32_t llk_assert_matmul_row_mop_rt_dim;
#endif

/**
 * @brief Program ADDR_MOD_6 with the row MOP's step to the next tile of the reuse row.
 *
 * Resets src and fidelity and steps dest cr (and the counter with it) to the base row of the next tile: the next
 * column when SrcB is reused along a row, the next row when SrcA is reused down a column.
 *
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @note Called by @ref _llk_math_matmul_ at entry of a row-MOP call, which restores the ADDR_MOD_6 invariant
 *       (dest += 2) before returning.
 */
inline void matmul_row_mop_set_next_tile_addrmod(const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    const bool reuse_a                   = ct_dim >= rt_dim;
    const std::uint32_t dest_tile_stride = (reuse_a ? 1 : ct_dim) << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
    LLK_ASSERT(dest_tile_stride <= DEST_INCR_MASK, "matmul row MOP: the DEST step to the next tile does not fit the dest increment");
    // Dest step is runtime (ct_dim / rt_dim), so the Dest word goes through the runtime-Dest overload.
    constexpr hal_lib::addr_mod::Math rewind_sources_next_dest_tile {
        .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.clr = 1}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod6, rewind_sources_next_dest_tile>(dest_tile_stride);
}

/** @brief DEST row of the last MVMUL of each half of a full tile (B0A0 and B1A2), see @ref matmul_full_tile_mvmuls. */
inline constexpr std::uint16_t MATMUL_FULL_TILE_LAST_DEST_ROW = 8;

/**
 * @brief Address mods 0, 1, 2, 3 and 4 of @ref matmul_full_tile_mvmuls; DEST does not step.
 *
 * SrcA holds the faces in the order A0 A1 A2 A3, or A0 A2 A1 A3 if transposed. The counters wrap at 64 rows.
 */
inline void matmul_configure_full_tile_addrmod(const bool transpose)
{
    constexpr hal_lib::addr_mod::Math other_srcb_face {.srcb = {.incr = 32}};
    constexpr hal_lib::addr_mod::Math next_srcb_rows {.srcb = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, other_srcb_face>();
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_srcb_rows>();
    if (transpose)
    {
        constexpr hal_lib::addr_mod::Math other_srca_column_face {.srca = {.incr = 32}};
        constexpr hal_lib::addr_mod::Math next_srca_face_row_next_srcb_face {.srca = {.incr = 16}, .srcb = {.incr = 8}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, other_srca_column_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, other_srca_column_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod3, next_srca_face_row_next_srcb_face>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Math next_srca_face {.srca = {.incr = 16}};
        constexpr hal_lib::addr_mod::Math previous_srca_face {.srca = {.incr = 48}};
        constexpr hal_lib::addr_mod::Math next_srca_face_row_next_srcb_face {.srca = {.incr = 32}, .srcb = {.incr = 8}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_srca_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, previous_srca_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod3, next_srca_face_row_next_srcb_face>();
    }
}

/** @brief 7 of the 8 MVMULs of one half of the inner dimension; the caller issues the 8th, at DEST row 8. */
inline __attribute__((always_inline)) void matmul_full_tile_half_mvmuls()
{
    constexpr auto keep = hal::fpu::SourceRelease::None;
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 0 /*DestRow*/>();  // B0A0 or B1A2 // srca to the other column face
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 16 /*DestRow*/>(); // B0A1 or B1A3 // srcb to the other row face
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2, keep, 48 /*DestRow*/>(); // B2A1 or B3A3 // srca back
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4, keep, 32 /*DestRow*/>(); // B2A0 or B3A2 // srcb+=8
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 40 /*DestRow*/>(); // B2A0 or B3A2 // srca to the other column face
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 56 /*DestRow*/>(); // B2A1 or B3A3 // srcb to the other row face
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2, keep, 24 /*DestRow*/>(); // B0A1 or B1A3 // srca back
}

/**
 * @brief The first 15 MVMULs of a full 32x32 tile, unthrottled; the 16th is @ref matmul_last_mvmul.
 *
 * The order saves power: each step moves only SrcA or SrcB, except the one to the second half of the inner dimension,
 * which has to move both. The MVMULs' own offsets address DEST. An 8-row DEST block comes back after 8 MVMULs, late
 * enough not to stall on the previous write. The MOP and the no-MOP matmul must record the same order: a no-MOP reinit
 * rewrites the address mods but not the replay buffer.
 */
inline __attribute__((always_inline)) void matmul_full_tile_mvmuls()
{
    matmul_full_tile_half_mvmuls();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::None, MATMUL_FULL_TILE_LAST_DEST_ROW>(); // B0A0 // srca to A2, srcb to B1
    matmul_full_tile_half_mvmuls();
}

/**
 * @brief Whether full tiles take the order of @ref matmul_full_tile_mvmuls_4_mods: only for the row MOP above LoFi, which
 * needs ADDR_MOD_3 for itself (@ref MATMUL_ROW_MOP_END_OF_ROW_MOD).
 */
template <MathFidelity math_fidelity, bool ROW_MOP>
inline constexpr bool MATMUL_FULL_TILE_4_MODS = ROW_MOP && is_high_fidelity(math_fidelity);

/** @brief DEST row of the last MVMUL of each half in @ref matmul_full_tile_mvmuls_4_mods (B0A1 and B1A3). */
inline constexpr std::uint16_t MATMUL_FULL_TILE_4_MODS_LAST_DEST_ROW = 16;

/** @brief Address mods 0, 1, 2 and 4 of @ref matmul_full_tile_mvmuls_4_mods; DEST does not step. */
inline void matmul_configure_full_tile_addrmod_4_mods(const bool transpose)
{
    constexpr hal_lib::addr_mod::Math next_srcb_rows {.srcb = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_srcb_rows>();
    if (transpose)
    {
        constexpr hal_lib::addr_mod::Math other_srca_column_face {.srca = {.incr = 32}};
        constexpr hal_lib::addr_mod::Math other_srcb_face_previous_rows {.srcb = {.incr = 24}};
        constexpr hal_lib::addr_mod::Math next_srca_face_row_next_srcb_face {.srca = {.incr = 48}, .srcb = {.incr = 16}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, other_srca_column_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, other_srcb_face_previous_rows>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_srca_face_row_next_srcb_face>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Math other_srcb_face_cr {.srcb = {.incr = 32, .cr = 1}};
        constexpr hal_lib::addr_mod::Math next_srca_face_next_srcb_rows_cr {.srca = {.incr = 16}, .srcb = {.incr = 8, .cr = 1}};
        constexpr hal_lib::addr_mod::Math previous_srcb_rows {.srcb = {.incr = 56}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, other_srcb_face_cr>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_next_srcb_rows_cr>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, previous_srcb_rows>();
    }
}

/** @brief 7 of the 8 MVMULs of one half of the inner dimension; the caller issues the 8th, at DEST row 16. */
inline __attribute__((always_inline)) void matmul_full_tile_half_mvmuls_4_mods(const bool transpose)
{
    constexpr auto keep = hal::fpu::SourceRelease::None;
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 0 /*DestRow*/>(); // B0A0 or B1A2 // srcb+=8
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 8 /*DestRow*/>(); // B0A0 or B1A2 // other srcb row face; transposed: other srca column face
    if (transpose)
    {
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2, keep, 24 /*DestRow*/>(); // B0A1 or B1A3 // srcb to the other row face, -8
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 48 /*DestRow*/>(); // B2A1 or B3A3 // srca back
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 32 /*DestRow*/>(); // B2A0 or B3A2 // srcb+=8
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 40 /*DestRow*/>(); // B2A0 or B3A2 // srca to the other column face
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2, keep, 56 /*DestRow*/>(); // B2A1 or B3A3 // srcb to the other row face, -8
    }
    else
    {
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 32 /*DestRow*/>(); // B2A0 or B3A2 // srcb+=8
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2, keep, 40 /*DestRow*/>(); // B2A0 or B3A2 // srca to the other column face
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4, keep, 56 /*DestRow*/>(); // B2A1 or B3A3 // srcb-=8
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 48 /*DestRow*/>(); // B2A1 or B3A3 // srcb to the other row face, +8
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4, keep, 24 /*DestRow*/>(); // B0A1 or B1A3 // srcb-=8
    }
}

/**
 * @brief @ref matmul_full_tile_mvmuls in an order that leaves ADDR_MOD_3 free, for a little more power.
 *
 * SrcA moves 4 times a tile and SrcB changes its row face 4 times, the dearest move. The order depends on transpose.
 */
inline __attribute__((always_inline)) void matmul_full_tile_mvmuls_4_mods(const bool transpose)
{
    constexpr auto keep = hal::fpu::SourceRelease::None;
    matmul_full_tile_half_mvmuls_4_mods(transpose);
    if (transpose)
    {
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4, keep, MATMUL_FULL_TILE_4_MODS_LAST_DEST_ROW>(); // B0A1 // srca to A2, srcb to B1
    }
    else
    {
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2, keep, MATMUL_FULL_TILE_4_MODS_LAST_DEST_ROW>(); // B0A1 // srca to A2, srcb to B1
    }
    matmul_full_tile_half_mvmuls_4_mods(transpose);
}

/**
 * @brief Address mod of the row MOP's last MVMUL of a row. LoFi has 5 free. Above LoFi 5 ends a fidelity phase, so it is 3,
 * which @ref matmul_full_tile_mvmuls_4_mods leaves free. Init sets it once; a call does not have to set and restore it.
 */
template <MathFidelity math_fidelity>
inline constexpr hal::AddressModifier MATMUL_ROW_MOP_END_OF_ROW_MOD =
    is_high_fidelity(math_fidelity) ? hal::AddressModifier::AddrMod3 : hal::AddressModifier::AddrMod5;

/**
 * @brief Program @ref MATMUL_ROW_MOP_END_OF_ROW_MOD: reset srca/srcb/fidelity and return DEST (counter and CR) to the block
 * base, as the SETRWC(SET_ABD_F) after the per-tile MOP does, so the next run starts from the same state.
 */
template <MathFidelity math_fidelity>
inline void matmul_row_mop_set_end_of_row_addrmod()
{
    constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
        .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
    hal_lib::addr_mod::set<MATMUL_ROW_MOP_END_OF_ROW_MOD<math_fidelity>, rewind_all_reset_fidelity>();
}

/** @brief A tile's last MVMUL of a fidelity phase (addr_mod_5): reset srca/srcb/dest, step the phase above LoFi, release Release. */
template <hal::fpu::SourceRelease Release>
inline __attribute__((always_inline)) void matmul_last_mvmul(const bool full_tiles)
{
    if (full_tiles)
    {
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, Release, MATMUL_FULL_TILE_LAST_DEST_ROW>(); // B1A2
    }
    else
    {
        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, Release>(); // B3A1, B2A1, B1A3 or B1A1
    }
}

/**
 * @brief Program the matmul address-mod slots for the given tile shapes, transpose, and fidelity.
 *
 * Sets up the SrcA/SrcB/dest increments and the fidelity-phase reset mod (ADDR_MOD_5). Full 32x32 tiles use slots 0 to 4
 * for the sources (@ref matmul_configure_full_tile_addrmod), or 0, 1, 2 and 4 with the row MOP above LoFi. Under
 * linear-dest mode (linear_dst_stride != 0), ADDR_MOD_5 returns dest to dest.cr above LoFi, and the slot that steps DEST to
 * the next tile is the one of @ref matmul_linear_dst_set_next_tile_addrmod. ADDR_MOD_6, which the row MOP, the throttled
 * MOP and the linear-dest MOP of full tiles above LoFi use, is programmed by @ref _llk_math_matmul_ for the duration of
 * each call.
 * The increment pattern branches on the in0/in1 face geometry (16x32, 32x16, full 32x32) and transpose.
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; full 32x32 tiles have different address mods at 0 and above,
 *         and linear-dest mode needs 0.
 * @tparam ROW_MOP: True to program the row MOP's address mods, @ref MATMUL_ROW_MOP_END_OF_ROW_MOD included (@ref matmul_runs_row_mop).
 * @param transpose: True to transpose in1 faces during the multiply.
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 * @param linear_dst_stride: DEST row stride to the next tile for the linear-dest Template 0 MOP; 0 disables
 *        linear-dest mode (e.g. non-MOP callers).
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL, bool ROW_MOP>
inline void matmul_configure_addrmod(
    const bool transpose,
    const std::uint32_t in0_tile_r_dim    = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim    = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim    = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim    = TILE_C_DIM,
    const bool partial_face               = false,
    const std::uint32_t linear_dst_stride = 0)
{
    static_assert(!(ROW_MOP && THROTTLE_LEVEL), "The row MOP and the throttled MOP both own ADDR_MOD_6");
    constexpr std::uint32_t fidelity_increment = is_high_fidelity(math_fidelity) ? 1 : 0;
    // 16x16 inputs not supported - no dedicated math path; falls to 32x32 default which is incorrect for < 4 faces
    LLK_ASSERT(
        !((in0_tile_r_dim == FACE_R_DIM) && (in0_tile_c_dim == FACE_C_DIM) && (in1_tile_r_dim == FACE_R_DIM) && (in1_tile_c_dim == FACE_C_DIM)),
        "16x16 by 16x16 matmul is not supported");

    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);

    const bool enable_linear_dst = !ROW_MOP && (THROTTLE_LEVEL == 0) && (linear_dst_stride != 0);
    const bool full_tiles        = matmul_full_tiles(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

    if constexpr (ROW_MOP)
    {
        if constexpr (is_high_fidelity(math_fidelity))
        {
            // reset src, return dest to the current tile's base row (dest cr), increment fidelity
            constexpr hal_lib::addr_mod::Math rewind_src_dest_cr_next_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = fidelity_increment}};
            hal_lib::addr_mod::set<hal::AddressModifier::AddrMod5, rewind_src_dest_cr_next_fidelity>();
        }
        matmul_row_mop_set_end_of_row_addrmod<math_fidelity>();
    }
    else if (enable_linear_dst)
    {
        if constexpr (is_high_fidelity(math_fidelity))
        {
            constexpr hal_lib::addr_mod::Math rewind_src_dest_cr_next_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = 1}};
            hal_lib::addr_mod::set<hal::AddressModifier::AddrMod5, rewind_src_dest_cr_next_fidelity>();
        }
        // Full tiles above LoFi borrow ADDR_MOD_6 for this step, in the execute.
        if (!(full_tiles && is_high_fidelity(math_fidelity)))
        {
            matmul_linear_dst_set_next_tile_addrmod<math_fidelity>(linear_dst_stride, full_tiles);
        }
    }
    else
    {
        // reset all, increment fidelity if we have more fidelity phases
        constexpr hal_lib::addr_mod::Math rewind_all_next_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = fidelity_increment}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod5, rewind_all_next_fidelity>();
    }

    if constexpr (THROTTLE_LEVEL == 0)
    {
        if (full_tiles)
        {
            if constexpr (MATMUL_FULL_TILE_4_MODS<math_fidelity, ROW_MOP>)
            {
                matmul_configure_full_tile_addrmod_4_mods(transpose);
            }
            else
            {
                matmul_configure_full_tile_addrmod(transpose);
            }
            return;
        }
    }

    // MVMUL does D = B*A

    // Inner Loop --> 32/8 = 4 times for the full 32x16 face
    // DEST -- 8 rows are calculated each time
    // SRCB -- 8 rows are needed
    // SRCA -- full 16x16 gets used -- hardware will pair cols of A with rows of B
    // D[8,16] = B[8,16] * A[16,16]
    constexpr hal_lib::addr_mod::Math step_srcb_dest_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, step_srcb_dest_rows>();

    if ((is_in0_16x32 && (!is_in1_32x16)) || is_in0_32x16)
    {
        if (transpose)
        {
            // cr=16 before
            constexpr hal_lib::addr_mod::Math next_srca_face_transposed_rewind_srcb {.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
            hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_transposed_rewind_srcb>();
        }
        else
        {
            // cr=16 before
            constexpr hal_lib::addr_mod::Math next_srca_face_rewind_srcb {.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
            hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_rewind_srcb>();
        }
    }
    else
    {
        if (is_in1_32x16)
        {
            constexpr hal_lib::addr_mod::Math next_srca_face_srcb_rows_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 8}, .dest = {.cr = 1}};
            hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_srcb_rows_rewind_dest>();
        }
        else
        {
            if (transpose)
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_transposed_rewind_srcb {.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_transposed_rewind_srcb>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_rewind_srcb {.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_srca_face_rewind_srcb>();
            }
        }
    }

    if (is_in1_32x16)
    {
        // cr=16
        constexpr hal_lib::addr_mod::Math next_srca_face_srcb_rows_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 8}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_srcb_rows_rewind_dest>();
    }
    else if (is_in0_16x32 || is_in0_32x16)
    {
        if (partial_face)
        {
            if (transpose)
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_transposed_next_dest_face {.srca = {.incr = 32}, .dest = {.incr = 16}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_transposed_next_dest_face>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_next_dest_face {.srca = {.incr = 16}, .dest = {.incr = 16}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_next_dest_face>();
            }
        }
        else
        {
            if (transpose)
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_transposed_rewind_srcb {.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_transposed_rewind_srcb>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_rewind_srcb {.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_rewind_srcb>();
            }
        }
    }
    else
    {
        constexpr hal_lib::addr_mod::Math rewind_srca_next_srcb_half {.srca = {.cr = 1}, .srcb = {.incr = 32, .cr = 1}, .dest = {.incr = 8}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, rewind_srca_next_srcb_half>();
    }

    if (is_in0_16x32)
    {
        if (partial_face)
        {
            if (transpose)
            {
                // srca=16; dest.cr=1 rewinds to the active tile base (0 when cr==0, tile base under linear dest stride)
                constexpr hal_lib::addr_mod::Math next_faces_srca_cr_rewind_dest {.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 16}, .dest = {.cr = 1}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_faces_srca_cr_rewind_dest>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_faces_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 16}, .dest = {.cr = 1}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_faces_rewind_dest>();
            }
        }
        else
        {
            if (transpose)
            {
                // srca=16
                constexpr hal_lib::addr_mod::Math next_faces_set_cr_rewind_dest {
                    .srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 16, .cr = 1}, .dest = {.cr = 1}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_faces_set_cr_rewind_dest>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_faces_srcb_cr_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 16, .cr = 1}, .dest = {.cr = 1}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_faces_srcb_cr_rewind_dest>();
            }
        }
    }
    else if (is_in0_32x16)
    {
        constexpr hal_lib::addr_mod::Math rewind_srca_next_srcb_face {.srca = {.cr = 1}, .srcb = {.incr = 16, .cr = 1}, .dest = {.incr = 8}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, rewind_srca_next_srcb_face>();
    }
    else if (is_in1_32x16)
    {
        constexpr hal_lib::addr_mod::Math rewind_srca_step_srcb_next_dest_face {.srca = {.cr = 1}, .srcb = {.incr = 8}, .dest = {.incr = 16, .cr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, rewind_srca_step_srcb_next_dest_face>();
    }
    else
    {
        if (transpose)
        {
            // cr=32 before, cr+48=16 after wrapping
            constexpr hal_lib::addr_mod::Math wrap_srcb_transposed {.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
            hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, wrap_srcb_transposed>();
        }
        else
        {
            // cr=32 before, cr+48=16 after wrapping
            constexpr hal_lib::addr_mod::Math wrap_srcb {.srca = {.incr = 32, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
            hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, wrap_srcb>();
        }
    }
}

/**
 * @brief Build the matmul MOP: records the per-tile MVMUL sequence into the replay buffer and programs the MOP.
 *
 * The recorded MVMUL order depends on the in0/in1 face geometry. Depending on mode, programs:
 * - ROW_MOP: a Template 1 per-reuse-row MOP whose inner loop runs the fidelity phases and whose outer loop steps DEST.
 * - Linear-dest mode (!ROW_MOP && THROTTLE_LEVEL == 0 && @ref matmul_use_linear_dst): a Template 0 mask-driven MOP
 *   stepping DEST via @ref matmul_linear_dst_set_next_tile_addrmod's slot (LoFi/HiFi2 use mask bit 1 to release the reused source at reuse-line boundaries;
 *   HiFi3/HiFi4 use mask bit 1 for each tile's final fidelity phase).
 * - Default per-tile fallback: a Template 1 per-tile MOP whose inner loop runs the fidelity phases; for high
 *   fidelity, the end op clears the per-tile source register (SrcA when reuse_a, SrcB otherwise).
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam ROW_MOP: Build the per-reuse-row MOP of @ref matmul_runs_row_mop; the tile's last MVMUL is loop_op1 / the
 *         last-loop ops, not replayed.
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; 0 enables linear-dest Template 0 MOP eligibility.
 * @tparam Dst: Destination synchronization mode (DstSync::SyncHalf or DstSync::SyncFull); gates linear-dest policy.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 * @param transpose: True to transpose in1 faces, as given to @ref matmul_configure_addrmod; it selects the MVMUL order of the
 *        row MOP above LoFi.
 */
template <MathFidelity math_fidelity, bool ROW_MOP, int THROTTLE_LEVEL = 0, DstSync Dst = DstSync::SyncHalf>
inline void matmul_configure_mop(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false,
    const bool transpose               = false)
{
    // in0 - loaded to SrcB
    // in1 - loaded to SrcA
    // Unpacker will always load faces in f0,f1,f2,f3 order
    // if in1 is transposed then faces 1&2 need to be swapped during read
    // by changing address increment amount via addr_mods
    // Col major layout in dest only impacts destination address increment
    // if col major layout faces are ordered as f0,f2,f1,f3
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);

    const bool reuse_a        = ct_dim >= rt_dim;
    const std::uint32_t t_dim = reuse_a ? rt_dim : ct_dim;

    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool full_tiles   = matmul_full_tiles(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

    const std::uint32_t dest_tile_stride = (reuse_a ? 1 : ct_dim) << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
    const bool enable_linear_dst         = matmul_use_linear_dst<math_fidelity, THROTTLE_LEVEL, ROW_MOP, Dst>(
        ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, dest_tile_stride, ckernel::math::src_zero_flag_srca_fmt);
    const bool omit_last_mvmul = ROW_MOP || (enable_linear_dst && high_fidelity);

    // With ROW_MOP or high-fidelity enable_linear_dst, the tile's last MVMUL is issued by the MOP itself, not replayed
    const std::uint32_t replay_buf_len = (full_tiles ? 16 : ((is_in0_16x32 && (is_in1_32x16 || partial_face)) ? 4 : 8)) - (omit_last_mvmul ? 1 : 0);

    const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, replay_buf_len};
    hal::replay::record(
        replay_range,
        // Lambda function to load reply buffer
        [omit_last_mvmul, enable_linear_dst, reuse_a, partial_face, is_in1_32x16, is_in0_16x32, is_in0_32x16, t_dim, full_tiles, transpose]
        {
            if (full_tiles)
            {
                if constexpr (MATMUL_FULL_TILE_4_MODS<math_fidelity, ROW_MOP>)
                {
                    matmul_full_tile_mvmuls_4_mods(transpose);
                }
                else
                {
                    matmul_full_tile_mvmuls();
                }
            }
            else if (is_in1_32x16)
            {
                if (is_in0_16x32)
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0 // srca+=16,  srcb+=8,  dest=0
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A1 // srca=srca, srcb+=8,  dest=+8, bias=1
                }
                else
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0 // srca+=16,  srcb+=8,  dest=0
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A1 // srca=srca, srcb+=8,  dest=+8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B1A1 // srca=0,    srcb+=8,  dest=16 (addr_mod_4), bias=0

                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A0 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B2A0 // srca+=16,  srcb+=8,  dest=16
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A1 // srca=srca, srcb+=8,  dest+=8
                }
            }
            else if (is_in0_16x32 || is_in0_32x16)
            {
                if (partial_face)
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A0 // srca+=16,  srcb=0,   dest=+16
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B0A1 // srca+=16,  srcb+=16,  dest=0 (addr_mod_4), bias=0
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B1A2 // srca+=16,  srcb=0,  dest=+16
                }
                else
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A0 // srca+=16,  srcb=0,   dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A1 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B0A1 // srca+=16/=0,  srcb=16,  dest=0/+=8 (addr_mod_4), bias=0 // srca=0
                                                                             // dest+=8 if in0_32x16

                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A2 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B1A2 // srca+=16,  srcb=16,  dest+=8/24 // dest+=24 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A3 // srca=srca, srcb+=8,  dest+=8
                }
            }
            else // in1 16x32
            {
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0 // srca+=16/32, srcb=0, dest+=8  // srca+=32 if transposed
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A1 // srca=srca, srcb+=8,  dest+=8  // A1 -> A2 if transposed
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A1 // srca=0,    srcb=32,  dest+=8  // A1 -> A2 if transposed

                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A0 // srca=srca, srcb+=8,  dest+=8
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B2A0 // srca+=16/32, srcb=0, dest+=8 // srca+=32 if transposed
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A1 // srca=srca, srcb+=8,  dest+=8 // A1 -> A2 if transposed
            }

            // With ROW_MOP or high-fidelity enable_linear_dst, the tile's last MVMUL is issued by the MOP, not replayed
            if (!omit_last_mvmul)
            {
                if constexpr (high_fidelity)
                {
                    matmul_last_mvmul<hal::fpu::SourceRelease::None>(full_tiles);
                }
                else if (enable_linear_dst && !full_tiles) // full tiles step DEST in addr_mod_5, below
                {
                    if (reuse_a)
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::SrcA>();
                    }
                    else
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::SrcB>();
                    }
                }
                else if (reuse_a)
                {
                    matmul_last_mvmul<hal::fpu::SourceRelease::SrcA>(full_tiles);
                }
                else
                {
                    matmul_last_mvmul<hal::fpu::SourceRelease::SrcB>(full_tiles);
                }
            }
        });

    // TODO: can we commonize this?
    constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;

    const std::uint32_t replay_op = hal::replay::get_operation(replay_range);

    if constexpr (ROW_MOP)
    {
        constexpr std::uint16_t last_row =
            MATMUL_FULL_TILE_4_MODS<math_fidelity, ROW_MOP> ? MATMUL_FULL_TILE_4_MODS_LAST_DEST_ROW : MATMUL_FULL_TILE_LAST_DEST_ROW; // (full tiles only)
        // Outer loop: the tiles of the reuse row. Inner loop: their fidelity phases, each ending in the tile's last MVMUL
        // (reset srca/srcb, dest to the tile base, increment phase: addr_mod_5).
        const std::uint32_t row_tiles = reuse_a ? ct_dim : rt_dim;
        // Last MVMUL of a tile's last phase: clear the per-tile source, reset srca/srcb/fidelity, dest to the next tile (addr_mod_6).
        // Stored for a single-tile row too; the MOP never issues it there.
        const std::uint32_t last_phase_op = reuse_a ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA, last_row>
                                                    : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB, last_row>;
        // Last MVMUL of the row's last tile: also release the reused source and reset all counters to the block base
        // (MATMUL_ROW_MOP_END_OF_ROW_MOD), replacing the per-tile path's end-of-row SETRWC.
        hal::mop::program(
            hal::mop::loop(
                row_tiles,
                hal::mop::loop(inner_loops, replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::None, last_row>))
                .patch(hal::mop::last_inner, last_phase_op)
                .patch(hal::mop::last_outer, hal_lib::matmul_mvmul_op<MATMUL_ROW_MOP_END_OF_ROW_MOD<math_fidelity>, hal::fpu::SourceRelease::Both, last_row>));
        return;
    }

    if constexpr ((THROTTLE_LEVEL == 0) && !ROW_MOP)
    {
        if (enable_linear_dst)
        {
            constexpr auto full_step_mod          = MATMUL_LINEAR_DST_FULL_TILE_STEP_MOD<math_fidelity>;
            constexpr std::uint16_t full_last_row = MATMUL_FULL_TILE_LAST_DEST_ROW;
            const std::uint32_t tile_release_op   = full_tiles
                                                        ? (reuse_a ? hal_lib::matmul_mvmul_op<full_step_mod, hal::fpu::SourceRelease::SrcA, full_last_row>
                                                                   : hal_lib::matmul_mvmul_op<full_step_mod, hal::fpu::SourceRelease::SrcB, full_last_row>)
                                                        : (reuse_a ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::SrcA>
                                                                   : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::SrcB>);
            const std::uint32_t phase_end_op      = full_tiles
                                                        ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::None, full_last_row>
                                                        : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>;

            if constexpr (math_fidelity == MathFidelity::LoFi)
            {
                // Bit 0: one full tile (replay ends in an MVMUL that steps DEST and releases SrcA/SrcB).
                // Bit 1: end of reuse line (releases reused source 1 cycle after per-tile source).
                const std::uint32_t row_release_op = reuse_a ? hal_lib::matmul_reset_ab_f_release<hal::counters::rwc::Src::B>.operation()
                                                             : hal_lib::matmul_reset_ab_f_release<hal::counters::rwc::Src::A>.operation();
                hal::mop::program(hal::mop::foreach_mask_bit(hal::mop::if_clear(replay_op), hal::mop::otherwise(row_release_op)));
                return;
            }
            else if constexpr (math_fidelity == MathFidelity::HiFi2)
            {
                const std::uint32_t row_release_op = reuse_a ? hal_lib::matmul_reset_ab_f_release<hal::counters::rwc::Src::B>.operation()
                                                             : hal_lib::matmul_reset_ab_f_release<hal::counters::rwc::Src::A>.operation();
                hal::mop::program(
                    hal::mop::foreach_mask_bit(hal::mop::if_clear(replay_op, phase_end_op, replay_op, tile_release_op), hal::mop::otherwise(row_release_op)));
                return;
            }
            else
            {
                // HiFi3 (HIFI3_LAST_PHASE_MASK, 5 tiles/call) and HiFi4 (HIFI4_LAST_PHASE_MASK, 4 tiles/call).
                hal::mop::program(hal::mop::foreach_mask_bit(hal::mop::if_clear(replay_op, phase_end_op), hal::mop::otherwise(replay_op, tile_release_op)));
                return;
            }
        }
    }

    if constexpr (high_fidelity)
    {
        const std::uint32_t end_op = reuse_a ? hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>.operation()
                                             : hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::B>.operation();
        hal::mop::program(hal::mop::loop(1 /* outer loop */, hal::mop::loop(inner_loops, replay_op), end_op));
    }
    else
    {
        hal::mop::program(hal::mop::loop(1 /* outer loop */, hal::mop::loop(inner_loops, replay_op)));
    }
}

/**
 * @brief Emit one throttled MVMUL sequence for a full 32x32 tile, interleaving NOPs to cap matmul throughput.
 *
 * Each Level specialization (1..5) uses a different NOP-to-MVMUL ratio, yielding progressively lower throughput
 * (Level 1 ~73% of max down to Level 5 ~33%).
 *
 * @tparam Level: Throttle level, values = <1/2/3/4/5>
 */
template <int Level>
void run_throttled_sequence();

template <>
void run_throttled_sequence<1>()
{
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
}

template <>
void run_throttled_sequence<2>()
{
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
}

template <>
void run_throttled_sequence<3>()
{
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
}

template <>
void run_throttled_sequence<4>()
{
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal::nop::thread();
}

template <>
void run_throttled_sequence<5>()
{
    hal::nop::thread();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>();
    hal::nop::thread();
    hal::nop::thread();
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>();
    hal::nop::thread();
    hal::nop::thread();
}

/**
 * @brief Whether the throttled MOP needs the execute path to issue one MOP run per fidelity phase.
 *
 * Above throttle level 3 at high fidelity, the throttled MOP covers a single fidelity phase, so
 * @ref _llk_math_matmul_ drives the phases itself; the unthrottled MOP walks them in its own inner
 * loop. The execute path applies this only while @ref ckernel::math::matmul_mop_throttle_level is non-zero.
 *
 * @tparam math_fidelity: Math fidelity the matmul is configured for.
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level.
 * @return True when the throttled MOP runs once per fidelity phase.
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL>
inline constexpr bool matmul_throttle_drives_phases()
{
    return (THROTTLE_LEVEL > 3) && is_high_fidelity(math_fidelity);
}

namespace ckernel::math
{
// MOP Template 0 zmask width and per-fidelity last-phase masks for the linear-dest fast path.
inline constexpr std::uint32_t MOP_T0_MAX_ZMASK_BITS = 16;
// HiFi3: 3 phases/tile, bit set on every 3rd phase (bits 2, 5, 8, 11, 14) -> up to 5 tiles (15 bits) per MOP run.
inline constexpr std::uint32_t HIFI3_LAST_PHASE_MASK = 0x4924u;
// HiFi4: 4 phases/tile, bit set on every 4th phase (bits 3, 7, 11, 15) -> up to 4 tiles (16 bits) per MOP run.
inline constexpr std::uint32_t HIFI4_LAST_PHASE_MASK = 0x8888u;

// Throttle level of the MOP the last _llk_math_matmul_init_ programmed; 0 when it programmed the unthrottled MOP.
// Only that init programs the matmul MOP, so an op that reprograms the MOP needs a fresh init before _llk_math_matmul_.
static std::uint32_t matmul_mop_throttle_level = 0;
// True when the last _llk_math_matmul_init_ programmed the linear-dest Template 0 MOP.
static bool matmul_linear_dst_stride = false;
// Whether that init was for full 32x32 tiles, which selects the address mod of the DEST step.
static bool matmul_linear_dst_full_tiles = false;
// Reuse direction (ct_dim >= rt_dim) baked into the linear-dest MOP by the last _llk_math_matmul_init_.
static bool matmul_linear_dst_reuse_a = true;
// Column count currently reflected in the address mod's DEST stride for !reuse_a linear-dest calls; refreshed if ct_dim changes.
static std::uint32_t matmul_linear_dst_ct_dim = 1;
} // namespace ckernel::math

/**
 * @brief Whether the matmul runs one MOP per reuse row rather than one per tile.
 *
 * True iff the caller asked for the row MOP and THROTTLE_LEVEL is 0 (throttling owns the MOP and hal::AddressModifier::AddrMod6). The row
 * MOP runs the same MVMULs into the same DEST rows as the per-tile MOP, so results are bit-identical. Full 32x32 tiles
 * only, and every execute must pass the init's ct_dim and rt_dim (checked under LLK asserts). See
 * @ref matmul_configure_mop and @ref matmul_configure_addrmod for the loop structure and address mods. Single source
 * of truth for the init and execute sides.
 *
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level.
 * @tparam ROW_MOP: Whether the caller asked for the row MOP.
 * @return True when init builds, and execute runs, the row MOP.
 */
template <int THROTTLE_LEVEL, bool ROW_MOP>
inline constexpr bool matmul_runs_row_mop()
{
    return ROW_MOP && (THROTTLE_LEVEL == 0);
}

/**
 * @brief Build the throttled matmul MOP, inserting NOPs between MVMULs to cap compute throughput.
 *
 * Records a per-level @ref run_throttled_sequence into the replay buffer and wraps it in a ckernel_template.
 * Each THROTTLE_LEVEL caps throughput at a fixed fraction of max: 1 -> 73%, 2 -> 67%, 3 -> 50%, 4 -> 40%, 5 -> 33%.
 * Only supported for full 32x32 tiles (asserts on partial faces or smaller tiles).
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Throttle level, values = <1/2/3/4/5>
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL>
inline void matmul_configure_mop_throttled(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    // in0 - loaded to SrcB
    // in1 - loaded to SrcA
    // Unpacker will always load faces in f0,f1,f2,f3 order
    // if in1 is transposed then faces 1&2 need to be swapped during read
    // by changing address increment amount via addr_mods
    // Col major layout in dest only impacts destination address increment
    // if col major layout faces are ordered as f0,f2,f1,f3
    constexpr bool high_fidelity = is_high_fidelity(math_fidelity);
    static_assert((THROTTLE_LEVEL > 0) && (THROTTLE_LEVEL <= 5), "MM throttling only enabled for THROTTLE_LEVEL={1,2,3,4,5}");
    LLK_ASSERT(
        matmul_full_tiles(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face), "MM throttling only enabled for full 32x32 tile size");

    const bool reuse_a = ct_dim >= rt_dim;

    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);

    constexpr std::uint32_t replay_buff_len_throttle = (THROTTLE_LEVEL > 3) ? (1 + THROTTLE_LEVEL * 2) : ((THROTTLE_LEVEL > 1) ? (3 + THROTTLE_LEVEL * 4) : 10);
    const std::uint32_t replay_buf_len =
        (is_in0_16x32 && is_in1_32x16) ? 4
                                       : ((is_in0_16x32 || is_in1_32x16 || is_in0_32x16 || is_in1_16x32) ? (partial_face ? 4 : 8) : replay_buff_len_throttle);

    const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, replay_buf_len};
    hal::replay::record(
        replay_range,
        // Lambda function to load reply buffer
        [is_in1_32x16, is_in1_16x32, is_in0_32x16, is_in0_16x32]
        {
            if (!is_in1_32x16 && !is_in1_16x32 && !is_in0_32x16 && !is_in0_16x32)
            {
                run_throttled_sequence<THROTTLE_LEVEL>();
            }
        });

    constexpr std::uint32_t outer_loops                = (THROTTLE_LEVEL > 3) ? 2 : (high_fidelity ? to_underlying(math_fidelity) : 1);
    const std::uint32_t inner_loops                    = (!is_in1_16x32) ? 2 : 1;
    constexpr hal::AddressModifier addr_mod_inner_loop = (THROTTLE_LEVEL > 3) ? hal::AddressModifier::AddrMod2 : hal::AddressModifier::AddrMod4;
    auto mop =
        hal::mop::loop(outer_loops, hal::mop::loop(inner_loops, hal::replay::get_operation(replay_range), hal_lib::matmul_mvmul_op<addr_mod_inner_loop>));

    if (!is_in1_32x16 && !is_in1_16x32 && !is_in0_32x16 && !is_in0_16x32)
    {
        if constexpr (high_fidelity && THROTTLE_LEVEL > 3)
        {
            mop = mop.patch(hal::mop::last_inner, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod4>)
                      .patch(hal::mop::last_outer, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>);
        }
        else if constexpr (high_fidelity)
        {
            mop = mop.patch(hal::mop::last_inner, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>)
                      .patch(
                          hal::mop::last_outer,
                          reuse_a ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA>
                                  : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB>);
        }
        else
        {
            if constexpr (THROTTLE_LEVEL > 3)
            {
                mop = mop.patch(hal::mop::last_inner, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod4>);
            }
            mop = mop.patch(
                hal::mop::last_outer,
                reuse_a ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcA>
                        : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcB>);
        }
    }

    hal::mop::program(mop);
}

/**
 * @brief Configure the math (FPU/matrix engine) thread for a matmul: programs address mods and the MVMUL MOP.
 *
 * Computes D = in0 * in1, where in0 is loaded to SrcB and in1 to SrcA. When THROTTLE_LEVEL > 0, builds the
 * throttled MOP variant that inserts NOPs between MVMULs to cap matmul throughput -- except where
 * @ref matmul_full_tiles is false and the fallback below applies.
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; 0 disables throttling, valid throttled range is {1,2,3,4,5}.
 *         Init records the MOP it programmed in @ref ckernel::math::matmul_mop_throttle_level.
 * @tparam ROW_MOP: Build the row MOP of @ref matmul_runs_row_mop (ignored when THROTTLE_LEVEL > 0).
 * @tparam Dst: Destination synchronization mode (DstSync::SyncHalf or DstSync::SyncFull); gates the linear-dest
 *         Template 0 MOP policy in @ref matmul_use_linear_dst.
 * @param in0_tensor_shape: Tile shape of in0 (loaded to SrcB). in0 faces shorter than 16 rows (1/2/4/8x32 tiles)
 *        use the partial-face MVMUL sequence.
 * @param in1_tensor_shape: Tile shape of in1 (loaded to SrcA).
 * @param transpose: Non-zero to transpose in1 faces during the multiply.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @note Asserts the in0 x in1 pair with @ref matmul_supports_tensor_shapes (when LLK asserts are on).
 * @note On the unpack thread, pair with @ref _llk_unpack_AB_matmul_init_ which feeds SrcA/SrcB.
 * @note @ref _llk_math_matmul_ runs the configured matmul with matching template args (with the row MOP, also this
 *       init's ct_dim and rt_dim).
 * @note Establishes the operand-driven DEFAULT Src zero-substitution state; @ref
 *       _llk_math_matmul_ asserts this precondition under LLK asserts, so a prior op that left PRESERVE
 *       must be followed by this init (or a format-changing reconfig) before the matmul.
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool ROW_MOP = false, DstSync Dst = DstSync::SyncHalf>
inline void _llk_math_matmul_init_(
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const std::uint32_t transpose               = 0,
    const std::uint32_t ct_dim                  = 1,
    const std::uint32_t rt_dim                  = 1)
{
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_matmul_init_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_matmul_init_", in1_tensor_shape);
    LLK_ASSERT(matmul_supports_tensor_shapes(in0_tensor_shape, in1_tensor_shape), "matmul does not support this in0 x in1 tile-shape pair");
    const std::uint32_t in0_tile_r_dim = in0_tensor_shape.total_row_dim();
    const std::uint32_t in0_tile_c_dim = in0_tensor_shape.total_col_dim();
    const std::uint32_t in1_tile_r_dim = in1_tensor_shape.total_row_dim();
    const std::uint32_t in1_tile_c_dim = in1_tensor_shape.total_col_dim();
    const bool partial_face            = in0_tensor_shape.face_r_dim < FACE_R_DIM;

    // in1=32x16 NOT supported with transpose (no addr_mod handling)
    LLK_ASSERT(!(transpose && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == FACE_C_DIM)), "Transpose with input 1 dimensions 32x16 not supported");
    // in1=16x32 with transpose: K is in1 columns, so the pair passes matmul_supports_tensor_shapes, but the addr mods
    // step SrcA by 32 rows past the 16 the tile fills (stale SrcA, silently wrong)
    LLK_ASSERT(!(transpose && (in1_tile_r_dim == FACE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM)), "Transpose with input 1 dimensions 16x32 not supported");

    constexpr bool row_mop = matmul_runs_row_mop<THROTTLE_LEVEL, ROW_MOP>();
    if constexpr (row_mop)
    {
        // The row MOP holds the tile's base row in the DEST CR, which the tiny-tile sequences do not all address relative to
        LLK_ASSERT(
            matmul_full_tiles(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face),
            "The matmul row MOP only supports full 32x32 tiles");
        LLK_ASSERT_BLOCK(llk_assert_matmul_row_mop_ct_dim = ct_dim);
        LLK_ASSERT_BLOCK(llk_assert_matmul_row_mop_rt_dim = rt_dim);
    }

    const bool reuse_a                   = ct_dim >= rt_dim;
    const std::uint32_t dest_tile_stride = (reuse_a ? 1 : ct_dim) << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
    const bool enable_linear_dst         = matmul_use_linear_dst<math_fidelity, THROTTLE_LEVEL, ROW_MOP, Dst>(
        ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, dest_tile_stride, ckernel::math::src_zero_flag_srca_fmt);

    ckernel::math::matmul_linear_dst_stride  = enable_linear_dst;
    ckernel::math::matmul_linear_dst_reuse_a = reuse_a;
    ckernel::math::matmul_linear_dst_ct_dim  = ct_dim;
    ckernel::math::matmul_linear_dst_full_tiles = matmul_full_tiles(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

    matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, row_mop>(
        transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, enable_linear_dst ? dest_tile_stride : 0);

    // The throttled replay sequence is written for full 32x32 tiles and wedges the math thread on any
    // other geometry; throttling is only a throughput cap, so those tiles take the unthrottled MOP.
    if constexpr (THROTTLE_LEVEL > 0)
    {
        if (matmul_full_tiles(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
        {
            matmul_configure_mop_throttled<math_fidelity, THROTTLE_LEVEL>(
                ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = THROTTLE_LEVEL;
        }
        else
        {
            matmul_configure_mop<math_fidelity, false /*ROW_MOP*/, THROTTLE_LEVEL, Dst>(
                ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = 0;
        }
    }
    else
    {
        matmul_configure_mop<math_fidelity, row_mop, THROTTLE_LEVEL, Dst>(
            ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, transpose);
        math::matmul_mop_throttle_level = 0;
    }
    hal_lib::reset_counters_abd_f();

    // Matmul never sets the Src zero-substitution flag itself, so
    // re-establish the operand-driven DEFAULT here. A preceding copy_init/datacopy op may have left the flag in
    // PRESERVE. Relying on a reconfig_data_format to clear it is not enough: the metal wrapper
    // llk_math_reconfig_data_format_srca(old, new) skips the LLK reconfig entirely when old == new format, so on a
    // same-format reconfig the reset never runs. Without this line MVMUL would inherit a stale keep-denormals flag
    // (denormal Src results differ). Mirrors what reduce/transpose/datacopy inits already do.
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Uninitialize/cleanup after matmul operations, restoring any modified state to defaults.
 *
 * @note Reverses @ref _llk_math_matmul_init_; currently a no-op since all state is transient.
 */
inline void _llk_math_matmul_uninit_()
{
    // No state to restore - all states are transient or default
}

/**
 * @brief Perform a matmul block, accumulating in0 * in1 into the destination register.
 *
 * Iterates over the output block reusing SrcA or SrcB (whichever dimension is larger) to minimize reloads,
 * clearing the reused source register at the end of each reuse row.
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; must match the value used at init.
 * @tparam ROW_MOP: Whether init built the row MOP; must match the value used at init.
 * @param dst_index: Base tile index into the destination register for the output block.
 * @param ct_dim: Number of column tiles in the output block.
 * @param rt_dim: Number of row tiles in the output block.
 * @param k_steps: Number of consecutive inner-dimension (K) steps to accumulate into the same output block, one
 *        unpacked in0/in1 set (one @ref _llk_unpack_AB_matmul_ call) per step. Equivalent to k_steps calls with
 *        k_steps = 1; with the row MOP and a single reuse row the DEST offset is then written once for all steps.
 * @note Call @ref _llk_math_matmul_init_ with matching template args before this
 *       function, and @ref _llk_math_matmul_uninit_ after it to restore modified state. With the row MOP,
 *       ct_dim and rt_dim must also match the init. When THROTTLE_LEVEL == 0 and ROW_MOP is false and init
 *       enabled @ref ckernel::math::matmul_linear_dst_stride, runs the linear-dest Template 0 fast path (reuse
 *       direction ct_dim >= rt_dim must match init, checked under LLK asserts).
 * @note With the row MOP, the throttled MOP or the linear-dest MOP of full tiles above LoFi, programs ADDR_MOD_6 at entry
 *       and restores its invariant before returning, so SFPU ops can follow in the same kernel.
 * @note On the unpack thread, @ref _llk_unpack_AB_matmul_ must feed the operand tiles into SrcA/SrcB.
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool ROW_MOP = false>
inline void _llk_math_matmul_(std::uint32_t dst_index, const std::uint32_t ct_dim = 1, const std::uint32_t rt_dim = 1, const std::uint32_t k_steps = 1)
{
    // Zero-flag leak guard. MVMUL reads ALU_ACC_CTRL_Zero_Flag_disabled_src, which for
    // denormal Src operands changes the result (flush vs keep — measured on WH n150 / BH p150b). Matmul is
    // a "runs-in-DEFAULT" op: it never sets the flag itself and relies on hw_configure / a format-changing
    // reconfig having established the format-driven DEFAULT. If a prior copy_init/datacopy op left the flag in
    // PRESERVE and no format-changing reconfig ran before this matmul, MVMUL silently
    // keeps denormals. This assert catches exactly that leak (fires only under LLK asserts).
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "matmul: Src zero-substitution flag does not hold the operand-driven value — a prior op (copy_init/datacopy) left "
        "a keep flag before MVMUL without a format-changing reconfig; denormal Src results will differ");

    if constexpr (THROTTLE_LEVEL)
    {
        // The throttled MOP's last MVMUL resets all counters, including fidelity, through ADDR_MOD_6.
        constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity>();
    }

    const bool reuse_a          = ct_dim >= rt_dim;
    const std::uint32_t t_dim   = reuse_a ? rt_dim : ct_dim;
    const std::uint32_t rut_dim = reuse_a ? ct_dim : rt_dim; // reuse-dim

    LLK_ASSERT(
        (math::matmul_mop_throttle_level == 0) || (math::matmul_mop_throttle_level == static_cast<std::uint32_t>(THROTTLE_LEVEL)),
        "matmul: THROTTLE_LEVEL differs from the throttled MOP _llk_math_matmul_init_ programmed");
    // The unthrottled MOP walks the fidelity phases itself; drive them here only while the throttled MOP is live.
    const bool drive_phases = matmul_throttle_drives_phases<math_fidelity, THROTTLE_LEVEL>() && (math::matmul_mop_throttle_level != 0);

    if constexpr (matmul_runs_row_mop<THROTTLE_LEVEL, ROW_MOP>())
    {
        LLK_ASSERT(
            ct_dim == llk_assert_matmul_row_mop_ct_dim && rt_dim == llk_assert_matmul_row_mop_rt_dim,
            "matmul row MOP: ct_dim / rt_dim must match the init's, which set the MOP's tile count");
        matmul_row_mop_set_next_tile_addrmod(ct_dim, rt_dim);
        // One MOP run per reuse row: it steps DEST from tile to tile, clears both sources and leaves every counter
        // reset at the block base, so consecutive runs need only the row's DEST offset
        if (t_dim == 1)
        {
            // A single reuse row: every K step accumulates into the same DEST tiles, so the offset is written once
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
            for (std::uint32_t k = 0; k < k_steps; k++)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            }
        }
        else
        {
            for (std::uint32_t k = 0; k < k_steps; k++)
            {
                for (std::uint32_t t = 0; t < t_dim; t++)
                {
                    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + (reuse_a ? ct_dim * t : t));
                    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                }
            }
        }
        // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
        hal_lib::addr_mod::restore_addr_mod6();
        return;
    }

    if constexpr ((THROTTLE_LEVEL == 0) && !ROW_MOP)
    {
        if (!drive_phases && math::matmul_linear_dst_stride)
        {
            LLK_ASSERT(reuse_a == math::matmul_linear_dst_reuse_a, "matmul: reuse direction (ct_dim >= rt_dim) must match _llk_math_matmul_init_");
            if (t_dim == 0 || rut_dim == 0)
            {
                return;
            }
            const std::uint32_t dest_tile_stride = (reuse_a ? 1 : ct_dim) << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
            // Full tiles above LoFi borrow ADDR_MOD_6 for the DEST step; it is restored before returning.
            const bool borrow_addr_mod6 = is_high_fidelity(math_fidelity) && math::matmul_linear_dst_full_tiles;
            if (borrow_addr_mod6 || (!reuse_a && (ct_dim != math::matmul_linear_dst_ct_dim)))
            {
                matmul_linear_dst_set_next_tile_addrmod<math_fidelity>(dest_tile_stride, math::matmul_linear_dst_full_tiles);
                math::matmul_linear_dst_ct_dim = ct_dim;
            }

            const bool contiguous_block = reuse_a || (t_dim == 1);

            if constexpr (math_fidelity == MathFidelity::LoFi || math_fidelity == MathFidelity::HiFi2)
            {
                if (contiguous_block)
                {
                    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
                    const std::uint32_t count = t_dim * rut_dim + (t_dim - 1);
                    if (count <= math::MOP_T0_MAX_ZMASK_BITS)
                    {
                        std::uint32_t mask = 0;
                        if (t_dim > 1)
                        {
                            for (std::uint32_t r = 0; r < t_dim - 1; r++)
                            {
                                mask |= (1u << ((r + 1) * (rut_dim + 1) - 1));
                            }
                        }
                        for (std::uint32_t k = 0; k < k_steps; k++)
                        {
                            hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(count /*count*/, mask /*mask*/);
                            if (reuse_a)
                            {
                                hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::B>>();
                            }
                            else
                            {
                                hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>>();
                            }
                        }
                    }
                    else
                    {
                        for (std::uint32_t k = 0; k < k_steps; k++)
                        {
                            for (std::uint32_t t = 0; t < t_dim; t++)
                            {
                                std::uint32_t rem = rut_dim;
                                while (rem > 0)
                                {
                                    const std::uint32_t chunk = rem > math::MOP_T0_MAX_ZMASK_BITS ? math::MOP_T0_MAX_ZMASK_BITS : rem;
                                    hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(chunk /*count*/, 0 /*mask*/);
                                    rem -= chunk;
                                }
                                if (t < t_dim - 1)
                                {
                                    hal::counters::rwc::set<hal_lib::matmul_reset_ab_f_release<hal::counters::rwc::Src::B>>();
                                }
                            }
                            if (reuse_a)
                            {
                                hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::B>>();
                            }
                            else
                            {
                                hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>>();
                            }
                        }
                    }
                }
                else
                {
                    for (std::uint32_t k = 0; k < k_steps; k++)
                    {
                        for (std::uint32_t t = 0; t < t_dim; t++)
                        {
                            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + t);
                            std::uint32_t rem = rut_dim;
                            while (rem > 0)
                            {
                                const std::uint32_t chunk = rem > math::MOP_T0_MAX_ZMASK_BITS ? math::MOP_T0_MAX_ZMASK_BITS : rem;
                                hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(chunk /*count*/, 0 /*mask*/);
                                rem -= chunk;
                            }
                            hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>>();
                        }
                    }
                }
                if (borrow_addr_mod6)
                {
                    hal_lib::addr_mod::restore_addr_mod6();
                }
                return;
            }
            else
            {
                constexpr std::uint32_t phases          = to_underlying(math_fidelity);
                constexpr std::uint32_t max_chunk_tiles = math::MOP_T0_MAX_ZMASK_BITS / phases;
                constexpr std::uint32_t phase_mask      = (math_fidelity == MathFidelity::HiFi3) ? math::HIFI3_LAST_PHASE_MASK : math::HIFI4_LAST_PHASE_MASK;

                if (contiguous_block)
                {
                    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
                    for (std::uint32_t k = 0; k < k_steps; k++)
                    {
                        for (std::uint32_t t = 0; t < t_dim; t++)
                        {
                            for (std::uint32_t rut = 0; rut < rut_dim; rut += max_chunk_tiles)
                            {
                                const std::uint32_t chunk_tiles = (rut_dim - rut > max_chunk_tiles) ? max_chunk_tiles : (rut_dim - rut);
                                hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(
                                    phases * chunk_tiles /*count*/, phase_mask /*mask*/);
                            }
                            if (t < t_dim - 1)
                            {
                                hal::counters::rwc::set<hal_lib::matmul_reset_ab_f_release<hal::counters::rwc::Src::B>>();
                            }
                            else if (reuse_a)
                            {
                                hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::B>>();
                            }
                            else
                            {
                                hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>>();
                            }
                        }
                    }
                }
                else
                {
                    for (std::uint32_t k = 0; k < k_steps; k++)
                    {
                        for (std::uint32_t t = 0; t < t_dim; t++)
                        {
                            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + t);
                            for (std::uint32_t rut = 0; rut < rut_dim; rut += max_chunk_tiles)
                            {
                                const std::uint32_t chunk_tiles = (rut_dim - rut > max_chunk_tiles) ? max_chunk_tiles : (rut_dim - rut);
                                hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(
                                    phases * chunk_tiles /*count*/, phase_mask /*mask*/);
                            }
                            hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>>();
                        }
                    }
                }
                if (borrow_addr_mod6)
                {
                    hal_lib::addr_mod::restore_addr_mod6();
                }
                return;
            }
        }
    }

    // Emits nothing. Keeps the compiler from merging the loop below with the linear-dest path above, which changes the
    // loop's issue timing: LoFi SyncHalf blocks of 1x2 and 2x2 tiles take 5-7% more cycles without it.
    asm volatile("" ::: "memory");

    LLK_ASSERT(
        !math::matmul_linear_dst_stride, "matmul: _llk_math_matmul_init_ programmed the linear-dest Template 0 MOP; THROTTLE_LEVEL / ROW_MOP must match init");

    for (std::uint32_t k = 0; k < k_steps; k++)
    {
        for (std::uint32_t t = 0; t < t_dim; t++)
        {
            for (std::uint32_t rut = 0; rut < rut_dim; rut++)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + (reuse_a ? ct_dim * t + rut : t + rut * ct_dim));

                if (drive_phases)
                {
                    for (std::uint32_t phase = 0; phase < to_underlying(math_fidelity); phase++)
                    {
                        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                    }
                    if (reuse_a)
                    {
                        hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>>();
                    }
                    else
                    {
                        hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::B>>();
                    }
                }
                else
                {
                    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                }

                // Clear srcB or srcA at end of reuse (once per u block row)
                if (rut == (rut_dim - 1))
                {
                    if (reuse_a)
                    {
                        hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::B>>();
                    }
                    else
                    {
                        hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>>();
                    }
                }
            }
        }
    }

    if constexpr (THROTTLE_LEVEL)
    {
        // Restore the ADDR_MOD_6 invariant (dest += 2) for the next op.
        hal_lib::addr_mod::restore_addr_mod6();
    }
}
