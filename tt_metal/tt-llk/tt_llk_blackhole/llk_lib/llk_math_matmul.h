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

} // namespace hal_lib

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
 * @brief Whether the throttled full-tile matmul (THROTTLE_LEVEL 1..5) runs the operand-move-minimizing order.
 *
 * True by default. Define ENERGY_C05_OLD_THROTTLE_ORDER to build main's order instead, for A/B measurements.
 * Both orders run the same MVMULs with the same NOPs between them and give bit-identical results.
 */
#ifdef ENERGY_C05_OLD_THROTTLE_ORDER
inline constexpr bool MATMUL_THROTTLED_GRAY_ORDER = false;
#else
inline constexpr bool MATMUL_THROTTLED_GRAY_ORDER = true;
#endif

/**
 * @brief Address mods 0 to 4 of the throttled order above level 3, which replays 3 MVMULs a quarter tile.
 *
 * A quarter is one 8-row SrcB block of each in0 row face (B0 and B2, or B1 and B3) times both SrcA column faces:
 * B0A0, B0A1, B2A1, B2A0. The MVMULs' own offsets address DEST, and the DEST counter steps 8 rows to the next quarter.
 * Mods 0, 1 and 2 are those of @ref matmul_configure_full_tile_addrmod; 3 ends a quarter, 4 ends a half of the inner
 * dimension (srca to A2, srcb to B1, DEST back to CR). SrcA holds A0 A1 A2 A3, or A0 A2 A1 A3 if transposed.
 */
inline void matmul_configure_full_tile_addrmod_throttled_quarters(const bool transpose)
{
    constexpr hal_lib::addr_mod::Math other_srcb_face {.srcb = {.incr = 32}};
    constexpr hal_lib::addr_mod::Math next_quarter {.srcb = {.incr = 40}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, other_srcb_face>();
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod3, next_quarter>();
    if (transpose)
    {
        constexpr hal_lib::addr_mod::Math other_srca_column_face {.srca = {.incr = 32}};
        constexpr hal_lib::addr_mod::Math next_half {.srca = {.incr = 16}, .srcb = {.incr = 40}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, other_srca_column_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, other_srca_column_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_half>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Math next_srca_face {.srca = {.incr = 16}};
        constexpr hal_lib::addr_mod::Math previous_srca_face {.srca = {.incr = 48}};
        constexpr hal_lib::addr_mod::Math next_half {.srca = {.incr = 32}, .srcb = {.incr = 40}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_srca_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, previous_srca_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_half>();
    }
}

/**
 * @brief Address mod of the throttled MOP's inner loop op: the MVMUL after the first replay of each inner loop.
 * Levels 1-3 replay half a tile, so it crosses to the second half of the inner dimension; levels 4-5 replay a quarter.
 */
template <int THROTTLE_LEVEL>
inline constexpr hal::AddressModifier MATMUL_THROTTLED_LOOP_MOD =
    MATMUL_THROTTLED_GRAY_ORDER ? hal::AddressModifier::AddrMod3 : ((THROTTLE_LEVEL > 3) ? hal::AddressModifier::AddrMod2 : hal::AddressModifier::AddrMod4);

/** @brief Address mod of the MVMUL that ends the first half of the inner dimension above throttle level 3. */
inline constexpr hal::AddressModifier MATMUL_THROTTLED_HALF_MOD = hal::AddressModifier::AddrMod4;

/** @brief DEST row offset of the throttled MVMULs that are not replayed (loop op, half end, phase end, tile end). */
template <int THROTTLE_LEVEL>
inline constexpr std::uint16_t MATMUL_THROTTLED_LAST_DEST_ROW = MATMUL_THROTTLED_GRAY_ORDER ? ((THROTTLE_LEVEL > 3) ? 32 : MATMUL_FULL_TILE_LAST_DEST_ROW) : 0;

/**
 * @brief The I-th replayed MVMUL of a throttled full tile: 7 a half tile at levels 1-3, 3 a quarter tile at levels 4-5.
 *
 * Gray order, levels 1-3: @ref matmul_full_tile_half_mvmuls (B0A0 B0A1 B2A1 B2A0 B2A0 B2A1 B0A1, then B0A0 as the loop op).
 * Gray order, levels 4-5: B0A0 B0A1 B2A1, then B2A0 as the loop op (see @ref matmul_configure_full_tile_addrmod_throttled_quarters).
 * Main's order steps SrcB every MVMUL: B0A0 B0A0 B0A1 B0A1 B2A0 B2A0 B2A1 (B2A1), DEST through the counter.
 */
template <int THROTTLE_LEVEL, int I>
inline __attribute__((always_inline)) void matmul_throttled_mvmul()
{
    using hal::AddressModifier;
    constexpr auto keep = hal::fpu::SourceRelease::None;
    if constexpr (!MATMUL_THROTTLED_GRAY_ORDER)
    {
        constexpr AddressModifier mods[7] = {
            AddressModifier::AddrMod0,
            AddressModifier::AddrMod1,
            AddressModifier::AddrMod0,
            AddressModifier::AddrMod2,
            AddressModifier::AddrMod0,
            AddressModifier::AddrMod1,
            AddressModifier::AddrMod0};
        hal_lib::matmul_mvmul<mods[I]>();
    }
    else if constexpr (THROTTLE_LEVEL > 3)
    {
        static_assert(I < 3, "levels 4-5 replay 3 MVMULs");
        constexpr AddressModifier mods[3] = {AddressModifier::AddrMod0, AddressModifier::AddrMod1, AddressModifier::AddrMod2};
        constexpr std::uint16_t rows[3]   = {0, 16, 48};
        hal_lib::matmul_mvmul<mods[I], keep, rows[I]>();
    }
    else
    {
        constexpr AddressModifier mods[7] = {
            AddressModifier::AddrMod0,
            AddressModifier::AddrMod1,
            AddressModifier::AddrMod2,
            AddressModifier::AddrMod4,
            AddressModifier::AddrMod0,
            AddressModifier::AddrMod1,
            AddressModifier::AddrMod2};
        constexpr std::uint16_t rows[7] = {0, 16, 48, 32, 40, 56, 24};
        hal_lib::matmul_mvmul<mods[I], keep, rows[I]>();
    }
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
 * Sets up the SrcA/SrcB/dest increments and the fidelity-phase reset mod (ADDR_MOD_5). ADDR_MOD_6, which the
 * row MOP and the throttled MOP both use, is programmed by @ref _llk_math_matmul_ for the duration of each call.
 * The increment pattern branches on the in0/in1 face geometry (16x32, 32x16, full 32x32) and transpose.
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; full 32x32 tiles have different address mods at 0, 1-3 and 4-5
 *         (the same at 0 and 1-3 unless ENERGY_C05_OLD_THROTTLE_ORDER is defined).
 * @tparam ROW_MOP: True to program the row MOP's address mods, @ref MATMUL_ROW_MOP_END_OF_ROW_MOD included (@ref matmul_runs_row_mop).
 * @param transpose: True to transpose in1 faces during the multiply.
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL, bool ROW_MOP>
inline void matmul_configure_addrmod(
    const bool transpose,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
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
    else
    {
        // reset all, increment fidelity if we have more fidelity phases
        constexpr hal_lib::addr_mod::Math rewind_all_next_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = fidelity_increment}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod5, rewind_all_next_fidelity>();
    }

    if constexpr (THROTTLE_LEVEL == 0)
    {
        if (matmul_full_tiles(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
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
    else if constexpr (MATMUL_THROTTLED_GRAY_ORDER)
    {
        // The throttled MOP (and the throttled no-MOP matmul) record run_throttled_sequence, for full tiles only
        if (matmul_full_tiles(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
        {
            if constexpr (THROTTLE_LEVEL > 3)
            {
                matmul_configure_full_tile_addrmod_throttled_quarters(transpose);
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
                // srca=16
                constexpr hal_lib::addr_mod::Math next_faces_srca_cr_clear_dest {.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 16}, .dest = {.clr = 1}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_faces_srca_cr_clear_dest>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_faces_clear_dest {.srca = {.incr = 16}, .srcb = {.incr = 16}, .dest = {.clr = 1}};
                hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_faces_clear_dest>();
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
 * @brief Build the matmul MOP: records the per-tile MVMUL sequence into the replay buffer and wraps it in a ckernel_template.
 *
 * The recorded MVMUL order depends on the in0/in1 face geometry; the inner loop count is the number of fidelity
 * phases. For high fidelity the end op clears the reused source register (SrcA or SrcB).
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam ROW_MOP: Build the per-reuse-row MOP of @ref matmul_runs_row_mop; the tile's last MVMUL is loop_op1 / the
 *         last-loop ops, not replayed.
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
template <MathFidelity math_fidelity, bool ROW_MOP>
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

    // The row MOP issues the tile's last MVMUL itself (loop_op1 or a last-loop instruction), so it is not replayed
    const std::uint32_t replay_buf_len = (full_tiles ? 16 : ((is_in0_16x32 && (is_in1_32x16 || partial_face)) ? 4 : 8)) - (ROW_MOP ? 1 : 0);

    const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, replay_buf_len};
    hal::replay::record(
        replay_range,
        // Lambda function to load reply buffer
        [high_fidelity, reuse_a, partial_face, is_in1_32x16, is_in0_16x32, is_in0_32x16, t_dim, full_tiles, transpose]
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

            // With ROW_MOP the tile's last MVMUL (B1A2) is loop_op1 / a last-loop op of the MOP, not replayed
            if constexpr (!ROW_MOP)
            {
                if constexpr (high_fidelity)
                {
                    matmul_last_mvmul<hal::fpu::SourceRelease::None>(full_tiles);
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
 * (Level 1 ~73% of max down to Level 5 ~33%). Levels 1-3 replay half a tile, levels 4-5 a quarter; the MVMULs are
 * @ref matmul_throttled_mvmul, the NOPs sit between the same MVMULs in either order.
 *
 * @tparam Level: Throttle level, values = <1/2/3/4/5>
 */
template <int Level>
void run_throttled_sequence();

template <>
void run_throttled_sequence<1>()
{
    hal::nop::thread();
    matmul_throttled_mvmul<1, 0>();
    matmul_throttled_mvmul<1, 1>();
    matmul_throttled_mvmul<1, 2>();
    hal::nop::thread();
    matmul_throttled_mvmul<1, 3>();
    matmul_throttled_mvmul<1, 4>();
    matmul_throttled_mvmul<1, 5>();
    hal::nop::thread();
    matmul_throttled_mvmul<1, 6>();
}

template <>
void run_throttled_sequence<2>()
{
    hal::nop::thread();
    matmul_throttled_mvmul<2, 0>();
    matmul_throttled_mvmul<2, 1>();
    hal::nop::thread();
    matmul_throttled_mvmul<2, 2>();
    matmul_throttled_mvmul<2, 3>();
    hal::nop::thread();
    matmul_throttled_mvmul<2, 4>();
    matmul_throttled_mvmul<2, 5>();
    hal::nop::thread();
    matmul_throttled_mvmul<2, 6>();
}

template <>
void run_throttled_sequence<3>()
{
    hal::nop::thread();
    matmul_throttled_mvmul<3, 0>();
    hal::nop::thread();
    matmul_throttled_mvmul<3, 1>();
    hal::nop::thread();
    matmul_throttled_mvmul<3, 2>();
    hal::nop::thread();
    matmul_throttled_mvmul<3, 3>();
    hal::nop::thread();
    matmul_throttled_mvmul<3, 4>();
    hal::nop::thread();
    matmul_throttled_mvmul<3, 5>();
    hal::nop::thread();
    matmul_throttled_mvmul<3, 6>();
    hal::nop::thread();
}

template <>
void run_throttled_sequence<4>()
{
    hal::nop::thread();
    matmul_throttled_mvmul<4, 0>();
    hal::nop::thread();
    hal::nop::thread();
    matmul_throttled_mvmul<4, 1>();
    hal::nop::thread();
    matmul_throttled_mvmul<4, 2>();
    hal::nop::thread();
    hal::nop::thread();
}

template <>
void run_throttled_sequence<5>()
{
    hal::nop::thread();
    hal::nop::thread();
    matmul_throttled_mvmul<5, 0>();
    hal::nop::thread();
    hal::nop::thread();
    matmul_throttled_mvmul<5, 1>();
    hal::nop::thread();
    hal::nop::thread();
    matmul_throttled_mvmul<5, 2>();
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
// Throttle level of the MOP the last _llk_math_matmul_init_ programmed; 0 when it programmed the unthrottled MOP.
// Only that init programs the matmul MOP, so an op that reprograms the MOP needs a fresh init before _llk_math_matmul_.
static std::uint32_t matmul_mop_throttle_level = 0;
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

    constexpr std::uint32_t outer_loops = (THROTTLE_LEVEL > 3) ? 2 : (high_fidelity ? to_underlying(math_fidelity) : 1);
    const std::uint32_t inner_loops     = (!is_in1_16x32) ? 2 : 1;
    // The MVMULs that are not replayed carry the DEST row of the order's last MVMUL of a half (levels 1-3) or quarter (4-5)
    constexpr std::uint16_t last_row                   = MATMUL_THROTTLED_LAST_DEST_ROW<THROTTLE_LEVEL>;
    constexpr hal::AddressModifier addr_mod_inner_loop = MATMUL_THROTTLED_LOOP_MOD<THROTTLE_LEVEL>;
    constexpr auto keep                                = hal::fpu::SourceRelease::None;
    auto mop                                           = hal::mop::loop(
        outer_loops, hal::mop::loop(inner_loops, hal::replay::get_operation(replay_range), hal_lib::matmul_mvmul_op<addr_mod_inner_loop, keep, last_row>));

    if (!is_in1_32x16 && !is_in1_16x32 && !is_in0_32x16 && !is_in0_16x32)
    {
        if constexpr (high_fidelity && THROTTLE_LEVEL > 3)
        {
            mop = mop.patch(hal::mop::last_inner, hal_lib::matmul_mvmul_op<MATMUL_THROTTLED_HALF_MOD, keep, last_row>)
                      .patch(hal::mop::last_outer, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5, keep, last_row>);
        }
        else if constexpr (high_fidelity)
        {
            mop = mop.patch(hal::mop::last_inner, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5, keep, last_row>)
                      .patch(
                          hal::mop::last_outer,
                          reuse_a ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA, last_row>
                                  : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB, last_row>);
        }
        else
        {
            if constexpr (THROTTLE_LEVEL > 3)
            {
                mop = mop.patch(hal::mop::last_inner, hal_lib::matmul_mvmul_op<MATMUL_THROTTLED_HALF_MOD, keep, last_row>);
            }
            mop = mop.patch(
                hal::mop::last_outer,
                reuse_a ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcA, last_row>
                        : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcB, last_row>);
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
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool ROW_MOP = false>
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

    matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, row_mop>(
        transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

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
            matmul_configure_mop<math_fidelity, false /*ROW_MOP*/>(
                ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = 0;
        }
    }
    else
    {
        matmul_configure_mop<math_fidelity, row_mop>(ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, transpose);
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
 *       ct_dim and rt_dim must also match the init.
 * @note With the row MOP or the throttled MOP, programs ADDR_MOD_6 at entry and
 *       restores its invariant before returning, so SFPU ops can follow in the same kernel.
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
