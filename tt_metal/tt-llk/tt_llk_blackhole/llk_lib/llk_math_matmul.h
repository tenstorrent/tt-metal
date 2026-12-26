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

/**
 * @brief Program the matmul address-mod slots for the given tile shapes, transpose, and fidelity.
 *
 * Sets up the SrcA/SrcB/dest increments and the fidelity-phase reset mod (ADDR_MOD_5). ADDR_MOD_6, which the
 * row MOP and the throttled MOP both use, is programmed by @ref _llk_math_matmul_ for the duration of each call.
 * The increment pattern branches on the in0/in1 face geometry (16x32, 32x16, full 32x32) and transpose.
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; does not change the slots programmed here.
 * @tparam ROW_MOP: True to program the address mods of the row MOP (@ref matmul_runs_row_mop): ADDR_MOD_5 and 3.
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

    // MVMUL does D = B*A

    // Inner Loop --> 32/8 = 4 times for the full 32x16 face
    // DEST -- 8 rows are calculated each time
    // SRCB -- 8 rows are needed
    // SRCA -- full 16x16 gets used -- hardware will pair cols of A with rows of B
    // D[8,16] = B[8,16] * A[16,16]
    constexpr hal_lib::addr_mod::Math step_srcb_dest_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, step_srcb_dest_rows>();

    if constexpr (ROW_MOP)
    {
        // reset src, return dest to the current tile's base row (dest cr), increment fidelity if we have more
        // fidelity phases
        constexpr hal_lib::addr_mod::Math rewind_src_dest_cr_next_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = fidelity_increment}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod5, rewind_src_dest_cr_next_fidelity>();

        // The row's last MVMUL: reset srca/srcb/fidelity and return DEST (counter and CR) to the block base, as the
        // SETRWC(SET_ABD_F) after the per-tile MOP does, so the next run starts from the same state.
        constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod3, rewind_all_reset_fidelity>();
    }
    else
    {
        // reset all, increment fidelity if we have more fidelity phases
        constexpr hal_lib::addr_mod::Math rewind_all_next_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = fidelity_increment}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod5, rewind_all_next_fidelity>();
    }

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
 * @brief Whether the unthrottled matmul uses the low-power MVMUL order: full 32x32 tiles, with or without transpose.
 *
 * Each SrcA face stays for 4 consecutive MVMULs (2 in the order of the tiny tiles) and SrcB's rows stay when SrcA
 * moves to the next face, so fewer source bits toggle. Every DEST row accumulates the same products in the same order,
 * so results are bit-identical, at the same cycle count. The MVMULs' own offsets address DEST. An 8-row DEST block
 * comes back after 8 MVMULs (it must not within 6: the FPU would stall on the read after write).
 */
inline constexpr bool matmul_low_power_order(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    return (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM) &&
           !partial_face;
}

/** @brief DEST row of a tile's last MVMUL (B3A3) in the low-power order. */
inline constexpr std::uint16_t MATMUL_LOW_POWER_LAST_DEST_ROW = 48;

/** @brief Address mods 0, 1, 2 and 4 of the low-power order (@ref matmul_low_power_order); DEST does not step. */
inline void matmul_configure_low_power_addrmod(const bool transpose)
{
    constexpr hal_lib::addr_mod::Math next_srcb_rows {.srcb = {.incr = 8}};
    constexpr hal_lib::addr_mod::Math next_srcb_face_pair {.srcb = {.incr = 24}};
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod0, next_srcb_rows>();
    hal_lib::addr_mod::set<hal::AddressModifier::AddrMod1, next_srcb_face_pair>();
    if (transpose)
    {
        // faces in the order A0 A2 A1 A3: srca 0, 32, 16 (32 + 48 wraps at 64), 48
        constexpr hal_lib::addr_mod::Math next_srca_face_transposed {.srca = {.incr = 32}};
        constexpr hal_lib::addr_mod::Math next_srca_face_transposed_wrap_srcb {.srca = {.incr = 48}, .srcb = {.incr = 48}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face_transposed>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_srca_face_transposed_wrap_srcb>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Math next_srca_face {.srca = {.incr = 16}};
        constexpr hal_lib::addr_mod::Math next_srca_face_wrap_srcb {.srca = {.incr = 16}, .srcb = {.incr = 48}};
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod2, next_srca_face>();
        hal_lib::addr_mod::set<hal::AddressModifier::AddrMod4, next_srca_face_wrap_srcb>();
    }
}

/** @brief The first 15 MVMULs of a tile in the low-power order; the 16th (DEST row 48) resets the counters. */
inline __attribute__((always_inline)) void matmul_low_power_mvmuls()
{
    constexpr auto keep = hal::fpu::SourceRelease::None;
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 0>();  // A0
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 8>();  // A0
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 32>(); // A0
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2, keep, 40>(); // A0, next face, srcb stays
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 56>(); // A1
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 16>(); // A1
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 24>(); // A1
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4, keep, 48>(); // A1, next face, srcb 16
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 0>();  // A2
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 8>();  // A2
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 32>(); // A2
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2, keep, 40>(); // A2, next face, srcb stays
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 56>(); // A3
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0, keep, 16>(); // A3
    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1, keep, 24>(); // A3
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
 */
template <MathFidelity math_fidelity, bool ROW_MOP>
inline void matmul_configure_mop(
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

    const bool reuse_a        = ct_dim >= rt_dim;
    const std::uint32_t t_dim = reuse_a ? rt_dim : ct_dim;

    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);

    // The row MOP issues the tile's last MVMUL itself (loop_op1 or a last-loop instruction), so it is not replayed
    const std::uint32_t replay_buf_len =
        ((is_in0_16x32 && is_in1_32x16) ? 4 : ((is_in0_16x32 || is_in1_32x16 || is_in0_32x16 || is_in1_16x32) ? (partial_face ? 4 : 8) : 16)) -
        (ROW_MOP ? 1 : 0);

    // Fewer source bit toggles for full tiles; the no-MOP matmul records the same order
    const bool low_power = matmul_low_power_order(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);

    const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, replay_buf_len};
    hal::replay::record(
        replay_range,
        // Lambda function to load reply buffer
        [high_fidelity, reuse_a, partial_face, is_in1_32x16, is_in0_16x32, is_in0_32x16, is_in1_16x32, t_dim, low_power]
        {
            if (low_power)
            {
                matmul_low_power_mvmuls();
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
            else
            {
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0 // srca+=16/32, srcb=0, dest+=8  // srca+=32 if transposed
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A1 // srca=srca, srcb+=8,  dest+=8  // A1 -> A2 if transposed
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A1 // srca=0,    srcb=32,  dest+=8  // A1 -> A2 if transposed

                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A0 // srca=srca, srcb+=8,  dest+=8
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B2A0 // srca+=16/32, srcb=0, dest+=8 // srca+=32 if transposed
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A1 // srca=srca, srcb+=8,  dest+=8 // A1 -> A2 if transposed
                if (!is_in1_16x32)
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B2A1 // srca=32/16,srcb=16,  dest=0 (addr_mod_4) // A1 -> A2 && srca=16 if
                                                                             // transposed

                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A2 // srca=srca, srcb+=8,  dest+=8 // A2 -> A1 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B1A2 // srca+=16,  srcb=16,  dest+=8 // A2 -> A1 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A3 // srca=srca, srcb+=8,  dest+=8
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B1A3 // srca=32,   srcb=48,  dest+=8

                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A2 // srca=srca, srcb+=8,  dest+=8 // A2 -> A1 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B3A2 // srca+=16,  srcb=0,   dest+=8 // A2 -> A1 if transposed
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A3 // srca=srca, srcb+=8,  dest+=8
                }
            }

            // With ROW_MOP the tile's last MVMUL (B3A3) is loop_op1 / a last-loop op of the MOP, not replayed
            if constexpr (!ROW_MOP)
            {
                if constexpr (high_fidelity)
                {
                    // reset srca/srcb/dest, increment phase (addr_mod_5)
                    if (low_power)
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::None, MATMUL_LOW_POWER_LAST_DEST_ROW>();
                    }
                    else
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>();
                    }
                }
                else if (reuse_a)
                {
                    // reset srca/srcb/dest, increment phase (addr_mod_5), release the source
                    if (low_power)
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcA, MATMUL_LOW_POWER_LAST_DEST_ROW>();
                    }
                    else
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcA>();
                    }
                }
                else
                {
                    // reset srca/srcb/dest, increment phase (addr_mod_5), release the source
                    if (low_power)
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcB, MATMUL_LOW_POWER_LAST_DEST_ROW>();
                    }
                    else
                    {
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcB>();
                    }
                }
            }
        });

    // TODO: can we commonize this?
    constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;

    const std::uint32_t replay_op = hal::replay::get_operation(replay_range);

    if constexpr (ROW_MOP)
    {
        // Full tiles only (matmul_row_mop_supports_tile), so always the low-power order
        constexpr std::uint16_t last_row = MATMUL_LOW_POWER_LAST_DEST_ROW;
        // Outer loop: the tiles of the reuse row. Inner loop: their fidelity phases, each ending in B3A3
        // (reset srca/srcb, dest to the tile base, increment phase: addr_mod_5).
        const std::uint32_t row_tiles = reuse_a ? ct_dim : rt_dim;
        // B3A3 of a tile's last phase: clear the per-tile source, reset srca/srcb/fidelity, dest to the next tile (addr_mod_6).
        // Stored for a single-tile row too; the MOP never issues it there.
        const std::uint32_t last_phase_op = reuse_a ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA, last_row>
                                                    : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB, last_row>;
        // B3A3 of the row's last tile: also release the reused source and reset all counters to the block base
        // (addr_mod_3), replacing the per-tile path's end-of-row SETRWC.
        hal::mop::program(
            hal::mop::loop(
                row_tiles,
                hal::mop::loop(inner_loops, replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::None, last_row>))
                .patch(hal::mop::last_inner, last_phase_op)
                .patch(hal::mop::last_outer, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::Both, last_row>));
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
 * @brief Whether the throttled matmul MOP supports this operand geometry.
 *
 * Its replay sequences are hand-written for a full 32x32 tile; on any other geometry the recorded
 * window and the emitted sequence disagree. Single source of truth for both the assert inside
 * matmul_configure_mop_throttled and the dispatch guard in _llk_math_matmul_init_.
 *
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 * @return True when the throttled MOP may be used for this geometry.
 */
inline constexpr bool matmul_throttle_supports_tile(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    return (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM) &&
           !partial_face;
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
 * @brief Whether the row MOP supports this operand geometry.
 *
 * The row MOP holds the tile's base row in the DEST CR, so every MVMUL of a tile must address DEST relative to it.
 * The full 32x32 sequence does (its only DEST reset is hal::AddressModifier::AddrMod4's return to the CR); the partial-face sequence
 * clears DEST mid-tile, and the other tiny-tile sequences are not covered.
 *
 * @param in0_tile_r_dim: Row dimension of an in0 tile.
 * @param in0_tile_c_dim: Column dimension of an in0 tile.
 * @param in1_tile_r_dim: Row dimension of an in1 tile.
 * @param in1_tile_c_dim: Column dimension of an in1 tile.
 * @param partial_face: True when the tile has fewer than the full set of faces.
 * @return True when the row MOP may be used for this geometry.
 */
inline constexpr bool matmul_row_mop_supports_tile(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    return (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM) &&
           !partial_face;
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
        matmul_throttle_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face),
        "MM throttling only enabled for full 32x32 tile size");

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
 * @ref matmul_throttle_supports_tile rejects the geometry and the fallback below applies.
 *
 * @tparam math_fidelity: Math fidelity for controlling precision, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level; 0 disables throttling, valid throttled range is {1,2,3,4,5}.
 *         Init records the MOP it programmed in @ref ckernel::math::matmul_mop_throttle_level.
 * @tparam ROW_MOP: Build the row MOP of @ref matmul_runs_row_mop (ignored when THROTTLE_LEVEL > 0); also programs
 *         ADDR_MOD_3.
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
        LLK_ASSERT(
            matmul_row_mop_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face),
            "The matmul row MOP only supports full 32x32 tiles");
        LLK_ASSERT_BLOCK(llk_assert_matmul_row_mop_ct_dim = ct_dim);
        LLK_ASSERT_BLOCK(llk_assert_matmul_row_mop_rt_dim = rt_dim);
    }

    matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, row_mop>(transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    if (THROTTLE_LEVEL == 0 && matmul_low_power_order(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
    {
        matmul_configure_low_power_addrmod(transpose);
    }

    // The throttled replay sequence is written for full 32x32 tiles and wedges the math thread on any
    // other geometry; throttling is only a throughput cap, so those tiles take the unthrottled MOP.
    if constexpr (THROTTLE_LEVEL > 0)
    {
        if (matmul_throttle_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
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
        matmul_configure_mop<math_fidelity, row_mop>(ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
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
 * @note With the row MOP or the throttled MOP, programs ADDR_MOD_6 at entry and restores its dest += 2
 *       invariant before returning, so SFPU ops can follow in the same kernel.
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
