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
#include "llk_matmul_config.h"
#include "tensor_shape.h"
#include "tensor_shape_coverage_math.h"

#ifndef HF
#define HF 0
#endif

using namespace ckernel;

namespace hal_lib
{

template <hal::AddressModifier AddrMode, hal::fpu::SourceRelease Release = hal::fpu::SourceRelease::None>
inline constexpr std::uint32_t matmul_mvmul_op = hal::fpu::MatrixUnit.operation().matmul<hal::fpu::Matmul {.address_modifier = AddrMode, .release = Release}>();

template <hal::AddressModifier AddrMode, hal::fpu::SourceRelease Release = hal::fpu::SourceRelease::None>
inline __attribute__((always_inline)) void matmul_mvmul()
{
    hal::fpu::MatrixUnit.matmul<hal::fpu::Matmul {.address_modifier = AddrMode, .release = Release}>();
}

// Reset SrcA/SrcB/Dest and the fidelity phase, releasing one source.
template <rwc::Src Flip>
inline constexpr rwc::MathCounter matmul_reset_abd_f_release {
    .src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = Flip, .clear_fidelity = true};

// Reset SrcA/SrcB and the fidelity phase, releasing one source, preserving Dest counter and CR.
template <rwc::Src Flip>
inline constexpr rwc::MathCounter matmul_reset_ab_f_release {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .flip = Flip, .clear_fidelity = true};

} // namespace hal_lib

inline constexpr bool matmul_row_mop_supports_tile(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face);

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

template <MathFidelity math_fidelity, bool WriteBias = true>
inline void matmul_linear_dst_set_next_tile_addrmod(const std::uint32_t dest_tile_stride)
{
    LLK_ASSERT(dest_tile_stride <= DEST_INCR_MASK, "matmul linear dst: DEST step to next tile does not fit dest increment");
    constexpr std::uint32_t fidelity_clr = is_high_fidelity(math_fidelity) ? 1 : 0;
    constexpr hal_lib::addr_mod::Math rewind_src_dest_step_reset_fidelity {
        .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.clr = fidelity_clr}};
    hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod3, rewind_src_dest_step_reset_fidelity, WriteBias>(dest_tile_stride);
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
template <MathFidelity math_fidelity, int THROTTLE_LEVEL, bool ROW_MOP, bool In1Alt = false, bool WriteBias = true>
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
    const bool in1_alt      = In1Alt && is_in1_32x16 && !is_in0_16x32;

    const bool enable_linear_dst = !ROW_MOP && (THROTTLE_LEVEL == 0) && (linear_dst_stride != 0);

    // MVMUL does D = B*A

    // Inner Loop --> 32/8 = 4 times for the full 32x16 face
    // DEST -- 8 rows are calculated each time
    // SRCB -- 8 rows are needed
    // SRCA -- full 16x16 gets used -- hardware will pair cols of A with rows of B
    // D[8,16] = B[8,16] * A[16,16]
    constexpr hal_lib::addr_mod::Math step_srcb_dest_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod0, step_srcb_dest_rows, WriteBias>();

    if constexpr (ROW_MOP)
    {
        // reset src, return dest to the current tile's base row (dest cr), increment fidelity if we have more
        // fidelity phases
        constexpr hal_lib::addr_mod::Math rewind_src_dest_cr_next_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = fidelity_increment}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_src_dest_cr_next_fidelity, WriteBias>();

        // The row's last MVMUL: reset srca/srcb/fidelity and return DEST (counter and CR) to the block base, as the
        // SETRWC(SET_ABD_F) after the per-tile MOP does, so the next run starts from the same state.
        constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod3, rewind_all_reset_fidelity, WriteBias>();
    }
    else
    {
        if (enable_linear_dst)
        {
            if constexpr (is_high_fidelity(math_fidelity))
            {
                constexpr hal_lib::addr_mod::Math rewind_src_dest_cr_next_fidelity {
                    .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = 1}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_src_dest_cr_next_fidelity, WriteBias>();
            }
            matmul_linear_dst_set_next_tile_addrmod<math_fidelity, WriteBias>(linear_dst_stride);
        }
        else
        {
            // reset all, increment fidelity if we have more fidelity phases
            constexpr hal_lib::addr_mod::Math rewind_all_next_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = fidelity_increment}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_all_next_fidelity, WriteBias>();
        }
    }

    if ((is_in0_16x32 && (!is_in1_32x16)) || is_in0_32x16)
    {
        if (transpose)
        {
            // cr=16 before
            constexpr hal_lib::addr_mod::Math next_srca_face_transposed_rewind_srcb {.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod1, next_srca_face_transposed_rewind_srcb, WriteBias>();
        }
        else
        {
            // cr=16 before
            constexpr hal_lib::addr_mod::Math next_srca_face_rewind_srcb {.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod1, next_srca_face_rewind_srcb, WriteBias>();
        }
    }
    else
    {
        if (in1_alt)
        {
            // Alternate the four DEST row groups of in1 32x16: from row 40 (B2 second half), 40 + 40 = 80 wraps mod 64
            // to row 16 (B1 first half) via the 6-bit SrcB RWC, spacing DEST row-group rewrites 4 MVMULs apart.
            constexpr hal_lib::addr_mod::Math next_srca_face_alt_srcb_wrap_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 40}, .dest = {.cr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod1, next_srca_face_alt_srcb_wrap_rewind_dest, WriteBias>();
        }
        else if (is_in1_32x16)
        {
            constexpr hal_lib::addr_mod::Math next_srca_face_srcb_rows_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 8}, .dest = {.cr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod1, next_srca_face_srcb_rows_rewind_dest, WriteBias>();
        }
        else
        {
            if (transpose)
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_transposed_rewind_srcb {.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod1, next_srca_face_transposed_rewind_srcb, WriteBias>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_rewind_srcb {.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod1, next_srca_face_rewind_srcb, WriteBias>();
            }
        }
    }

    if (in1_alt)
    {
        // Jump from in0 face 0 (or 1) to face 2 (or 3) with the same in1 face.
        constexpr hal_lib::addr_mod::Math alt_next_in0_face {.srcb = {.incr = 24}, .dest = {.incr = 8}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod2, alt_next_in0_face, WriteBias>();
    }
    else if (is_in1_32x16)
    {
        // cr=16
        constexpr hal_lib::addr_mod::Math next_srca_face_srcb_rows_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 8}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod2, next_srca_face_srcb_rows_rewind_dest, WriteBias>();
    }
    else if (is_in0_16x32 || is_in0_32x16)
    {
        if (partial_face)
        {
            if (transpose)
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_transposed_next_dest_face {.srca = {.incr = 32}, .dest = {.incr = 16}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod2, next_srca_face_transposed_next_dest_face, WriteBias>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_next_dest_face {.srca = {.incr = 16}, .dest = {.incr = 16}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod2, next_srca_face_next_dest_face, WriteBias>();
            }
        }
        else
        {
            if (transpose)
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_transposed_rewind_srcb {.srca = {.incr = 32}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod2, next_srca_face_transposed_rewind_srcb, WriteBias>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_srca_face_rewind_srcb {.srca = {.incr = 16}, .srcb = {.cr = 1}, .dest = {.incr = 8}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod2, next_srca_face_rewind_srcb, WriteBias>();
            }
        }
    }
    else
    {
        constexpr hal_lib::addr_mod::Math rewind_srca_next_srcb_half {.srca = {.cr = 1}, .srcb = {.incr = 32, .cr = 1}, .dest = {.incr = 8}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod2, rewind_srca_next_srcb_half, WriteBias>();
    }

    if (is_in0_16x32)
    {
        if (partial_face)
        {
            if (transpose)
            {
                // srca=16; dest.cr=1 rewinds to the active tile base (0 when cr==0, tile base under linear dest stride)
                constexpr hal_lib::addr_mod::Math next_faces_srca_cr_rewind_dest {.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 16}, .dest = {.cr = 1}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, next_faces_srca_cr_rewind_dest, WriteBias>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_faces_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 16}, .dest = {.cr = 1}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, next_faces_rewind_dest, WriteBias>();
            }
        }
        else
        {
            if (transpose)
            {
                // srca=16
                constexpr hal_lib::addr_mod::Math next_faces_set_cr_rewind_dest {
                    .srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 16, .cr = 1}, .dest = {.cr = 1}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, next_faces_set_cr_rewind_dest, WriteBias>();
            }
            else
            {
                constexpr hal_lib::addr_mod::Math next_faces_srcb_cr_rewind_dest {.srca = {.incr = 16}, .srcb = {.incr = 16, .cr = 1}, .dest = {.cr = 1}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, next_faces_srcb_cr_rewind_dest, WriteBias>();
            }
        }
    }
    else if (is_in0_32x16)
    {
        constexpr hal_lib::addr_mod::Math rewind_srca_next_srcb_face {.srca = {.cr = 1}, .srcb = {.incr = 16, .cr = 1}, .dest = {.incr = 8}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, rewind_srca_next_srcb_face, WriteBias>();
    }
    else if (is_in1_32x16)
    {
        if (!in1_alt)
        {
            constexpr hal_lib::addr_mod::Math rewind_srca_step_srcb_next_dest_face {.srca = {.cr = 1}, .srcb = {.incr = 8}, .dest = {.incr = 16, .cr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, rewind_srca_step_srcb_next_dest_face, WriteBias>();
        }
    }
    else
    {
        if (transpose)
        {
            // cr=32 before, cr+48=16 after wrapping
            constexpr hal_lib::addr_mod::Math wrap_srcb_transposed {.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, wrap_srcb_transposed, WriteBias>();
        }
        else
        {
            // cr=32 before, cr+48=16 after wrapping
            constexpr hal_lib::addr_mod::Math wrap_srcb {.srca = {.incr = 32, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, wrap_srcb, WriteBias>();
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
 */
template <MathFidelity math_fidelity, bool ROW_MOP, int THROTTLE_LEVEL = 0, DstSync Dst = DstSync::SyncHalf>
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

    const std::uint32_t dest_tile_stride = (reuse_a ? 1 : ct_dim) << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
    const bool enable_linear_dst         = matmul_use_linear_dst<math_fidelity, THROTTLE_LEVEL, ROW_MOP, Dst>(
        ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, dest_tile_stride, ckernel::math::src_zero_flag_srca_fmt);
    const bool omit_last_mvmul = ROW_MOP || (enable_linear_dst && high_fidelity);

    // With ROW_MOP or high-fidelity enable_linear_dst, the tile's last MVMUL is issued by the MOP itself, not replayed
    const std::uint32_t replay_buf_len =
        ((is_in0_16x32 && is_in1_32x16) ? 4 : ((is_in0_16x32 || is_in1_32x16 || is_in0_32x16 || is_in1_16x32) ? (partial_face ? 4 : 8) : 16)) -
        (omit_last_mvmul ? 1 : 0);

    const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, replay_buf_len};
    hal::replay::record(
        replay_range,
        // Lambda function to load reply buffer
        [omit_last_mvmul, enable_linear_dst, reuse_a, partial_face, is_in1_32x16, is_in0_16x32, is_in0_32x16, is_in1_16x32, t_dim]
        {
            if (is_in1_32x16)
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

            // With ROW_MOP or high-fidelity enable_linear_dst, the tile's last MVMUL is issued by the MOP, not replayed
            if (!omit_last_mvmul)
            {
                if constexpr (high_fidelity)
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>(); // B3A3 or B3A2 // reset srca/srcb/dest, increment phase (addr_mod_5)
                }
                else if (enable_linear_dst)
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
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcA>(); // B3A3 or B3A2 // reset srca/srcb/dest, increment
                                                                                                            // phase (addr_mod_5), clear src A
                }
                else
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcB>(); // B3A3 or B2A1 // reset srca/srcb/dest, increment
                                                                                                            // phase (addr_mod_5), clear src A
                }
            }
        });

    // TODO: can we commonize this?
    constexpr std::uint32_t inner_loops = high_fidelity ? to_underlying(math_fidelity) : 1;

    const std::uint32_t replay_op = hal::replay::get_operation(replay_range);

    if constexpr (ROW_MOP)
    {
        // Outer loop: the tiles of the reuse row. Inner loop: their fidelity phases, each ending in B3A3
        // (reset srca/srcb, dest to the tile base, increment phase: addr_mod_5).
        const std::uint32_t row_tiles = reuse_a ? ct_dim : rt_dim;
        // B3A3 of a tile's last phase: clear the per-tile source, reset srca/srcb/fidelity, dest to the next tile (addr_mod_6).
        // Stored for a single-tile row too; the MOP never issues it there.
        const std::uint32_t last_phase_op = reuse_a ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA>
                                                    : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB>;
        // B3A3 of the row's last tile: also release the reused source and reset all counters to the block base
        // (addr_mod_3), replacing the per-tile path's end-of-row SETRWC.
        hal::mop::program(hal::mop::loop(row_tiles, hal::mop::loop(inner_loops, replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>))
                              .patch(hal::mop::last_inner, last_phase_op)
                              .patch(hal::mop::last_outer, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::Both>));
        return;
    }

    if constexpr ((THROTTLE_LEVEL == 0) && !ROW_MOP)
    {
        if (enable_linear_dst)
        {
            const std::uint32_t tile_release_op = reuse_a ? hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::SrcA>
                                                          : hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::SrcB>;

            if constexpr (math_fidelity == MathFidelity::LoFi)
            {
                // Bit 0: one full tile (replay ends in MVMUL(AddrMod3, SrcA/SrcB) stepping DEST).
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
                hal::mop::program(hal::mop::foreach_mask_bit(
                    hal::mop::if_clear(replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>, replay_op, tile_release_op),
                    hal::mop::otherwise(row_release_op)));
                return;
            }
            else
            {
                // HiFi3 (3-phase mask 0x4924u, 5 tiles/call) and HiFi4 (4-phase mask 0x8888u, 4 tiles/call).
                hal::mop::program(hal::mop::foreach_mask_bit(
                    hal::mop::if_clear(replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>), hal::mop::otherwise(replay_op, tile_release_op)));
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
static bool matmul_linear_dst_stride           = false;
static bool matmul_linear_dst_reuse_a          = true;
static std::uint32_t matmul_linear_dst_ct_dim  = 1;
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
        LLK_ASSERT(
            matmul_row_mop_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face),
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

    matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, row_mop>(
        transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, enable_linear_dst ? dest_tile_stride : 0);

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
            matmul_configure_mop<math_fidelity, false /*ROW_MOP*/, THROTTLE_LEVEL, Dst>(
                ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = 0;
        }
    }
    else
    {
        matmul_configure_mop<math_fidelity, row_mop, THROTTLE_LEVEL, Dst>(
            ct_dim, rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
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

    if constexpr ((THROTTLE_LEVEL == 0) && !ROW_MOP)
    {
        if (!drive_phases && math::matmul_linear_dst_stride)
        {
            LLK_ASSERT(reuse_a == math::matmul_linear_dst_reuse_a, "matmul: reuse direction (ct_dim >= rt_dim) must match _llk_math_matmul_init_");
            if (t_dim == 0 || rut_dim == 0)
            {
                return;
            }
            if (!reuse_a && (ct_dim != math::matmul_linear_dst_ct_dim))
            {
                const std::uint32_t dest_tile_stride = ct_dim << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
                matmul_linear_dst_set_next_tile_addrmod<math_fidelity>(dest_tile_stride);
                math::matmul_linear_dst_ct_dim = ct_dim;
            }

            const bool contiguous_block = reuse_a || (t_dim == 1);

            if constexpr (math_fidelity == MathFidelity::LoFi || math_fidelity == MathFidelity::HiFi2)
            {
                if (contiguous_block)
                {
                    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
                    const std::uint32_t count = t_dim * rut_dim + (t_dim - 1);
                    if (count <= 16)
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
                            hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(count, mask);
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
                                    const std::uint32_t chunk = rem > 16 ? 16 : rem;
                                    hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(chunk, 0);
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
                                const std::uint32_t chunk = rem > 16 ? 16 : rem;
                                hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(chunk, 0);
                                rem -= chunk;
                            }
                            hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>>();
                        }
                    }
                }
                return;
            }
            else
            {
                // HiFi3: 3 phases/tile, mask 0x4924u (up to 5 tiles = 15 bits).
                // HiFi4: 4 phases/tile, mask 0x8888u (up to 4 tiles = 16 bits).
                constexpr std::uint32_t phases          = to_underlying(math_fidelity);
                constexpr std::uint32_t max_chunk_tiles = 16 / phases;
                constexpr std::uint32_t phase_mask      = (math_fidelity == MathFidelity::HiFi3) ? 0x4924u : 0x8888u;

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
                                hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(phases * chunk_tiles, phase_mask);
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
                                hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<hal::mop::MaskHigh::Preset>(phases * chunk_tiles, phase_mask);
                            }
                            hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>>();
                        }
                    }
                }
                return;
            }
        }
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

namespace hal_lib
{

// Record the per-tile MVMUL sequence (all MVMULs except the tile's final MVMUL) into the math replay buffer.
// Shared by 1x1 and compile-time block matmul primitives; with In1Alt=true, 32x32 x 32x16 alternates across
// all 4 DEST row groups (spacing DEST RAW rewrites 4 MVMULs apart instead of 2 and keeping dest.cr pinned).
template <bool In1Alt>
inline __attribute__((always_inline)) void matmul_record_tile_mvmul_prefix(
    const bool is_in0_16x32, const bool is_in0_32x16, const bool is_in1_32x16, const bool is_in1_16x32, const bool partial_face)
{
    if (is_in1_32x16)
    {
        if (is_in0_16x32)
        {
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
            matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0 // srca+=16,  srcb+=8,  dest=0
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A1 // srca=srca, srcb+=8,  dest+=8
        }
        else if constexpr (In1Alt)
        {
            // Four DEST row groups in turn (0 -> 8 -> 16 -> 24, then 0 -> 8 -> 16 -> 24).
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // dest 0
            matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A0 // dest 8,  srcb -> B2
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A0 // dest 16
            matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B2A0 // dest 24, srca -> A1, srcb -> B1, dest -> cr

            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A1 // dest 0
            matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B1A1 // dest 8,  srcb -> B3
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A1 // dest 16
        }
        else
        {
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0 // srca=srca, srcb+=8,  dest+=8
            matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0 // srca+=16,  srcb+=8,  dest=0
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A1 // srca=srca, srcb+=8,  dest+=8
            matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B1A1 // srca=0,    srcb+=8,  dest=16

            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A0 // srca=srca, srcb+=8,  dest+=8
            matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B2A0 // srca+=16,  srcb+=8,  dest=16
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A1 // srca=srca, srcb+=8,  dest+=8
        }
    }
    else if (is_in0_16x32 || is_in0_32x16)
    {
        if (partial_face)
        {
            matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A0 // srca+=16,  srcb=0,   dest+=16
            matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B0A1 // srca+=16,  srcb+=16, dest=0
            matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B1A2 // srca+=16,  srcb=0,   dest+=16
        }
        else
        {
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0
            matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A0
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A1
            matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B0A1

            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A2
            matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B1A2
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A3
        }
    }
    else
    {
        matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A0
        matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B0A0
        matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B0A1
        matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B0A1

        matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A0
        matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B2A0
        matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B2A1
        if (!is_in1_16x32)
        {
            matmul_mvmul<hal::AddressModifier::AddrMod4>(); // B2A1

            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A2
            matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B1A2
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B1A3
            matmul_mvmul<hal::AddressModifier::AddrMod2>(); // B1A3

            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A2
            matmul_mvmul<hal::AddressModifier::AddrMod1>(); // B3A2
            matmul_mvmul<hal::AddressModifier::AddrMod0>(); // B3A3
        }
    }
}

} // namespace hal_lib

/**
 * @brief Dedicated lightweight math init for 1x1 single-tile matmul.
 *
 * Releases both SrcA and SrcB directly on the tile's final MVMUL (folding the HiFi end-op onto the last MVMUL via
 * ADDR_MOD_3 and eliminating the post-MOP SETRWC completely when THROTTLE_LEVEL == 0). Also applies bias-less
 * ADDR_MOD writes and alternating DEST row groups for in1 32x16 tiles.
 *
 * @tparam math_fidelity: Math fidelity <LoFi/HiFi2/HiFi3/HiFi4>.
 * @tparam THROTTLE_LEVEL: Compute-throughput throttle level (0 = unthrottled, 1..5 = throttled).
 * @tparam In1Alt: Alternate all 4 DEST row groups for 32x32 x 32x16 tiles.
 * @tparam EffectivePhases: Override high-fidelity phase count (0 = use math_fidelity; >=2 for phase elision).
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool In1Alt = true, std::uint32_t EffectivePhases = 0>
inline void _llk_math_matmul_1x1_init_(
    const ckernel::TensorShape in0_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const ckernel::TensorShape in1_tensor_shape = ckernel::DEFAULT_TENSOR_SHAPE,
    const std::uint32_t transpose               = 0)
{
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_matmul_1x1_init_", in0_tensor_shape);
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_matmul_1x1_init_", in1_tensor_shape);
    LLK_ASSERT(matmul_supports_tensor_shapes(in0_tensor_shape, in1_tensor_shape), "matmul does not support this in0 x in1 tile-shape pair");

    const std::uint32_t in0_tile_r_dim = in0_tensor_shape.total_row_dim();
    const std::uint32_t in0_tile_c_dim = in0_tensor_shape.total_col_dim();
    const std::uint32_t in1_tile_r_dim = in1_tensor_shape.total_row_dim();
    const std::uint32_t in1_tile_c_dim = in1_tensor_shape.total_col_dim();
    const bool partial_face            = in0_tensor_shape.face_r_dim < FACE_R_DIM;

    LLK_ASSERT(!(transpose && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == FACE_C_DIM)), "Transpose with input 1 dimensions 32x16 not supported");
    LLK_ASSERT(!(transpose && (in1_tile_r_dim == FACE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM)), "Transpose with input 1 dimensions 16x32 not supported");

    constexpr bool high_fidelity        = is_high_fidelity(math_fidelity);
    constexpr std::uint32_t inner_loops = high_fidelity ? ((EffectivePhases != 0) ? EffectivePhases : to_underlying(math_fidelity)) : 1;
    static_assert(!high_fidelity || inner_loops >= 2, "High-fidelity matmul must never elide below HiFi2");

    matmul_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*ROW_MOP*/, In1Alt, false /*WriteBias*/>(
        transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, 0 /*linear_dst_stride*/);

    auto configure_unthrottled_1x1_mop = [&]() __attribute__((always_inline))
    {
        const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
        const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
        const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
        const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);

        const std::uint32_t full_tile_len =
            (is_in0_16x32 && is_in1_32x16) ? 4 : ((is_in0_16x32 || is_in1_32x16 || is_in0_32x16 || is_in1_16x32) ? (partial_face ? 4 : 8) : 16);

        if constexpr (high_fidelity)
        {
            // Fold the final phase's source release (Both) + fidelity reset directly onto the last MVMUL via ADDR_MOD_3.
            constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod3, rewind_all_reset_fidelity, false /*WriteBias*/>();

            const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, full_tile_len - 1};
            hal::replay::record(
                replay_range,
                [is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face]
                { hal_lib::matmul_record_tile_mvmul_prefix<In1Alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
            const std::uint32_t replay_op = hal::replay::get_operation(replay_range);
            hal::mop::program(hal::mop::loop(1 /*outer*/, hal::mop::loop(inner_loops, replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>))
                                  .patch(hal::mop::last_outer, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::Both>));
        }
        else
        {
            // LoFi: replay all MVMULs and release both SrcA and SrcB on the final MVMUL (zero post-MOP SETRWC).
            const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, full_tile_len};
            hal::replay::record(
                replay_range,
                [is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face]
                {
                    hal_lib::matmul_record_tile_mvmul_prefix<In1Alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>();
                });
            const std::uint32_t replay_op = hal::replay::get_operation(replay_range);
            hal::mop::program(hal::mop::loop(1 /*outer*/, hal::mop::loop(1 /*inner*/, replay_op)));
        }
    };

    if constexpr (THROTTLE_LEVEL > 0)
    {
        if (matmul_throttle_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
        {
            matmul_configure_mop_throttled<math_fidelity, THROTTLE_LEVEL>(
                1 /*ct_dim*/, 1 /*rt_dim*/, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = THROTTLE_LEVEL;
        }
        else
        {
            configure_unthrottled_1x1_mop();
            math::matmul_mop_throttle_level = 0;
        }
    }
    else
    {
        configure_unthrottled_1x1_mop();
        math::matmul_mop_throttle_level = 0;
    }

    hal_lib::reset_counters_abd_f();
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Dedicated straight-line math execute for 1x1 single-tile matmul.
 *
 * When THROTTLE_LEVEL == 0, reduces to one SETC16 (set_dst_write_addr) plus k_steps MOP launches — zero t/rut loops,
 * zero reuse_a branches, zero linear-dest globals, and zero post-MOP SETRWC (both sources released by the final MVMUL).
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0>
__attribute__((always_inline)) inline void _llk_math_matmul_1x1_(const std::uint32_t dst_index, const std::uint32_t k_steps = 1)
{
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "matmul 1x1: Src zero-substitution flag does not hold the operand-driven value");

    if constexpr (THROTTLE_LEVEL == 0)
    {
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
        for (std::uint32_t k = 0; k < k_steps; k++)
        {
            hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
        }
    }
    else
    {
        LLK_ASSERT(
            (math::matmul_mop_throttle_level == 0) || (math::matmul_mop_throttle_level == static_cast<std::uint32_t>(THROTTLE_LEVEL)),
            "matmul 1x1: THROTTLE_LEVEL differs from the throttled MOP _llk_math_matmul_1x1_init_ programmed");

        if (math::matmul_mop_throttle_level == 0)
        {
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
            for (std::uint32_t k = 0; k < k_steps; k++)
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
            }
            return;
        }

        constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity, false /*WriteBias*/>();

        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
        for (std::uint32_t k = 0; k < k_steps; k++)
        {
            if constexpr (matmul_throttle_drives_phases<math_fidelity, THROTTLE_LEVEL>())
            {
                for (std::uint32_t phase = 0; phase < to_underlying(math_fidelity); phase++)
                {
                    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                }
                hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A | hal::counters::rwc::Src::B>>();
            }
            else
            {
                hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::B>>();
            }
        }
        hal_lib::addr_mod::restore_addr_mod6();
    }
}

/**
 * @brief Compile-time specialized math init for Blackhole block matmul.
 *
 * Resolves reuse_a, linear_dst, row_mop, effective_phases (HiFi3/4 elision floored at HiFi2), in1 32x16
 * DEST row-group alternation, bias-less ADDR_MOD writes, and HiFi end-op folding at compile time via
 * @ref select_bh_matmul_strategy, without touching runtime matmul_linear_dst_* globals.
 */
template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void _llk_math_matmul_block_init_(
    const std::uint32_t transpose               = Cfg.transpose ? 1u : 0u,
    const ckernel::TensorShape in0_tensor_shape = Cfg.in0_shape,
    const ckernel::TensorShape in1_tensor_shape = Cfg.in1_shape)
{
    constexpr ckernel::BhMatmulStrategy S = ckernel::select_bh_matmul_strategy<Cfg>();
    const ckernel::TensorShape eff_in0    = Cfg.runtime_shapes ? in0_tensor_shape : Cfg.in0_shape;
    const ckernel::TensorShape eff_in1    = Cfg.runtime_shapes ? in1_tensor_shape : Cfg.in1_shape;
    const std::uint32_t eff_transpose     = Cfg.runtime_transpose ? transpose : (Cfg.transpose ? 1u : 0u);

    if constexpr (S.is_1x1)
    {
        _llk_math_matmul_1x1_init_<Cfg.fidelity, Cfg.throttle, S.use_in1_alt, S.effective_phases>(eff_in0, eff_in1, eff_transpose);
        return;
    }

    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_matmul_block_init_", eff_in0);
    LLK_VALIDATE_TENSOR_SHAPE_MATH("_llk_math_matmul_block_init_", eff_in1);
    LLK_ASSERT(matmul_supports_tensor_shapes(eff_in0, eff_in1), "matmul block does not support this in0 x in1 tile-shape pair");

    const std::uint32_t in0_tile_r_dim = eff_in0.total_row_dim();
    const std::uint32_t in0_tile_c_dim = eff_in0.total_col_dim();
    const std::uint32_t in1_tile_r_dim = eff_in1.total_row_dim();
    const std::uint32_t in1_tile_c_dim = eff_in1.total_col_dim();
    const bool partial_face            = eff_in0.face_r_dim < FACE_R_DIM;

    LLK_ASSERT(!(eff_transpose && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == FACE_C_DIM)), "Transpose with input 1 dimensions 32x16 not supported");
    LLK_ASSERT(!(eff_transpose && (in1_tile_r_dim == FACE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM)), "Transpose with input 1 dimensions 16x32 not supported");

    if constexpr (S.use_row_mop)
    {
        LLK_ASSERT(
            matmul_row_mop_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face),
            "The matmul row MOP only supports full 32x32 tiles");
    }

    constexpr std::uint32_t linear_stride = S.use_linear_dst ? S.dest_tile_stride : 0u;
    matmul_configure_addrmod<Cfg.fidelity, Cfg.throttle, S.use_row_mop, S.use_in1_alt, false /*WriteBias*/>(
        eff_transpose != 0u, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, linear_stride);

    constexpr bool high_fidelity = is_high_fidelity(Cfg.fidelity);
    constexpr auto per_tile_rel  = S.reuse_a ? hal::fpu::SourceRelease::SrcA : hal::fpu::SourceRelease::SrcB;

    auto configure_unthrottled_block_mop = [&]() __attribute__((always_inline))
    {
        const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
        const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
        const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
        const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);

        const std::uint32_t full_tile_len =
            (is_in0_16x32 && is_in1_32x16) ? 4u : ((is_in0_16x32 || is_in1_32x16 || is_in0_32x16 || is_in1_16x32) ? (partial_face ? 4u : 8u) : 16u);

        if constexpr (S.use_row_mop)
        {
            const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, full_tile_len - 1u};
            hal::replay::record(
                replay_range,
                [is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face]
                { hal_lib::matmul_record_tile_mvmul_prefix<false /*In1Alt*/>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
            const std::uint32_t replay_op     = hal::replay::get_operation(replay_range);
            constexpr std::uint32_t last_tile = hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod6, per_tile_rel>;
            hal::mop::program(hal::mop::loop(S.rut_dim, hal::mop::loop(S.effective_phases, replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>))
                                  .patch(hal::mop::last_inner, last_tile)
                                  .patch(hal::mop::last_outer, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, hal::fpu::SourceRelease::Both>));
        }
        else if constexpr (S.use_linear_dst)
        {
            constexpr std::uint32_t tile_release_op = hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, per_tile_rel>;
            constexpr std::uint32_t row_release_op  = S.reuse_a ? hal_lib::matmul_reset_ab_f_release<hal::counters::rwc::Src::B>.operation()
                                                                : hal_lib::matmul_reset_ab_f_release<hal::counters::rwc::Src::A>.operation();
            if constexpr (S.effective_phases == 1u)
            {
                const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, full_tile_len};
                hal::replay::record(
                    replay_range,
                    [is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face]
                    {
                        hal_lib::matmul_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
                        hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod3, per_tile_rel>();
                    });
                const std::uint32_t replay_op = hal::replay::get_operation(replay_range);
                hal::mop::program(hal::mop::foreach_mask_bit(hal::mop::if_clear(replay_op), hal::mop::otherwise(row_release_op)));
            }
            else if constexpr (S.effective_phases == 2u)
            {
                const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, full_tile_len - 1u};
                hal::replay::record(
                    replay_range,
                    [is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face]
                    { hal_lib::matmul_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
                const std::uint32_t replay_op = hal::replay::get_operation(replay_range);
                hal::mop::program(hal::mop::foreach_mask_bit(
                    hal::mop::if_clear(replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>, replay_op, tile_release_op),
                    hal::mop::otherwise(row_release_op)));
            }
            else
            {
                const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, full_tile_len - 1u};
                hal::replay::record(
                    replay_range,
                    [is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face]
                    { hal_lib::matmul_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
                const std::uint32_t replay_op = hal::replay::get_operation(replay_range);
                hal::mop::program(hal::mop::foreach_mask_bit(
                    hal::mop::if_clear(replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>), hal::mop::otherwise(replay_op, tile_release_op)));
            }
        }
        else if constexpr (high_fidelity && S.use_hifi_end_fold)
        {
            // Fold final phase source release + fidelity reset onto the last MVMUL via ADDR_MOD_3 (zero SETRWC bubble).
            constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod3, rewind_all_reset_fidelity, false /*WriteBias*/>();

            const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, full_tile_len - 1u};
            hal::replay::record(
                replay_range,
                [is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face]
                { hal_lib::matmul_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
            const std::uint32_t replay_op = hal::replay::get_operation(replay_range);
            hal::mop::program(
                hal::mop::loop(1 /*outer*/, hal::mop::loop(S.effective_phases, replay_op, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod5>))
                    .patch(hal::mop::last_outer, hal_lib::matmul_mvmul_op<hal::AddressModifier::AddrMod3, per_tile_rel>));
        }
        else if constexpr (high_fidelity)
        {
            const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, full_tile_len};
            hal::replay::record(
                replay_range,
                [is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face]
                {
                    hal_lib::matmul_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>();
                });
            const std::uint32_t replay_op  = hal::replay::get_operation(replay_range);
            constexpr std::uint32_t end_op = S.reuse_a ? hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::A>.operation()
                                                       : hal_lib::matmul_reset_abd_f_release<hal::counters::rwc::Src::B>.operation();
            hal::mop::program(hal::mop::loop(1 /*outer*/, hal::mop::loop(S.effective_phases, replay_op), end_op));
        }
        else
        {
            const hal::replay::BufferRange replay_range {ckernel::math::replay_buf_offset, full_tile_len};
            hal::replay::record(
                replay_range,
                [is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face]
                {
                    hal_lib::matmul_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, per_tile_rel>();
                });
            const std::uint32_t replay_op = hal::replay::get_operation(replay_range);
            hal::mop::program(hal::mop::loop(1 /*outer*/, hal::mop::loop(1 /*inner*/, replay_op)));
        }
    };

    if constexpr (Cfg.throttle > 0)
    {
        if (matmul_throttle_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face))
        {
            matmul_configure_mop_throttled<Cfg.fidelity, Cfg.throttle>(
                Cfg.ct_dim, Cfg.rt_dim, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
            math::matmul_mop_throttle_level = Cfg.throttle;
        }
        else
        {
            configure_unthrottled_block_mop();
            math::matmul_mop_throttle_level = 0;
        }
    }
    else
    {
        configure_unthrottled_block_mop();
        math::matmul_mop_throttle_level = 0;
    }

    hal_lib::reset_counters_abd_f();
    ckernel::math::_configure_default_zero_flag_state_();
}

/**
 * @brief Compile-time specialized math execute for Blackhole block matmul.
 *
 * Eliminates all matmul_linear_dst_* global reads, runtime reuse_a branches, runtime bitmask construction loops,
 * and runtime MOP encoding. Emits single-instruction compile-time immediate MOP launches for linear-Dest blocks.
 */
template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void _llk_math_matmul_block_(const std::uint32_t dst_index, const std::uint32_t k_steps = 1)
{
    constexpr ckernel::BhMatmulStrategy S = ckernel::select_bh_matmul_strategy<Cfg>();

    if constexpr (S.is_1x1)
    {
        _llk_math_matmul_1x1_<Cfg.fidelity, Cfg.throttle>(dst_index, k_steps);
        return;
    }

    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "matmul block: Src zero-substitution flag does not hold the operand-driven value");

    constexpr auto reused_src   = S.reuse_a ? hal::counters::rwc::Src::B : hal::counters::rwc::Src::A;
    constexpr auto per_tile_src = S.reuse_a ? hal::counters::rwc::Src::A : hal::counters::rwc::Src::B;
    constexpr auto row_rel_ab   = hal_lib::matmul_reset_ab_f_release<reused_src>;
    constexpr auto end_rel_abd  = hal_lib::matmul_reset_abd_f_release<reused_src>;

    if constexpr (S.use_row_mop)
    {
        constexpr hal_lib::addr_mod::Math rewind_sources_next_dest_tile {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_sources_next_dest_tile, false /*WriteBias*/>(S.dest_tile_stride);

        if constexpr (S.t_dim == 1u)
        {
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
                for (std::uint32_t t = 0; t < S.t_dim; t++)
                {
                    hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + (S.reuse_a ? Cfg.ct_dim * t : t));
                    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                }
            }
        }
        hal_lib::addr_mod::restore_addr_mod6();
        return;
    }

    if constexpr (S.use_linear_dst)
    {
        constexpr bool contiguous_block = S.reuse_a || (S.t_dim == 1u);

        if constexpr (S.effective_phases <= 2u)
        {
            auto emit_rut_chunks = []() __attribute__((always_inline))
            {
                constexpr std::uint32_t full_16 = S.rut_dim / 16u;
                constexpr std::uint32_t rem_16  = S.rut_dim % 16u;
                for (std::uint32_t c = 0; c < full_16; c++)
                {
                    hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<16u, 0u, hal::mop::MaskHigh::Preset>();
                }
                if constexpr (rem_16 > 0u)
                {
                    hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<rem_16, 0u, hal::mop::MaskHigh::Preset>();
                }
            };

            if constexpr (contiguous_block)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
                constexpr std::uint32_t count = S.t_dim * S.rut_dim + (S.t_dim - 1u);
                if constexpr (count <= 16u)
                {
                    constexpr std::uint32_t mask = ckernel::detail::bh_linear_dst_mask(S.t_dim, S.rut_dim);
                    for (std::uint32_t k = 0; k < k_steps; k++)
                    {
                        hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<count, mask, hal::mop::MaskHigh::Preset>();
                        hal::counters::rwc::set<end_rel_abd>();
                    }
                }
                else
                {
                    for (std::uint32_t k = 0; k < k_steps; k++)
                    {
                        for (std::uint32_t t = 0; t < S.t_dim; t++)
                        {
                            emit_rut_chunks();
                            if (t < S.t_dim - 1u)
                            {
                                hal::counters::rwc::set<row_rel_ab>();
                            }
                        }
                        hal::counters::rwc::set<end_rel_abd>();
                    }
                }
            }
            else
            {
                for (std::uint32_t k = 0; k < k_steps; k++)
                {
                    for (std::uint32_t t = 0; t < S.t_dim; t++)
                    {
                        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + t);
                        emit_rut_chunks();
                        hal::counters::rwc::set<end_rel_abd>();
                    }
                }
            }
            return;
        }
        else
        {
            constexpr std::uint32_t phases          = S.effective_phases;
            constexpr std::uint32_t max_chunk_tiles = 16u / phases;
            constexpr std::uint32_t phase_mask      = (phases == 3u) ? 0x4924u : 0x8888u;
            auto emit_phase_chunks                  = []() __attribute__((always_inline))
            {
                constexpr std::uint32_t full_chunks = S.rut_dim / max_chunk_tiles;
                constexpr std::uint32_t rem_tiles   = S.rut_dim % max_chunk_tiles;
                for (std::uint32_t c = 0; c < full_chunks; c++)
                {
                    hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<phases * max_chunk_tiles, phase_mask, hal::mop::MaskHigh::Preset>();
                }
                if constexpr (rem_tiles > 0u)
                {
                    hal::mop::Runner<hal::mop::MopTemplate::Template0>::run<phases * rem_tiles, phase_mask, hal::mop::MaskHigh::Preset>();
                }
            };

            if constexpr (contiguous_block)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
                for (std::uint32_t k = 0; k < k_steps; k++)
                {
                    for (std::uint32_t t = 0; t < S.t_dim; t++)
                    {
                        emit_phase_chunks();
                        if (t < S.t_dim - 1u)
                        {
                            hal::counters::rwc::set<row_rel_ab>();
                        }
                    }
                    hal::counters::rwc::set<end_rel_abd>();
                }
            }
            else
            {
                for (std::uint32_t k = 0; k < k_steps; k++)
                {
                    for (std::uint32_t t = 0; t < S.t_dim; t++)
                    {
                        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + t);
                        emit_phase_chunks();
                        hal::counters::rwc::set<end_rel_abd>();
                    }
                }
            }
            return;
        }
    }

    if constexpr (Cfg.throttle > 0)
    {
        constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity, false /*WriteBias*/>();
    }

    const bool drive_phases = (Cfg.throttle > 0) && matmul_throttle_drives_phases<Cfg.fidelity, Cfg.throttle>() && (math::matmul_mop_throttle_level != 0);

    for (std::uint32_t k = 0; k < k_steps; k++)
    {
        for (std::uint32_t t = 0; t < S.t_dim; t++)
        {
            for (std::uint32_t rut = 0; rut < S.rut_dim; rut++)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(
                    dst_index + (S.reuse_a ? (Cfg.ct_dim * t + rut) : (t + rut * Cfg.ct_dim)));
                if (drive_phases)
                {
                    for (std::uint32_t phase = 0; phase < to_underlying(Cfg.fidelity); phase++)
                    {
                        hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                    }
                    hal::counters::rwc::set<hal_lib::matmul_reset_abd_f_release<per_tile_src>>();
                }
                else
                {
                    hal::mop::Runner<hal::mop::MopTemplate::Template1>::run();
                }
            }
            hal::counters::rwc::set<end_rel_abd>();
        }
    }

    if constexpr (Cfg.throttle > 0)
    {
        hal_lib::addr_mod::restore_addr_mod6();
    }
}
