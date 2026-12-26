// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../llk_math_matmul.h"
#include "llk_math_matmul_custom_no_mop.h"
#include "llk_matmul_config.h"

template <MathFidelity math_fidelity, bool WriteBias = true>
inline void matmul_spec_linear_dst_set_next_tile_addrmod(const std::uint32_t dest_tile_stride)
{
    LLK_ASSERT(dest_tile_stride <= DEST_INCR_MASK, "matmul linear dst: DEST step to next tile does not fit dest increment");
    constexpr std::uint32_t fidelity_clr = is_high_fidelity(math_fidelity) ? 1 : 0;
    constexpr hal_lib::addr_mod::Math rewind_src_dest_step_reset_fidelity {
        .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.clr = fidelity_clr}};
    hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod3, rewind_src_dest_step_reset_fidelity, WriteBias>(dest_tile_stride);
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL, bool ROW_MOP, bool In1Alt = false, bool WriteBias = true>
inline void matmul_spec_configure_addrmod(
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
            matmul_spec_linear_dst_set_next_tile_addrmod<math_fidelity, WriteBias>(linear_dst_stride);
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

namespace hal_lib
{

// Record the per-tile MVMUL sequence (all MVMULs except the tile's final MVMUL) into the math replay buffer.
// Shared by 1x1 and compile-time block matmul primitives; with In1Alt=true, 32x32 x 32x16 alternates across
// all 4 DEST row groups (spacing DEST RAW rewrites 4 MVMULs apart instead of 2 and keeping dest.cr pinned).
template <bool In1Alt>
inline __attribute__((always_inline)) void matmul_spec_record_tile_mvmul_prefix(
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

    matmul_spec_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*ROW_MOP*/, In1Alt, false /*WriteBias*/>(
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
                { hal_lib::matmul_spec_record_tile_mvmul_prefix<In1Alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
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
                    hal_lib::matmul_spec_record_tile_mvmul_prefix<In1Alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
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
    matmul_spec_configure_addrmod<Cfg.fidelity, Cfg.throttle, S.use_row_mop, S.use_in1_alt, false /*WriteBias*/>(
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
                { hal_lib::matmul_spec_record_tile_mvmul_prefix<false /*In1Alt*/>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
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
                        hal_lib::matmul_spec_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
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
                    { hal_lib::matmul_spec_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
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
                    { hal_lib::matmul_spec_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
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
                { hal_lib::matmul_spec_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face); });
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
                    hal_lib::matmul_spec_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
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
                    hal_lib::matmul_spec_record_tile_mvmul_prefix<S.use_in1_alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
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

namespace hal_lib
{
template <hal::counters::rwc::Src Flip>
inline __attribute__((always_inline)) void spec_no_mop_reset_abd_f_release()
{
    namespace rwc = hal::counters::rwc;
    constexpr rwc::MathCounter c {.src_a = rwc::Set(0), .src_b = rwc::Set(0), .dest = rwc::Set(0), .flip = Flip, .clear_fidelity = true};
    rwc::set<c>();
}

} // namespace hal_lib

template <bool In1Alt = false>
inline constexpr std::uint32_t matmul_spec_no_mop_linear_dst_stride(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM)
{
    const std::uint32_t num_tiles = ct_dim * rt_dim;
    const bool reuse_a            = ct_dim >= rt_dim;
    const std::uint32_t stride    = (reuse_a ? 1u : ct_dim) << DstTileSizeLog2[to_underlying(DstTileShape::Tile32x32)];
    const bool tile_supported     = In1Alt || matmul_linear_dst_supports_tile(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim);
    if (num_tiles <= 1 || !tile_supported || stride > DEST_INCR_MASK)
    {
        return 0;
    }
    return stride;
}

inline void matmul_spec_validate_no_mop_contract(
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    LLK_ASSERT(
        in0_tile_r_dim == TILE_R_DIM && in0_tile_c_dim == TILE_C_DIM && in1_tile_r_dim == TILE_R_DIM && in1_tile_c_dim == TILE_C_DIM && !partial_face,
        "Blackhole custom no-mop matmul currently supports only full 32x32 tiles with partial_face disabled");
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL, bool In1Alt = false, bool WriteBias = false>
inline void matmul_spec_configure_addrmod_no_mop(
    const bool transpose,
    const std::uint32_t in0_tile_r_dim    = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim    = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim    = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim    = TILE_C_DIM,
    const bool partial_face               = false,
    const std::uint32_t linear_dst_stride = 0)
{
    static_assert(THROTTLE_LEVEL >= 0 && THROTTLE_LEVEL <= 5, "THROTTLE_LEVEL must be in range [0, 5]");

    constexpr bool high_fidelity     = math_fidelity != MathFidelity::LoFi;
    constexpr int fidelity_increment = high_fidelity ? 1 : 0;

    // For 16x32 tiny tiles (or any non-full-tile geometry) delegate to the tile-shape-aware regular
    // matmul address-modifier programming. That path programs the SrcB cr-reset / reduced increments
    // so the fixed no-mop replay stays confined to the tile's actual face-rows.
    // Note: no-MOP matmul intentionally NEVER touches ADDR_MOD_3 so SDPA's
    // reduce_max_row_configure_addrmod_reinit_minimal() retains its +20 DEST jump across transitions.
    const bool is_full_tile =
        (in0_tile_r_dim == TILE_R_DIM) && (in0_tile_c_dim == TILE_C_DIM) && (in1_tile_r_dim == TILE_R_DIM) && (in1_tile_c_dim == TILE_C_DIM) && !partial_face;
    if (!is_full_tile)
    {
        matmul_spec_configure_addrmod<math_fidelity, THROTTLE_LEVEL, false /*ROW_MOP*/, In1Alt, WriteBias>(
            transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, 0u /*linear_dst_stride*/);
        if constexpr (THROTTLE_LEVEL == 0 && high_fidelity)
        {
            if (linear_dst_stride != 0)
            {
                // Preserve dest_cr across fidelity phases of the same tile.
                constexpr hal_lib::addr_mod::Math rewind_src_dest_cr_next_fidelity {
                    .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = 1}};
                hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_src_dest_cr_next_fidelity, WriteBias>();
            }
        }
        return;
    }

    // MVMUL does D = B*A

    // Inner Loop --> 32/8 = 4 times for the full 32x16 face
    // DEST -- 8 rows are calculated each time
    // SRCB -- 8 rows are needed
    // SRCA -- full 16x16 gets used -- hardware will pair cols of A with rows of B
    // D[8,16] = B[8,16] * A[16,16]
    constexpr hal_lib::addr_mod::Math step_srcb_dest_rows {.srcb = {.incr = 8}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod0, step_srcb_dest_rows, WriteBias>();

    if constexpr (THROTTLE_LEVEL == 0 && high_fidelity)
    {
        if (linear_dst_stride != 0)
        {
            // Preserve dest_cr across fidelity phases of the same tile (execute steps dest via ADDR_MOD_6).
            constexpr hal_lib::addr_mod::Math rewind_src_dest_cr_next_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.cr = 1}, .fidelity = {.incr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_src_dest_cr_next_fidelity, WriteBias>();
        }
        else
        {
            constexpr hal_lib::addr_mod::Math rewind_all_next_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_all_next_fidelity, WriteBias>();
        }
    }
    else
    {
        // reset all, increment fidelity if we have more fidelity phases
        constexpr hal_lib::addr_mod::Math rewind_all_next_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.incr = fidelity_increment}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod5, rewind_all_next_fidelity, WriteBias>();
    }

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

    constexpr hal_lib::addr_mod::Math rewind_srca_next_srcb_half {.srca = {.cr = 1}, .srcb = {.incr = 32, .cr = 1}, .dest = {.incr = 8}};
    hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod2, rewind_srca_next_srcb_half, WriteBias>();

    if (transpose)
    {
        constexpr hal_lib::addr_mod::Math wrap_srcb_transposed {.srca = {.incr = 16, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, wrap_srcb_transposed, WriteBias>();
    }
    else
    {
        constexpr hal_lib::addr_mod::Math wrap_srcb {.srca = {.incr = 32, .cr = 1}, .srcb = {.incr = 48, .cr = 1}, .dest = {.cr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod4, wrap_srcb, WriteBias>();
    }
}

template <MathFidelity math_fidelity = MathFidelity::LoFi, int THROTTLE_LEVEL = 0, bool In1Alt = false>
inline void matmul_spec_configure_addrmod_reinit(
    const bool transpose                        = false,
    const std::uint32_t in0_tile_r_dim          = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim          = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim          = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim          = TILE_C_DIM,
    const bool partial_face                     = false,
    [[maybe_unused]] const std::uint32_t ct_dim = 1,
    [[maybe_unused]] const std::uint32_t rt_dim = 1)
{
    // Reinit must restore the address-modifier contract used by replay.
    // Dynamic no-MOP never touches ADDR_MOD_6 in execute (keeps zero per-call FPU stalls); ADDR_MOD_5 rewinds dest.
    matmul_spec_configure_addrmod_no_mop<math_fidelity, THROTTLE_LEVEL, In1Alt, false /*WriteBias*/>(
        transpose, in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, 0u /*linear_dst_stride*/);
}

// Number of MVMULs (including the trailing fidelity/clear op) in the no-mop replay image for the given
// operand geometry. Mirrors the replay_buf_len formula in the regular matmul_configure_mop so the tiny
// (16x32 / 32x16) face-row-confined sequences record and replay the correct length.
constexpr std::uint32_t matmul_spec_no_mop_replay_len(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    const bool partial_face)
{
    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);
    return (is_in0_16x32 && is_in1_32x16) ? 4 : ((is_in0_16x32 || is_in1_32x16 || is_in0_32x16 || is_in1_16x32) ? (partial_face ? 4 : 8) : 16);
}

template <MathFidelity math_fidelity, bool In1Alt = false, bool OmitFinalLoFi = false>
inline void matmul_spec_configure_mop_custom(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t in0_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in0_tile_c_dim = TILE_C_DIM,
    const std::uint32_t in1_tile_r_dim = TILE_R_DIM,
    const std::uint32_t in1_tile_c_dim = TILE_C_DIM,
    const bool partial_face            = false)
{
    // Dynamic no-MOP (OmitFinalLoFi == false) records all replay_buf_len MVMULs including the final
    // AddrMod5 (+ SrcA/SrcB release in LoFi) so LoFi executes in a single TT_REPLAY per tile with zero
    // replay-to-direct MVMUL transition bubble. Static no-MOP (OmitFinalLoFi == true) omits the final
    // LoFi op so execute emits the releasing/linear-dest-stepping MVMUL directly.
    constexpr bool high_fidelity = math_fidelity != MathFidelity::LoFi;
    const bool reuse_a           = ct_dim >= rt_dim;

    const bool is_in1_32x16 = (in1_tile_r_dim > FACE_R_DIM) && (in1_tile_c_dim <= FACE_C_DIM);
    const bool is_in0_16x32 = (in0_tile_r_dim <= FACE_R_DIM) && (in0_tile_c_dim > FACE_C_DIM);
    const bool is_in0_32x16 = (in0_tile_r_dim > FACE_R_DIM) && (in0_tile_c_dim <= FACE_C_DIM);
    const bool is_in1_16x32 = (in1_tile_r_dim <= FACE_R_DIM) && (in1_tile_c_dim > FACE_C_DIM);

    const std::uint32_t replay_buf_len = matmul_spec_no_mop_replay_len(in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face);
    const std::uint32_t record_len     = (high_fidelity || !OmitFinalLoFi) ? replay_buf_len : (replay_buf_len - 1u);

    hal::replay::record(
        hal::replay::BufferRange {ckernel::math::replay_buf_offset, record_len},
        [reuse_a, partial_face, is_in1_32x16, is_in0_16x32, is_in0_32x16, is_in1_16x32]
        {
            hal_lib::matmul_spec_record_tile_mvmul_prefix<In1Alt>(is_in0_16x32, is_in0_32x16, is_in1_32x16, is_in1_16x32, partial_face);
            if constexpr (high_fidelity)
            {
                hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5>(); // non-final phase: rewind srca/srcb/dest_cr, fidelity++
            }
            else if constexpr (!OmitFinalLoFi)
            {
                if (reuse_a)
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcA>();
                }
                else
                {
                    hal_lib::matmul_mvmul<hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::SrcB>();
                }
            }
        });
}

namespace hal_lib
{
template <std::uint32_t EffectivePhases, std::uint32_t ReplayLen, hal::AddressModifier FinalAddrMod, hal::fpu::SourceRelease Release>
inline __attribute__((always_inline)) void no_mop_run_tile_static()
{
    if constexpr (EffectivePhases > 1u)
    {
#pragma GCC unroll 4
        for (std::uint32_t phase = 0; phase + 1u < EffectivePhases; ++phase)
        {
            hal::replay::run<hal::replay::BufferRange {ckernel::math::replay_buf_offset, ReplayLen}>();
        }
    }
    hal::replay::run<hal::replay::BufferRange {ckernel::math::replay_buf_offset, ReplayLen - 1u}>();
    hal_lib::matmul_mvmul<FinalAddrMod, Release>();
}

} // namespace hal_lib

/**
 * @brief Compile-time specialized Blackhole no-MOP matmul init driven by @ref ckernel::MatmulConfig.
 *
 * Resolves tile geometry, replay buffer length, effective fidelity phases (HiFi3/4 elision floored at HiFi2),
 * in1 32x16 4-group DEST alternation, and ADDR_MOD_3 linear-dest stride at compile time.
 */
template <ckernel::MatmulConfig Cfg>
inline void _llk_math_matmul_init_no_mop_static_(const std::uint32_t runtime_transpose = 0)
{
    static_assert(Cfg.throttle == 0, "Static no-MOP matmul specializes THROTTLE_LEVEL == 0");
    static_assert(Cfg.ct_dim > 0 && Cfg.rt_dim > 0, "Static no-MOP matmul requires static ct_dim > 0 and rt_dim > 0");
    constexpr auto S = ckernel::select_bh_matmul_strategy<Cfg>();

    const bool transpose                  = Cfg.runtime_transpose ? (runtime_transpose != 0) : Cfg.transpose;
    constexpr std::uint32_t in0_r         = Cfg.in0_shape.total_row_dim();
    constexpr std::uint32_t in0_c         = Cfg.in0_shape.total_col_dim();
    constexpr std::uint32_t in1_r         = Cfg.in1_shape.total_row_dim();
    constexpr std::uint32_t in1_c         = Cfg.in1_shape.total_col_dim();
    constexpr bool partial_face           = Cfg.in0_shape.face_r_dim < FACE_R_DIM;
    constexpr std::uint32_t linear_stride = matmul_spec_no_mop_linear_dst_stride<S.use_in1_alt>(Cfg.ct_dim, Cfg.rt_dim, in0_r, in0_c, in1_r, in1_c);

    matmul_spec_configure_addrmod_no_mop<Cfg.fidelity, 0 /*THROTTLE_LEVEL*/, S.use_in1_alt, false /*WriteBias*/>(
        transpose, in0_r, in0_c, in1_r, in1_c, partial_face, linear_stride);
    matmul_spec_configure_mop_custom<Cfg.fidelity, S.use_in1_alt, true /*OmitFinalLoFi*/>(Cfg.ct_dim, Cfg.rt_dim, in0_r, in0_c, in1_r, in1_c, partial_face);
    hal_lib::reset_counters_abd_f();
    math::_configure_default_zero_flag_state_();
}

/**
 * @brief Compile-time specialized Blackhole no-MOP matmul reinit (restores addrmods + counters without re-recording replay).
 */
template <ckernel::MatmulConfig Cfg>
inline void _llk_math_matmul_reinit_no_mop_static_(const std::uint32_t runtime_transpose = 0)
{
    static_assert(Cfg.throttle == 0, "Static no-MOP matmul specializes THROTTLE_LEVEL == 0");
    static_assert(Cfg.ct_dim > 0 && Cfg.rt_dim > 0, "Static no-MOP matmul requires static ct_dim > 0 and rt_dim > 0");
    constexpr auto S = ckernel::select_bh_matmul_strategy<Cfg>();

    const bool transpose                  = Cfg.runtime_transpose ? (runtime_transpose != 0) : Cfg.transpose;
    constexpr std::uint32_t in0_r         = Cfg.in0_shape.total_row_dim();
    constexpr std::uint32_t in0_c         = Cfg.in0_shape.total_col_dim();
    constexpr std::uint32_t in1_r         = Cfg.in1_shape.total_row_dim();
    constexpr std::uint32_t in1_c         = Cfg.in1_shape.total_col_dim();
    constexpr bool partial_face           = Cfg.in0_shape.face_r_dim < FACE_R_DIM;
    constexpr std::uint32_t linear_stride = matmul_spec_no_mop_linear_dst_stride<S.use_in1_alt>(Cfg.ct_dim, Cfg.rt_dim, in0_r, in0_c, in1_r, in1_c);

    matmul_spec_configure_addrmod_no_mop<Cfg.fidelity, 0 /*THROTTLE_LEVEL*/, S.use_in1_alt, false /*WriteBias*/>(
        transpose, in0_r, in0_c, in1_r, in1_c, partial_face, linear_stride);
    hal_lib::reset_counters_abd_f();
}

/**
 * @brief Compile-time specialized Blackhole no-MOP matmul execute with built-in @p k_steps accumulation.
 *
 * Uses compile-time immediate @c TT_OP_REPLAY lengths, compile-time HiFi3/4 phase elision, ADDR_MOD_3 linear-dest
 * stepping, and hoists @c set_dst_write_addr outside the entire @p k_steps loop for 1x1, reuse_a, and ct==1 shapes.
 */
template <ckernel::MatmulConfig Cfg>
inline void _llk_math_matmul_no_mop_static_(const std::uint32_t dst_index, const std::uint32_t k_steps = 1)
{
    static_assert(Cfg.throttle == 0, "Static no-MOP matmul specializes THROTTLE_LEVEL == 0");
    static_assert(Cfg.ct_dim > 0 && Cfg.rt_dim > 0, "Static no-MOP matmul requires static ct_dim > 0 and rt_dim > 0");
    LLK_ASSERT(
        math::src_zero_flag_hw == (requires_disabled_src_zero_flag(math::src_zero_flag_srca_fmt, math::src_zero_flag_srcb_fmt) ? 1u : 0u),
        "no-MOP matmul static: Src zero flag does not hold the operand-driven value; denormal Src results will differ");

    constexpr auto S                      = ckernel::select_bh_matmul_strategy<Cfg>();
    constexpr std::uint32_t in0_r         = Cfg.in0_shape.total_row_dim();
    constexpr std::uint32_t in0_c         = Cfg.in0_shape.total_col_dim();
    constexpr std::uint32_t in1_r         = Cfg.in1_shape.total_row_dim();
    constexpr std::uint32_t in1_c         = Cfg.in1_shape.total_col_dim();
    constexpr bool partial_face           = Cfg.in0_shape.face_r_dim < FACE_R_DIM;
    constexpr std::uint32_t replay_len    = matmul_spec_no_mop_replay_len(in0_r, in0_c, in1_r, in1_c, partial_face);
    constexpr std::uint32_t linear_stride = matmul_spec_no_mop_linear_dst_stride<S.use_in1_alt>(Cfg.ct_dim, Cfg.rt_dim, in0_r, in0_c, in1_r, in1_c);
    constexpr bool high_fidelity          = (S.effective_phases > 1u);

    if constexpr (S.is_1x1)
    {
        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
        if constexpr (high_fidelity)
        {
            constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
                .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
            hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity, false /*WriteBias*/>();
        }
        for (std::uint32_t k = 0; k < k_steps; ++k)
        {
            constexpr hal::AddressModifier final_mod = high_fidelity ? hal::AddressModifier::AddrMod6 : hal::AddressModifier::AddrMod5;
            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, final_mod, hal::fpu::SourceRelease::Both>();
        }
        if constexpr (high_fidelity)
        {
            hal_lib::addr_mod::restore_addr_mod6();
        }
        return;
    }

    if constexpr (linear_stride != 0u)
    {
        constexpr std::uint32_t fidelity_clr = high_fidelity ? 1u : 0u;
        constexpr hal_lib::addr_mod::Math rewind_src_dest_step_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.incr = linear_stride, .cr = 1}, .fidelity = {.clr = fidelity_clr}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_src_dest_step_reset_fidelity, false /*WriteBias*/>();

        if constexpr (S.reuse_a)
        {
            // Entire block is contiguous and ends with dest_cr == 0, so set_dst_write_addr hoists outside k_steps!
            hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
            for (std::uint32_t k = 0; k < k_steps; ++k)
            {
                if constexpr (S.t_dim == 1u)
                {
                    for (std::uint32_t rut = 0; rut + 1u < S.rut_dim; ++rut)
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA>();
                    }
                    if constexpr (high_fidelity)
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                        hal_lib::clear_dst_reg_addr();
                    }
                    else
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>();
                    }
                }
                else
                {
                    for (std::uint32_t t = 0; t < S.t_dim; ++t)
                    {
                        for (std::uint32_t rut = 0; rut + 1u < S.rut_dim; ++rut)
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcA>();
                        }
                        if (t + 1u < S.t_dim)
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                        }
                        else
                        {
                            if constexpr (high_fidelity)
                            {
                                hal_lib::
                                    no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                                hal_lib::clear_dst_reg_addr();
                            }
                            else
                            {
                                hal_lib::
                                    no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>();
                            }
                        }
                    }
                }
            }
        }
        else
        {
            if constexpr (S.t_dim == 1u)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index);
                for (std::uint32_t k = 0; k < k_steps; ++k)
                {
                    for (std::uint32_t rut = 0; rut + 1u < S.rut_dim; ++rut)
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB>();
                    }
                    if constexpr (high_fidelity)
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                        hal_lib::clear_dst_reg_addr();
                    }
                    else
                    {
                        hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>();
                    }
                }
            }
            else
            {
                for (std::uint32_t k = 0; k < k_steps; ++k)
                {
                    for (std::uint32_t t = 0; t < S.t_dim; ++t)
                    {
                        hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_index + t);
                        for (std::uint32_t rut = 0; rut + 1u < S.rut_dim; ++rut)
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::SrcB>();
                        }
                        if constexpr (high_fidelity)
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod6, hal::fpu::SourceRelease::Both>();
                            hal_lib::clear_dst_reg_addr();
                        }
                        else
                        {
                            hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, hal::AddressModifier::AddrMod5, hal::fpu::SourceRelease::Both>();
                        }
                    }
                }
            }
        }
        hal_lib::addr_mod::restore_addr_mod6();
        return;
    }

    // Non-linear static fallback
    constexpr hal::fpu::SourceRelease per_tile_rel = S.reuse_a ? hal::fpu::SourceRelease::SrcA : hal::fpu::SourceRelease::SrcB;
    constexpr hal::AddressModifier fallback_mod    = high_fidelity ? hal::AddressModifier::AddrMod6 : hal::AddressModifier::AddrMod5;
    if constexpr (high_fidelity)
    {
        constexpr hal_lib::addr_mod::Math rewind_all_reset_fidelity {
            .srca = {.clr = 1, .cr = 1}, .srcb = {.clr = 1, .cr = 1}, .dest = {.clr = 1, .cr = 1}, .fidelity = {.clr = 1}};
        hal_lib::addr_mod::set_with_bias<hal::AddressModifier::AddrMod6, rewind_all_reset_fidelity, false /*WriteBias*/>();
    }
    for (std::uint32_t k = 0; k < k_steps; ++k)
    {
        for (std::uint32_t t = 0; t < S.t_dim; ++t)
        {
            for (std::uint32_t rut = 0; rut < S.rut_dim; ++rut)
            {
                hal_lib::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(
                    dst_index + (S.reuse_a ? Cfg.ct_dim * t + rut : t + rut * Cfg.ct_dim));
                if (rut + 1u < S.rut_dim)
                {
                    hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, fallback_mod, per_tile_rel>();
                }
                else
                {
                    hal_lib::no_mop_run_tile_static<S.effective_phases, replay_len, fallback_mod, hal::fpu::SourceRelease::Both>();
                }
            }
        }
    }
    if constexpr (high_fidelity)
    {
        hal_lib::addr_mod::restore_addr_mod6();
    }
}
