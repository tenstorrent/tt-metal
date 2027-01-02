// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "experimental/llk_compressed_custom_mm_common.h"
#include "llk_math_common.h"
#include "llk_math_matmul.h"

// Math side of compressed_custom_mm, see experimental/llk_compressed_custom_mm_common.h.
//
// This is the standard matmul MOP, one run per weight tile, with the Input0 tile-rows done one after another. Zero
// weight tiles need no special handling here: the unpack thread sends a zeroed SrcA bank for each of them, so math
// does not read the metadata.

/**
 * @brief Initializes addrmods and the MOP for compressed matrix multiply: Input0 (SrcB) x compressed Input1 (SrcA).
 *
 * @tparam MATH_FIDELITY_TYPE: Requested multiplication fidelity, values = <LoFi/HiFi2/HiFi3/HiFi4>
 * @param src_a_format: SrcA register format (input 1), the format every weight tile unpacks to.
 * @param src_b_format: SrcB register format (input 0).
 * @param src_b_shape: Input 0/SrcB tile shape, [{1, 2, 4, 8, 16}, 32] or [32, 32].
 * @note On the unpack thread, pair with @ref _llk_unpack_compressed_custom_mm_init_ (T0); on the pack thread, pair with
 *       @ref _llk_pack_matmul_init_ (T2).
 * @note @ref _llk_math_compressed_custom_mm_ runs the configured matmul.
 */
template <ckernel::MathFidelity MATH_FIDELITY_TYPE = ckernel::MathFidelity::LoFi>
inline void _llk_math_compressed_custom_mm_init_(const DataFormat src_a_format, const DataFormat src_b_format, const ckernel::TensorShape src_b_shape)
{
    LLK_ASSERT(
        _llk_compressed_custom_mm_is_valid_src_b_shape_(src_b_shape), "compressed_custom_mm supports in0 tile shapes [{1, 2, 4, 8, 16}, 32] and [32, 32] only");

    // The MOP multiplies one tile, releases SrcA and steps Dest to the next output tile, for any ct_dim and rt_dim.
    _llk_math_matmul_init_<MATH_FIDELITY_TYPE>(
        src_a_format, src_b_format, 1 /*ct_dim*/, 1 /*rt_dim*/, src_b_shape, ckernel::DEFAULT_TENSOR_SHAPE /*src_a_shape*/);
}

/**
 * @brief Does compressed matrix multiply for one Input0 tile-row: Output [1, ct_dim] += Input0 [1, kt_dim] x Input1
 *        [kt_dim, ct_dim].
 *
 * Accumulates the ct_dim output tiles in Dest over kt_dim, starting at dst_index.
 *
 * @param dst_index: Tile index of the first output tile in the destination register.
 * @param kt_dim: Number of tiles in the common dimension, values >= 1.
 * @param ct_dim: Number of tiles in the column dimension of Input 1, values >= 1. The output must fit one Dest section.
 * @note Call @ref _llk_math_compressed_custom_mm_init_ before this function.
 * @note On the unpack thread, pair with @ref _llk_unpack_compressed_custom_mm_ with the same kt_dim and ct_dim.
 * @note The Dest sync mode and width are not known here. A caller that knows them should assert that the output fits:
 *       dst_index + ct_dim <= @ref get_dest_max_tiles, after the init.
 */
inline void _llk_math_compressed_custom_mm_(const std::uint32_t dst_index, const std::uint32_t kt_dim, const std::uint32_t ct_dim)
{
    LLK_ASSERT(kt_dim >= 1 && ct_dim >= 1, "compressed_custom_mm: kt_dim and ct_dim must be at least 1");

    ckernel::math::_set_dst_write_addr_by_rows_(dst_index);

    for (std::uint32_t k = 0; k < kt_dim; k++)
    {
        for (std::uint32_t c = 0; c < ct_dim; c++)
        {
            ckernel::ckernel_template::run_bank0_sw_cntl(ckernel::instrn_buffer);
        }

        // Release SrcB and go back to the first output tile for the next k.
        TTI_SETRWC(ckernel::p_setrwc::CLR_B, 0 /*rwc_cr*/, 0 /*rwc_val*/, ckernel::p_setrwc::SET_ABD_F);
    }
}

/**
 * @brief Does compressed matrix multiply for rt_dim Input0 tile-rows: Output [rt_dim, ct_dim] += Input0
 *        [rt_dim, kt_dim] x Input1 [kt_dim, ct_dim].
 *
 * Runs the execute for one tile-row once per row. Output tile (r, c) is Dest tile dst_index + r * ct_dim + c.
 *
 * @param dst_index: Tile index of the first output tile in the destination register.
 * @param kt_dim: Number of tiles in the common dimension, values >= 1.
 * @param ct_dim: Number of tiles in the column dimension of Input 1, values >= 1.
 * @param rt_dim: Number of Input 0 tile-rows, values >= 1. The rt_dim * ct_dim output tiles must fit one Dest section.
 * @note Call @ref _llk_math_compressed_custom_mm_init_ before this function.
 * @note On the unpack thread, pair with the @ref _llk_unpack_compressed_custom_mm_ that takes rt_dim, with the same
 *       rt_dim, kt_dim and ct_dim. With rt_dim = 1 this function does what the execute for one tile-row does, so
 *       the unpack execute for one tile-row pairs with it as well.
 * @note The Dest sync mode and width are not known here. A caller that knows them should assert that the output fits:
 *       dst_index + rt_dim * ct_dim <= @ref get_dest_max_tiles, after the init.
 */
inline void _llk_math_compressed_custom_mm_(const std::uint32_t dst_index, const std::uint32_t kt_dim, const std::uint32_t ct_dim, const std::uint32_t rt_dim)
{
    LLK_ASSERT(rt_dim >= 1, "compressed_custom_mm: rt_dim must be at least 1");

    for (std::uint32_t r = 0; r < rt_dim; r++)
    {
        _llk_math_compressed_custom_mm_(dst_index + r * ct_dim /*dst_index*/, kt_dim, ct_dim);
    }
}
