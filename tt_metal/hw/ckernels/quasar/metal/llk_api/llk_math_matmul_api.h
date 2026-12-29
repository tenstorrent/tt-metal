// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_math_common_api.h"
#include "llk_math_matmul.h"

/*************************************************************************
 * LLK MATMUL
 *************************************************************************/

/**
*
* @brief Initialize matrix multiply operation of Input 0 * Input 1 -> SrcB * SrcA

* @tparam math_fidelity: 0 = LoFi, 2 = HiFi2, 3 = HiFi3, 4 = HiFi4 - controls precision of multiplication when
* math is in Fp32 format
* @param operandA: Logical dataflow buffer identifier for input 0 (-> SrcB)
* @param operandB: Logical dataflow buffer identifier for input 1 (-> SrcA)
* @param ct_dim: number of tiles in the column dimension for a matrix multiply
* @param rt_dim: number of tiles in the row dimension for a matrix multiply
*
* This function initializes the matrix multiply operation where:
* Input 0 * Input 1 -> SrcB * SrcA
* Input 0 dim = [rt_dim, 1], Input 1 dim = [1, ct_dim]
* Output is a matrix block of dimension [rt_dim, ct_dim]
* Operand tile shapes are read from circular-buffer metadata. The 2x path requires full 32x32 tiles.
*/
template <ckernel::MathFidelity math_fidelity>
inline void llk_math_matmul_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    // MxFp4 fed to matmul is unpacked as the 2x-packed src-register format (MxFp4_2x_B) where it exists (base Quasar;
    // see is_operand_mxfp4_2x). The generated unpack_dst_format[] table keeps the op-agnostic MX default (Float16_b),
    // so derive the effective src-register format here; the matching unpacker OUT_DATA_FORMAT override lives in
    // llk_unpack_AB_matmul_init.
    const auto matmul_src_reg_format = [](const std::uint32_t op_id) -> DataFormat {
        return is_operand_mxfp4_2x(op_id) ? DataFormat::MxFp4_2x_B
                                           : static_cast<DataFormat>(get_operand_dst_format(op_id));
    };
    const DataFormat srcB_format = matmul_src_reg_format(operandA_id);
    const DataFormat srcA_format = matmul_src_reg_format(operandB_id);
    const ckernel::TensorShape src_b_shape = get_operand_tensor_shape(operandA_id);
    const ckernel::TensorShape src_a_shape = get_operand_tensor_shape(operandB_id);
    LLK_ASSERT(
        is_2x_format(srcA_format) == is_2x_format(srcB_format),
        "SrcA and SrcB must both be 2x formats or both non-2x formats");

    // These are the per-op effective src-register formats, which for MxFp4 deviate from the
    // op-agnostic unpack_dst_format[] table. The tracker keys on the formats, so the deviation is
    // programmed and a repeat call is free.
    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(srcA_format, srcB_format);
    const bool src_2x = is_2x_format(srcA_format) && is_2x_format(srcB_format);
    if (src_2x) {
        _llk_math_matmul_init_<math_fidelity, false /*EN_DI*/, true /*EN_X2*/>(
            srcA_format, srcB_format, ct_dim, rt_dim, src_b_shape, src_a_shape);
    } else {
        LLK_ASSERT(
            ckernel::validate_matmul_tensor_shapes_(src_b_shape, src_a_shape),
            "unsupported SrcB/input0 and SrcA/input1 TensorShape pair for matmul");
        const std::uint8_t tile_group =
            ckernel::trisc::matmul_effective_tile_group_<math_fidelity>(ct_dim, rt_dim, src_b_shape, src_a_shape);
        _llk_math_matmul_init_<math_fidelity, false /*EN_DI*/, false /*EN_X2*/>(
            srcA_format, srcB_format, ct_dim, rt_dim, src_b_shape, src_a_shape, tile_group);
    }
}

/**
 * @brief Performs matrix multiply operation, where Input 0, Input 1 and Output are each 1 tile
 *
 * @param dst_index: Tile index into the destination register
 *
 * This function performs the matrix multiply operation of Input 0 * Input 1 -> SrcB * SrcA,
 * Input 0 = 1 tile -> SrcB reg, Input 1 = 1 tile -> SrcA reg,
 * Output = 1 tile -> Dst reg at specified dst_index
 */
inline void llk_math_matmul_tile(const std::uint32_t dst_index) {
    LLK_ASSERT(
        (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_matmul_tile: dst_index exceeds dest capacity");
    _llk_math_matmul_tile_(dst_index);
}

/**
 * @brief Returns the active tile_group (1, 2, or 4) matching the matmul init for operandA x operandB.
 */
template <ckernel::MathFidelity math_fidelity>
inline std::uint8_t llk_math_matmul_tile_group(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    const bool src_2x = is_operand_mxfp4_2x(operandA_id) || is_operand_mxfp4_2x(operandB_id) ||
                        is_2x_format(static_cast<DataFormat>(get_operand_dst_format(operandA_id))) ||
                        is_2x_format(static_cast<DataFormat>(get_operand_dst_format(operandB_id)));
    return ckernel::trisc::matmul_effective_tile_group_<math_fidelity>(
        ct_dim, rt_dim, get_operand_tensor_shape(operandA_id), get_operand_tensor_shape(operandB_id), src_2x);
}

/**
 * @brief Programs the Math Dest base offset register once before a sequence of
 * @ref llk_math_matmul_block<false> K-steps accumulating into the same output block.
 */
inline void llk_math_matmul_set_dest_base() { _llk_math_matmul_set_dest_base_(); }

/**
 * @brief Performs matrix multiply operation of Input 0 * Input 1 -> SrcB * SrcA over a [rt_dim, ct_dim] block.
 *
 * @param ct_dim: number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: number of tiles in the row dimension for a matrix multiply
 * @param tile_group: tiles per streamed bank (1, 2, or 4); must match @ref llk_math_matmul_tile_group
 */
template <bool set_dest_base = true>
inline void llk_math_matmul_block(
    const std::uint32_t ct_dim, const std::uint32_t rt_dim, const std::uint8_t tile_group = 1) {
    LLK_ASSERT(
        (ct_dim * rt_dim <= get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_matmul_block: ct_dim * rt_dim exceeds dest capacity");
    if (tile_group == 1) {
        _llk_math_matmul_block_<set_dest_base>(ct_dim, rt_dim, 1);
    } else {
        _llk_math_matmul_block_<set_dest_base>(ct_dim, rt_dim, tile_group);
    }
}

/**
 * @brief Runs k_steps consecutive block matmul steps into the same output Dest block,
 * programming the Math Dest base once before the K-loop and reusing it across all steps.
 *
 * @param ct_dim: number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: number of tiles in the row dimension for a matrix multiply
 * @param k_steps: number of inner-dimension steps to accumulate
 * @param tile_group: tiles per streamed bank (1, 2, or 4); must match @ref llk_math_matmul_tile_group
 */
inline void llk_math_matmul_block_k(
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t k_steps,
    const std::uint8_t tile_group = 1) {
    LLK_ASSERT(
        (ct_dim * rt_dim <= get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_matmul_block_k: ct_dim * rt_dim exceeds dest capacity");
    if (k_steps == 0) {
        return;
    }
    _llk_math_matmul_set_dest_base_();
    if (tile_group == 1) {
        for (std::uint32_t k = 0; k < k_steps; k++) {
            _llk_math_matmul_block_<false /*SET_DEST_BASE*/>(ct_dim, rt_dim, 1);
        }
    } else {
        for (std::uint32_t k = 0; k < k_steps; k++) {
            _llk_math_matmul_block_<false /*SET_DEST_BASE*/>(ct_dim, rt_dim, tile_group);
        }
    }
}
