// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_math_common_api.h"
#include "llk_math_matmul.h"
#include "llk_matmul_operand_api.h"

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
*
* @note Known limit, 4-row variant: an MxFp4 operand runs on the table format (Float16_b), see matmul_operand_is_2x.
* No run has exercised a matmul on the 4-row variant (the functional simulator cannot run one), so this path is
* unverified. The paired llk_unpack_AB_matmul_init rejects a transposed MxFp4 operand there.
*/
template <ckernel::MathFidelity math_fidelity>
inline void llk_math_matmul_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    // An MxFp4 operand fed to matmul is unpacked as the 2x-packed src-register format (MxFp4_2x_B) on base Quasar,
    // where there is no non-2x MxFp4 matmul, and keeps the table format (Float16_b) on the 4-row variant, which has
    // no MxFp4_2x formats (matmul_operand_is_2x). The generated unpack_dst_format[] table keeps the op-agnostic MX
    // default (Float16_b), so derive the effective src-register format from the L1 (src) format here; the matching
    // unpacker OUT_DATA_FORMAT override lives in llk_unpack_AB_matmul_init. On base Quasar this reaches the same HW
    // state the old host-side remap produced.
    const auto matmul_src_reg_format = [](const std::uint32_t op_id) -> DataFormat {
        return matmul_operand_is_2x(op_id) ? DataFormat::MxFp4_2x_B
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
        _llk_math_matmul_init_<math_fidelity, false /*EN_DI*/, false /*EN_X2*/>(
            srcA_format, srcB_format, ct_dim, rt_dim, src_b_shape, src_a_shape);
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
 *
 * @brief Performs matrix multiply operation of Input 0 * Input 1 -> SrcB * SrcA, where
 * Input 0 dim = [rt_dim, 1], Input 1 dim = [1, ct_dim]
 * Output is a matrix block of dimension [rt_dim, ct_dim]
 *
 * @param ct_dim: number of tiles in the column dimension for a matrix multiply
 * @param rt_dim: number of tiles in the row dimension for a matrix multiply
 *
 * This function performs the matrix multiply operation of Input 0 * Input 1 -> SrcB * SrcA,
 * Input 0 dim = [rt_dim, 1] -> SrcB reg, Input 1 dim = [1, ct_dim] -> SrcA reg
 * Output is a matrix block of dimension [rt_dim, ct_dim]
 * This function does not iterate over kt_dim, must iterate over kt_dim externally to this function
 * Dest index is always assumed to start at 0 for this operation
 *
 */
inline void llk_math_matmul_block(const std::uint32_t ct_dim, const std::uint32_t rt_dim) {
    LLK_ASSERT(
        (ct_dim * rt_dim <= get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_matmul_block: ct_dim * rt_dim exceeds dest capacity");
    _llk_math_matmul_block_(ct_dim, rt_dim);
}
