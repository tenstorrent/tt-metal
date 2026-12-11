// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "llk_assert.h"
#include "llk_math_common_api.h"
#include "experimental/llk_math_matmul_reuse.h"

/*************************************************************************
 * LLK MATMUL, ONE SOURCE REGISTER RELEASED A PRODUCT
 *************************************************************************/

/**
 * @brief Initializes a single-tile matmul of Input 0 * Input 1 -> SrcB * SrcA whose products release the source
 * registers one at a time.
 *
 * Configures the ALU data formats as llk_math_matmul_init does, then programs the matmul with a closing MVMUL that
 * keeps both source registers.
 *
 * @tparam math_fidelity: 0 = LoFi, 2 = HiFi2, 3 = HiFi3, 4 = HiFi4 - controls precision of multiplication when
 * math is in Fp32 format
 * @param operandA: Logical dataflow buffer identifier for input 0 (-> SrcB)
 * @param operandB: Logical dataflow buffer identifier for input 1 (-> SrcA)
 * @note MxFp4 operands are not supported (matmul runs them in the 2x formats).
 * @note @ref llk_math_matmul_reuse_tile runs one product.
 */
template <ckernel::MathFidelity math_fidelity>
inline void llk_math_matmul_reuse_init(const std::uint32_t operandA, const std::uint32_t operandB) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    LLK_ASSERT(
        static_cast<DataFormat>(get_operand_src_format(operandA_id)) != DataFormat::MxFp4 &&
            static_cast<DataFormat>(get_operand_src_format(operandB_id)) != DataFormat::MxFp4,
        "llk_math_matmul_reuse_init: MxFp4 operands run matmul in 2x formats, which it does not support");
    const DataFormat srcB_format = static_cast<DataFormat>(get_operand_dst_format(operandA_id));
    const DataFormat srcA_format = static_cast<DataFormat>(get_operand_dst_format(operandB_id));
    LLK_ASSERT(
        !is_2x_format(srcA_format) && !is_2x_format(srcB_format),
        "llk_math_matmul_reuse_init: 2x source formats are not supported");

    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(srcA_format, srcB_format);
    _llk_math_matmul_reuse_init_<math_fidelity>(
        srcA_format, srcB_format, get_operand_tensor_shape(operandA_id), get_operand_tensor_shape(operandB_id));
}

/**
 * @brief Multiplies the tiles in SrcB and SrcA into DEST tile dst_index, then releases the source registers in
 * clear_src.
 *
 * @param dst_index: Tile index into the destination register
 * @param clear_src: Source registers to release, values = <p_setrwc::CLR_A (input 1) / CLR_B (input 0) / CLR_AB>
 * @note Call @ref llk_math_matmul_reuse_init first.
 */
inline void llk_math_matmul_reuse_tile(const std::uint32_t dst_index, const std::uint32_t clear_src) {
    LLK_ASSERT(
        (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_matmul_reuse_tile: dst_index exceeds dest capacity");
    _llk_math_matmul_reuse_tile_(dst_index, clear_src);
}
