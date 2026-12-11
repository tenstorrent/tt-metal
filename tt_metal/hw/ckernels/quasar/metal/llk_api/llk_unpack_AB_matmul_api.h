// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_unpack_matmul.h"
#include "llk_unpack_common_api.h"
#include "llk_matmul_operand_api.h"
#include "api/dataflow/dataflow_buffer.h"

/*************************************************************************
 * LLK UNPACK AB MATMUL
 *************************************************************************/

// Column-strided in1 streaming is not implemented on Quasar; stride 1 is the default contiguous step.
inline void llk_unpack_AB_matmul_set_in1_column_stride(
    [[maybe_unused]] const std::uint32_t in1_cb_id, [[maybe_unused]] const std::uint32_t stride_tiles) {
    LLK_ASSERT(stride_tiles == 1, "Matmul in1 column stride is not supported on Quasar");
}

/**
* @brief Initialize unpacker for matrix multiply

* @tparam TRANSPOSE_EN: Enables transpose of a tile. Required; no default.
* @param operandA: The input0 operand circular buffer
* @param operandB: The input1 operand circular buffer
* @param ct_dim: number of tiles in the column dimension for input1 of matrix multiply
* @param rt_dim: number of tiles in the row dimension for input0 of matrix multiply
* @param kt_dim: number of tiles in the common dimension between input0 & input1 of matrix multiply
*
* This function initializes the unpacker to unpack operand 0 from the input0 operand circular buffer into SrcB
* and operand 1 from the input1 operand circular buffer into SrcA. Matrix multiply FPU operation does SrcB * SrcA.
*
* Each operand's table entry (fixed per-engine BFD id) is programmed here;
* the DFB ids are used only to fetch buffer info, never as BFD ids. Mind the role flip: operandA feeds
* UNPACR1 -> SrcB (Unp1) and operandB feeds UNPACR0 -> SrcA (Unp0).
* Operand tile shapes are read from circular-buffer metadata.
*
* @note Known limit, 4-row variant: an MxFp4 operand is unpacked to the table format (Float16_b), see
* matmul_operand_is_2x. No run has exercised a matmul on the 4-row variant (the functional simulator cannot run
* one), so this path is unverified. A transposed MxFp4 operand (TRANSPOSE_EN) is rejected by LLK_ASSERT there.
*/
template <bool TRANSPOSE_EN>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim) {
    // In0 -> srcB (UNPACR1)
    // In1 -> srcA (UNPACR0)
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    const ckernel::TensorShape src_b_shape = get_operand_tensor_shape(operandA_id);
    const ckernel::TensorShape src_a_shape = get_operand_tensor_shape(operandB_id);
    LLK_ASSERT(
        ckernel::validate_matmul_tensor_shapes_(src_b_shape, src_a_shape),
        "unsupported SrcB/input0 and SrcA/input1 TensorShape pair for matmul");

    // Base Quasar unpacks an MxFp4 operand as the 2x-packed src-register format (MxFp4_2x_B), and 2x dataformats
    // are currently unsupported with transpose.
    LLK_ASSERT(
        !TRANSPOSE_EN || !matmul_operand_is_2x(operandB_id), "matmul SrcA transpose is not supported for 2x-format inputs");
    // The 4-row variant unpacks MxFp4 to the table format instead, and no run has exercised that with transpose.
    LLK_ASSERT(
        !TRANSPOSE_EN || ckernel::trisc::HAS_MXFP4_2X_SRC_FORMAT ||
            static_cast<DataFormat>(get_operand_src_format(operandB_id)) != DataFormat::MxFp4,
        "matmul SrcA transpose of an MxFp4 input is unverified on the 4-row variant");

    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(operandA_id);
    constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP1;
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(operandB_id);
    constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP0;

    _llk_unpack_matmul_init_<TRANSPOSE_EN>(bfd_a, bfd_b, ct_dim, rt_dim, kt_dim, src_b_shape, src_a_shape);

    // On base Quasar an MxFp4 operand feeding matmul is unpacked as the 2x-packed src-register format (MxFp4_2x_B).
    // The generated unpack_dst_format[] table keeps the op-agnostic MX default (Float16_b, needed by non-matmul MxFp4
    // ops), so override only the unpacker gasket OUT_DATA_FORMAT here. Safe: this runs at init with the unpacker idle
    // (before the first UNPACR), OUT_DATA_FORMAT is a shadow register, and the buffer descriptor (keyed on the MxFp4
    // L1 format + tile geometry) is unchanged. EN_32BIT_DEST does not affect the MxFp4->MxFp4_2x_B reconfig validity,
    // so pass false. The 4-row variant has no MxFp4_2x formats and keeps the table format (matmul_operand_is_2x).
    if (matmul_operand_is_2x(operandB_id)) {
        _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_A, false>(
            get_operand_src_format(operandB_id), static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B));
    }
    if (matmul_operand_is_2x(operandA_id)) {
        _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, false>(
            get_operand_src_format(operandA_id), static_cast<std::uint32_t>(DataFormat::MxFp4_2x_B));
    }
}

/**
 * @brief Undo the MxFp4 -> MxFp4_2x_B unpacker OUT_DATA_FORMAT override from @ref llk_unpack_AB_matmul_init.
 *
 * @param operandA: The input0 operand circular buffer (matches the matmul init call)
 * @param operandB: The input1 operand circular buffer
 *
 * Restores each MxFp4 operand's unpacker OUT_DATA_FORMAT to the op-agnostic unpack_dst_format[]
 * value (Float16_b), so a following NON-matmul op on the same MxFp4 buffer unpacks correctly. This
 * explicit restore is required because the non-matmul unpack inits never reprogram OUT_DATA_FORMAT,
 * and llk_unpack_reconfig_data_format is silently skipped for a same-format operand
 * (should_reconfig_src_reg_df keys on the generated table, which never saw the 2x override).
 *
 * @note Call after all matmuls, before initializing the next op, whenever an MxFp4 matmul operand is
 * reused by a non-matmul op in the same kernel.
 * Same UNP mapping as init: In0(operandA)->SrcB->UNP_B, In1(operandB)->SrcA->UNP_A.
 */
inline void llk_unpack_AB_matmul_uninit(const std::uint32_t operandA, const std::uint32_t operandB) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    if (matmul_operand_is_2x(operandB_id)) {
        _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_A, false>(
            get_operand_src_format(operandB_id), unpack_dst_format[operandB_id]);
    }
    if (matmul_operand_is_2x(operandA_id)) {
        _llk_unpack_reconfig_data_format_src_<p_unpacr::UNP_B, false>(
            get_operand_src_format(operandA_id), unpack_dst_format[operandA_id]);
    }
}

/**
 * @brief Runtime-transpose overload, signature-compatible with the Wormhole/Blackhole llk_api.
 *
 * Quasar takes transpose as a template argument, but the shared Compute API passes it as a runtime
 * value. This overload absorbs that difference here rather than forcing an arch branch into the
 * Compute API.
 *
 * @param operandA: The input0 operand circular buffer
 * @param operandB: The input1 operand circular buffer
 * @param transpose: Transpose flag; enables srcA transpose
 * @param ct_dim: number of tiles in the column dimension for input1 of matrix multiply
 * @param rt_dim: number of tiles in the row dimension for input0 of matrix multiply
 * @param kt_dim: number of tiles in the common dimension between input0 & input1 of matrix multiply
 */
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1) {
    if (transpose == 0) {
        llk_unpack_AB_matmul_init<false /*TRANSPOSE_EN*/>(operandA, operandB, ct_dim, rt_dim, kt_dim);
    } else {
        llk_unpack_AB_matmul_init<true /*TRANSPOSE_EN*/>(operandA, operandB, ct_dim, rt_dim, kt_dim);
    }
}

/**
 *
 * @brief Performs unpack operation for matrix multiply such that:
 *
 * @param operandA: The input0 operand circular buffer
 * @param operandB: The input1 operand circular buffer
 * @param tile_index_a: The index into the input0 CB (UNPACKER1 -> SRCB)
 * @param tile_index_b: The index into the input1 CB (UNPACKER0 -> SRCA)
 * @param ct_dim: number of tiles in the column dimension for input1 of matrix multiply
 * @param rt_dim: number of tiles in the row dimension for input0 of matrix multiply
 * @param kt_dim: number of tiles in the common dimension between input0 & input1 of matrix multiply
 *
 * This function unpacks input0 and input1 operands from the input circular buffers to the src registers such that:
 * Input 0 -> unpack to SrcB
 * Input 1 -> unpack to SrcA
 * The matrix multiply has the following dimensions:
 * Output [rt_dim, ct_dim] = Input0 [rt_dim, kt_dim] x Input1 [kt_dim, ct_dim]
 * This unpacker only sets up Input0 [rt_dim, 1] x Input1 [1, ct_dim]
 * kt_dim is assumed to be iterated over outside this api call
 * Operand tile shapes are read from circular-buffer metadata.
 */
inline void llk_unpack_AB_matmul(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1) {
    // In0/InA -> srcB
    // In1/InB -> srcA
    LLK_TDMA_GUARD_NOTE_TDMA(operandA);  // TEN-4746: real unpack (UNPACR) disarms these dfbs
    LLK_TDMA_GUARD_NOTE_TDMA(operandB);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1,
        operandA,
        "unpack_AB_matmul operandA DFB differs from the one llk_unpack_AB_matmul_init programmed");
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0,
        operandB,
        "unpack_AB_matmul operandB DFB differs from the one llk_unpack_AB_matmul_init programmed");

    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    const ckernel::TensorShape src_b_shape = get_operand_tensor_shape(operandA_id);
    const ckernel::TensorShape src_a_shape = get_operand_tensor_shape(operandB_id);

    const LocalDFBInterface& local_dfb_interface_a = get_local_dfb_interface(operandA_id);
    const LocalDFBInterface& local_dfb_interface_b = get_local_dfb_interface(operandB_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface_a, "unpack_AB_matmul operandA");
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface_b, "unpack_AB_matmul operandB");

    const std::uint32_t l1_tile_idx_0 =
        local_dfb_interface_a.tc_slots[local_dfb_interface_a.tc_idx].rd_entry_idx + tile_index_a;
    const std::uint32_t l1_tile_idx_1 =
        local_dfb_interface_b.tc_slots[local_dfb_interface_b.tc_idx].rd_entry_idx + tile_index_b;

    WAYPOINT("UPMW");
    _llk_unpack_matmul_(ct_dim, rt_dim, kt_dim, l1_tile_idx_0, l1_tile_idx_1, src_b_shape, src_a_shape);
    WAYPOINT("UPMD");
}
