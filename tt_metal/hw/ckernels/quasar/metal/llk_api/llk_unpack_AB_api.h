// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_unpack_binary_broadcast_operands.h"
#include "llk_unpack_binary_operands.h"
#include "llk_unpack_common_api.h"
#include "api/dataflow/dataflow_buffer.h"

/*************************************************************************
 * LLK UNPACK AB
 *************************************************************************/

/**
 * @brief Initialization for unpack of binary operations, uses SrcA & SrcB
 * @details Sets up MOP for unpacking binary operands
 * operandA will be used for UNPACKER0 -> SRCA
 * operandB will be used for UNPACKER1 -> SRCB
 *
 * Each operand's table entry (operandA on Unp0 / UNPACR0, operandB on Unp1 / UNPACR1) is
 * programmed here; the DFB ids are used only to fetch buffer info, never as BFD ids. Each engine
 * has one fixed BFD id (see ckernel_buf_desc.h), so re-init before re-execute whenever the operand
 * changes.
 *
 * Tile shapes: BType NONE takes any tile shape, except that MX operands must be 32x32 or 16x16. The broadcast
 * types take 32x32 and 16x32 tiles only.
 *
 * @tparam BType: Broadcast type for SrcB; one of {NONE, ROW, COL, SCALAR}.
 * @param operandA: The input operand dataflow buffer for source A
 * @param operandB: The input operand dataflow buffer for source B
 * @param transpose: Unused param; only for API compatibility.
 * @note Both operands must have the same tile shape; the unpack MOP is built from operandA's shape.
 */
template <BroadcastType BType = BroadcastType::NONE>
inline void llk_unpack_AB_init(
    const std::uint32_t operandA, const std::uint32_t operandB, [[maybe_unused]] const ckernel::Transpose transpose) {
    // TODO (tt-metal #42916): Once runtime asserts are added for Quasar, assert that transpose is unused
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    // The binary unpack LLKs take one shape for both operands.
    const ckernel::TensorShape tensor_shape_a = get_operand_tensor_shape(operandA_id);
    const ckernel::TensorShape tensor_shape_b = get_operand_tensor_shape(operandB_id);
    LLK_ASSERT(
        tensor_shape_a.face_r_dim == tensor_shape_b.face_r_dim &&
            tensor_shape_a.face_c_dim == tensor_shape_b.face_c_dim &&
            tensor_shape_a.num_faces_r_dim == tensor_shape_b.num_faces_r_dim &&
            tensor_shape_a.num_faces_c_dim == tensor_shape_b.num_faces_c_dim,
        "operandA and operandB must have the same tile shape");

    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP0>(operandA_id);
    constexpr std::uint8_t bfd_a = ckernel::trisc::BFD_ID_UNP0;
    llk_unpack_program_bfd<ckernel::trisc::BFD_ID_UNP1>(operandB_id);
    constexpr std::uint8_t bfd_b = ckernel::trisc::BFD_ID_UNP1;
    llk_unpack_set_unp1_format(operandB_id);

    if constexpr (BType == BroadcastType::NONE) {
        // An MX tile stores all its scales before all its data, but a 2-face tile is unpacked one face at a time,
        // so the second face would read its scales from the data. Only 1- and 4-face MX tiles are supported.
        const std::uint32_t num_faces = tensor_shape_a.total_num_faces();
        LLK_ASSERT(
            !(is_mx_format(static_cast<DataFormat>(unpack_src_format[operandA_id])) ||
              is_mx_format(static_cast<DataFormat>(unpack_src_format[operandB_id]))) ||
                num_faces == 1 || num_faces == ckernel::MAX_NUM_FACES,
            "unpack_AB: MX operands support 32x32 and 16x16 tiles only");
        _llk_unpack_binary_operands_init_(bfd_a, bfd_b, tensor_shape_a, 1);
    } else {
        // Other tile shapes wait for Metal integration coverage (tt-metal #47597).
        constexpr ckernel::TensorShape tensor_shape_16x32 =
            ckernel::tensor_shape_from_tile_dims(ckernel::MAX_FACE_R_DIM, ckernel::MAX_TILE_C_DIM);
        LLK_ASSERT(
            tensor_shape_a == ckernel::DEFAULT_TENSOR_SHAPE || tensor_shape_a == tensor_shape_16x32,
            "eltwise binary broadcast supports 32x32 and 16x32 tiles only");
        _llk_unpack_binary_broadcast_operands_init_<BType>(bfd_a, bfd_b, tensor_shape_a, 1);
    }
}

template <BroadcastType BType = BroadcastType::NONE>
inline void llk_unpack_AB_init(const std::uint32_t operandA, const std::uint32_t operandB) {
    llk_unpack_AB_init<BType>(operandA, operandB, ckernel::Transpose::None);
}

/**
 * @brief Unpacks binary operands for SrcA & SrcB
 * @tparam BType: Broadcast type for SrcB; one of {NONE, ROW, COL, SCALAR}.
 * @param operandA: The logical dataflow buffer id for source A. Used to derive L1 addresses for SrcA unpacking.
 * @param operandB: The logical dataflow buffer id for source B. Used to derive L1 addresses for SrcB unpacking.
 * @param tile_index_a: Position of the tile within this consumer's operandA batch; scaled by the ring stride
 * @param tile_index_b: Position of the tile within this consumer's operandB batch; scaled by the ring stride
 * @param bcast_row_idx: Present for API compatibility with Blackhole binary `llk_unpack_AB` (ROW uses it there).
 *     Unused on Quasar; row selection within the B tile is not implemented in this wrapper.
 */
template <BroadcastType BType = BroadcastType::NONE>
inline void llk_unpack_AB(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    [[maybe_unused]] const std::uint32_t bcast_row_idx = 0) {
    // TODO (tt-metal #42916): Once runtime asserts are added for Quasar, assert that bcast_row_idx is unused
    LLK_TDMA_GUARD_NOTE_TDMA(operandA);  // TEN-4746: real unpack (UNPACR) disarms these dfbs
    LLK_TDMA_GUARD_NOTE_TDMA(operandB);
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP0,
        operandA,
        "unpack_AB: operandA DFB differs from the one llk_unpack_AB_init programmed");
    LLK_REINIT_GUARD_ASSERT_MATCHES(
        ckernel::trisc::BFD_ID_UNP1,
        operandB,
        "unpack_AB: operandB DFB differs from the one llk_unpack_AB_init programmed");

    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    const LocalDFBInterface& local_dfb_interface_a = get_local_dfb_interface(operandA_id);
    const LocalDFBInterface& local_dfb_interface_b = get_local_dfb_interface(operandB_id);
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface_a, "unpack_AB operandA");
    LLK_DFB_ASSERT_MY_CONSUMER(local_dfb_interface_b, "unpack_AB operandB");

    // Consecutive tiles of a batch are stride_size_tiles entries apart, as in llk_unpack_A and on the pack side.
    const std::uint32_t l1_tile_idx_a = dfb_ring_entry(
        local_dfb_interface_a,
        local_dfb_interface_a.tc_slots[local_dfb_interface_a.tc_idx].rd_entry_idx +
            tile_index_a * local_dfb_interface_a.stride_size_tiles);
    const std::uint32_t l1_tile_idx_b = dfb_ring_entry(
        local_dfb_interface_b,
        local_dfb_interface_b.tc_slots[local_dfb_interface_b.tc_idx].rd_entry_idx +
            tile_index_b * local_dfb_interface_b.stride_size_tiles);

    WAYPOINT("UABW");
    if constexpr (BType == BroadcastType::NONE) {
        _llk_unpack_binary_operands_(l1_tile_idx_a, l1_tile_idx_b, get_operand_tensor_shape(operandA_id));
    } else {
        _llk_unpack_binary_broadcast_operands_(l1_tile_idx_a, l1_tile_idx_b, get_operand_tensor_shape(operandA_id));
    }
    WAYPOINT("UABD");
}
