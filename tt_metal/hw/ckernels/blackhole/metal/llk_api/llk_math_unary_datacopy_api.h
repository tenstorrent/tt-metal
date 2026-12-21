// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_math_common_api.h"
#include "llk_math_eltwise_unary_datacopy.h"
#include "llk_kernel_flags.h"
#include "sanitizer/api.h"

// The math thread's unpack to dest handshake is the unpack API's (LLK_U2D_MAIN_HANDSHAKE)
template <>
struct u2d_math_risc_ack<false> {
    static constexpr bool value = LLK_U2D_MAIN_HANDSHAKE;
};
template <>
struct u2d_math_risc_ack<true> {
    static constexpr bool value = LLK_U2D_MAIN_HANDSHAKE;
};

/*************************************************************************
 * LLK ELTWISE UNARY DATACOPY
 *************************************************************************/

// Unified cores, shared by the CB-id API below and the LLKOperand API (experimental/). They take
// already-resolved scalar formats/geometry; the per-source prologue lives in the callers.
template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool unpack_to_dest = false,
    bool acc_to_dest = false>
inline void llk_math_eltwise_unary_datacopy_impl(
    std::uint32_t dst_index, std::uint32_t src_format, std::uint32_t dst_format) {
    LLK_ASSERT((dst_index < get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()), "");
    _llk_math_eltwise_unary_datacopy_<
        type,
        DST_SYNC_MODE,
        is_fp32_dest_acc_en,
        src_b_bcast_type,
        unpack_to_dest,
        acc_to_dest>(dst_index, src_format, dst_format);
}

template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en = false,
    PackMode pack_mode = PackMode::Default,
    bool acc_to_dest = false,
    bool exact_col_bcast = false>
inline void llk_math_eltwise_unary_datacopy_init_impl(
    const ckernel::TensorShape tensor_shape, std::uint32_t dst_format) {
    static_assert(
        pack_mode == PackMode::Default || pack_mode == PackMode::Tilize,
        "Blackhole math datacopy init supports only PackMode::Default and PackMode::Tilize");

    SAN_HOOK(init<OperationFpuEltwiseUnaryDatacopy>(
        StateVal<OperationFpuEltwiseUnaryDatacopy::DataCopyType>(to_underlying(type)),
        StateVal<OperationFpuEltwiseUnaryDatacopy::BroadcastType>(to_underlying(src_b_bcast_type)),
        StateVal<OperationFpuEltwiseUnaryDatacopy::NumFaces>(tensor_shape.total_num_faces()),
        StateVal<OperationFpuEltwiseUnaryDatacopy::AccumulateToDest>(acc_to_dest),
        StateVal<Operand<Exu::Fpu>::Format>(dst_format)));

    _llk_math_eltwise_unary_datacopy_init_<
        type,
        is_fp32_dest_acc_en,
        src_b_bcast_type,
        is_int_fpu_en,
        pack_mode,
        acc_to_dest,
        exact_col_bcast>(tensor_shape, dst_format);
}

// Kept for the experimental/2_0 callers; remove when they move to TensorShape.
// Outside of asserts the LLK only uses the total face count, so the 1x2 grid picked for num_faces == 2 gives the
// same behaviour as passing num_faces.
template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en = false,
    PackMode pack_mode = PackMode::Default,
    bool acc_to_dest = false>
inline void llk_math_eltwise_unary_datacopy_init_impl(std::uint32_t num_faces, std::uint32_t dst_format) {
    llk_math_eltwise_unary_datacopy_init_impl<
        type,
        is_fp32_dest_acc_en,
        src_b_bcast_type,
        is_int_fpu_en,
        pack_mode,
        acc_to_dest>(ckernel::tensor_shape_from_num_faces(FACE_R_DIM, num_faces), dst_format);
}

template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool unpack_to_dest = false,
    bool acc_to_dest = false>
inline void llk_math_eltwise_unary_datacopy(std::uint32_t dst_index, std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    SAN_HOOK(execute<OperationFpuEltwiseUnaryDatacopy>(
        StateVal<OperationFpuEltwiseUnaryDatacopy::DataCopyType>(to_underlying(type)),
        StateVal<OperationFpuEltwiseUnaryDatacopy::BroadcastType>(to_underlying(src_b_bcast_type)),
        StateVal<OperationFpuEltwiseUnaryDatacopy::NumFaces>(get_operand_num_faces(operand_id)),
        StateVal<OperationFpuEltwiseUnaryDatacopy::AccumulateToDest>(acc_to_dest),
        StateVal<Operand<Exu::Fpu>::Format>(unpack_dst_format[operand_id]),
        StateDiscard<std::uint32_t>(dst_index)));

    // No shape passed: the LLK's DEFAULT_TENSOR_SHAPE makes execute clear Dest zero flags for all 4 faces
    // on 32-bit unpack to dest, regardless of operand shape.
    llk_math_eltwise_unary_datacopy_impl<type, is_fp32_dest_acc_en, src_b_bcast_type, unpack_to_dest, acc_to_dest>(
        dst_index, unpack_src_format[operand_id], unpack_dst_format[operand_id]);
}

template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool unpack_to_dest = false,
    bool acc_to_dest = false>
inline void llk_math_eltwise_unary_datacopy_block(
    std::uint32_t start_dst_index, std::uint32_t ntiles, std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);

    SAN_HOOK(execute<OperationFpuEltwiseUnaryDatacopy>(
        StateVal<OperationFpuEltwiseUnaryDatacopy::DataCopyType>(to_underlying(type)),
        StateVal<OperationFpuEltwiseUnaryDatacopy::BroadcastType>(to_underlying(src_b_bcast_type)),
        StateVal<OperationFpuEltwiseUnaryDatacopy::NumFaces>(get_operand_num_faces(operand_id)),
        StateVal<OperationFpuEltwiseUnaryDatacopy::AccumulateToDest>(acc_to_dest),
        StateVal<Operand<Exu::Fpu>::Format>(unpack_dst_format[operand_id]),
        StateDiscard<std::uint32_t>(start_dst_index),
        StateDiscard<std::uint32_t>(ntiles)));

    // Must decide as llk_unpack_A_block does on the unpack thread: one handshake per block of four-face 32-bit tiles,
    // and none in a kernel on main's handshake (LLK_U2D_MAIN_HANDSHAKE), whose unpack side keeps the per-tile loop.
    if constexpr (
        !LLK_U2D_MAIN_HANDSHAKE && DST_ACCUM_MODE && unpack_to_dest && type == DataCopyType::A2D &&
        src_b_bcast_type == BroadcastType::NONE) {
        if (ntiles >= 2 && is_32bit_input(unpack_src_format[operand_id], unpack_dst_format[operand_id]) &&
            get_operand_num_faces(operand_id) == 4) {
            LLK_ASSERT(
                (start_dst_index + ntiles <= get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()), "");
            _llk_math_eltwise_unary_datacopy_block_<
                type,
                DST_SYNC_MODE,
                DST_ACCUM_MODE,
                src_b_bcast_type,
                unpack_to_dest>(
                start_dst_index, ntiles, unpack_src_format[operand_id], unpack_dst_format[operand_id], 4 /*num_faces*/);
            return;
        }
    }

    for (std::uint32_t dst_index = start_dst_index; dst_index < start_dst_index + ntiles; dst_index++) {
        LLK_ASSERT((dst_index < get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()), "");

        // No shape passed: execute clears Dest zero flags for all 4 faces on 32-bit unpack to dest,
        // regardless of operand shape.
        _llk_math_eltwise_unary_datacopy_<
            type,
            DST_SYNC_MODE,
            is_fp32_dest_acc_en,
            src_b_bcast_type,
            unpack_to_dest,
            acc_to_dest>(dst_index, unpack_src_format[operand_id], unpack_dst_format[operand_id]);
    }
}

template <
    DataCopyType type,
    bool is_fp32_dest_acc_en,
    BroadcastType src_b_bcast_type = BroadcastType::NONE,
    bool is_int_fpu_en = false,
    PackMode pack_mode = PackMode::Default,
    bool acc_to_dest = false,
    bool exact_col_bcast = false>
inline void llk_math_eltwise_unary_datacopy_init(const std::uint32_t operand) {
    const std::uint32_t operand_id = get_operand_id(operand);
    llk_math_eltwise_unary_datacopy_init_impl<
        type,
        is_fp32_dest_acc_en,
        src_b_bcast_type,
        is_int_fpu_en,
        pack_mode,
        acc_to_dest,
        exact_col_bcast>(get_operand_tensor_shape(operand_id), get_operand_dst_format(operand_id));
}

template <BroadcastType src_b_bcast_type = BroadcastType::NONE, bool unpack_to_dest = false>
inline void llk_math_eltwise_unary_datacopy_uninit() {
    SAN_HOOK(uninit<OperationFpuEltwiseUnaryDatacopy>(
        StateVal<OperationFpuEltwiseUnaryDatacopy::BroadcastType>(to_underlying(src_b_bcast_type)),
        StateDiscard<bool>(unpack_to_dest)));
    _llk_math_eltwise_unary_datacopy_uninit_<src_b_bcast_type, unpack_to_dest>();
}
