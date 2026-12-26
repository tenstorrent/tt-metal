// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common_api.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK AB MATMUL
 *************************************************************************/

// Unified cores, shared by the CB-id API below and the LLKOperand API (experimental/2_0/). Matmul unpack is
// FORMAT-FREE at the op level (src/dst formats are programmed at compute_kernel_hw_startup<SrcOrder::Reverse>),
// so the cores take only the in0/in1 tile shapes + runtime addresses + per-tile sizes. The LLK maps
// in0 -> SrcB and in1 -> SrcA.
inline void llk_unpack_AB_matmul_init_impl(
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape) {
    _llk_unpack_AB_matmul_init_<0, 0, DST_SYNC_MODE>(
        transpose, ct_dim, rt_dim, kt_dim, in0_tensor_shape, in1_tensor_shape);
}

inline void llk_unpack_AB_matmul_impl(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim) {
    WAYPOINT("UPMW");
    _llk_unpack_AB_matmul_<0, 0, DST_SYNC_MODE>(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        in0_tensor_shape,
        in1_tensor_shape,
        ct_dim,
        rt_dim,
        kt_dim);
    WAYPOINT("UPMD");
}

// Kept for the experimental/2_0 callers; remove when they move to TensorShape.
// Face grid: 4 faces -> 2x2, 1 -> 1x1, 2 -> 1x2 if partial (16x32, 8x32, ...) else 2x1 (32x16).
// unpA (SrcA) is in1, unpB (SrcB) is in0.
inline void llk_unpack_AB_matmul_init_impl(
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const std::uint32_t unpA_face_r_dim,
    const std::uint32_t unpB_face_r_dim,
    const std::uint32_t unpA_num_faces,
    const std::uint32_t unpB_num_faces,
    const bool partial_face_a,
    const bool partial_face_b) {
    // make_tensor_shape_from_legacy maps 2 faces to 1x2 only; the non-partial 2x1 case is built explicitly.
    const auto shape_from_legacy =
        [](const std::uint32_t face_r_dim, const std::uint32_t num_faces, const bool partial_face) {
            const std::uint8_t fr = static_cast<std::uint8_t>(face_r_dim);
            return (num_faces == 2 && !partial_face)
                       ? ckernel::make_tensor_shape(fr, ckernel::MAX_FACE_C_DIM, ckernel::MAX_NUM_FACES_R_DIM, 1)
                       : ckernel::make_tensor_shape_from_legacy(fr, static_cast<std::uint8_t>(num_faces));
        };
    const ckernel::TensorShape in0_tensor_shape = shape_from_legacy(unpB_face_r_dim, unpB_num_faces, partial_face_b);
    const ckernel::TensorShape in1_tensor_shape = shape_from_legacy(unpA_face_r_dim, unpA_num_faces, partial_face_a);
    LLK_ASSERT(
        (in1_tensor_shape.total_row_dim() < TILE_R_DIM) == partial_face_a &&
            (in0_tensor_shape.total_row_dim() < TILE_R_DIM) == partial_face_b,
        "matmul partial_face does not match face_r_dim / num_faces");
    llk_unpack_AB_matmul_init_impl(transpose, ct_dim, rt_dim, kt_dim, in0_tensor_shape, in1_tensor_shape);
}

// Kept for the experimental/2_0 callers; remove when they move to TensorShape.
// The execute reads only total_row_dim() < TILE_R_DIM from each shape, so 16x32 (partial) or 32x32 (not partial)
// gives back the passed flag exactly. partial_face_a is SrcA (in1), partial_face_b is SrcB (in0).
inline void llk_unpack_AB_matmul_impl(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const bool partial_face_a,
    const bool partial_face_b,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim) {
    constexpr ckernel::TensorShape partial_shape =
        ckernel::make_tensor_shape(FACE_R_DIM, FACE_C_DIM, 1, ckernel::MAX_NUM_FACES_C_DIM);
    static_assert(
        partial_shape.total_row_dim() == 16 && partial_shape.total_col_dim() == 32, "partial shape must be 16x32");
    llk_unpack_AB_matmul_impl(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        partial_face_b ? partial_shape : ckernel::DEFAULT_TENSOR_SHAPE,  // in0 -> SrcB
        partial_face_a ? partial_shape : ckernel::DEFAULT_TENSOR_SHAPE,  // in1 -> SrcA
        ct_dim,
        rt_dim,
        kt_dim);
}

// Matmul in1 maps to hardware SrcA. CB page sizes already use unpacker address units.
inline void llk_unpack_AB_matmul_set_in1_column_stride(
    const std::uint32_t in1_cb_id, const std::uint32_t stride_tiles) {
    const std::uint32_t operand_id = get_operand_id(in1_cb_id);
    const std::uint32_t tile_size = get_local_cb_interface(operand_id).fifo_page_size;
    _llk_unpack_AB_matmul_set_in1_column_stride_(tile_size, stride_tiles);
}

__attribute__((always_inline)) inline void llk_unpack_AB_matmul_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1) {
    // In0 -> srcB (supports partial face)
    // In1 -> srcA
    const std::uint32_t operandA_id = get_operand_id(operandB);
    const std::uint32_t operandB_id = get_operand_id(operandA);

    [[maybe_unused]] const std::uint32_t unpA_face_r_dim = get_operand_face_r_dim(operandA_id);
    [[maybe_unused]] const std::uint32_t unpB_face_r_dim = get_operand_face_r_dim(operandB_id);

    const bool reuse_a = ct_dim >= rt_dim;
    [[maybe_unused]] const bool partial_face_a = get_operand_partial_face(operandA_id);
    [[maybe_unused]] const bool partial_face_b = get_operand_partial_face(operandB_id);

    [[maybe_unused]] const std::uint32_t unpA_num_faces = get_operand_num_faces(operandA_id);
    [[maybe_unused]] const std::uint32_t unpB_num_faces =
        get_operand_num_faces(operandB_id);  // if partial face -> unpack face by face

    LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
        unpack_src_format[operandA_id],
        unpack_dst_format[operandA_id],
        unpack_src_format[operandB_id],
        unpack_dst_format[operandB_id],
        get_operand_tensor_shape(operandA_id),
        get_operand_tensor_shape(operandB_id)));

    SAN_HOOK(init<OperationUnpackMatmul>(
        StateVal<OperationUnpackMatmul::Transpose>(transpose),
        StateVal<OperationUnpackMatmul::CtDim>(ct_dim),
        StateVal<OperationUnpackMatmul::RtDim>(rt_dim),
        StateVal<OperationUnpackMatmul::KtDim>(kt_dim),
        StateVal<OperationUnpackMatmul::PartialFaceA>(partial_face_a),
        StateVal<OperationUnpackMatmul::PartialFaceB>(partial_face_b),
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::FaceHeightA>(unpA_face_r_dim),
        StateVal<Operand<Exu::Unpack>::FaceHeightB>(unpB_face_r_dim),
        StateVal<Operand<Exu::Unpack>::NumFacesA>(unpA_num_faces),
        StateVal<Operand<Exu::Unpack>::NumFacesB>(unpB_num_faces)));

    llk_unpack_AB_matmul_init_impl(
        transpose,
        ct_dim,
        rt_dim,
        kt_dim,
        get_operand_tensor_shape(operandB_id),   // in0 -> SrcB
        get_operand_tensor_shape(operandA_id));  // in1 -> SrcA
}

inline void llk_unpack_AB_matmul(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1) {
    // In0/InA -> srcB (supports partial face)
    // In1/InB -> srcA

    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    // partial_face is only recorded for the sanitizer; the LLK derives it from the TensorShapes.
    [[maybe_unused]] const bool partial_face_a = get_operand_partial_face(operandB_id);
    [[maybe_unused]] const bool partial_face_b = get_operand_partial_face(operandA_id);

    std::uint32_t base_address_a = get_local_cb_interface(operandA_id).fifo_rd_ptr - 1;
    std::uint32_t base_address_b = get_local_cb_interface(operandB_id).fifo_rd_ptr - 1;

    std::uint32_t tile_size_a = get_local_cb_interface(operandA_id).fifo_page_size;
    std::uint32_t tile_size_b = get_local_cb_interface(operandB_id).fifo_page_size;

    LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
        unpack_src_format[operandB_id],
        unpack_dst_format[operandB_id],
        unpack_src_format[operandA_id],
        unpack_dst_format[operandA_id],
        get_operand_tensor_shape(operandB_id),
        get_operand_tensor_shape(operandA_id)));

    SAN_HOOK(execute<OperationUnpackMatmul>(
        StateVal<OperationUnpackMatmul::CtDim>(ct_dim),
        StateVal<OperationUnpackMatmul::RtDim>(rt_dim),
        StateVal<OperationUnpackMatmul::KtDim>(kt_dim),
        StateVal<OperationUnpackMatmul::PartialFaceA>(partial_face_a),
        StateVal<OperationUnpackMatmul::PartialFaceB>(partial_face_b),
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::FaceHeightA>(get_operand_face_r_dim(operandB_id)),
        StateVal<Operand<Exu::Unpack>::FaceHeightB>(get_operand_face_r_dim(operandA_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesA>(get_operand_num_faces(operandB_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesB>(get_operand_num_faces(operandA_id)),
        StateDiscard<std::uint32_t>(tile_index_a),
        StateDiscard<std::uint32_t>(tile_index_b)));

    llk_unpack_AB_matmul_impl(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        get_operand_tensor_shape(operandA_id),  // in0 -> SrcB
        get_operand_tensor_shape(operandB_id),  // in1 -> SrcA
        ct_dim,
        rt_dim,
        kt_dim);
}

/*************************************************************************
 * LLK UNPACK AB MATMUL 1x1 (Dedicated Blackhole Single-Tile Fast Path)
 *************************************************************************/

template <int PartialFaceA = -1, int PartialFaceB = -1>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_1x1_init_impl(
    const std::uint32_t transpose,
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape) {
    _llk_unpack_AB_matmul_1x1_init_<PartialFaceA, PartialFaceB>(transpose, in0_tensor_shape, in1_tensor_shape);
}

template <int PartialFaceA = -1, int PartialFaceB = -1>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_1x1_impl(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape) {
    WAYPOINT("UPMW");
    _llk_unpack_AB_matmul_1x1_<0, 0, PartialFaceA, PartialFaceB>(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        in0_tensor_shape,
        in1_tensor_shape);
    WAYPOINT("UPMD");
}

__attribute__((always_inline)) inline void llk_unpack_AB_matmul_1x1_init(
    const std::uint32_t operandA, const std::uint32_t operandB, const std::uint32_t transpose = 0) {
    // In0 -> srcB, In1 -> srcA
    const std::uint32_t operandA_id = get_operand_id(operandB);
    const std::uint32_t operandB_id = get_operand_id(operandA);

    [[maybe_unused]] const std::uint32_t unpA_face_r_dim = get_operand_face_r_dim(operandA_id);
    [[maybe_unused]] const std::uint32_t unpB_face_r_dim = get_operand_face_r_dim(operandB_id);
    [[maybe_unused]] const bool partial_face_a = get_operand_partial_face(operandA_id);
    [[maybe_unused]] const bool partial_face_b = get_operand_partial_face(operandB_id);
    [[maybe_unused]] const std::uint32_t unpA_num_faces = get_operand_num_faces(operandA_id);
    [[maybe_unused]] const std::uint32_t unpB_num_faces = get_operand_num_faces(operandB_id);

    LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
        unpack_src_format[operandA_id],
        unpack_dst_format[operandA_id],
        unpack_src_format[operandB_id],
        unpack_dst_format[operandB_id],
        get_operand_tensor_shape(operandA_id),
        get_operand_tensor_shape(operandB_id)));

    SAN_HOOK(init<OperationUnpackMatmul>(
        StateVal<OperationUnpackMatmul::Transpose>(transpose),
        StateVal<OperationUnpackMatmul::CtDim>(1u),
        StateVal<OperationUnpackMatmul::RtDim>(1u),
        StateVal<OperationUnpackMatmul::KtDim>(1u),
        StateVal<OperationUnpackMatmul::PartialFaceA>(partial_face_a),
        StateVal<OperationUnpackMatmul::PartialFaceB>(partial_face_b),
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::FaceHeightA>(unpA_face_r_dim),
        StateVal<Operand<Exu::Unpack>::FaceHeightB>(unpB_face_r_dim),
        StateVal<Operand<Exu::Unpack>::NumFacesA>(unpA_num_faces),
        StateVal<Operand<Exu::Unpack>::NumFacesB>(unpB_num_faces)));

    llk_unpack_AB_matmul_1x1_init_impl(
        transpose,
        get_operand_tensor_shape(operandB_id),   // in0 -> SrcB
        get_operand_tensor_shape(operandA_id));  // in1 -> SrcA
}

__attribute__((always_inline)) inline void llk_unpack_AB_matmul_1x1(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    [[maybe_unused]] const bool partial_face_a = get_operand_partial_face(operandB_id);
    [[maybe_unused]] const bool partial_face_b = get_operand_partial_face(operandA_id);

    const std::uint32_t base_address_a = get_local_cb_interface(operandA_id).fifo_rd_ptr - 1;
    const std::uint32_t base_address_b = get_local_cb_interface(operandB_id).fifo_rd_ptr - 1;
    const std::uint32_t tile_size_a = get_local_cb_interface(operandA_id).fifo_page_size;
    const std::uint32_t tile_size_b = get_local_cb_interface(operandB_id).fifo_page_size;

    LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
        unpack_src_format[operandB_id],
        unpack_dst_format[operandB_id],
        unpack_src_format[operandA_id],
        unpack_dst_format[operandA_id],
        get_operand_tensor_shape(operandB_id),
        get_operand_tensor_shape(operandA_id)));

    SAN_HOOK(execute<OperationUnpackMatmul>(
        StateVal<OperationUnpackMatmul::CtDim>(1u),
        StateVal<OperationUnpackMatmul::RtDim>(1u),
        StateVal<OperationUnpackMatmul::KtDim>(1u),
        StateVal<OperationUnpackMatmul::PartialFaceA>(partial_face_a),
        StateVal<OperationUnpackMatmul::PartialFaceB>(partial_face_b),
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::FaceHeightA>(get_operand_face_r_dim(operandB_id)),
        StateVal<Operand<Exu::Unpack>::FaceHeightB>(get_operand_face_r_dim(operandA_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesA>(get_operand_num_faces(operandB_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesB>(get_operand_num_faces(operandA_id)),
        StateDiscard<std::uint32_t>(tile_index_a),
        StateDiscard<std::uint32_t>(tile_index_b)));

    llk_unpack_AB_matmul_1x1_impl(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        get_operand_tensor_shape(operandA_id),   // in0 -> SrcB
        get_operand_tensor_shape(operandB_id));  // in1 -> SrcA
}

/*************************************************************************
 * LLK UNPACK AB MATMUL BLOCK (Compile-Time MatmulConfig Fast Path)
 *************************************************************************/

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_block_init_impl(
    const std::uint32_t transpose = Cfg.transpose ? 1u : 0u,
    const std::uint32_t kt_dim = Cfg.kt_dim,
    const ckernel::TensorShape in0_tensor_shape = Cfg.in0_shape,
    const ckernel::TensorShape in1_tensor_shape = Cfg.in1_shape) {
    _llk_unpack_AB_matmul_block_init_<Cfg>(transpose, kt_dim, in0_tensor_shape, in1_tensor_shape);
}

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_block_impl(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const std::uint32_t kt_dim = Cfg.kt_dim,
    const ckernel::TensorShape in0_tensor_shape = Cfg.in0_shape,
    const ckernel::TensorShape in1_tensor_shape = Cfg.in1_shape) {
    WAYPOINT("UPMW");
    _llk_unpack_AB_matmul_block_<Cfg>(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        kt_dim,
        in0_tensor_shape,
        in1_tensor_shape);
    WAYPOINT("UPMD");
}

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_block_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = Cfg.transpose ? 1u : 0u,
    const std::uint32_t kt_dim = Cfg.kt_dim) {
    // In0 -> srcB, In1 -> srcA
    const std::uint32_t operandA_id = get_operand_id(operandB);
    const std::uint32_t operandB_id = get_operand_id(operandA);

    [[maybe_unused]] const std::uint32_t unpA_face_r_dim = get_operand_face_r_dim(operandA_id);
    [[maybe_unused]] const std::uint32_t unpB_face_r_dim = get_operand_face_r_dim(operandB_id);
    [[maybe_unused]] const bool partial_face_a = get_operand_partial_face(operandA_id);
    [[maybe_unused]] const bool partial_face_b = get_operand_partial_face(operandB_id);
    [[maybe_unused]] const std::uint32_t unpA_num_faces = get_operand_num_faces(operandA_id);
    [[maybe_unused]] const std::uint32_t unpB_num_faces = get_operand_num_faces(operandB_id);

    LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
        unpack_src_format[operandA_id],
        unpack_dst_format[operandA_id],
        unpack_src_format[operandB_id],
        unpack_dst_format[operandB_id],
        get_operand_tensor_shape(operandA_id),
        get_operand_tensor_shape(operandB_id)));

    SAN_HOOK(init<OperationUnpackMatmul>(
        StateVal<OperationUnpackMatmul::Transpose>(transpose),
        StateVal<OperationUnpackMatmul::CtDim>(Cfg.ct_dim),
        StateVal<OperationUnpackMatmul::RtDim>(Cfg.rt_dim),
        StateVal<OperationUnpackMatmul::KtDim>((Cfg.kt_dim != 0) ? Cfg.kt_dim : kt_dim),
        StateVal<OperationUnpackMatmul::PartialFaceA>(partial_face_a),
        StateVal<OperationUnpackMatmul::PartialFaceB>(partial_face_b),
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::FaceHeightA>(unpA_face_r_dim),
        StateVal<Operand<Exu::Unpack>::FaceHeightB>(unpB_face_r_dim),
        StateVal<Operand<Exu::Unpack>::NumFacesA>(unpA_num_faces),
        StateVal<Operand<Exu::Unpack>::NumFacesB>(unpB_num_faces)));

    llk_unpack_AB_matmul_block_init_impl<Cfg>(
        transpose,
        (Cfg.kt_dim != 0) ? Cfg.kt_dim : kt_dim,
        get_operand_tensor_shape(operandB_id),   // in0 -> SrcB
        get_operand_tensor_shape(operandA_id));  // in1 -> SrcA
}

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_block(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t kt_dim = Cfg.kt_dim) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    [[maybe_unused]] const bool partial_face_a = get_operand_partial_face(operandB_id);
    [[maybe_unused]] const bool partial_face_b = get_operand_partial_face(operandA_id);

    const std::uint32_t base_address_a = get_local_cb_interface(operandA_id).fifo_rd_ptr - 1;
    const std::uint32_t base_address_b = get_local_cb_interface(operandB_id).fifo_rd_ptr - 1;
    const std::uint32_t tile_size_a = get_local_cb_interface(operandA_id).fifo_page_size;
    const std::uint32_t tile_size_b = get_local_cb_interface(operandB_id).fifo_page_size;

    LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
        unpack_src_format[operandB_id],
        unpack_dst_format[operandB_id],
        unpack_src_format[operandA_id],
        unpack_dst_format[operandA_id],
        get_operand_tensor_shape(operandB_id),
        get_operand_tensor_shape(operandA_id)));

    SAN_HOOK(execute<OperationUnpackMatmul>(
        StateVal<OperationUnpackMatmul::CtDim>(Cfg.ct_dim),
        StateVal<OperationUnpackMatmul::RtDim>(Cfg.rt_dim),
        StateVal<OperationUnpackMatmul::KtDim>((Cfg.kt_dim != 0) ? Cfg.kt_dim : kt_dim),
        StateVal<OperationUnpackMatmul::PartialFaceA>(partial_face_a),
        StateVal<OperationUnpackMatmul::PartialFaceB>(partial_face_b),
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::FaceHeightA>(get_operand_face_r_dim(operandB_id)),
        StateVal<Operand<Exu::Unpack>::FaceHeightB>(get_operand_face_r_dim(operandA_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesA>(get_operand_num_faces(operandB_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesB>(get_operand_num_faces(operandA_id)),
        StateDiscard<std::uint32_t>(tile_index_a),
        StateDiscard<std::uint32_t>(tile_index_b)));

    llk_unpack_AB_matmul_block_impl<Cfg>(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        (Cfg.kt_dim != 0) ? Cfg.kt_dim : kt_dim,
        get_operand_tensor_shape(operandA_id),   // in0 -> SrcB
        get_operand_tensor_shape(operandB_id));  // in1 -> SrcA
}

/*************************************************************************
 * LLK UNPACK AB MATMUL K (Fused Multi-K-Step Unpack Fast Path)
 *************************************************************************/

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_block_k_impl(
    const std::uint32_t base_address_a,
    const std::uint32_t base_address_b,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t tile_size_a,
    const std::uint32_t tile_size_b,
    const std::uint32_t k_steps,
    const std::uint32_t in1_k_stride,
    const std::uint32_t in0_k_stride = 1,
    const std::uint32_t kt_dim = Cfg.kt_dim,
    const ckernel::TensorShape in0_tensor_shape = Cfg.in0_shape,
    const ckernel::TensorShape in1_tensor_shape = Cfg.in1_shape) {
    WAYPOINT("UPMW");
    _llk_unpack_AB_matmul_block_k_<Cfg>(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        k_steps,
        in1_k_stride,
        in0_k_stride,
        kt_dim,
        in0_tensor_shape,
        in1_tensor_shape);
    WAYPOINT("UPMD");
}

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_block_k(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t k_steps,
    const std::uint32_t in1_k_stride,
    const std::uint32_t in0_k_stride = 1,
    const std::uint32_t kt_dim = Cfg.kt_dim) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    [[maybe_unused]] const bool partial_face_a = get_operand_partial_face(operandB_id);
    [[maybe_unused]] const bool partial_face_b = get_operand_partial_face(operandA_id);

    const std::uint32_t base_address_a = get_local_cb_interface(operandA_id).fifo_rd_ptr - 1;
    const std::uint32_t base_address_b = get_local_cb_interface(operandB_id).fifo_rd_ptr - 1;
    const std::uint32_t tile_size_a = get_local_cb_interface(operandA_id).fifo_page_size;
    const std::uint32_t tile_size_b = get_local_cb_interface(operandB_id).fifo_page_size;

    LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
        unpack_src_format[operandB_id],
        unpack_dst_format[operandB_id],
        unpack_src_format[operandA_id],
        unpack_dst_format[operandA_id],
        get_operand_tensor_shape(operandB_id),
        get_operand_tensor_shape(operandA_id)));

    SAN_HOOK(execute<OperationUnpackMatmul>(
        StateVal<OperationUnpackMatmul::CtDim>(Cfg.ct_dim),
        StateVal<OperationUnpackMatmul::RtDim>(Cfg.rt_dim),
        StateVal<OperationUnpackMatmul::KtDim>((Cfg.kt_dim != 0) ? Cfg.kt_dim : kt_dim),
        StateVal<OperationUnpackMatmul::PartialFaceA>(partial_face_a),
        StateVal<OperationUnpackMatmul::PartialFaceB>(partial_face_b),
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::FaceHeightA>(get_operand_face_r_dim(operandB_id)),
        StateVal<Operand<Exu::Unpack>::FaceHeightB>(get_operand_face_r_dim(operandA_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesA>(get_operand_num_faces(operandB_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesB>(get_operand_num_faces(operandA_id)),
        StateDiscard<std::uint32_t>(tile_index_a),
        StateDiscard<std::uint32_t>(tile_index_b)));

    llk_unpack_AB_matmul_block_k_impl<Cfg>(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        k_steps,
        in1_k_stride,
        in0_k_stride,
        (Cfg.kt_dim != 0) ? Cfg.kt_dim : kt_dim,
        get_operand_tensor_shape(operandA_id),   // in0 -> SrcB
        get_operand_tensor_shape(operandB_id));  // in1 -> SrcA
}

__attribute__((always_inline)) inline void llk_unpack_AB_matmul_k(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const std::uint32_t k_steps,
    const std::uint32_t in1_k_stride,
    const std::uint32_t in0_k_stride = 1) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);

    [[maybe_unused]] const bool partial_face_a = get_operand_partial_face(operandB_id);
    [[maybe_unused]] const bool partial_face_b = get_operand_partial_face(operandA_id);

    const std::uint32_t base_address_a = get_local_cb_interface(operandA_id).fifo_rd_ptr - 1;
    const std::uint32_t base_address_b = get_local_cb_interface(operandB_id).fifo_rd_ptr - 1;
    const std::uint32_t tile_size_a = get_local_cb_interface(operandA_id).fifo_page_size;
    const std::uint32_t tile_size_b = get_local_cb_interface(operandB_id).fifo_page_size;

    LLK_ASSERT_BLOCK(are_unpackers_AB_configured_correctly(
        unpack_src_format[operandB_id],
        unpack_dst_format[operandB_id],
        unpack_src_format[operandA_id],
        unpack_dst_format[operandA_id],
        get_operand_tensor_shape(operandB_id),
        get_operand_tensor_shape(operandA_id)));

    SAN_HOOK(execute<OperationUnpackMatmul>(
        StateVal<OperationUnpackMatmul::CtDim>(ct_dim),
        StateVal<OperationUnpackMatmul::RtDim>(rt_dim),
        StateVal<OperationUnpackMatmul::KtDim>(kt_dim),
        StateVal<OperationUnpackMatmul::PartialFaceA>(partial_face_a),
        StateVal<OperationUnpackMatmul::PartialFaceB>(partial_face_b),
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[operandB_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[operandA_id]),
        StateVal<Operand<Exu::Unpack>::FaceHeightA>(get_operand_face_r_dim(operandB_id)),
        StateVal<Operand<Exu::Unpack>::FaceHeightB>(get_operand_face_r_dim(operandA_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesA>(get_operand_num_faces(operandB_id)),
        StateVal<Operand<Exu::Unpack>::NumFacesB>(get_operand_num_faces(operandA_id)),
        StateDiscard<std::uint32_t>(tile_index_a),
        StateDiscard<std::uint32_t>(tile_index_b)));

    WAYPOINT("UPMW");
    _llk_unpack_AB_matmul_k_<0, 0, DST_SYNC_MODE>(
        base_address_a,
        base_address_b,
        tile_index_a,
        tile_index_b,
        tile_size_a,
        tile_size_b,
        get_operand_tensor_shape(operandA_id),  // in0 -> SrcB
        get_operand_tensor_shape(operandB_id),  // in1 -> SrcA
        ct_dim,
        rt_dim,
        kt_dim,
        k_steps,
        in1_k_stride,
        in0_k_stride);
    WAYPOINT("UPMD");
}

template <bool FullFaceOnly = false>
inline void llk_unpack_AB_matmul_reinit(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    const ckernel::TensorShape in0_shape = get_operand_tensor_shape(operandA_id);
    const ckernel::TensorShape in1_shape = get_operand_tensor_shape(operandB_id);

    SAN_HOOK(init<OperationUnpackMatmul>(
        StateVal<OperationUnpackMatmul::CtDim>(ct_dim),
        StateVal<OperationUnpackMatmul::RtDim>(rt_dim),
        StateVal<OperationUnpackMatmul::KtDim>(kt_dim),
        StateVal<OperationUnpackMatmul::PartialFaceA>(get_operand_partial_face(operandB_id)),
        StateVal<OperationUnpackMatmul::PartialFaceB>(get_operand_partial_face(operandA_id)),
        StateVal<OperationUnpackMatmul::Transpose>(transpose)));

    _llk_unpack_AB_matmul_reinit_<0, 0, DST_SYNC_MODE, FullFaceOnly>(
        transpose, ct_dim, rt_dim, kt_dim, in0_shape, in1_shape);
}

inline void llk_unpack_AB_matmul_reinit_dims(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const bool reuse_or_cfgshiftmask_changed = false,
    const bool use_cfgshiftmask_on_syncfull = false) {
    const std::uint32_t operandA_id = get_operand_id(operandA);
    const std::uint32_t operandB_id = get_operand_id(operandB);
    _llk_unpack_AB_matmul_reinit_dims_<0, 0, DST_SYNC_MODE>(
        ct_dim,
        rt_dim,
        kt_dim,
        reuse_or_cfgshiftmask_changed,
        use_cfgshiftmask_on_syncfull,
        get_operand_tensor_shape(operandA_id),
        get_operand_tensor_shape(operandB_id));
}
