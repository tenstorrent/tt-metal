// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#ifdef TRISC_UNPACK
#include "llk_unpack_AB_matmul_api.h"
#include "experimental/llk_unpack_AB_matmul_specialized.h"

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

#endif  // TRISC_UNPACK

#ifdef TRISC_MATH
#include "llk_math_matmul_api.h"
#include "experimental/llk_math_matmul_custom_api.h"
#include "experimental/llk_math_matmul_specialized.h"

/*************************************************************************
 * LLK MATMUL 1x1 (Dedicated Blackhole Single-Tile Fast Path)
 *************************************************************************/

template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool In1Alt = true, std::uint32_t EffectivePhases = 0>
inline void llk_math_matmul_1x1_init_impl(
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape,
    const std::uint32_t transpose) {
    _llk_math_matmul_1x1_init_<math_fidelity, THROTTLE_LEVEL, In1Alt, EffectivePhases>(
        in0_tensor_shape, in1_tensor_shape, transpose);
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0>
inline void llk_math_matmul_1x1_init(
    const std::uint32_t operandA, const std::uint32_t operandB, const std::uint32_t transpose = 0) {
    const std::uint32_t in0_id = get_operand_id(operandA);
    const std::uint32_t in1_id = get_operand_id(operandB);

    SAN_HOOK(init<OperationFpuMatmul>(
        StateVal<OperationFpuMatmul::MathFidelity>(to_underlying(math_fidelity)),
        StateVal<OperationFpuMatmul::ThrottleLevel>(THROTTLE_LEVEL),
        StateVal<OperationFpuMatmul::CtDim>(1u),
        StateVal<OperationFpuMatmul::RtDim>(1u),
        StateVal<Operand<Exu::Fpu>::Format>(unpack_dst_format[in1_id]),
        StateDiscard<std::uint32_t>(transpose),
        StateDiscard<std::uint32_t>(get_operand_tile_r_dim(in0_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_c_dim(in0_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_r_dim(in1_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_c_dim(in1_id)),
        StateDiscard<bool>(get_operand_tile_r_dim(in0_id) < FACE_R_DIM)));

    llk_math_matmul_1x1_init_impl<math_fidelity, THROTTLE_LEVEL>(
        get_operand_tensor_shape(in0_id), get_operand_tensor_shape(in1_id), transpose);
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0>
__attribute__((always_inline)) inline void llk_math_matmul_1x1(
    const std::uint32_t dst_index, const std::uint32_t k_steps = 1) {
    LLK_ASSERT(
        (dst_index < get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()),
        "llk_math_matmul_1x1: dst_index exceeds available dest register capacity.");

    SAN_HOOK(execute<OperationFpuMatmul>(
        StateVal<OperationFpuMatmul::MathFidelity>(to_underlying(math_fidelity)),
        StateVal<OperationFpuMatmul::ThrottleLevel>(THROTTLE_LEVEL),
        StateVal<OperationFpuMatmul::CtDim>(1u),
        StateVal<OperationFpuMatmul::RtDim>(1u),
        StateDiscard<std::uint32_t>(dst_index)));

    _llk_math_matmul_1x1_<math_fidelity, THROTTLE_LEVEL>(dst_index, k_steps);
}

/*************************************************************************
 * LLK MATH MATMUL BLOCK (Compile-Time MatmulConfig Fast Path)
 *************************************************************************/

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_math_matmul_block_init_impl(
    const std::uint32_t transpose = Cfg.transpose ? 1u : 0u,
    const ckernel::TensorShape in0_tensor_shape = Cfg.in0_shape,
    const ckernel::TensorShape in1_tensor_shape = Cfg.in1_shape) {
    _llk_math_matmul_block_init_<Cfg>(transpose, in0_tensor_shape, in1_tensor_shape);
}

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_math_matmul_block_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = Cfg.transpose ? 1u : 0u) {
    const std::uint32_t in0_id = get_operand_id(operandA);
    const std::uint32_t in1_id = get_operand_id(operandB);

    SAN_HOOK(init<OperationFpuMatmul>(
        StateVal<OperationFpuMatmul::MathFidelity>(to_underlying(Cfg.fidelity)),
        StateVal<OperationFpuMatmul::ThrottleLevel>(Cfg.throttle),
        StateVal<OperationFpuMatmul::CtDim>(Cfg.ct_dim),
        StateVal<OperationFpuMatmul::RtDim>(Cfg.rt_dim),
        StateVal<Operand<Exu::Fpu>::Format>(unpack_dst_format[in1_id]),
        StateDiscard<std::uint32_t>(transpose),
        StateDiscard<std::uint32_t>(get_operand_tile_r_dim(in0_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_c_dim(in0_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_r_dim(in1_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_c_dim(in1_id)),
        StateDiscard<bool>(get_operand_tile_r_dim(in0_id) < FACE_R_DIM)));

    llk_math_matmul_block_init_impl<Cfg>(transpose, get_operand_tensor_shape(in0_id), get_operand_tensor_shape(in1_id));
}

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_math_matmul_block(
    const std::uint32_t dst_index, const std::uint32_t k_steps = 1) {
    LLK_ASSERT(
        (dst_index + Cfg.ct_dim * Cfg.rt_dim <= get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()),
        "llk_math_matmul_block: dst_index + block size exceeds available dest register capacity.");

    SAN_HOOK(execute<OperationFpuMatmul>(
        StateVal<OperationFpuMatmul::MathFidelity>(to_underlying(Cfg.fidelity)),
        StateVal<OperationFpuMatmul::ThrottleLevel>(Cfg.throttle),
        StateVal<OperationFpuMatmul::CtDim>(Cfg.ct_dim),
        StateVal<OperationFpuMatmul::RtDim>(Cfg.rt_dim),
        StateDiscard<std::uint32_t>(dst_index)));

    _llk_math_matmul_block_<Cfg>(dst_index, k_steps);
}

template <ckernel::MatmulConfig Cfg>
inline void llk_math_matmul_init_no_mop_static(const std::uint32_t transpose = 0) {
    SAN_HOOK(unsupported());
    _llk_math_matmul_init_no_mop_static_<Cfg>(transpose);
}

template <ckernel::MatmulConfig Cfg>
inline void llk_math_matmul_reinit_no_mop_static(const std::uint32_t transpose = 0) {
    SAN_HOOK(unsupported());
    _llk_math_matmul_reinit_no_mop_static_<Cfg>(transpose);
}

template <ckernel::MatmulConfig Cfg>
__attribute__((always_inline)) inline void llk_math_matmul_no_mop_static(
    const std::uint32_t dst_index, const std::uint32_t k_steps = 1) {
    SAN_HOOK(unsupported());
    _llk_math_matmul_no_mop_static_<Cfg>(dst_index, k_steps);
}

#endif  // TRISC_MATH
