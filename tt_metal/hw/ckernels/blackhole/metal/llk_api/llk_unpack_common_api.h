// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "sanitizer/api.h"
#include "internal/circular_buffer_interface.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_globals.h"
#include "ckernel_template.h"
#include "cunpack_common.h"
#include "api/debug/waypoint.h"
#include "llk_defs.h"
#include "llk_io.h"
#include "llk_operands.h"
#include "llk_param_structs.h"
#include "llk_assert.h"
#include "llk_fp32_dest_acc.h"
#include "llk_unpack_common.h"

/*************************************************************************
 * LLK UNPACK COMMON
 *************************************************************************/

/**
 * Configure the unpacker hardware for operands A and B.
 *
 * Tile shape (get_operand_tensor_shape) and tile size for both operands are
 * derived from the CB metadata associated with each operand id. This is the
 * primary entry point: callers no longer need to thread face geometry through
 * the API, since per-CB face geometry is recorded in the CB descriptor at
 * program creation time.
 *
 * @tparam is_fp32_dest_acc_en   Enable FP32 accumulation in the destination register.
 * @param  unpA_operand          Operand index for unpack source A (In0).
 * @param  unpB_operand          Operand index for unpack source B (In1).
 */
template <bool is_fp32_dest_acc_en>
inline void llk_unpack_hw_configure(const std::uint32_t unpA_operand, const std::uint32_t unpB_operand) {
    // In0 -> unpA
    // In1 -> unpB
    const uint32_t unpA_operand_id = get_operand_id(unpA_operand);
    const uint32_t unpB_operand_id = get_operand_id(unpB_operand);

    // unpA -> srcA
    // unpB -> srcB
    const ckernel::TensorShape unpA_tensor_shape = get_operand_tensor_shape(unpA_operand_id);
    const ckernel::TensorShape unpB_tensor_shape = get_operand_tensor_shape(unpB_operand_id);

    // Currently, there is a constraint that tile size is equal to the fifo page size
    // TODO NC: tile size should be computed in the LLK instead, as the part of #34495
    const uint32_t unpA_tile_size = get_local_cb_interface(unpA_operand_id).fifo_page_size;
    const uint32_t unpB_tile_size = get_local_cb_interface(unpB_operand_id).fifo_page_size;

    SAN_HOOK(configure(
        StateVal<Operand<Exu::Unpack>::DestWidth32>(is_fp32_dest_acc_en),
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[unpA_operand_id]),
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[unpB_operand_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[unpA_operand_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[unpB_operand_id]),
        StateVal<Operand<Exu::Unpack>::FaceHeightA>(unpA_tensor_shape.face_r_dim),
        StateVal<Operand<Exu::Unpack>::FaceHeightB>(unpB_tensor_shape.face_r_dim),
        StateVal<Operand<Exu::Unpack>::NumFacesA>(unpA_tensor_shape.total_num_faces()),
        StateVal<Operand<Exu::Unpack>::NumFacesB>(unpB_tensor_shape.total_num_faces()),
        StateDiscard<std::uint32_t>(unpA_tile_size),
        StateDiscard<std::uint32_t>(unpB_tile_size)));
    _llk_unpack_hw_configure_<is_fp32_dest_acc_en>(
        unpack_src_format[unpA_operand_id],
        unpack_src_format[unpB_operand_id],
        unpack_dst_format[unpA_operand_id],
        unpack_dst_format[unpB_operand_id],
        unpA_tensor_shape,
        unpB_tensor_shape,
        unpA_tile_size,
        unpB_tile_size);
}

/**
 * Single-operand convenience overload that configures both unpack sources from
 * the same operand id. Equivalent to calling the two-operand overload with
 * unpA_operand == unpB_operand.
 *
 * @tparam is_fp32_dest_acc_en   Enable FP32 accumulation in the destination register.
 * @param  unpA_operand          Operand index used for both unpack source A and B.
 */
template <bool is_fp32_dest_acc_en>
inline void llk_unpack_hw_configure(const std::uint32_t unpA_operand) {
    llk_unpack_hw_configure<is_fp32_dest_acc_en>(unpA_operand, unpA_operand);
}

/**
 * Unpack-thread half of a mid-kernel FP32 dest-acc reconfiguration.
 *
 * Drains the unpacker FIFO, waits for MATH to program dest-acc CFG, then STALLWAITs.
 *
 * @note Must be called together with llk_math_set_fp32_dest_acc and llk_pack_wait_fp32_dest_acc.
 */
inline void llk_unpack_wait_fp32_dest_acc(bool enable) {
    SAN_HOOK(unsupported());
    _llk_set_fp32_dest_acc_<ThreadId::UnpackThreadId>(enable);
}

/**
 * Determine whether the unpacker must be reconfigured when switching operands, i.e. whether the
 * source or destination data format differs between the two operands.
 *
 * @param old_operand Currently configured operand id.
 * @param new_operand Candidate operand id to switch to.
 * @return True if the src or dst data format differs between the operands.
 */
TT_ALWAYS_INLINE bool should_reconfigure_cbs(std::uint32_t old_operand, std::uint32_t new_operand) {
    return (unpack_src_format[old_operand] != unpack_src_format[new_operand]) ||
           (unpack_dst_format[old_operand] != unpack_dst_format[new_operand]);
}

/**
 * Reconfigure the srcA unpacker for a new operand's data format.
 *
 * Face geometry (face_r_dim, num_faces) and tile size are derived from the new operand's CB metadata.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam dim_stride_target   Dimension/stride programming target for the unpacker.
 * @tparam skip_int8           Skip re-deriving the SrcUnsigned bit from the new format; leave false unless the
 *                             caller guarantees no Int8/UInt8/Int32 boundary is crossed (tt-metal#34499).
 * @param  srca_new_operand    New operand id to configure srcA for.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void llk_unpack_reconfig_data_format_srca(const std::uint32_t srca_new_operand) {
    const std::uint32_t srca_operand_id = get_operand_id(srca_new_operand);
    const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(srca_operand_id);

    // Currently, there is a constraint that tile size is equal to the fifo page size
    // TODO NC: tile size should be computed in the LLK instead, as the part of #34495
    const std::uint32_t tile_size = get_local_cb_interface(srca_operand_id).fifo_page_size;
    SAN_HOOK(reconfigure(
        StateVal<Operand<Exu::Unpack>::InputFormatA>(unpack_src_format[srca_operand_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatA>(unpack_dst_format[srca_operand_id]),
        StateDiscard<std::uint32_t>(tile_size),
        StateDiscard<std::uint32_t>(tensor_shape.face_r_dim),
        StateDiscard<std::uint32_t>(tensor_shape.total_num_faces())));
    _llk_unpack_reconfig_data_format_srca_impl_<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(
        unpack_src_format[srca_operand_id], unpack_dst_format[srca_operand_id], tile_size, tensor_shape);
}

/**
 * Reconfigure the srcB unpacker for a new operand's data format.
 *
 * Face geometry (face_r_dim, num_faces) and tile size are derived from the new operand's CB metadata.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam dim_stride_target   Dimension/stride programming target for the unpacker.
 * @tparam skip_int8           Skip re-deriving the SrcUnsigned bit from the new format; leave false unless the
 *                             caller guarantees no Int8/UInt8/Int32 boundary is crossed (tt-metal#34499).
 * @param  srcb_new_operand    New operand id to configure srcB for.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void llk_unpack_reconfig_data_format_srcb(const std::uint32_t srcb_new_operand) {
    std::uint32_t srcb_operand_id = get_operand_id(srcb_new_operand);
    const ckernel::TensorShape tensor_shape = get_operand_tensor_shape(srcb_operand_id);

    // Currently, there is a constraint that tile size is equal to the fifo page size
    // TODO NC: tile size should be computed in the LLK instead, as the part of #34495
    const std::uint32_t tile_size = get_local_cb_interface(srcb_operand_id).fifo_page_size;
    SAN_HOOK(reconfigure(
        StateVal<Operand<Exu::Unpack>::InputFormatB>(unpack_src_format[srcb_operand_id]),
        StateVal<Operand<Exu::Unpack>::OutputFormatB>(unpack_dst_format[srcb_operand_id]),
        StateDiscard<std::uint32_t>(tile_size),
        StateDiscard<std::uint32_t>(tensor_shape.face_r_dim),
        StateDiscard<std::uint32_t>(tensor_shape.total_num_faces())));
    _llk_unpack_reconfig_data_format_srcb_impl_<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(
        unpack_src_format[srcb_operand_id], unpack_dst_format[srcb_operand_id], tile_size, tensor_shape);
}

/**
 * Conditionally reconfigure the srcA unpacker when switching operands. Reprograms only when the CBs
 * differ, an explicit dim/stride target is requested, or the face geometry changed between the old
 * and new operands.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam dim_stride_target   Dimension/stride programming target for the unpacker.
 * @tparam skip_int8           Skip re-deriving the SrcUnsigned bit from the new format; leave false unless the
 *                             caller guarantees no Int8/UInt8/Int32 boundary is crossed (tt-metal#34499).
 * @param  srca_old_operand    Currently configured srcA operand id.
 * @param  srca_new_operand    New srcA operand id to switch to.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
TT_ALWAYS_INLINE void llk_unpack_reconfig_data_format_srca(
    const std::uint32_t srca_old_operand, const std::uint32_t srca_new_operand) {
    std::uint32_t old_srca_operand_id = get_operand_id(srca_old_operand);
    std::uint32_t new_srca_operand_id = get_operand_id(srca_new_operand);

    if constexpr (dim_stride_target != p_dim_stride_target::IGNORE) {
        llk_unpack_reconfig_data_format_srca<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(srca_new_operand);
    } else if (
        get_operand_face_r_dim(old_srca_operand_id) != get_operand_face_r_dim(new_srca_operand_id) ||
        get_operand_num_faces(old_srca_operand_id) != get_operand_num_faces(new_srca_operand_id)) {
        // A geometry change needs the face geometry reprogrammed, whether or not the format changed too.
        llk_unpack_reconfig_data_format_srca<is_fp32_dest_acc_en, p_dim_stride_target::FACE_ROW_MAJOR, skip_int8>(
            srca_new_operand);
    } else if (should_reconfigure_cbs(srca_old_operand, srca_new_operand)) {
        llk_unpack_reconfig_data_format_srca<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(srca_new_operand);
    }
}

/**
 * Conditionally reconfigure the srcB unpacker when switching operands. Reprograms only when the CBs
 * differ, an explicit dim/stride target is requested, or the face geometry changed between the old
 * and new operands.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam dim_stride_target   Dimension/stride programming target for the unpacker.
 * @tparam skip_int8           Skip re-deriving the SrcUnsigned bit from the new format; leave false unless the
 *                             caller guarantees no Int8/UInt8/Int32 boundary is crossed (tt-metal#34499).
 * @param  srcb_old_operand    Currently configured srcB operand id.
 * @param  srcb_new_operand    New srcB operand id to switch to.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
TT_ALWAYS_INLINE void llk_unpack_reconfig_data_format_srcb(
    const std::uint32_t srcb_old_operand, const std::uint32_t srcb_new_operand) {
    std::uint32_t old_srcb_operand_id = get_operand_id(srcb_old_operand);
    std::uint32_t new_srcb_operand_id = get_operand_id(srcb_new_operand);

    if constexpr (dim_stride_target != p_dim_stride_target::IGNORE) {
        llk_unpack_reconfig_data_format_srcb<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(srcb_new_operand);
    } else if (
        get_operand_face_r_dim(old_srcb_operand_id) != get_operand_face_r_dim(new_srcb_operand_id) ||
        get_operand_num_faces(old_srcb_operand_id) != get_operand_num_faces(new_srcb_operand_id)) {
        // A geometry change needs the face geometry reprogrammed, whether or not the format changed too.
        llk_unpack_reconfig_data_format_srcb<is_fp32_dest_acc_en, p_dim_stride_target::FACE_ROW_MAJOR, skip_int8>(
            srcb_new_operand);
    } else if (should_reconfigure_cbs(srcb_old_operand, srcb_new_operand)) {
        llk_unpack_reconfig_data_format_srcb<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(srcb_new_operand);
    }
}

/**
 * Reconfigure both srcA and srcB unpackers for new operands and refresh the zero-source flag.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam dim_stride_target   Dimension/stride programming target for the unpacker.
 * @tparam skip_int8           Skip re-deriving the SrcUnsigned bit from the new format; leave false unless the
 *                             caller guarantees no Int8/UInt8/Int32 boundary is crossed (tt-metal#34499).
 * @param  srca_new_operand    New srcA operand id.
 * @param  srcb_new_operand    New srcB operand id.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void llk_unpack_reconfig_data_format(
    const std::uint32_t srca_new_operand, const std::uint32_t srcb_new_operand) {
    llk_unpack_reconfig_data_format_srca<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(srca_new_operand);
    llk_unpack_reconfig_data_format_srcb<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(srcb_new_operand);
}

/**
 * Determine whether the unpacker's data format or face geometry must be reprogrammed when switching operands.
 *
 * @param old_operand Currently configured operand id.
 * @param new_operand Candidate operand id to switch to.
 */
TT_ALWAYS_INLINE bool should_reconfigure_operand(const std::uint32_t old_operand, const std::uint32_t new_operand) {
    return get_operand_face_r_dim(get_operand_id(old_operand)) != get_operand_face_r_dim(get_operand_id(new_operand)) ||
           get_operand_num_faces(get_operand_id(old_operand)) != get_operand_num_faces(get_operand_id(new_operand)) ||
           should_reconfigure_cbs(old_operand, new_operand);
}

/**
 * Slow path of the conditional two-source reconfig below: runs the conditional reconfig of each source.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam dim_stride_target   Dimension/stride programming target for the unpacker.
 * @tparam skip_int8           Skip re-deriving the SrcUnsigned bit from the new format.
 * @param  srca_old_operand    Currently configured srcA operand id.
 * @param  srca_new_operand    New srcA operand id.
 * @param  srcb_old_operand    Currently configured srcB operand id.
 * @param  srcb_new_operand    New srcB operand id.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
inline void llk_unpack_reconfig_data_format_changed(
    const std::uint32_t srca_old_operand,
    const std::uint32_t srca_new_operand,
    const std::uint32_t srcb_old_operand,
    const std::uint32_t srcb_new_operand) {
    llk_unpack_reconfig_data_format_srca<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(
        srca_old_operand, srca_new_operand);
    llk_unpack_reconfig_data_format_srcb<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(
        srcb_old_operand, srcb_new_operand);
}

/**
 * Conditionally reconfigure both srcA and srcB unpackers when switching operands (using the old
 * operands to decide whether reprogramming is needed) and refresh the zero-source flag.
 *
 * @tparam is_fp32_dest_acc_en Enable FP32 accumulation in the destination register.
 * @tparam dim_stride_target   Dimension/stride programming target for the unpacker.
 * @tparam skip_int8           Skip re-deriving the SrcUnsigned bit from the new format; leave false unless the
 *                             caller guarantees no Int8/UInt8/Int32 boundary is crossed (tt-metal#34499).
 * @param  srca_old_operand    Currently configured srcA operand id.
 * @param  srca_new_operand    New srcA operand id.
 * @param  srcb_old_operand    Currently configured srcB operand id.
 * @param  srcb_new_operand    New srcB operand id.
 */
template <bool is_fp32_dest_acc_en, p_dim_stride_target dim_stride_target, bool skip_int8 = false>
TT_ALWAYS_INLINE void llk_unpack_reconfig_data_format(
    const std::uint32_t srca_old_operand,
    const std::uint32_t srca_new_operand,
    const std::uint32_t srcb_old_operand,
    const std::uint32_t srcb_new_operand) {
    // Inlined so that, without a stride target, a call whose compile-time operands match costs nothing.
    if constexpr (dim_stride_target != p_dim_stride_target::IGNORE) {
        llk_unpack_reconfig_data_format_changed<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(
            srca_old_operand, srca_new_operand, srcb_old_operand, srcb_new_operand);
    } else if (
        should_reconfigure_operand(srca_old_operand, srca_new_operand) ||
        should_reconfigure_operand(srcb_old_operand, srcb_new_operand)) {
        llk_unpack_reconfig_data_format_changed<is_fp32_dest_acc_en, dim_stride_target, skip_int8>(
            srca_old_operand, srca_new_operand, srcb_old_operand, srcb_new_operand);
    }
}

/**
 * Reprogram only the srcA unpacker tile/face geometry (dim/stride) for a new operand, leaving the data
 * format untouched. Face geometry (face_r_dim, num_faces) and the current dst format (for the stride
 * baselines) are read from the operand's CB metadata.
 *
 * @param srca_new_operand New operand id whose tile shape to program srcA for.
 */
inline void llk_unpack_reconfig_tile_shape_srca(const std::uint32_t srca_new_operand) {
    SAN_HOOK(unsupported());
    const std::uint32_t srca_operand_id = get_operand_id(srca_new_operand);
    // A tile-shape change is a tile-size (CB page size) change too; refresh the tile-size GPR alongside geometry.
    const std::uint32_t tile_size = get_local_cb_interface(srca_operand_id).fifo_page_size;
    _llk_unpack_reconfig_tile_shape_srca_(tile_size, get_operand_tensor_shape(srca_operand_id));
}

/**
 * Conditionally reprogram the srcA unpacker tile/face geometry when switching operands. Reprograms only
 * when the CBs differ or the face geometry changed between the old and new operands.
 *
 * @param srca_old_operand Currently configured srcA operand id.
 * @param srca_new_operand New srcA operand id to switch to.
 */
TT_ALWAYS_INLINE void llk_unpack_reconfig_tile_shape_srca(
    const std::uint32_t srca_old_operand, const std::uint32_t srca_new_operand) {
    SAN_HOOK(unsupported());
    const std::uint32_t old_srca_operand_id = get_operand_id(srca_old_operand);
    const std::uint32_t new_srca_operand_id = get_operand_id(srca_new_operand);

    if (should_reconfigure_cbs(srca_old_operand, srca_new_operand) ||
        get_operand_face_r_dim(old_srca_operand_id) != get_operand_face_r_dim(new_srca_operand_id) ||
        get_operand_num_faces(old_srca_operand_id) != get_operand_num_faces(new_srca_operand_id)) {
        llk_unpack_reconfig_tile_shape_srca(srca_new_operand);
    }
}

/**
 * Reprogram only the srcB unpacker tile/face geometry (dim/stride) for a new operand, leaving the data
 * format untouched. Face geometry (face_r_dim, num_faces) and the current dst format (for the stride
 * baseline) are read from the operand's CB metadata.
 *
 * @param srcb_new_operand New operand id whose tile shape to program srcB for.
 */
inline void llk_unpack_reconfig_tile_shape_srcb(const std::uint32_t srcb_new_operand) {
    SAN_HOOK(unsupported());
    const std::uint32_t srcb_operand_id = get_operand_id(srcb_new_operand);
    // A tile-shape change is a tile-size (CB page size) change too; refresh the tile-size GPR alongside geometry.
    const std::uint32_t tile_size = get_local_cb_interface(srcb_operand_id).fifo_page_size;
    _llk_unpack_reconfig_tile_shape_srcb_(tile_size, get_operand_tensor_shape(srcb_operand_id));
}

/**
 * Conditionally reprogram the srcB unpacker tile/face geometry when switching operands. Reprograms only
 * when the CBs differ or the face geometry changed between the old and new operands.
 *
 * @param srcb_old_operand Currently configured srcB operand id.
 * @param srcb_new_operand New srcB operand id to switch to.
 */
TT_ALWAYS_INLINE void llk_unpack_reconfig_tile_shape_srcb(
    const std::uint32_t srcb_old_operand, const std::uint32_t srcb_new_operand) {
    SAN_HOOK(unsupported());
    const std::uint32_t old_srcb_operand_id = get_operand_id(srcb_old_operand);
    const std::uint32_t new_srcb_operand_id = get_operand_id(srcb_new_operand);

    if (should_reconfigure_cbs(srcb_old_operand, srcb_new_operand) ||
        get_operand_face_r_dim(old_srcb_operand_id) != get_operand_face_r_dim(new_srcb_operand_id) ||
        get_operand_num_faces(old_srcb_operand_id) != get_operand_num_faces(new_srcb_operand_id)) {
        llk_unpack_reconfig_tile_shape_srcb(srcb_new_operand);
    }
}

/**
 * Mark srcB as holding dummy-valid data so the math thread can proceed without a real srcB unpack.
 */
inline void llk_unpack_set_srcb_dummy_valid() {
    SAN_HOOK(unsupported());
    _llk_unpack_set_srcb_dummy_valid_();
}

/**
 * Unpack-thread halves of tile_regs_acquire / tile_regs_commit. No-ops on this architecture: its unpack-to-dest path
 * (_llk_unpack_A_ with unpack_to_dest) synchronizes with math per tile on the UNPACK_TO_DEST semaphore inside the
 * LLKs, so there is no section-level unpack handshake for these to run. Quasar's unpack-to-dest path gives them a
 * body.
 */
inline void llk_unpack_wait_for_dest_available() {}

template <bool EN_32BIT_DEST>
inline void llk_unpack_dest_section_done() {}
