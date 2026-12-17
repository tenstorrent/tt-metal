// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_unpack_AB_matmul.h"
#include "llk_unpack_common_api.h"
#include "llk_kernel_flags.h"
#include "api/compute/matmul_named_args.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK AB MATMUL
 *************************************************************************/

// Whether the kernel may run the Auto TTSync unpack rows (class rule and cell picks). Each condition comes from kernels that hung under the
// ttsync rows and pass with the polling unpack:
// - a 32-bit DEST (DST_ACCUM_MODE): bf16 2D multicast matmuls with 1x2 subblocks hung with a 16-bit DEST at HiFi2, HiFi3 and HiFi4, at half
//   and at full sync, and pass with a 32-bit DEST;
// - every CB of the kernel with a format holds whole 32x32 tiles of four faces (a 32x32 in0 against a 32x16 in1 at HiFi4 hung).
// Any other kernel keeps the polling unpack, and the TRISC wrapper leaves Auto TTSync off for it.
constexpr bool llk_unpack_AB_matmul_kernel_ttsync_allowed() {
    if (!DST_ACCUM_MODE) {
        return false;
    }
    for (std::uint32_t cb = 0; cb < sizeof(unpack_src_format); cb++) {
        if (unpack_src_format[cb] != static_cast<std::uint8_t>(DataFormat::Invalid) &&
            (unpack_tile_r_dim[cb] != 32 || unpack_tile_c_dim[cb] != 32 || unpack_tile_num_faces[cb] != 4 ||
             unpack_partial_face[cb] != 0)) {
            return false;
        }
    }
    return true;
}

// matmul_kernel_ttsync of the kernel's JIT inputs
constexpr bool llk_unpack_AB_matmul_kernel_ttsync() {
    // a kernel bound by the kernel config buffer keeps the polling unpack at LoFi (the ttsync unpack is larger); a LoFi
    // half-sync kernel of long-K one-tile calls takes it (its poll binds the call). The chunk gated delta kernels
    // (32 or 33 CBs at HiFi4 with a 32-bit DEST: chunk_gdn_prep, prepare_chunk_recurrence) sit under 4 KB from the
    // kernel config buffer limit and keep it at any fidelity.
    return (matmul_kernel_ttsync(
                MATH_FIDELITY, DST_SYNC_MODE == DstSync::SyncFull, DST_ACCUM_MODE, unpack_src_format) ||
            (MATH_FIDELITY == MathFidelity::LoFi && DST_SYNC_MODE == DstSync::SyncHalf &&
             llk_unpack_AB_matmul_named_1x1_long_k())) &&
           !(MATH_FIDELITY == MathFidelity::LoFi && LLK_SIZE_MODE) && llk_unpack_AB_matmul_kernel_ttsync_allowed() &&
           !(MATH_FIDELITY == MathFidelity::HiFi4 && DST_ACCUM_MODE &&
             (::ckernel::llk_configured_cbs(unpack_src_format) == ::ckernel::llk_size_mode_gdn_cbs ||
              ::ckernel::llk_configured_cbs(unpack_src_format) == ::ckernel::llk_size_mode_gdn_cbs + 1));
}

// Unified cores, shared by the CB-id API below and the LLKOperand API (experimental/2_0/). Matmul unpack is
// FORMAT-FREE at the op level (src/dst formats are programmed at compute_kernel_hw_startup<SrcOrder::Reverse>),
// so the cores take only the in0/in1 tile shapes + runtime addresses + per-tile sizes. The LLK maps
// in0 -> SrcB and in1 -> SrcA.

// Whether the last matmul unpack init turned Auto TTSync on (0 or 1; 2: no init has run). A call that takes the ttsync rows needs an init that did:
// that init orders the unpack config stores once (the rows have no per row stall for them). A polling call after an init that turned it on is
// fine: its per row stall orders them again. The state exists only with ENABLE_LLK_ASSERT, so release kernels carry neither the store nor the check.
#ifdef ENABLE_LLK_ASSERT
inline std::uint32_t llk_unpack_AB_matmul_init_ttsync = 2;
#endif

template <
    std::uint32_t auto_ttsync = false,
    bool stream_narrow = false,
    std::uint32_t stream_z = 0,
    std::uint32_t reuse_dir = 0>
inline void llk_unpack_AB_matmul_init_impl(
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim,
    const std::uint32_t kt_dim,
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape,
    const matmul_held_a_arg<reuse_dir> held_a = {}) {
    static_assert(
        auto_ttsync != 2 && (auto_ttsync == 0 || auto_ttsync == 3 || llk_unpack_AB_matmul_kernel_ttsync()),
        "only a kernel the firmware restores may turn Auto TTSync on, and metal never takes the value 2 (no "
        "UNPACK_SYNC post)");
#ifdef ENABLE_LLK_ASSERT
    llk_unpack_AB_matmul_init_ttsync = auto_ttsync != 0 ? 1 : 0;
#endif
    // a kernel bound by the kernel config buffer (LLK_SIZE_MODE) keeps main's per-call direction at reuse_dir 0
    // (matmul_lib_reuse_dir): its init records none and its calls hold the operand their own ct_dim >= rt_dim picks, so
    // its code stays main's
    constexpr std::uint32_t lib_dir = matmul_lib_reuse_dir<reuse_dir, LLK_SIZE_MODE>;
    _llk_unpack_AB_matmul_init_<0, 0, auto_ttsync, stream_narrow, stream_z, lib_dir>(
        transpose, ct_dim, rt_dim, kt_dim, in0_tensor_shape, in1_tensor_shape, matmul_held_a_arg<lib_dir>(held_a));
}

// kt_per_section, out_format, unkeyed_hoist and unhoist choose hoist_rows below; one_tile_key chooses one_tile_calls.
template <
    std::uint32_t auto_ttsync = false,
    std::uint32_t kt_per_section = 0,
    DataFormat out_format = DataFormat::Invalid,
    std::uint32_t stream_z = 0,
    std::uint32_t reuse_dir = 0,
    bool unkeyed_hoist = true,
    bool one_tile_key = false,
    bool unhoist = false>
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
    const std::uint32_t kt_dim,
    const std::uint32_t held_a = matmul_held_a_init) {
    static_assert(
        auto_ttsync != 2 && (auto_ttsync == 0 || auto_ttsync == 3 || llk_unpack_AB_matmul_kernel_ttsync()),
        "the ttsync matmul unpack runs only where every matmul init turns it on, and metal never takes the value 2 (no "
        "UNPACK_SYNC post)");
    #ifdef ENABLE_LLK_ASSERT
    LLK_ASSERT(
        llk_unpack_AB_matmul_init_ttsync == 2 || llk_unpack_AB_matmul_init_ttsync == 1 || auto_ttsync == 0,
        "matmul unpack: a call that takes the Auto TTSync rows follows an init that polls; the init orders the unpack config stores once for those rows");
#endif
    WAYPOINT("UPMW");
    _llk_unpack_AB_matmul_<
        0,
        0,
        auto_ttsync,
        get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>(),
        // hoist_rows (the row invariants once per call, not an offset multiply per row on the unpack thread): never for an
        // unhoist cell; for an unkeyed call (kt_per_section 0, a run-time block) that the front end does not exclude
        // (unkeyed_hoist), outside size mode (the hoisted body costs program size in a kernel bound by the kernel config
        // buffer) and at LoFi or with a 16-bit DEST (above LoFi with a 32-bit DEST it measured slower: HiFi2 blocks of 2x2
        // and 1x2 tiles); for a keyed call where the form table picks a hoisting form (unpack_AB_matmul_hoist_rows)
        !unhoist &&
            ((unkeyed_hoist && kt_per_section == 0 && !LLK_SIZE_MODE &&
              (MATH_FIDELITY == MathFidelity::LoFi || !DST_ACCUM_MODE)) ||
             unpack_AB_matmul_hoist_rows<MATH_FIDELITY, DST_SYNC_MODE, DST_ACCUM_MODE, kt_per_section, out_format>()),
        // max_row_tiles: the DEST capacity, so a row of 9 to 16 tiles gets the full context 1 mask
        get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>(),
        stream_z,
        matmul_lib_reuse_dir<reuse_dir, LLK_SIZE_MODE>,
        one_tile_key || llk_unpack_AB_matmul_named_1x1_long_k()>(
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
        kt_dim,
        held_a);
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

// False when no unpack format of the kernel has 8 bits per datum or less: the 8-bit stream then folds away even in a
// kernel whose operand ids are run-time values.
constexpr bool llk_unpack_AB_matmul_kernel_has_narrow_format() {
    for (const std::uint8_t format : unpack_src_format) {
        if (_llk_unpack_AB_matmul_narrow_format_(format)) {
            return true;
        }
    }
    return false;
}

template <std::uint32_t auto_ttsync = false, std::uint32_t stream_z = 0, std::uint32_t reuse_dir = 0>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1,
    const matmul_held_a_arg<reuse_dir> held_a = {}) {
    // In0 -> srcB (supports partial face)
    // In1 -> srcA
    const std::uint32_t operandA_id = get_operand_id(operandB);
    const std::uint32_t operandB_id = get_operand_id(operandA);

    [[maybe_unused]] const std::uint32_t unpA_face_r_dim = get_operand_face_r_dim(operandA_id);
    [[maybe_unused]] const std::uint32_t unpB_face_r_dim = get_operand_face_r_dim(operandB_id);

    const bool reuse_a = ct_dim >= rt_dim;
    constexpr std::uint32_t dest_max_tiles =
        get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, DstTileShape::Tile32x32>();
    constexpr bool may_stream_narrow = !LLK_SIZE_MODE && dest_max_tiles > 8 && llk_unpack_AB_matmul_kernel_has_narrow_format();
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
        unpA_face_r_dim,
        unpB_face_r_dim,
        unpA_num_faces,
        unpB_num_faces));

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

    // a forced reuse direction streams on the default body; reuse_dir 3 streams narrow when the init is given the operand ct_dim >= rt_dim holds
    if ((reuse_dir == 0 || (reuse_dir == 3 && (held_a != 0) == (ct_dim >= rt_dim))) && may_stream_narrow &&
        _llk_unpack_AB_matmul_stream_narrow_(
            ct_dim,
            rt_dim,
            unpack_src_format[operandA_id],
            unpack_src_format[operandB_id],
            dest_max_tiles,
            unpB_face_r_dim,
            MATH_FIDELITY == ckernel::MathFidelity::HiFi4,
            MATH_FIDELITY == ckernel::MathFidelity::LoFi)) {
        // the narrow init runs direction 0, which keeps no operand: the thread's calls read the one this init is given
        matmul_init_held_a<reuse_dir>(held_a);
        llk_unpack_AB_matmul_init_impl<auto_ttsync, true /*stream_narrow*/, 0 /*stream_z*/, 0 /*reuse_dir*/>(
            transpose,
            ct_dim,
            rt_dim,
            kt_dim,
            get_operand_tensor_shape(operandB_id),   // in0 -> SrcB
            get_operand_tensor_shape(operandA_id));  // in1 -> SrcA
    } else {
        llk_unpack_AB_matmul_init_impl<auto_ttsync, false, stream_z, reuse_dir>(
            transpose,
            ct_dim,
            rt_dim,
            kt_dim,
            get_operand_tensor_shape(operandB_id),   // in0 -> SrcB
            get_operand_tensor_shape(operandA_id),   // in1 -> SrcA
            held_a);
    }
}

template <
    std::uint32_t auto_ttsync = false,
    std::uint32_t kt_per_section = 0,
    DataFormat out_format = DataFormat::Invalid,
    std::uint32_t stream_z = 0,
    std::uint32_t reuse_dir = 0,
    bool unkeyed_hoist = true,
    bool one_tile_key = false,
    bool unhoist = false>
inline void llk_unpack_AB_matmul(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t tile_index_a,
    const std::uint32_t tile_index_b,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1,
    const std::uint32_t held_a = matmul_held_a_init) {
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
        get_operand_face_r_dim(operandB_id),
        get_operand_face_r_dim(operandA_id),
        get_operand_num_faces(operandB_id),
        get_operand_num_faces(operandA_id)));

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

    llk_unpack_AB_matmul_impl<
        auto_ttsync,
        kt_per_section,
        out_format,
        stream_z,
        reuse_dir,
        unkeyed_hoist,
        one_tile_key,
        unhoist>(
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
        held_a);
}
