// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "api/debug/assert.h"
#include "llk_math_common_api.h"
#include "llk_math_eltwise_binary.h"
#include "llk_math_eltwise_binary_broadcast.h"
#include "tensor_shape.h"

/*************************************************************************
 * LLK ELTWISE BINARY
 *************************************************************************/

// acc_to_dest of the last llk_math_eltwise_binary_init on this Neo. The calculate call has no such argument, but a
// phase-major HiFi multiply issues its non-accumulating phase 0 only without it. Per Neo like alu_cfg; defined in
// tt_metal/hw/firmware/src/tt-2xx/trisc.cc.
extern thread_local bool eltwise_binary_acc_to_dest;

/**
 * @brief Initialize FPU to perform an elementwise binary operation where Output = SrcA [+, -, *] SrcB.
 * Derives the tensor shape from operand_A to support non-default tile dimensions.
 * SrcA/SrcB contain 1 tile each, and output is 1 tile in destination register
 *
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>
 * @tparam src_b_bcast_type: Broadcast type for SrcB; one of {NONE, ROW, COL, SCALAR}.
 * @tparam math_fidelity: 0 = LoFi, 2 = HiFi2, 3 = HiFi3, 4 = HiFi4 - controls precision of multiplication
 *     when input is Tf32 format. Only applicable for ELWMUL operations.
 * @tparam binary_reuse_dest: When not NONE, reuses the destination register as SrcA or SrcB
 * @param operand_A: Logical dataflow buffer id for input A, used to derive the tensor shape
 * @param operand_B: Logical dataflow buffer id for input B
 * @param acc_to_dest: Flag to control if the result should be accumulated with the current dest.
 *     Applies to NONE and to ROW, COL, and SCALAR broadcast.
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type,
    MathFidelity math_fidelity,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE>
inline void llk_math_eltwise_binary_init(
    const std::uint32_t operand_A, const std::uint32_t operand_B, const bool acc_to_dest = false) {
    const std::uint32_t operandA_id = get_operand_id(operand_A);
    const std::uint32_t operandB_id = get_operand_id(operand_B);
    const ckernel::TensorShape tensor_shape_A = get_operand_tensor_shape(operandA_id);
    const DataFormat srcA_format = static_cast<DataFormat>(get_operand_dst_format(operandA_id));
    const DataFormat srcB_format = static_cast<DataFormat>(get_operand_dst_format(operandB_id));

    constexpr auto effective_math_fidelity = get_effective_math_fidelity<eltwise_binary_type, math_fidelity>();
    eltwise_binary_acc_to_dest = acc_to_dest;

    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(srcA_format, srcB_format);
    if constexpr (src_b_bcast_type == BroadcastType::NONE) {
        const DataFormat dest_src_format = ckernel::math::dest_src_format<DST_ACCUM_MODE>(srcA_format);
        _llk_math_eltwise_binary_init_<eltwise_binary_type, effective_math_fidelity, binary_reuse_dest>(
            binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA ? dest_src_format : srcA_format,
            binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB ? dest_src_format : srcB_format,
            tensor_shape_A,
            acc_to_dest);
    } else {
        static_assert(
            binary_reuse_dest == EltwiseBinaryReuseDestType::NONE,
            "Quasar: dest reuse (binary_reuse_dest) is not supported on the broadcast eltwise binary init path");
        _llk_math_eltwise_binary_broadcast_init_<eltwise_binary_type, src_b_bcast_type, effective_math_fidelity>(
            srcA_format, srcB_format, tensor_shape_A, acc_to_dest);
    }
}

/**
 * @brief Perform an elementwise binary operation where Output = SrcA [+, -, *] SrcB.
 * SrcA/SrcB contain 1 tile each, and output is 1 tile in the destination register.
 * Assumes default tile shape (32x32) or 4 faces.
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>. Unused tparam; only for API
 * compatibility.
 * @tparam src_b_bcast_type: Broadcast type for SrcB; one of {NONE, ROW, COL, SCALAR}.
 * @tparam is_fp32_dest_acc_en: Unused tparam; only for API compatibility.
 * @tparam math_fidelity: 0 = LoFi, 2 = HiFi2, 3 = HiFi3, 4 = HiFi4 - controls precision of multiplication
 *     when input is Tf32 format. Used only for HiFi, where it must match the value passed to init.
 * @tparam binary_reuse_dest: When not NONE, reuses the destination register as SrcA or SrcB.
 *     The MOVD2A/B instruction copies a face from dest to the source register before each MOP run.
 * @param dst_index: Tile index into the destination register
 * If dest reg in float16 mode -> values = [0 - 8] in double buffering mode, values = [0 - 16] in full mode
 * If dest reg in float32 mode -> values = [0 - 4] in double buffering mode, values = [0 - 8] in full mode
 * @param clear_fp32_dst_acc: Unused param; only for API compatibility.
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE>
inline void llk_math_eltwise_binary(std::uint32_t dst_index, [[maybe_unused]] const bool clear_fp32_dst_acc = true) {
    constexpr auto effective_math_fidelity = get_effective_math_fidelity<eltwise_binary_type, math_fidelity>();
    LLK_ASSERT(
        (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_eltwise_binary: dst_index exceeds dest capacity");

    WAYPOINT("MBIW");
    if constexpr (src_b_bcast_type == BroadcastType::NONE) {
        static_assert(
            binary_reuse_dest == EltwiseBinaryReuseDestType::NONE && effective_math_fidelity == MathFidelity::LoFi,
            "Quasar: dest reuse and HiFi multiplies need the operand ids to derive the source formats, use the "
            "overload "
            "that takes operand_A and operand_B");
        // The formats only select the HiFi phase schedule, so they are unused at LoFi.
        _llk_math_eltwise_binary_<eltwise_binary_type, effective_math_fidelity, binary_reuse_dest>(
            dst_index,
            ckernel::DEFAULT_TENSOR_SHAPE,
            DataFormat::Float16_b,
            DataFormat::Float16_b,
            eltwise_binary_acc_to_dest);
    } else {
        static_assert(
            binary_reuse_dest == EltwiseBinaryReuseDestType::NONE,
            "Quasar: dest reuse (binary_reuse_dest) is not supported on the broadcast eltwise binary path");
        _llk_math_eltwise_binary_broadcast_(dst_index);
    }
    WAYPOINT("MBID");
}

/**
 * @brief Perform an elementwise binary operation where Output = SrcA [+, -, *] SrcB.
 * SrcA/SrcB contain 1 tile each, and output is 1 tile in the destination register.
 * Derives num_faces from operand_A to support non-default tile dimensions.
 * @tparam eltwise_binary_type: Type of eltwise binary op, values = <ELWADD/ELWSUB/ELWMUL>. Used only for HiFi
 * multiplies.
 * @tparam src_b_bcast_type: Broadcast type for SrcB; one of {NONE, ROW, COL, SCALAR}.
 * @tparam is_fp32_dest_acc_en: Unused tparam; only for API compatibility.
 * @tparam math_fidelity: 0 = LoFi, 2 = HiFi2, 3 = HiFi3, 4 = HiFi4 - controls precision of multiplication
 *     when input is Tf32 format. Fidelity is programmed by @ref llk_math_eltwise_binary_init, which runs ELWADD/ELWSUB
 *     at LoFi regardless of this value. Used only for HiFi, where it must match the value passed to init.
 * @tparam binary_reuse_dest: When not NONE, reuses the destination register as SrcA or SrcB.
 *     The MOVD2A/B instruction copies a face from dest to the source register before each MOP run.
 * @param operand_A: Logical dataflow buffer id for input A, used to derive the number of faces
 * @param operand_B: Logical dataflow buffer id for input B, used to derive the source format for dest reuse. Unused
 * otherwise.
 * @param dst_index: Tile index into the destination register
 * If dest reg in float16 mode -> values = [0 - 8] in double buffering mode, values = [0 - 16] in full mode
 * If dest reg in float32 mode -> values = [0 - 4] in double buffering mode, values = [0 - 8] in full mode
 * @param clear_fp32_dst_acc: Unused param; only for API compatibility.
 */
template <
    EltwiseBinaryType eltwise_binary_type,
    BroadcastType src_b_bcast_type,
    bool is_fp32_dest_acc_en,
    MathFidelity math_fidelity,
    EltwiseBinaryReuseDestType binary_reuse_dest = EltwiseBinaryReuseDestType::NONE>
inline void llk_math_eltwise_binary(
    const std::uint32_t operand_A,
    const std::uint32_t operand_B,
    std::uint32_t dst_index,
    [[maybe_unused]] const bool clear_fp32_dst_acc) {
    LLK_ASSERT(
        (dst_index < get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE>()),
        "llk_math_eltwise_binary: dst_index exceeds dest capacity");

    WAYPOINT("MBIW");
    if constexpr (src_b_bcast_type == BroadcastType::NONE) {
        const std::uint32_t operand_id = get_operand_id(operand_A);
        const ckernel::TensorShape tensor_shape_A = get_operand_tensor_shape(operand_id);
        constexpr auto effective_math_fidelity = get_effective_math_fidelity<eltwise_binary_type, math_fidelity>();
        // Same source formats as llk_math_eltwise_binary_init, so the HiFi phase schedule matches. LoFi ignores them.
        DataFormat srcA_format = DataFormat::Float16_b;
        DataFormat srcB_format = DataFormat::Float16_b;
        if constexpr (effective_math_fidelity != MathFidelity::LoFi) {
            srcA_format = static_cast<DataFormat>(get_operand_dst_format(operand_id));
            srcB_format = static_cast<DataFormat>(get_operand_dst_format(get_operand_id(operand_B)));
            if constexpr (binary_reuse_dest != EltwiseBinaryReuseDestType::NONE) {
                const DataFormat dest_src_format = ckernel::math::dest_src_format<DST_ACCUM_MODE>(srcA_format);
                if constexpr (binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA) {
                    srcA_format = dest_src_format;
                } else {
                    srcB_format = dest_src_format;
                }
            }
        }
        _llk_math_eltwise_binary_<eltwise_binary_type, effective_math_fidelity, binary_reuse_dest>(
            dst_index, tensor_shape_A, srcA_format, srcB_format, eltwise_binary_acc_to_dest);
    } else {
        srcB_format = dest_src_format;
    }
}
        // The dest-reuse inits of the compute API run with acc_to_dest false, so execute does too.
        _llk_math_eltwise_binary_<eltwise_binary_type, effective_math_fidelity, binary_reuse_dest>(
            dst_index, tensor_shape_A, srcA_format, srcB_format, false /* acc_to_dest */);
    } else {
        static_assert(
            binary_reuse_dest == EltwiseBinaryReuseDestType::NONE,
            "Quasar: dest reuse (binary_reuse_dest) is not supported on the broadcast eltwise binary path");
        _llk_math_eltwise_binary_broadcast_(dst_index);
    }
    WAYPOINT("MBID");
}
