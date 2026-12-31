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

/// ELWADD/ELWSUB into the Dest operand skips the Dest->SrcA move with a 16-bit Dest.
template <EltwiseBinaryType eltwise_binary_type, EltwiseBinaryReuseDestType binary_reuse_dest>
constexpr bool eltwise_binary_reuse_move_free =
    binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA && !DST_ACCUM_MODE &&
    (eltwise_binary_type == EltwiseBinaryType::ELWADD || eltwise_binary_type == EltwiseBinaryType::ELWSUB);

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

    // An operand copied back from Dest reaches its source register in the Dest source format (Tf32 for Float16_b in a
    // 32-bit Dest). The Dest read format follows the SrcA format, so a copy from Dest into either source register moves
    // Dest-format data to a register declared in that same format: with reuse both ALU sources are declared in the Dest
    // source format, as the reduce API does for its Dest-to-source moves. A Float16_b operand unpacked from L1 holds the
    // same value in a Tf32 source register. The init takes the per-operand formats, which pick the phase schedule.
    const DataFormat dest_src_format = ckernel::math::dest_src_format<DST_ACCUM_MODE>(srcA_format);
    const DataFormat init_format_a =
        binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCA ? dest_src_format : srcA_format;
    const DataFormat init_format_b =
        binary_reuse_dest == EltwiseBinaryReuseDestType::DEST_TO_SRCB ? dest_src_format : srcB_format;
    constexpr bool reuses_dest = binary_reuse_dest != EltwiseBinaryReuseDestType::NONE;
    const DataFormat alu_format_a = reuses_dest ? dest_src_format : srcA_format;
    const DataFormat alu_format_b = reuses_dest ? dest_src_format : srcB_format;

    _configure_alu_cfg_<AluCfgType::DEFAULT, DST_ACCUM_MODE>(alu_format_a, alu_format_b);
    if constexpr (src_b_bcast_type == BroadcastType::NONE) {
        _llk_math_eltwise_binary_init_<
            eltwise_binary_type,
            effective_math_fidelity,
            binary_reuse_dest,
            eltwise_binary_reuse_move_free<eltwise_binary_type, binary_reuse_dest>>(
            init_format_a, init_format_b, tensor_shape_A, acc_to_dest);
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
 *     The MOVD2A/B instruction copies a face from dest to the source register before each MOP run, except for
 * ELWADD/ELWSUB with DEST_TO_SRCA and a 16-bit dest without acc_to_dest, which add SrcB into dest on the SrcA the
 * unpack zeroed, with no move.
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
        _llk_math_eltwise_binary_<
            eltwise_binary_type,
            effective_math_fidelity,
            binary_reuse_dest,
            eltwise_binary_reuse_move_free<eltwise_binary_type, binary_reuse_dest>>(
            dst_index, ckernel::DEFAULT_TENSOR_SHAPE);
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
 *     The MOVD2A/B instruction copies a face from dest to the source register before each MOP run, except for
 * ELWADD/ELWSUB with DEST_TO_SRCA and a 16-bit dest without acc_to_dest, which add SrcB into dest on the SrcA the
 * unpack zeroed, with no move.
 * @param operand_A: Logical dataflow buffer id for input A, used to derive the number of faces
 * @param operand_B: Unused param; only for API compatibility.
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
    [[maybe_unused]] const std::uint32_t operand_B,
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
        _llk_math_eltwise_binary_<
            eltwise_binary_type,
            effective_math_fidelity,
            binary_reuse_dest,
            eltwise_binary_reuse_move_free<eltwise_binary_type, binary_reuse_dest>>(dst_index, tensor_shape_A);
    } else {
        static_assert(
            binary_reuse_dest == EltwiseBinaryReuseDestType::NONE,
            "Quasar: dest reuse (binary_reuse_dest) is not supported on the broadcast eltwise binary path");
        _llk_math_eltwise_binary_broadcast_(dst_index);
    }
    WAYPOINT("MBID");
}
