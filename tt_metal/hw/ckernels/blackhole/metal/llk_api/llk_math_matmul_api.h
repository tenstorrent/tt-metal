// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include "llk_math_common_api.h"
#include "llk_math_matmul.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK MATMUL
 *************************************************************************/

// Unified core, shared by the CB-id API below and the LLKOperand API (experimental/2_0/). Matmul math is
// FORMAT-FREE: it consumes only the in0/in1 tile shapes. The per-source prologue (resolving these from a CB
// id, or from an LLKMemDescriptor) lives in the callers. The matmul math EXECUTE (llk_math_matmul below)
// already takes no operand, so it is reused directly by the id-free API.
// ROW_MOP: see _llk_math_matmul_init_.
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool ROW_MOP = false>
inline void llk_math_matmul_init_impl(
    const ckernel::TensorShape in0_tensor_shape,
    const ckernel::TensorShape in1_tensor_shape,
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim) {
    _llk_math_matmul_init_<math_fidelity, THROTTLE_LEVEL, ROW_MOP, DST_SYNC_MODE>(
        in0_tensor_shape, in1_tensor_shape, transpose, ct_dim, rt_dim);
}

// Kept for the experimental/2_0 callers; remove when they move to TensorShape.
// Builds exact shapes from the tile dims (1/2/4/8/16/32 rows, 16/32 cols); the LLK derives the same tile dims
// and partial_face (in0 face_r_dim < FACE_R_DIM) back from them.
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool ROW_MOP = false>
inline void llk_math_matmul_init_impl(
    const std::uint32_t in0_tile_r_dim,
    const std::uint32_t in0_tile_c_dim,
    const std::uint32_t in1_tile_r_dim,
    const std::uint32_t in1_tile_c_dim,
    [[maybe_unused]] const bool partial_face,
    const std::uint32_t transpose,
    const std::uint32_t ct_dim,
    const std::uint32_t rt_dim) {
    const ckernel::TensorShape in0_tensor_shape = ckernel::tensor_shape_from_tile_dims(in0_tile_r_dim, in0_tile_c_dim);
    const ckernel::TensorShape in1_tensor_shape = ckernel::tensor_shape_from_tile_dims(in1_tile_r_dim, in1_tile_c_dim);
    LLK_ASSERT(
        partial_face == (in0_tensor_shape.face_r_dim < FACE_R_DIM), "matmul partial_face does not match in0 tile dims");
    llk_math_matmul_init_impl<math_fidelity, THROTTLE_LEVEL, ROW_MOP>(
        in0_tensor_shape, in1_tensor_shape, transpose, ct_dim, rt_dim);
}

template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0, bool ROW_MOP = false>
inline void llk_math_matmul_init(
    const std::uint32_t operandA,
    const std::uint32_t operandB,
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1) {
    const std::uint32_t in0_id = get_operand_id(operandA);
    const std::uint32_t in1_id = get_operand_id(operandB);

    // In0/operandA -> srcB, In1/operandB -> srcA
    SAN_HOOK(init<OperationFpuMatmul>(
        StateVal<OperationFpuMatmul::MathFidelity>(to_underlying(math_fidelity)),
        StateVal<OperationFpuMatmul::ThrottleLevel>(THROTTLE_LEVEL),
        StateVal<OperationFpuMatmul::CtDim>(ct_dim),
        StateVal<OperationFpuMatmul::RtDim>(rt_dim),
        StateVal<Operand<Exu::Fpu>::Format>(unpack_dst_format[in1_id]),
        StateDiscard<std::uint32_t>(transpose),
        StateDiscard<std::uint32_t>(get_operand_tile_r_dim(in0_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_c_dim(in0_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_r_dim(in1_id)),
        StateDiscard<std::uint32_t>(get_operand_tile_c_dim(in1_id)),
        StateDiscard<bool>(get_operand_tile_r_dim(in0_id) < FACE_R_DIM)));

    llk_math_matmul_init_impl<math_fidelity, THROTTLE_LEVEL, ROW_MOP>(
        get_operand_tensor_shape(in0_id), get_operand_tensor_shape(in1_id), transpose, ct_dim, rt_dim);
}

template <
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL = 0,
    bool ROW_MOP = false,
    std::uint32_t num_faces = 4 /*not used*/>
inline void llk_math_matmul(
    const std::uint32_t dst_index,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t k_steps = 1) {
    static_assert(num_faces == 4, "num_faces other than 4 is not supported in llk_math_matmul");

    // DPRINT("llk_math_matmul: calculated dest tiles = {}, max dest tiles = {} (dst_index={}, ct_dim={},
    // rt_dim={})\n",
    //     ckernel::math::get_dest_max_matmul_tiles(dst_index, ct_dim, rt_dim),
    //     get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>(),
    //     dst_index,
    //     ct_dim,
    //     rt_dim);

    LLK_ASSERT(
        (ckernel::math::get_dest_max_matmul_tiles(dst_index, ct_dim, rt_dim) <
         get_dest_max_tiles_rt<DST_SYNC_MODE, DstTileShape::Tile32x32>()),
        "llk_math_matmul: computed matmul dest tile range exceeds available dest register "
        "capacity. Uncomment the DPRINT block above and enable DPRINT support to inspect "
        "the calculated and max dest tile values.");

    SAN_HOOK(execute<OperationFpuMatmul>(
        StateVal<OperationFpuMatmul::MathFidelity>(to_underlying(math_fidelity)),
        StateVal<OperationFpuMatmul::ThrottleLevel>(THROTTLE_LEVEL),
        StateVal<OperationFpuMatmul::CtDim>(ct_dim),
        StateVal<OperationFpuMatmul::RtDim>(rt_dim),
        StateDiscard<std::uint32_t>(dst_index)));

    _llk_math_matmul_<math_fidelity, THROTTLE_LEVEL, ROW_MOP>(dst_index, ct_dim, rt_dim, k_steps);
}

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
