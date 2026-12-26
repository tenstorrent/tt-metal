// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_math_matmul_api.h"  // legacy CB-id API + unified llk_math_matmul_init_impl; execute reused as-is
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK MATMUL MATH -- LLKOperand (id-free, compile-time NTTP) overload (init only)
 *
 * Only the init needs an id-free overload: it derives the per-source tile r/c dims + partial_face from the
 * two descriptors (IN0 -> SrcB, IN1 -> SrcA). Matmul math is FORMAT-FREE. The matmul math EXECUTE
 * (llk_math_matmul<fidelity, throttle>(idst, ct, rt)) takes no operand id, so the id-free path reuses the
 * legacy execute directly -- no overload here.
 *
 * partial_face is derived INLINE as (in0 total_row_dim() < FACE_R_DIM), exactly as the legacy CB-id
 * llk_math_matmul_init derives it from unpack_tile_r_dim. NOTE this is a DIFFERENT threshold than the UNPACK
 * path (llk_unpack_AB_matmul.h, < TILE_R_DIM); the divergence is inherited from legacy (see llk_descriptor.h).
 *************************************************************************/

template <
    ckernel::experimental::LLKMemDescriptor IN0_DESC,
    ckernel::experimental::LLKMemDescriptor IN1_DESC,
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL = 0>
inline void llk_math_matmul_init(
    const std::uint32_t transpose = 0, const std::uint32_t ct_dim = 1, const std::uint32_t rt_dim = 1) {
    SAN_HOOK(unsupported());
    constexpr std::uint32_t in0_tile_r_dim = IN0_DESC.shape.total_row_dim();
    constexpr std::uint32_t in0_tile_c_dim = IN0_DESC.shape.total_col_dim();
    constexpr std::uint32_t in1_tile_r_dim = IN1_DESC.shape.total_row_dim();
    constexpr std::uint32_t in1_tile_c_dim = IN1_DESC.shape.total_col_dim();
    // MATH-side rule == legacy (in0 tile_r < FACE_R_DIM). The UNPACK path uses the looser < TILE_R_DIM (see
    // llk_unpack_AB_matmul.h / llk_descriptor.h) -- the legacy MATH/UNPACK divergence, preserved.
    constexpr bool partial_face = in0_tile_r_dim < ckernel::FACE_R_DIM;

    llk_math_matmul_init_impl<math_fidelity, THROTTLE_LEVEL>(
        in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim, partial_face, transpose, ct_dim, rt_dim);
}

template <
    ckernel::experimental::LLKMemDescriptor IN0_DESC,
    ckernel::experimental::LLKMemDescriptor IN1_DESC,
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL = 0>
inline void llk_math_matmul_1x1_init(const std::uint32_t transpose = 0) {
    SAN_HOOK(unsupported());
    llk_math_matmul_1x1_init_impl<math_fidelity, THROTTLE_LEVEL>(IN0_DESC.shape, IN1_DESC.shape, transpose);
}

template <
    ckernel::experimental::LLKMemDescriptor IN0_DESC,
    ckernel::experimental::LLKMemDescriptor IN1_DESC,
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 1>
__attribute__((always_inline)) inline void llk_math_matmul_block_init(const std::uint32_t transpose = 0) {
    SAN_HOOK(unsupported());
    constexpr ckernel::MatmulConfig cfg{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = math_fidelity,
        .dst_sync = DST_SYNC_MODE,
        .throttle = THROTTLE_LEVEL,
        .k_gt_1 = (kt_dim > 1),
        .runtime_transpose = true,
        .in0_shape = IN0_DESC.shape,
        .in1_shape = IN1_DESC.shape,
        .in0_fmt = IN0_DESC.format,
        .in1_fmt = IN1_DESC.format,
    };
    llk_math_matmul_block_init_impl<cfg>(transpose, IN0_DESC.shape, IN1_DESC.shape);
}

template <
    ckernel::experimental::LLKMemDescriptor IN0_DESC,
    ckernel::experimental::LLKMemDescriptor IN1_DESC,
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 1>
__attribute__((always_inline)) inline void llk_math_matmul_block(
    const std::uint32_t dst_index, const std::uint32_t k_steps = 1) {
    SAN_HOOK(unsupported());
    constexpr ckernel::MatmulConfig cfg{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = math_fidelity,
        .dst_sync = DST_SYNC_MODE,
        .throttle = THROTTLE_LEVEL,
        .k_gt_1 = (kt_dim > 1),
        .runtime_transpose = true,
        .in0_shape = IN0_DESC.shape,
        .in1_shape = IN1_DESC.shape,
        .in0_fmt = IN0_DESC.format,
        .in1_fmt = IN1_DESC.format,
    };
    llk_math_matmul_block<cfg>(dst_index, k_steps);
}
