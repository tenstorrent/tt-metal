// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "llk_unpack_AB_matmul_api.h"  // legacy CB-id API + unified llk_unpack_AB_matmul_{init_,}impl
#include "api/compute/experimental/2_0/internal/llk_descriptor.h"
#include "sanitizer/api.h"

/*************************************************************************
 * LLK UNPACK AB MATMUL -- LLKOperand (id-free, compile-time NTTP) overloads
 *
 * Same function names as the CB-id API, distinguished by two LLKMemDescriptor NTTPs: IN0_DESC (-> SrcB) and
 * IN1_DESC (-> SrcA). Matmul unpack is FORMAT-FREE at the op level (formats set at
 * compute_kernel_hw_startup<SrcOrder::Reverse>), so these forward only geometry + addresses + per-tile sizes.
 *
 * ROLE SWAP (preserved from legacy): in0 -> SrcB, in1 -> SrcA.
 *   - init: "unpA"(SrcA) geometry comes from IN1, "unpB"(SrcB) from IN0.
 *   - execute: base_a/tile_size_a from IN0, base_b/tile_size_b from IN1, but partial_face_a from IN1 and
 *     partial_face_b from IN0 (mirrors the legacy execute's operand wiring exactly, incl. its known quirk).
 *
 * ASSUMPTIONS (documented at the compute layer, 2_0/matmul.h):
 *   - partial_face is derived inline as (total_row_dim() < TILE_R_DIM), matching the legacy CB-id path, which
 *     feeds the unpacker the host-side Tile::partial_face (tile height < TILE_HEIGHT) via
 *     get_operand_partial_face(). This is INTENTIONALLY a looser threshold than the MATH engine's rule
 *     (llk_math_matmul.h uses < FACE_R_DIM): a one-face-high tile (total_row_dim() == 16) is partial-face to the
 *     unpacker but full-face to the math. The divergence is inherited from legacy; do not unify the two.
 *   - per-tile size derived from the descriptor (fifo_page_size == a single tile's size; exact for linear
 *     formats, single-tile test path never applies the multiplier).
 *************************************************************************/

// partial_face is derived INLINE below (< TILE_R_DIM) rather than via a helper -- the UNPACK/MATH
// threshold divergence is documented in llk_descriptor.h.

template <ckernel::experimental::LLKMemDescriptor IN0_DESC, ckernel::experimental::LLKMemDescriptor IN1_DESC>
inline void llk_unpack_AB_matmul_init(
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1,
    [[maybe_unused]] const std::uint32_t l1_base_in0 = 0,  // Quasar's buffer-descriptor bases; unused here
    [[maybe_unused]] const std::uint32_t l1_base_in1 = 0) {
    SAN_HOOK(unsupported());
    // unpA(SrcA) <- IN1, unpB(SrcB) <- IN0.
    llk_unpack_AB_matmul_init_impl(
        transpose,
        ct_dim,
        rt_dim,
        kt_dim,
        IN1_DESC.shape.face_r_dim,
        IN0_DESC.shape.face_r_dim,
        IN1_DESC.shape.total_num_faces(),
        IN0_DESC.shape.total_num_faces(),
        IN1_DESC.shape.total_row_dim() < ckernel::TILE_R_DIM,   // partial_face_a (SrcA <- IN1)
        IN0_DESC.shape.total_row_dim() < ckernel::TILE_R_DIM);  // partial_face_b (SrcB <- IN0)
}

template <ckernel::experimental::LLKMemDescriptor IN0_DESC, ckernel::experimental::LLKMemDescriptor IN1_DESC>
inline void llk_unpack_AB_matmul(
    std::uint32_t base_ptr_in0,
    std::uint32_t base_ptr_in1,
    std::uint32_t tile_index_in0,
    std::uint32_t tile_index_in1,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1) {
    SAN_HOOK(unsupported());
    // Legacy execute wiring: base_a/tile_size_a <- IN0, base_b/tile_size_b <- IN1; partial_face_a <- IN1,
    // partial_face_b <- IN0 (preserved verbatim, including the "TODO: Review RT" quirk).
    llk_unpack_AB_matmul_impl(
        base_ptr_in0,
        base_ptr_in1,
        tile_index_in0,
        tile_index_in1,
        ckernel::experimental::tile_stride_words(IN0_DESC.format, IN0_DESC.shape),
        ckernel::experimental::tile_stride_words(IN1_DESC.format, IN1_DESC.shape),
        IN1_DESC.shape.total_row_dim() < ckernel::TILE_R_DIM,  // partial_face_a (SrcA <- IN1)
        IN0_DESC.shape.total_row_dim() < ckernel::TILE_R_DIM,  // partial_face_b (SrcB <- IN0)
        ct_dim,
        rt_dim,
        kt_dim);
}

template <ckernel::experimental::LLKMemDescriptor IN0_DESC, ckernel::experimental::LLKMemDescriptor IN1_DESC>
inline void llk_unpack_AB_matmul_1x1_init(const std::uint32_t transpose = 0) {
    SAN_HOOK(unsupported());
    constexpr int partial_face_a = (IN1_DESC.shape.total_row_dim() < ckernel::TILE_R_DIM) ? 1 : 0;
    constexpr int partial_face_b = (IN0_DESC.shape.total_row_dim() < ckernel::TILE_R_DIM) ? 1 : 0;
    llk_unpack_AB_matmul_1x1_init_impl<partial_face_a, partial_face_b>(transpose, IN0_DESC.shape, IN1_DESC.shape);
}

template <ckernel::experimental::LLKMemDescriptor IN0_DESC, ckernel::experimental::LLKMemDescriptor IN1_DESC>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_1x1(
    const std::uint32_t base_ptr_in0,
    const std::uint32_t base_ptr_in1,
    const std::uint32_t tile_index_in0,
    const std::uint32_t tile_index_in1) {
    SAN_HOOK(unsupported());
    constexpr int partial_face_a = (IN1_DESC.shape.total_row_dim() < ckernel::TILE_R_DIM) ? 1 : 0;
    constexpr int partial_face_b = (IN0_DESC.shape.total_row_dim() < ckernel::TILE_R_DIM) ? 1 : 0;
    constexpr std::uint32_t tile_size_a = ckernel::experimental::tile_stride_words(IN0_DESC.format, IN0_DESC.shape);
    constexpr std::uint32_t tile_size_b = ckernel::experimental::tile_stride_words(IN1_DESC.format, IN1_DESC.shape);
    llk_unpack_AB_matmul_1x1_impl<partial_face_a, partial_face_b>(
        base_ptr_in0,
        base_ptr_in1,
        tile_index_in0,
        tile_index_in1,
        tile_size_a,
        tile_size_b,
        IN0_DESC.shape,
        IN1_DESC.shape);
}

template <
    ckernel::experimental::LLKMemDescriptor IN0_DESC,
    ckernel::experimental::LLKMemDescriptor IN1_DESC,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 1,
    MathFidelity math_fidelity = MathFidelity::LoFi>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_block_init(const std::uint32_t transpose = 0) {
    SAN_HOOK(unsupported());
    constexpr ckernel::MatmulConfig cfg{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = math_fidelity,
        .dst_sync = DST_SYNC_MODE,
        .k_gt_1 = (kt_dim > 1),
        .runtime_transpose = true,
        .in0_shape = IN0_DESC.shape,
        .in1_shape = IN1_DESC.shape,
        .in0_fmt = IN0_DESC.format,
        .in1_fmt = IN1_DESC.format,
    };
    llk_unpack_AB_matmul_block_init_impl<cfg>(transpose, kt_dim, IN0_DESC.shape, IN1_DESC.shape);
}

template <
    ckernel::experimental::LLKMemDescriptor IN0_DESC,
    ckernel::experimental::LLKMemDescriptor IN1_DESC,
    std::uint32_t ct_dim,
    std::uint32_t rt_dim,
    std::uint32_t kt_dim = 1,
    MathFidelity math_fidelity = MathFidelity::LoFi>
__attribute__((always_inline)) inline void llk_unpack_AB_matmul_block(
    const std::uint32_t base_ptr_in0,
    const std::uint32_t base_ptr_in1,
    const std::uint32_t tile_index_in0,
    const std::uint32_t tile_index_in1) {
    SAN_HOOK(unsupported());
    constexpr ckernel::MatmulConfig cfg{
        .ct_dim = ct_dim,
        .rt_dim = rt_dim,
        .kt_dim = kt_dim,
        .fidelity = math_fidelity,
        .dst_sync = DST_SYNC_MODE,
        .k_gt_1 = (kt_dim > 1),
        .runtime_transpose = true,
        .in0_shape = IN0_DESC.shape,
        .in1_shape = IN1_DESC.shape,
        .in0_fmt = IN0_DESC.format,
        .in1_fmt = IN1_DESC.format,
    };
    constexpr std::uint32_t tile_size_a = ckernel::experimental::tile_stride_words(IN0_DESC.format, IN0_DESC.shape);
    constexpr std::uint32_t tile_size_b = ckernel::experimental::tile_stride_words(IN1_DESC.format, IN1_DESC.shape);
    llk_unpack_AB_matmul_block_impl<cfg>(
        base_ptr_in0,
        base_ptr_in1,
        tile_index_in0,
        tile_index_in1,
        tile_size_a,
        tile_size_b,
        kt_dim,
        IN0_DESC.shape,
        IN1_DESC.shape);
}
