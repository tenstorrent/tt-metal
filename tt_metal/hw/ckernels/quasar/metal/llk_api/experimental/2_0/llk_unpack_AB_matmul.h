// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK matmul unpack: same names and signatures as Blackhole's experimental/2_0/llk_unpack_AB_matmul.h.
// in0 -> SrcB (Unp1), in1 -> SrcA (Unp0), fixed buffer-descriptor ids.

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"
#include "llk_unpack_matmul.h"

/**
 * @brief Init for the matmul unpack: Unp1 (in0) / Unp0 (in1) descriptors at `l1_base_in0` / `l1_base_in1`, Src
 * formats, MOP for a ct_dim x rt_dim block (kt_dim: in0's row stride in tiles).
 * @param transpose: Transpose each in1 tile (within and across faces).
 * @param l1_base_in0, l1_base_in1: Buffer-descriptor bases (16B units); tile indices of @ref llk_unpack_AB_matmul are
 * relative to them.
 */
template <ckernel::experimental::LLKMemDescriptor IN0_DESC, ckernel::experimental::LLKMemDescriptor IN1_DESC>
__attribute__((noinline)) void llk_unpack_AB_matmul_init(
    const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1,
    const std::uint32_t l1_base_in0 = 0,
    const std::uint32_t l1_base_in1 = 0) {
    namespace qd = ckernel::experimental::llk_detail;
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP1>(
        IN0_DESC.shape, l1_base_in0, static_cast<std::uint32_t>(IN0_DESC.format));
    ckernel::trisc::program_bfd<ckernel::trisc::BFD_ID_UNP0>(
        IN1_DESC.shape, l1_base_in1, static_cast<std::uint32_t>(IN1_DESC.format));
    constexpr DataFormat srca = qd::matmul_src_format(IN1_DESC.format, IN0_DESC.format, DST_ACCUM_MODE);
    constexpr DataFormat srcb = qd::matmul_src_format(IN0_DESC.format, IN1_DESC.format, DST_ACCUM_MODE);
    LLK_ASSERT(!transpose || !is_2x_format(srca), "matmul (Quasar): no in1 transpose when both operands are MxFp4");
    _llk_unpack_configure_binary_<p_unpacr::UNP_A, p_unpacr::UNP_B>(srca, srcb);
    if (transpose) {
        _llk_unpack_matmul_init_<true>(
            ckernel::trisc::BFD_ID_UNP1,
            ckernel::trisc::BFD_ID_UNP0,
            ct_dim,
            rt_dim,
            kt_dim,
            IN0_DESC.shape,
            IN1_DESC.shape);
    } else {
        _llk_unpack_matmul_init_<false>(
            ckernel::trisc::BFD_ID_UNP1,
            ckernel::trisc::BFD_ID_UNP0,
            ct_dim,
            rt_dim,
            kt_dim,
            IN0_DESC.shape,
            IN1_DESC.shape);
    }
    qd::tdma_guard_set_base<qd::UNP1>(l1_base_in0);
    qd::tdma_guard_set_base<qd::UNP0>(l1_base_in1);
}

/**
 * @brief Unpack the in0 / in1 tiles of a ct_dim x rt_dim block step. Tile of in0 = base_ptr_in0 + tile_index_in0 (and
 * likewise in1), both L1 tile indices relative to the init's bases.
 */
template <ckernel::experimental::LLKMemDescriptor IN0_DESC, ckernel::experimental::LLKMemDescriptor IN1_DESC>
inline void llk_unpack_AB_matmul(
    std::uint32_t base_ptr_in0,
    std::uint32_t base_ptr_in1,
    std::uint32_t tile_index_in0,
    std::uint32_t tile_index_in1,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1,
    const std::uint32_t kt_dim = 1) {
    namespace qd = ckernel::experimental::llk_detail;
    qd::tdma_guard_note<qd::UNP1>();
    qd::tdma_guard_note<qd::UNP0>();
    _llk_unpack_matmul_(
        ct_dim,
        rt_dim,
        kt_dim,
        base_ptr_in0 + tile_index_in0,
        base_ptr_in1 + tile_index_in1,
        IN0_DESC.shape,
        IN1_DESC.shape);
}
