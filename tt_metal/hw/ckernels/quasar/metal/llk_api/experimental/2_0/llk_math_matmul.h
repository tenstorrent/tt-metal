// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar 2.0 LLK matmul math: same names and signatures as Blackhole's experimental/2_0/llk_math_matmul.h (init) and
// legacy llk_math_matmul (execute).

#include <cstdint>

#include "experimental/2_0/llk_hw_configure.h"
#include "llk_math_matmul_api.h"

/**
 * @brief Init for Dest += SrcB (in0) x SrcA (in1) over a ct_dim x rt_dim block (ALU formats + MOP).
 * transpose (applied by the unpacker) and THROTTLE_LEVEL are unused on Quasar.
 */
template <
    ckernel::experimental::LLKMemDescriptor IN0_DESC,
    ckernel::experimental::LLKMemDescriptor IN1_DESC,
    MathFidelity math_fidelity,
    int THROTTLE_LEVEL = 0>
inline void llk_math_matmul_init(
    [[maybe_unused]] const std::uint32_t transpose = 0,
    const std::uint32_t ct_dim = 1,
    const std::uint32_t rt_dim = 1) {
    static_assert(
        ckernel::experimental::llk_fpu_operand_format<IN0_DESC.format, DST_ACCUM_MODE>() &&
            ckernel::experimental::llk_fpu_operand_format<IN1_DESC.format, DST_ACCUM_MODE>(),
        "matmul_block_init (Quasar): unsupported operand format (Float16_b / Float32 / MxFp8R / MxFp8P / MxInt8).");
    namespace qd = ckernel::experimental::llk_detail;
    constexpr DataFormat srca = qd::src_format(IN1_DESC.format, DST_ACCUM_MODE);
    constexpr DataFormat srcb = qd::src_format(IN0_DESC.format, DST_ACCUM_MODE);
    qd::math_alu_formats<DST_ACCUM_MODE>(srca, srcb);
    _llk_math_matmul_init_<math_fidelity>(srca, srcb, ct_dim, rt_dim, IN0_DESC.shape, IN1_DESC.shape);
}

/**
 * @brief One matmul step: a single tile into Dest tile `dst_index` (ct_dim == rt_dim == 1), else a ct_dim x rt_dim
 * block, which the Quasar block LLK writes from Dest tile 0 (dst_index must be 0).
 */
template <MathFidelity math_fidelity, int THROTTLE_LEVEL = 0>
inline void llk_math_matmul(
    const std::uint32_t dst_index, const std::uint32_t ct_dim = 1, const std::uint32_t rt_dim = 1) {
    if (ct_dim == 1 && rt_dim == 1) {
        LLK_ASSERT(
            (dst_index <
             ckernel::trisc::
                 get_dest_max_tiles<DST_SYNC_MODE, DST_ACCUM_MODE, ckernel::trisc::DstTileShape::Tile32x32>()),
            "matmul: Dest tile exceeds the Dest section");
        _llk_math_matmul_tile_(dst_index);
    } else {
        LLK_ASSERT(dst_index == 0, "matmul_block: Quasar block matmul writes from Dest tile 0");
        _llk_math_matmul_block_(ct_dim, rt_dim);
    }
}
