// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The softmax over columns 0..15 of the first rows of face 0, in the 32-bit dest by one SFPU pass: tile `dst` the logits,
// tile dst + 1 each row's largest in the same columns.  Four rows by the eight even (or odd) columns are one vector, so
// a row's sum is its two vectors added and rotated along the row.
#pragma once
#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/exp.h"
#include "../../kernels/source_reciprocal.h"

#ifdef TRISC_MATH
#include "llk_math_eltwise_unary_sfpu_init.h"
namespace ckernel::sfpu {

inline void softmax_four_rows(uint32_t at) {
    constexpr uint32_t tile = 32;  // vectors
    for (uint32_t odd = 0; odd < 2; ++odd) {
        sfpi::vFloat x = sfpi::dst_reg[at + odd];
        x = x - sfpi::dst_reg[at + odd + tile];
        sfpi::dst_reg[at + odd] = _sfpu_exp_fp32_accurate_<false>(x);
    }
    sfpi::vFloat sum = sfpi::dst_reg[at];
    sum = sum + sfpi::dst_reg[at + 1];
    sfpi::vFloat turned = sfpi::subvec_shflror1(sum);
    sum = sum + turned;
    turned = sfpi::subvec_shflror1(sum);
    turned = sfpi::subvec_shflror1(turned);
    sum = sum + turned;
    turned = sfpi::subvec_shflror1(sum);
    turned = sfpi::subvec_shflror1(turned);
    turned = sfpi::subvec_shflror1(turned);
    turned = sfpi::subvec_shflror1(turned);
    sum = sum + turned;
    const sfpi::vFloat scale = qwen38_reciprocal_scalar<3>(sum);
    sfpi::dst_reg[at] = sfpi::dst_reg[at] * scale;
    sfpi::dst_reg[at + 1] = sfpi::dst_reg[at + 1] * scale;
}

template <uint32_t rows>
inline void softmax_rows_math(uint32_t dst) {
    _llk_math_eltwise_sfpu_start_(dst);
    for (uint32_t four = 0; four < (rows + 3) / 4; ++four) {
        softmax_four_rows(2 * four);
    }
    _llk_math_eltwise_sfpu_done_();
}

}  // namespace ckernel::sfpu
#endif

ALWI void softmax_rows_init() { MATH((llk_math_eltwise_unary_sfpu_init<SfpuType::unused, DST_ACCUM_MODE>())); }

template <uint32_t rows>
ALWI void softmax_rows(uint32_t dst) {
    MATH((ckernel::sfpu::softmax_rows_math<rows>(dst)));
}
