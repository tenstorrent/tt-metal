// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/compute/compute_kernel_api.h"

// A user's reduction tree must not depend on its batch lane. The merged
// row butterfly in the general-purpose reducer rotates different 4-row
// groups into column zero, which changes fp32 addition order. Keep two
// groups separate through the three horizontal stages.
#ifdef TRISC_MATH
namespace ckernel::sfpu {
template <uint32_t n>
inline void cascade_fold() {
    TTI_SFPSHFT2(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    TTI_SFPSHFT2(0, p_sfpu::LREG4, p_sfpu::LREG5, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
#pragma GCC unroll 4
    for (uint32_t i = 1; i < n; ++i) {
        TTI_SFPSHFT2(0, p_sfpu::LREG1, p_sfpu::LREG1, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
        TTI_SFPSHFT2(0, p_sfpu::LREG5, p_sfpu::LREG5, sfpi::SFPSHFT2_MOD1_SUBVEC_SHFLROR1);
    }
    row_fold<RowFold::FloatAdd, p_sfpu::LREG0, p_sfpu::LREG1>();
    row_fold<RowFold::FloatAdd, p_sfpu::LREG4, p_sfpu::LREG5>();
}

template <uint32_t base>
inline void cascade_sum_eight() {
    constexpr auto fmt = InstrModLoadStore::FP32;
    load_row_group<p_sfpu::LREG0, fmt, false, false, false, base>();
    load_row_group<p_sfpu::LREG4, fmt, false, false, false, base + 4>();
    // sfpu_reduce_init records the four-lane partial sums at slots 0..5.
    TTI_REPLAY(0, 6, 0, 0);
    cascade_fold<1>();
    cascade_fold<2>();
    cascade_fold<4>();
    store_row_result<p_sfpu::LREG0, base, static_cast<uint32_t>(fmt)>();
    store_row_result<p_sfpu::LREG4, base + 4, static_cast<uint32_t>(fmt)>();
}

template <uint32_t rows>
inline void cascade_row_sum() {
    cascade_sum_eight<0>();
    if constexpr (rows > 8) {
        cascade_sum_eight<8>();
    }
    if constexpr (rows > 16) {
        cascade_sum_eight<32>();
    }
    if constexpr (rows > 24) {
        cascade_sum_eight<40>();
    }
}
}  // namespace ckernel::sfpu
#endif

template <uint32_t rows>
inline void fixed_row_sum() {
    static_assert(rows > 0 && rows <= 32);
    sfpu_reduce_init<PoolType::SUM, DataFormat::Float32>();
    MATH(SFPU_UNARY_CALL(DST_SYNC_MODE, true, cascade_row_sum, (rows), 0, VectorMode::None));
}
