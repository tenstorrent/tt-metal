// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

/** @brief Int32 -> Float32 typecast math policy for a sign-magnitude Int32, shared by Dest and SrcS. */
struct TypecastInt32ToFp32Math {
    using value_type = sfpi::vInt;
    sfpi_inline static sfpi::vFloat apply(sfpi::vInt in) {
        return sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(in), sfpi::RoundMode::NearestEven);
    }
};

/** @brief Math of op::TypecastInt32ToFp32 on Dest and SrcS: a sign-magnitude Int32 (SM32) in, F32 out. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::TypecastInt32ToFp32, LAYOUT> {
    using type = std::conditional_t<LAYOUT == sfpi::DataLayout::SM32, TypecastInt32ToFp32Math, NoMath>;
    static constexpr sfpi::DataLayout out_layout = sfpi::DataLayout::F32;
};

// Calculates Typecast for number of rows of output SFPU ops (Quasar = 2 rows)
inline void _calculate_typecast_int32_to_fp32_rows() {
    TTI_SFPLOAD(
        p_sfpu::LREG0,
        p_sfpu::sfpmem::INT32,
        ADDR_MOD_7,
        0,
        0);  // load from dest into lreg[0], uses ADDR_MOD_7 (set to all zeroes)
    // TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG2, 3); //convert from 2s complement to sign+magnitude

    TTI_SFPCAST(p_sfpu::LREG0, p_sfpu::LREG1, 0);  // convert from int32 sign+mag to fp32 using rnd nearest even

    TTI_SFPSTORE(p_sfpu::LREG1, p_sfpu::sfpmem::FP32, ADDR_MOD_7, 0, 0);  // Store from lreg[1] into dest register
}

template <int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_typecast_int32_to_fp32_() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_typecast_int32_to_fp32_rows();
        // does the dest_reg++ (increments by 2 rows)
        ckernel::math::_incr_counters_<0x0, 0x0, ckernel::math::SFP_ROWS, 0x0>();
    }
}

}  // namespace sfpu
}  // namespace ckernel
