// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

/** @brief Int32 -> Float32 typecast math policy for a sign-magnitude Int32, shared by Dest and SrcS. */
struct TypecastInt32ToFp32Math {
    using value_type = sfpi::vInt;
    sfpi_inline static sfpi::vFloat apply(sfpi::vInt in) {
        // convert from int32 sign+mag to fp32 using rnd nearest even
        return sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(in), sfpi::RoundMode::NearestEven);
    }
};

// Calculates Typecast for number of rows of output SFPU ops (Quasar = 2 rows)
inline void _calculate_typecast_int32_to_fp32_rows() {
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::F32, sfpi::vFloat>>;
    calculate_unary_operands<TypecastInt32ToFp32Math, 1 /*ITERATIONS*/>(Input{}, Output{});
}

template <int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_typecast_int32_to_fp32_() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        _calculate_typecast_int32_to_fp32_rows();
        // increments by 2 rows
        sfpi::dst_reg++;
    }
}

/** @brief SrcS Int32 -> Float32 typecast op type: I32 slice in, F32 slice out; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using TypecastInt32ToFp32Srcs = SrcsUnary<
    TypecastInt32ToFp32Math,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>(),
    sfpi::DataLayout::F32>;

}  // namespace sfpu
}  // namespace ckernel
