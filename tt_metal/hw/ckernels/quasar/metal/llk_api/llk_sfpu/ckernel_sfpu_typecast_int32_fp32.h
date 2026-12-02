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

/** @brief Math of op::TypecastInt32ToFp32 on Dest and SrcS: a sign-magnitude Int32 (SM32) in, F32 out. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::TypecastInt32ToFp32, LAYOUT> {
    using type = std::conditional_t<LAYOUT == sfpi::DataLayout::SM32, TypecastInt32ToFp32Math, NoMath>;
    static constexpr sfpi::DataLayout out_layout = sfpi::DataLayout::F32;
};

// Cast a Dest span in place from sign-magnitude Int32 to Float32.
template <int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_typecast_int32_to_fp32_() {
    // Own loop, not SfpuDestOp: ckernel_sfpu_dest.h reaches this header (through tt-llk's ckernel_sfpu.h) before it
    // declares SfpuDestOp.
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::F32, sfpi::vFloat>>;
    const auto setup = math_setup<TypecastInt32ToFp32Math>();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<TypecastInt32ToFp32Math, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
