// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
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

/** @brief Float negate math policy, shared by Dest and SrcS. */
struct NegativeMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) { return -x; }
};

// Element-wise negate for floats: out = -x. Identical to the Blackhole kernel: the plain sfpi store
// writes through the default (no-increment) address mode and dst_reg++ advances the Dest write
// counter by SFP_DESTREG_STRIDE (== SFP_ROWS == 2 on Quasar), so only the shared SFPU init is needed
// (no op-specific ADDR_MOD). There is no approximate variant (sign flip is exact), so
// APPROXIMATION_MODE is accepted for ABI parity but ignored.
// LAYOUT is the SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
template <bool APPROXIMATION_MODE, int ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_negative_() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<NegativeMath, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS float negate op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using NegativeSrcs = SrcsUnary<NegativeMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief Int32 negate math policy (two's-complement negate), shared by Dest and SrcS.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: The operand and the result are sign-magnitude; cast to 2's complement around the
 *         negate.
 */
template <bool SIGN_MAGNITUDE_FORMAT = false>
struct NegativeIntMath {
    using value_type = sfpi::vInt;
    sfpi_inline static sfpi::vInt apply(sfpi::vInt val) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            val = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(val));
        }
        sfpi::vInt result = -val;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

// Element-wise negate for int32: out = -x (two's-complement negate), for the negative_tile_int32 path.
template <bool APPROXIMATION_MODE, int ITERATIONS>
inline void _calculate_negative_int_() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<NegativeIntMath<>, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS Int32 negate op type; SrcS holds sign-magnitude Int32. Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using NegativeIntSrcs = SrcsUnary<
    NegativeIntMath<true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
