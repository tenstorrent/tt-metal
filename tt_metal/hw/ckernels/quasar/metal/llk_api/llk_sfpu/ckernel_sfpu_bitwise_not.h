// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

inline void bitwise_not_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/**
 * @brief Int32 bitwise NOT math policy, shared by Dest and SrcS.
 *
 * @tparam SIGN_MAGNITUDE_FORMAT: The operand and the result are sign-magnitude; cast to 2's complement around the NOT.
 */
template <bool SIGN_MAGNITUDE_FORMAT = false>
struct BitwiseNotMath {
    using value_type = sfpi::vInt;
    sfpi_inline static sfpi::vInt apply(sfpi::vInt v) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            v = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(v));
        }
        sfpi::vInt result = ~v;
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));
        }
        return result;
    }
};

/** @brief Int32 bitwise NOT of a Dest span in place: out = ~x. */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_bitwise_not() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<BitwiseNotMath<>, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        dst_reg++;
    }
}

/** @brief SrcS Int32 bitwise NOT op type; SrcS holds sign-magnitude Int32. Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using BitwiseNotSrcs = SrcsUnary<
    BitwiseNotMath<true /*SIGN_MAGNITUDE_FORMAT*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
