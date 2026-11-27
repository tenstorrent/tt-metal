// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

template <bool APPROXIMATION_MODE>
inline void init_fmod(const std::uint32_t value, const std::uint32_t recip) {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    sfpi::vConstFloatPrgm0 = Converter::as_float(value);
    sfpi::vConstFloatPrgm1 = Converter::as_float(recip);
}

/** @brief fmod math policy for a scalar divisor, shared by Dest and SrcS. */
struct FmodMath {
    using value_type = sfpi::vFloat;

    // |divisor| and |1 / divisor|, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat s;
        sfpi::vFloat recip_val;
    };

    // init_fmod programs the divisor and its reciprocal into vConstFloatPrgm0/1.
    sfpi_inline static Setup setup() { return {sfpi::abs(sfpi::vConstFloatPrgm0), sfpi::abs(sfpi::vConstFloatPrgm1)}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat val) {
        sfpi::vFloat v = sfpi::abs(val);

        sfpi::vFloat quotient;
        sfpi::vInt exp = sfpi::exexp(v * setup.recip_val);
        v_if(exp < 0) { quotient = 0.0f; }
        // Since fp32 has 23 mantissa bits, the LSB represents the fractional part when exp < 23.
        // We effectively round off the fractional bits to zero by right shifting using (exp - 23) and then left
        // shifting it back using (0 - (exp - 23)).
        v_elseif(exp < 23) {
            quotient = sfpi::as<sfpi::vFloat>(
                shft((shft(sfpi::as<sfpi::vUInt>(v * setup.recip_val), (exp - 23))), (0 - (exp - 23))));
        }
        v_else { quotient = v * setup.recip_val; }
        v_endif

        v_if(exp < 23 && quotient * setup.s > v) {
            quotient = quotient - 1;
        }
        v_endif;
        v = v - quotient * setup.s;

        v = sfpi::copysgn(v, val);

        v_if(setup.s == 0) { v = std::numeric_limits<float>::quiet_NaN(); }
        v_endif;

        constexpr auto iter = 10;
        for (int l = 0; l < iter; l++) {
            v_if(v >= setup.s) { v = v - setup.s; }
            v_endif;
        }
        v_if(sfpi::abs(v) - setup.s == 0.0f) { v = 0.0f; }
        v_endif;
        return v;
    }
};

/**
 * @brief fmod of a Dest span by a scalar divisor, in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call @ref init_fmod before this; it programs the divisor and its reciprocal.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_fmod() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<FmodMath>();

#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<FmodMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS fmod op type; Sfpi only. Call @ref init_fmod before run(): it programs the divisor. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using FmodSrcs = SrcsUnary<FmodMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
