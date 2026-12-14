// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_recip.h"
#include "cmath_common.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"

namespace ckernel {
namespace sfpu {

// Reset the counters and program the divisor and its reciprocal (fp32 bit patterns) into vConstFloatPrgm0/1.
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
    static constexpr int init_values = 2;
    static void init(const std::uint32_t value, const std::uint32_t recip) { init_fmod<false>(value, recip); }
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

/** @brief Math of op::Fmod on Dest and SrcS. The divisor is not a value of the op: init_fmod programs it. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Fmod, LAYOUT> {
    using type = FmodMath;
};

// fmod of a Dest span by a scalar divisor, in place; call init_fmod first. Own loop: not unrolled.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_fmod() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<FmodMath>();

#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<FmodMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief Dest fmod op type with the loop of @ref calculate_fmod (not unrolled). Call init_fmod after init(). */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<FmodMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<FmodMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate() { calculate_fmod<false /*APPROXIMATION_MODE*/, ITERATIONS, LAYOUT>(); }
};

}  // namespace sfpu
}  // namespace ckernel
