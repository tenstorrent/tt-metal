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

template <bool APPROXIMATION_MODE>
inline void init_fmod(const uint value, const uint recip) {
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

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_fmod() {
    // SFPU microcode
    sfpi::vFloat s = sfpi::abs(sfpi::vConstFloatPrgm0);
    sfpi::vFloat recip_val = sfpi::abs(sfpi::vConstFloatPrgm1);

#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat val = sfpi::dst_reg[0];
        sfpi::vFloat v = sfpi::abs(val);

        sfpi::vFloat quotient;
        sfpi::vInt exp = sfpi::exexp(v * recip_val);
        v_if(exp < 0) { quotient = 0.0f; }
        // Since fp32 has 23 mantissa bits, the LSB represents the fractional part when exp < 23.
        // We effectively round off the fractional bits to zero by right shifting using (exp - 23) and then left
        // shifting it back using (0 - (exp - 23)).
        v_elseif(exp < 23) {
            quotient = sfpi::as<sfpi::vFloat>(
                shft((shft(sfpi::as<sfpi::vUInt>(v * recip_val), (exp - 23))), (0 - (exp - 23))));
        }
        v_else { quotient = v * recip_val; }
        v_endif

        v_if(exp < 23 && quotient * s > v) {
            quotient = quotient - 1;
        }
        v_endif;
        v = v - quotient * s;

        v = sfpi::copysgn(v, val);

        v_if(s == 0) { v = std::numeric_limits<float>::quiet_NaN(); }
        v_endif;

        constexpr auto iter = 10;
        for (int l = 0; l < iter; l++) {
            v_if(v >= s) { v = v - s; }
            v_endif;
        }
        v_if(sfpi::abs(v) - s == 0.0f) { v = 0.0f; }
        v_endif;
        sfpi::dst_reg[0] = v;
        sfpi::dst_reg++;
    }
}

/** @brief Dest fmod op type with its own loop, not unrolled. Call init_fmod after init(). */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<FmodMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<FmodMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<FmodMath>();

#pragma GCC unroll 0
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<FmodMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel
