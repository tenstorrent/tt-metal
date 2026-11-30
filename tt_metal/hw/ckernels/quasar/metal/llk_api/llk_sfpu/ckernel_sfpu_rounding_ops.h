// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

/**
 * @brief Truncation (toward zero) math policy, by masking the fractional mantissa bits; shared by Dest and SrcS.
 *
 * Lane outcomes (same as Blackhole):
 *   exp < 0  (|x| < 1, including ±0 and subnormals): keep sign bit only → ±0
 *   0 ≤ exp ≤ 23: shift 0xffffffff left by (23 − exp) to drop fractional mantissa bits
 *   exp > 23 (already integral, inf, nan): keep all bits
 */
struct TruncMath {
    using value_type = sfpi::vFloat;

    // The constant 23 (fp32 mantissa bits), kept in a register across the rows.
    struct Setup {
        sfpi::vInt k23;
    };

    sfpi_inline static Setup setup() { return {23}; }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat val) {
        sfpi::vUInt mask = 0x80000000u;
        sfpi::vInt exp = sfpi::exexp(val);
        // nearby(): the compiler folds this test into SFPEXEXP; a plain compare costs an SFPLE.
        v_if(sfpi::nearby(exp >= 0)) {
            mask = 0xffffffffu;
            exp = setup.k23 - exp;
            // Plain compare: the compiler folds it into the SFPIADD above; nearby() costs an SFPSETCC. It only
            // narrows the lanes, so the shift amount stays in [0, 23].
            v_and(exp >= 0);
            mask <<= sfpi::as<sfpi::vUInt>(exp);
        }
        v_endif;
        return sfpi::as<sfpi::vFloat>(mask & sfpi::as<sfpi::vUInt>(val));
    }
};

/**
 * @brief Floor math policy, shared by Dest and SrcS: trunc, then trunc−1 on lanes where val < trunc (negative
 *        non-integers).
 */
struct FloorMath {
    using value_type = sfpi::vFloat;
    using Setup = TruncMath::Setup;

    sfpi_inline static Setup setup() { return TruncMath::setup(); }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat val) {
        sfpi::vFloat result = TruncMath::apply(setup, val);
        v_if(result > val) { result = result - 1.0f; }
        v_endif;
        return result;
    }
};

/**
 * @brief Ceil math policy, shared by Dest and SrcS: trunc, then trunc+1 on lanes where val > trunc (positive
 *        non-integers).
 */
struct CeilMath {
    using value_type = sfpi::vFloat;
    using Setup = TruncMath::Setup;

    sfpi_inline static Setup setup() { return TruncMath::setup(); }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat val) {
        sfpi::vFloat result = TruncMath::apply(setup, val);
        v_if(val > result) { result = result + 1.0f; }
        v_endif;
        return result;
    }
};

/** @brief Fractional-part math policy, out = x − trunc(x); shared by Dest and SrcS. */
struct FracMath {
    using value_type = sfpi::vFloat;
    using Setup = TruncMath::Setup;

    sfpi_inline static Setup setup() { return TruncMath::setup(); }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat val) {
        return val - TruncMath::apply(setup, val);
    }
};

// The bodies for callers that wrap them in their own sfpi code (rdiv, binary fmod, binary remainder): each
// call creates its own constant.
//
// LOAD_K23: accepted and ignored.
template <bool LOAD_K23 = true>
sfpi_inline sfpi::vFloat _trunc_body_(sfpi::vFloat val) {
    return TruncMath::apply(TruncMath::setup(), val);
}

template <bool LOAD_K23 = true>
sfpi_inline sfpi::vFloat _floor_body_(sfpi::vFloat val) {
    return FloorMath::apply(FloorMath::setup(), val);
}

template <bool LOAD_K23 = true>
sfpi_inline sfpi::vFloat _ceil_body_(sfpi::vFloat val) {
    return CeilMath::apply(CeilMath::setup(), val);
}

// Round-to-nearest-even for |x| < 2^23 via the 2^23 magic add; larger magnitudes are already
// integral. Uses abs + copysgn so the add is performed on a non-negative value (same as BH).
sfpi_inline sfpi::vFloat _round_even_(sfpi::vFloat v) {
    sfpi::vFloat tmp = sfpi::setsgn(v, 0);
    tmp += 0x1.p23f;
    const sfpi::vInt exp = sfpi::exexp(v);
    tmp += -0x1.p23f;
    v_if(exp < 23) { v = sfpi::copysgn(tmp, v); }
    v_endif;
    return v;
}

inline constexpr std::array<float, 84> PRECOMPUTED_POW10_TABLE = {
    1e-45F, 1e-44F, 1e-43F, 1e-42F, 1e-41F, 1e-40F, 1e-39F, 1e-38F, 1e-37F, 1e-36F, 1e-35F, 1e-34F, 1e-33F, 1e-32F,
    1e-31F, 1e-30F, 1e-29F, 1e-28F, 1e-27F, 1e-26F, 1e-25F, 1e-24F, 1e-23F, 1e-22F, 1e-21F, 1e-20F, 1e-19F, 1e-18F,
    1e-17F, 1e-16F, 1e-15F, 1e-14F, 1e-13F, 1e-12F, 1e-11F, 1e-10F, 1e-9F,  1e-8F,  1e-7F,  1e-6F,  1e-5F,  1e-4F,
    1e-3F,  1e-2F,  1e-1F,  1e0F,   1e1F,   1e2F,   1e3F,   1e4F,   1e5F,   1e6F,   1e7F,   1e8F,   1e9F,   1e10F,
    1e11F,  1e12F,  1e13F,  1e14F,  1e15F,  1e16F,  1e17F,  1e18F,  1e19F,  1e20F,  1e21F,  1e22F,  1e23F,  1e24F,
    1e25F,  1e26F,  1e27F,  1e28F,  1e29F,  1e30F,  1e31F,  1e32F,  1e33F,  1e34F,  1e35F,  1e36F,  1e37F,  1e38F,
};

/**
 * @brief Floor of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_floor_() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<FloorMath>();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<FloorMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS floor op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using FloorSrcs = SrcsUnary<FloorMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief Ceil of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_ceil_() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<CeilMath>();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<CeilMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS ceil op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using CeilSrcs = SrcsUnary<CeilMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief Truncation (toward zero) of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_trunc_() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<TruncMath>();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<TruncMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS trunc op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using TruncSrcs = SrcsUnary<TruncMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief Fractional part (x − trunc(x)) of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_frac_() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<FracMath>();
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<FracMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS frac op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using FracSrcs = SrcsUnary<FracMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/** @brief Round-to-decimals math policy: scale by 10^decimals, round-even, scale back; shared by Dest and SrcS. */
struct RoundMath {
    using value_type = sfpi::vFloat;

    // 10^decimals and 10^-decimals, kept in registers across the rows.
    struct Setup {
        sfpi::vFloat coeff;
        sfpi::vFloat inverse;
    };

    // decimals: number of decimal places to round to.
    sfpi_inline static Setup setup(const int decimals) {
        const auto exp10i = [](int n) {
            if (n > 38) {
                return 1.0F / 0.0F;
            }
            if (n < -45) {
                return 0.0F;
            }
            return PRECOMPUTED_POW10_TABLE[n + 45];
        };

        return {exp10i(decimals), exp10i(-decimals)};
    }

    sfpi_inline static sfpi::vFloat apply(const Setup& setup, sfpi::vFloat v) {
        return setup.inverse * _round_even_(v * setup.coeff);
    }
};

/**
 * @brief Round a Dest span to a number of decimals, in place.
 *
 * Template name APPROXIMATION_MODE (BH used APPROXIMATE) so the compute-API pack (APPROX, ITERATIONS)
 * matches other unaries.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @param decimals: number of decimal places to round to.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void _calculate_round_(const int decimals) {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    const auto setup = math_setup<RoundMath>(decimals);

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<RoundMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS round-to-decimals op type, run(num_tiles, decimals); Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using RoundSrcs = SrcsUnary<RoundMath, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

// Stochastic FP32 → BF16 narrow. Matches the Blackhole compute-API signature.
template <bool APPROXIMATION_MODE, int ITERATIONS = SFPU_ITERATIONS>
inline void _calculate_stochastic_round_() {
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat x = sfpi::dst_reg[0];
        x = sfpi::convert<sfpi::vFloat16b>(x, sfpi::RoundMode::NearestStochastic);
        sfpi::dst_reg[0] = x;
        sfpi::dst_reg++;
    }
}

}  // namespace sfpu
}  // namespace ckernel
