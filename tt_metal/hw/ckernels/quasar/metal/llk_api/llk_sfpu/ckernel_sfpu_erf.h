// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_converter.h"

#include "ckernel_sfpu_piecewise_rational.h"
#include "cmath_common.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel::sfpu {

// ======================================================================
// LUT-based erf via piecewise rational P(x)/Q(x)
//
// BF16: n8/d8, 1 segment, range [-10.0, 10.0] (parity x²-Horner)
// FP32: n16/d16, 1 segment, range [-10.0, 10.0] (parity x²-Horner)
// ======================================================================

#ifdef INP_FLOAT32
constexpr std::uint32_t ERF_NUM_DEGREE = 16;
constexpr std::uint32_t ERF_DEN_DEGREE = 16;
constexpr std::uint32_t ERF_NUM_SEGMENTS = 1;
constexpr std::uint32_t ERF_LUT_SIZE = 36;
constexpr std::array<float, ERF_LUT_SIZE> ERF_LUT = {
    {-1.0000000000e+01f, 1.0000000000e+01f, 0.0000000000e+00f,  1.1283791065e+00f,  0.0000000000e+00f,
     2.1477432549e-01f,  0.0000000000e+00f, 6.2133435160e-02f,  0.0000000000e+00f,  5.6230435148e-03f,
     0.0000000000e+00f,  6.1307044234e-04f, 0.0000000000e+00f,  1.7678321456e-05f,  0.0000000000e+00f,
     2.7384647439e-08f,  0.0000000000e+00f, -2.8632063387e-10f, 0.0000000000e+00f,  1.0000000000e+00f,
     0.0000000000e+00f,  5.2367275953e-01f, 0.0000000000e+00f,  1.2961706519e-01f,  0.0000000000e+00f,
     1.9642570987e-02f,  0.0000000000e+00f, 1.9545555115e-03f,  0.0000000000e+00f,  1.3179056987e-04f,
     0.0000000000e+00f,  1.3156344494e-06f, 0.0000000000e+00f,  -3.5153888689e-09f, 0.0000000000e+00f,
     -6.7350725691e-12f}};

#else

// n8/d8 rational, coefficients aligned with WH v3 on-device refit (see PR #42540).
constexpr std::uint32_t ERF_NUM_DEGREE = 8;
constexpr std::uint32_t ERF_DEN_DEGREE = 8;
constexpr std::uint32_t ERF_NUM_SEGMENTS = 1;
constexpr std::uint32_t ERF_LUT_SIZE = 20;
constexpr std::array<float, ERF_LUT_SIZE> ERF_LUT = {
    {-1.0000000000e+01f, 1.0000000000e+01f, 0.0000000000e+00f, 1.1280932447e+00f, 0.0000000000e+00f,
     2.7609212279e-01f,  0.0000000000e+00f, 4.5400281738e-02f, 0.0000000000e+00f, 7.4481184425e-04f,
     0.0000000000e+00f,  1.0000000000e+00f, 0.0000000000e+00f, 5.7439188334e-01f, 0.0000000000e+00f,
     1.3675764810e-01f,  0.0000000000e+00f, 8.2844606784e-03f, 0.0000000000e+00f, 2.4813862145e-05f}};

#endif

// Whether BF16 DEST runs the generated erf kernel as one call over the whole tile.
inline constexpr bool erf_bf16_whole_tile = false;

/** @brief Erf math policy, shared by Dest and SrcS. */
template <bool APPROXIMATION_MODE>
struct ErfMath {
    using value_type = sfpi::vFloat;

    static void init_op() {
        // Reciprocal constant of the rational evaluation.
        _init_reciprocal_<APPROXIMATION_MODE>();
    }

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat x) {
        // Clamp |x| to 10.0 before evaluation (erf is odd, rational is exact at boundary)
        x = sfpi::symmetric_clamp(x, 10.0f);
        sfpi::vFloat result = piecewise_rational_eval<
            ERF_NUM_DEGREE,
            ERF_DEN_DEGREE,
            ERF_NUM_SEGMENTS,
            ERF_LUT_SIZE,
            true,
            APPROXIMATION_MODE>(ERF_LUT, x);
        // Saturate to [-1, 1]: rational fit is not bounded and overshoots by
        // up to ~3e-8 (FP32) / ~2e-4 (BF16 LUT) in the tail. Persists in FP32
        // dest register and biases downstream ops (e.g. decomposed GELU in CLIP).
        result = sfpi::clamp(result, -1.0f, +1.0f);
        return result;
    }
};

/**
 * @brief Erf of a Dest span in place.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 * @note Call @ref erf_init before this.
 */
template <
    bool APPROXIMATION_MODE,
    int ITERATIONS = 8,
    bool is_fp32_dest_acc_en = true,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_erf() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_unary_operands<ErfMath<APPROXIMATION_MODE>, 1 /*ITERATIONS*/>(Operand{}, Operand{});
        sfpi::dst_reg++;
    }
}

/** @brief SrcS erf op type; Sfpi only. */
template <sfpi::DataLayout LAYOUT, bool APPROXIMATION_MODE = false, SfpuImpl IMPL = SfpuImpl::Sfpi>
using ErfSrcs = SrcsUnary<ErfMath<APPROXIMATION_MODE>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

template <bool APPROXIMATION_MODE>
void erf_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    ErfMath<APPROXIMATION_MODE>::init_op();
}

}  // namespace ckernel::sfpu
