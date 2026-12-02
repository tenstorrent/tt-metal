// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_polyval.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Blackhole's SFPI tanh polynomial and its init (softcap and situ_glu call them), copied from the
// Blackhole metal ckernel_sfpu_tanh.h; Quasar's calculate_tanh is the SFPNONLINEAR one below.
// tanh(x): t = 0.5*expm1(abs(2*x)); sgn(x) * t / (t + 1)
// val * (0.999004364013671875 + val * (3.0897438526153564453125e-2 + val * (-0.4890659749507904052734375 + val *
// (0.281917631626129150390625 + val * (-6.6649019718170166015625e-2 + val *
// (5.876733921468257904052734375e-3))))));
constexpr float TANH_POLY_C1 = 0.999004364013671875f;
constexpr float TANH_POLY_C2 = 3.0897438526153564453125e-2f;
constexpr float TANH_POLY_C3 = -0.4890659749507904052734375f;

sfpi_inline sfpi::vFloat _sfpu_tanh_polynomial_(sfpi::vFloat x) {
    // For negative numbers, we compute tanh(-x) = -tanh(x)
    sfpi::vFloat val = sfpi::abs(x);  // set positive

    sfpi::vFloat result = PolynomialEvaluator::eval(
        val,
        0.0f,
        TANH_POLY_C1,
        TANH_POLY_C2,
        TANH_POLY_C3,
        sfpi::vConstFloatPrgm2,
        sfpi::vConstFloatPrgm1,
        sfpi::vConstFloatPrgm0);

    // For larger x, the polynomial approximation may exceed 1.0.
    // Since tanh(x) is bounded by [-1, 1], we clamp output to 1.0.
    result = sfpi::min(result, 1.0f);

    result = sfpi::copysgn(result, x);  // restore sign (i.e. tanh(-x) = -tanh(x))

    return result;
}

// Loads the coefficients _sfpu_tanh_polynomial_ reads (softcap, situ_glu) and the address mode
// calculate_tanh stores through. The template parameters are unused; they keep the Blackhole
// signature so tanh_tile_init needs no Quasar branch.
template <bool APPROXIMATION_MODE /*unused*/, bool is_fp32_dest_acc_en /*unused*/>
inline void tanh_init() {
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // calculate_tanh stores through ADDR_MOD_6: Dest += SFP_ROWS per pass.
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    sfpi::vConstFloatPrgm0 = 5.876733921468257904052734375e-3;
    sfpi::vConstFloatPrgm1 = -6.6649019718170166015625e-2;
    sfpi::vConstFloatPrgm2 = 0.281917631626129150390625;
}

/** @brief Tanh math policy, shared by Dest and SrcS: the tanh of the SFPU nonlinear unit, which needs no init. */
struct TanhMath {
    using value_type = sfpi::vFloat;

    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat in) { return sfpi::approx_tanh(in); }
};

// Passes are pipelined (3 slots each): the next pass's load and the previous pass's store sit
// between an SFPNONLINEAR and its consumer. The store advances Dest through ADDR_MOD_6, set by
// tanh_init.
// Values carried between passes are pinned through l_reg[] so the recorded body ends in the state it
// starts in. Quasar cannot execute while recording, so the body is recorded, then replayed per pass.
inline constexpr sfpi::LRegs TANH_RESULT_LREG = sfpi::LRegs::LReg1;
inline constexpr unsigned TANH_REPLAY_START = 0;
// Load, store, and the one instruction of TanhMath::apply.
inline constexpr unsigned TANH_REPLAY_LEN = 3;

/** @brief Math of op::Tanh on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Tanh, LAYOUT> {
    using type = TanhMath;
};

// Tanh of a Dest span in place: TanhMath, software-pipelined across the passes; call tanh_init first.
template <int ITERATIONS = SFPU_ITERATIONS, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_tanh() {
    static_assert(ITERATIONS >= 1, "calculate_tanh needs at least one pass");
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;

    sfpi::l_reg[TANH_RESULT_LREG] = TanhMath::apply(Input{}.load(0));
    // Body for pass r: load pass r+1, store pass r (Dest += SFP_ROWS), tanh pass r+1.
    TTI_REPLAY(TANH_REPLAY_START, TANH_REPLAY_LEN, 0, 0, 0, 1);
    {
        sfpi::vFloat result = sfpi::l_reg[TANH_RESULT_LREG];
        sfpi::vFloat next = Input{}.load(1);
        Output{}.store(0, result);
        sfpi::l_reg[TANH_RESULT_LREG] = TanhMath::apply(next);
    }
#pragma GCC unroll 8
    for (int d = 1; d < ITERATIONS; d++) {
        TTI_REPLAY(TANH_REPLAY_START, TANH_REPLAY_LEN, 0, 0, 0, 0);
    }
    Output{}.store(0, sfpi::vFloat(sfpi::l_reg[TANH_RESULT_LREG]));
}

/** @brief Dest tanh op type: the pipelined loop of @ref calculate_tanh; init_op() sets its ADDR_MOD_6. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<TanhMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<TanhMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { tanh_init<false /*APPROXIMATION_MODE*/, false /*is_fp32_dest_acc_en*/>(); }
    static void calculate() { calculate_tanh<ITERATIONS, LAYOUT>(); }
};

}  // namespace sfpu
}  // namespace ckernel
