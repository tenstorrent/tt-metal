// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel.h"
#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "cmath_common.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

// Series I0(x) = sum_k A<k> * t^k, t = x*x, A<k> = 1 / (4^k * (k!)^2), truncated after k = 11.
struct I0Series {
    static constexpr float A0 = 1.0f;
    static constexpr float A1 = 0.25f;
    static constexpr float A2 = 0.015625f;
    static constexpr float A3 = 0.0004340277778f;
    static constexpr float A4 = 0.000006781684028f;
    static constexpr float A5 = 6.78E-08f;
    static constexpr float A6 = 4.71E-10f;
    static constexpr float A7 = 2.40E-12f;
    static constexpr float A8 = 9.39E-15f;
    static constexpr float A9 = 2.90E-17f;
    static constexpr float A10 = 7.24E-20f;
    static constexpr float A11 = 1.50E-22f;
};

// I0 math policy, shared by Dest and SrcS: the Horner chain of I0Series in t = x*x. ROWS: rows one apply() covers, 1
// or 2; a row pair (the Dest loop) runs the chain on both rows in lockstep and only its second store may advance
// Dest. apply() is the operand form: a row pair loads and stores two rows.
template <int ROWS>
struct I0Math {
    static_assert(ROWS == 1 || ROWS == 2, "one row, or the row pair of the Dest loop");
    using value_type = vFloat;
    static constexpr int arity = 1;

    // A11..A9, kept in registers across the rows.
    struct Setup {
        vFloat a11;
        vFloat a10;
        vFloat a9;
    };

    // A5..A3, which apply() reads from vConstFloatPrgm0-2.
    static void init_op() {
        vConstFloatPrgm0 = I0Series::A5;
        vConstFloatPrgm1 = I0Series::A4;
        vConstFloatPrgm2 = I0Series::A3;
    }

    sfpi_inline static Setup setup() { return {I0Series::A11, I0Series::A10, I0Series::A9}; }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        if constexpr (ROWS == 2) {
            // The second row's SFPMADs fill the first row's dependency stalls; a loaded coefficient serves both.
            vFloat in0 = input.load(index);
            vFloat in1 = input.load(index + 1);
            vFloat t0 = in0 * in0;
            vFloat t1 = in1 * in1;
            vFloat r0 = t0 * setup.a11 + setup.a10;
            vFloat r1 = t1 * setup.a11 + setup.a10;
            r0 = r0 * t0 + setup.a9;
            r1 = r1 * t1 + setup.a9;
            vFloat a = I0Series::A8;
            r0 = r0 * t0 + a;
            r1 = r1 * t1 + a;
            a = I0Series::A7;
            r0 = r0 * t0 + a;
            r1 = r1 * t1 + a;
            a = I0Series::A6;
            r0 = r0 * t0 + a;
            r1 = r1 * t1 + a;
            r0 = r0 * t0 + vConstFloatPrgm0;  // A5
            r1 = r1 * t1 + vConstFloatPrgm0;
            r0 = r0 * t0 + vConstFloatPrgm1;  // A4
            r1 = r1 * t1 + vConstFloatPrgm1;
            r0 = r0 * t0 + vConstFloatPrgm2;  // A3
            r1 = r1 * t1 + vConstFloatPrgm2;
            a = I0Series::A2;
            r0 = r0 * t0 + a;
            r1 = r1 * t1 + a;
            a = I0Series::A1;
            r0 = r0 * t0 + a;
            r1 = r1 * t1 + a;
            output.store_noinc(index, r0 * t0 + I0Series::A0);
            output.store(index + 1, r1 * t1 + I0Series::A0);
        } else {
            vFloat in = input.load(index);
            vFloat t = in * in;
            vFloat r = t * setup.a11 + setup.a10;
            r = r * t + setup.a9;
            r = r * t + I0Series::A8;
            r = r * t + I0Series::A7;
            r = r * t + I0Series::A6;
            r = r * t + vConstFloatPrgm0;  // A5
            r = r * t + vConstFloatPrgm1;  // A4
            r = r * t + vConstFloatPrgm2;  // A3
            r = r * t + I0Series::A2;
            r = r * t + I0Series::A1;
            output.store(index, r * t + I0Series::A0);
        }
    }
};

/** @brief Math of op::I0 on Dest and SrcS, one row per apply(). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::I0, LAYOUT> {
    using type = I0Math<1 /*ROWS*/>;
};

// Programs the state calculate_i0 reads: vConstFloatPrgm0-2 = I0Series::A5, A4, A3, and ADDR_MOD_6 = {dest.incr = 4},
// two sfpi rows, which the paired SFPSTORE selects directly (the Quasar SFPSTORE carries a 3-bit addr-mod index). The
// SFPU common init owns ADDR_MOD_7 and the matmul ADDR_MOD_0..5, so ADDR_MOD_6 is free for the op, as for logaddexp.
// Run it after any other SFPU op's init: the constant registers and ADDR_MOD_6 are shared with other ops' inits.
inline void i0_init() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * SFP_DESTREG_STRIDE}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // The constants do not depend on ROWS.
    I0Math<1 /*ROWS*/>::init_op();
}

// I0(x) for ITERATIONS (even) Dest rows in place, two rows per trip (I0Math with ROWS == 2). Call i0_init first: this
// reads vConstFloatPrgm0-2 and ADDR_MOD_6 as it programs them.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_i0() {
    static_assert(ITERATIONS % 2 == 0, "calculate_i0 processes two rows per trip");
    using Math = I0Math<2 /*ROWS*/>;
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, vFloat>>;
    // ADDR_MOD_6 (i0_init) advances Dest by the row pair on its last store, in place of a TTINCRWC.
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, vFloat, ADDR_MOD_6>>;
    const auto setup = math_setup<Math>();

    // Not unrolled: sfpi rolls an unrolled body into the replay buffer from slot 0, and this
    // body (38 instructions per trip) would not fit the replay window the FPU shares.
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d += 2) {
        calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
    }
}

/** @brief Dest I0 op type: the row-pair ADDR_MOD_6 loop, see @ref calculate_i0. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<I0Math<1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<I0Math<1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { i0_init(); }
    static void calculate() { calculate_i0<false /*APPROXIMATION_MODE*/, ITERATIONS, LAYOUT>(); }
};

}  // namespace sfpu
}  // namespace ckernel
