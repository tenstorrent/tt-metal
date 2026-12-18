// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_dest.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_operand.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

inline void sign_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/** @brief Sign math policy (-1, 0 or +1), shared by Dest and SrcS. */
struct SignMath {
    using value_type = sfpi::vFloat;
    sfpi_inline static sfpi::vFloat apply(sfpi::vFloat v) {
        // copysgn stamps v's sign bit onto 1.0, which is exactly the v < 0 arm. Only the
        // zero case is left for a branch, so the v_elseif and its predicate-complement
        // disappear.
        sfpi::vFloat res = sfpi::copysgn(sfpi::vFloat(1.0f), v);
        // SFPSETCC is unspecified for -0.0 (VectorUnit.md), so a bare compare can miss it.
        v_if(sfpi::abs(v) == 0.0F) { res = 0.0f; }
        v_endif;
        return res;
    }
};

/** @brief Math of op::Sign on Dest and SrcS. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Sign, LAYOUT> {
    using type = SignMath;
};

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_sign(const uint /*exponent_size_8*/) {
// All params are in FP16 format
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat v = sfpi::dst_reg[0];
        // copysgn stamps v's sign bit onto 1.0, which is exactly the v < 0 arm. Only the
        // zero case is left for a branch, so the v_elseif and its predicate-complement
        // disappear.
        sfpi::vFloat res = sfpi::copysgn(sfpi::vFloat(1.0f), v);
        // SFPSETCC is unspecified for -0.0 (VectorUnit.md), so a bare compare can miss it.
        v_if(sfpi::abs(v) == 0.0F) { res = 0.0f; }
        v_endif;
        sfpi::dst_reg[0] = res;
        sfpi::dst_reg++;
    }
}

/** @brief Dest sign op type: a row loop that is not unrolled. */
template <sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SignMath, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<SignMath, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        const auto setup = math_setup<SignMath>();
#pragma GCC unroll 0
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<SignMath, 1 /*ITERATIONS*/>(setup, Operand{}, Operand{});
            sfpi::dst_reg++;
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel
