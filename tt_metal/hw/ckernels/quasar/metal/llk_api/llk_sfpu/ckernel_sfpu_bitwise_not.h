// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

inline void bitwise_not_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

/** @brief Int32 bitwise NOT math policy, shared by Dest and SrcS; sign-magnitude is cast around the NOT. */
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

/** @brief Math of op::BitwiseNot on Dest and SrcS: I32 (two's complement) and SM32 (sign-magnitude). */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::BitwiseNot, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        BitwiseNotMath<LAYOUT == sfpi::DataLayout::SM32>,
        NoMath>;
};

// Int32 bitwise NOT of a Dest span in place: out = ~x. Not unrolled, unlike the shared Dest loop.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_bitwise_not() {
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
#pragma GCC unroll 0
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<BitwiseNotMath<>, 1 /*ITERATIONS*/>(math_setup<BitwiseNotMath<>>(), Operand{}, Operand{});
        dst_reg++;
    }
}

/** @brief Dest two's-complement bitwise NOT op type: the loop of calculate_bitwise_not, which is not unrolled. */
template <int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<BitwiseNotMath<false /*SIGN_MAGNITUDE_FORMAT*/>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<BitwiseNotMath<false /*SIGN_MAGNITUDE_FORMAT*/>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>,
          1 /*ARITY*/> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
    static void init_op() { bitwise_not_init(); }
    static void calculate() { calculate_bitwise_not<false /*APPROXIMATION_MODE*/, ITERATIONS>(); }
};

}  // namespace sfpu
}  // namespace ckernel
