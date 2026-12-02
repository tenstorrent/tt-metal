// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_is_fp16_zero.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

inline void mask_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// Float mask math policy (inputs: data, mask), out = fill (+inf for POSINF, else 0) where mask == 0, else data; shared
// by Dest and SrcS. IN_PLACE: the output is the data operand, so the data is neither loaded nor stored. Operand form.
template <bool POSINF, bool IN_PLACE>
struct MaskFloatMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 2;

    template <typename Input0, typename Input1, typename Output>
    sfpi_inline static void apply(const Input0& input0, const Input1& input1, const Output& output, const int index) {
        if constexpr (!IN_PLACE) {
            output.store_noinc(index, input0.load(index));
        }
        constexpr float fill = POSINF ? std::numeric_limits<float>::infinity() : 0.0f;
        vFloat mask = input1.load(index);
        v_if(_sfpu_is_fp16_zero_(mask)) { output.store(index, fill); }
        v_endif;
    }
};

// Int32 mask math policy (inputs: data, mask), out = 0 where mask == 0, else data; shared by Dest and SrcS. IN_PLACE as
// in MaskFloatMath. SIGN_MAGNITUDE_FORMAT casts the mask to 2's complement before the zero test. Operand form.
template <bool IN_PLACE, bool SIGN_MAGNITUDE_FORMAT = false>
struct MaskIntMath {
    using value_type = sfpi::vInt;
    static constexpr int arity = 2;

    template <typename Input0, typename Input1, typename Output>
    sfpi_inline static void apply(const Input0& input0, const Input1& input1, const Output& output, const int index) {
        if constexpr (!IN_PLACE) {
            output.store_noinc(index, input0.load(index));
        }
        vInt mask = input1.load(index);
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            // The cast turns -0 (0x80000000) into the word 0 that mask == 0 tests.
            mask = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(mask));
        }
        v_if(mask == 0) { output.store(index, vInt(0)); }
        v_endif;
    }
};

// Zeroes the Dest data tile, in place, where the mask tile, the tile after it, is zero.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_mask() {
    const int mask_val_idx = 32;
    using Math = MaskFloatMath<false /*POSINF*/, true /*IN_PLACE*/>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Operand{}, Operand{}, Operand{mask_val_idx});
        dst_reg++;
    }
}

// Zeroes the Int32 Dest data tile, in place, where the Int32 mask tile, the tile after it, is zero.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_int_mask() {
    const int mask_idx = 32;
    using Math = MaskIntMath<true /*IN_PLACE*/>;
    // Quasar: store as INT32. SFPSTORE's default format follows ALU_FORMAT_SPEC_REG rather than the 32-bit
    // Dest mode; on the Int32 unpack-to-dest path `dst_reg[0] = 0.0f` cleared only the top 16 bits.
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Operand{}, Operand{}, Operand{mask_idx});
        dst_reg++;
    }
}

// Math of op::Mask on Dest and SrcS (inputs: data, mask), three separate tiles: float layouts, I32 (two's complement
// mask) and SM32 (sign-magnitude mask).
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Mask, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        MaskIntMath<false /*IN_PLACE*/, LAYOUT == sfpi::DataLayout::SM32>,
        std::conditional_t<
            std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat>,
            MaskFloatMath<false /*POSINF*/, false /*IN_PLACE*/>,
            NoMath>>;
};

// Sets the Dest data tile, in place, to +inf where the mask tile, the tile after it, is zero.
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_mask_posinf() {
    const int mask_val_idx = 32;
    using Math = MaskFloatMath<true /*POSINF*/, true /*IN_PLACE*/>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Operand{}, Operand{}, Operand{mask_val_idx});
        dst_reg++;
    }
}

/** @brief Math of op::MaskPosinf on Dest and SrcS (inputs: data, mask), three separate tiles; float layouts only. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::MaskPosinf, LAYOUT> {
    using type = MaskFloatMath<true /*POSINF*/, false /*IN_PLACE*/>;
};

}  // namespace sfpu
}  // namespace ckernel
