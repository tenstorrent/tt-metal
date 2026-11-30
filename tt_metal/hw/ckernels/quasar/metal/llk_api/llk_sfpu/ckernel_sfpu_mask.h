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

/**
 * @brief Float mask math policy (inputs: data, mask), out = fill where mask == 0, else data; shared by Dest and
 *        SrcS.
 *
 * @tparam POSINF: The fill is +inf; false fills 0.
 * @tparam IN_PLACE: The output operand is the data operand: the lanes with a non-zero mask already hold the
 *         data, which is neither loaded nor stored. False stores the data to every lane first.
 * @note apply() is the operand form: the fill is stored under the condition.
 */
template <bool POSINF, bool IN_PLACE>
struct MaskFloatMath {
    using value_type = sfpi::vFloat;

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

/**
 * @brief Int32 mask math policy (inputs: data, mask), out = 0 where mask == 0, else data; shared by Dest and SrcS.
 *
 * @tparam IN_PLACE: The output operand is the data operand: the lanes with a non-zero mask already hold the
 *         data, which is neither loaded nor stored. False stores the data to every lane first.
 * @tparam SIGN_MAGNITUDE_FORMAT: The mask is sign-magnitude; cast to 2's complement before the zero test. The data
 *         is copied as it is, and 0 is the same word in both encodings.
 * @note apply() is the operand form: 0 is stored under the condition.
 */
template <bool IN_PLACE, bool SIGN_MAGNITUDE_FORMAT = false>
struct MaskIntMath {
    using value_type = sfpi::vInt;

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

/**
 * @brief Zeroes the Dest data tile where the mask tile, the tile after it, is zero.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_mask() {
    const int mask_val_idx = 32;
    using Math = MaskFloatMath<false /*POSINF*/, true /*IN_PLACE*/>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<Math, 1 /*ITERATIONS*/>(Operand{}, Operand{mask_val_idx}, Operand{});
        dst_reg++;
    }
}

/** @brief Zeroes the Int32 Dest data tile where the Int32 mask tile, the tile after it, is zero. */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_int_mask() {
    const int mask_idx = 32;
    using Math = MaskIntMath<true /*IN_PLACE*/>;
    // Quasar: store as INT32. SFPSTORE's default format follows ALU_FORMAT_SPEC_REG rather than the 32-bit
    // Dest mode; on the Int32 unpack-to-dest path `dst_reg[0] = 0.0f` cleared only the top 16 bits.
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::I32, sfpi::vInt>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<Math, 1 /*ITERATIONS*/>(Operand{}, Operand{mask_idx}, Operand{});
        dst_reg++;
    }
}

// Mask math for a SrcS layout: float layouts take the float policy; I32 takes the Int32 one with a sign-magnitude
// mask, which is how SrcS holds Int32.
template <sfpi::DataLayout LAYOUT>
using MaskMath = std::conditional_t<
    LAYOUT == sfpi::DataLayout::I32,
    MaskIntMath<false /*IN_PLACE*/, true /*SIGN_MAGNITUDE_FORMAT*/>,
    MaskFloatMath<false /*POSINF*/, false /*IN_PLACE*/>>;

/** @brief SrcS mask op type (inputs: data, mask; float or Int32 by LAYOUT); Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using MaskSrcs = SrcsBinary<MaskMath<LAYOUT>, LAYOUT, resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

/**
 * @brief Sets the Dest data tile to +inf where the mask tile, the tile after it, is zero.
 *
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format; Default lets the HW derive it from the ALU config.
 */
template <bool APPROXIMATION_MODE, int ITERATIONS = 8, sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_mask_posinf() {
    const int mask_val_idx = 32;
    using Math = MaskFloatMath<true /*POSINF*/, true /*IN_PLACE*/>;
    using Operand = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_binary_operands<Math, 1 /*ITERATIONS*/>(Operand{}, Operand{mask_val_idx}, Operand{});
        dst_reg++;
    }
}

/** @brief SrcS mask_posinf op type (inputs: data, mask); Sfpi only. */
template <sfpi::DataLayout LAYOUT, SfpuImpl IMPL = SfpuImpl::Sfpi>
using MaskPosinfSrcs = SrcsBinary<
    MaskFloatMath<true /*POSINF*/, false /*IN_PLACE*/>,
    LAYOUT,
    resolve_sfpu_impl<IMPL, false /*HAS_LOADMACRO*/>()>;

}  // namespace sfpu
}  // namespace ckernel
