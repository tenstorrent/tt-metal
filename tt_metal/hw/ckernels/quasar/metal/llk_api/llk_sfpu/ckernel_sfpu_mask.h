// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "cmath_common.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_is_fp16_zero.h"
#include "ckernel_sfpu_operand.h"

using namespace sfpi;

namespace ckernel {
namespace sfpu {

inline void mask_init() { math::_reset_counters_<p_setrwc::SET_ABD_F>(); }

// Float mask math policy (inputs: data, mask): fill (+inf for POSINF, else 0) where mask == 0, else data.
template <bool POSINF, bool IN_PLACE>
struct MaskFloatMath {
    using value_type = sfpi::vFloat;
    static constexpr int arity = 2;

    template <typename Input0, typename Input1, typename Output>
    sfpi_inline static void apply(const Input0& input0, const Input1& input1, const Output& output, const int index) {
        vFloat mask = input1.load(index);
        if constexpr (!IN_PLACE) {  // the mask is loaded first: on Dest the output tile may be the mask tile
            output.store_noinc(index, input0.load(index));
        }
        constexpr float fill = POSINF ? std::numeric_limits<float>::infinity() : 0.0f;
        v_if(_sfpu_is_fp16_zero_(mask)) { output.store(index, fill); }
        v_endif;
    }
};

// Int32 mask math policy (inputs: data, mask): 0 where mask == 0, else data.
template <bool IN_PLACE, bool SIGN_MAGNITUDE_FORMAT = false>
struct MaskIntMath {
    using value_type = sfpi::vInt;
    static constexpr int arity = 2;

    template <typename Input0, typename Input1, typename Output>
    sfpi_inline static void apply(const Input0& input0, const Input1& input1, const Output& output, const int index) {
        vInt mask = input1.load(index);
        if constexpr (!IN_PLACE) {  // the mask is loaded first: on Dest the output tile may be the mask tile
            output.store_noinc(index, input0.load(index));
        }
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            // The cast turns -0 (0x80000000) into the word 0 that mask == 0 tests.
            mask = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(mask));
        }
        v_if(mask == 0) { output.store(index, vInt(0)); }
        v_endif;
    }
};

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_mask() {
    const int mask_val_idx = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat mask = dst_reg[mask_val_idx];
        v_if(_sfpu_is_fp16_zero_(mask)) { dst_reg[0] = 0.0f; }
        v_endif;
        dst_reg++;
    }
}

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_int_mask() {
    const int mask_idx = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vInt mask = dst_reg[mask_idx];
        // Quasar: store as INT32. SFPSTORE's default format follows ALU_FORMAT_SPEC_REG rather than the 32-bit
        // Dest mode; on the Int32 unpack-to-dest path `dst_reg[0] = 0.0f` cleared only the top 16 bits.
        v_if(mask == 0) { dst_reg[0].mode<sfpi::DataLayout::I32>() = vInt(0); }
        v_endif;
        dst_reg++;
    }
}

// Math of op::Mask (inputs: data, mask): float layouts, I32 (two's-complement mask) and SM32 (sign-magnitude mask).
// Copying on SrcS. On Dest: in place when the output tile is the data tile, else copying.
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

// Dest op type of the copying mask maths (op::Mask, op::MaskPosinf). Output tile == data tile: the in-place math, so a
// row is load mask, test, store fill. Any other output tile: the copying math.
template <bool POSINF, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<MaskFloatMath<POSINF, false /*IN_PLACE*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<MaskFloatMath<POSINF, false /*IN_PLACE*/>, LAYOUT, ITERATIONS, TILE_SHAPE>, 2> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        if (dst_index_out == dst_index_in0) {
            SfpuDestOp<MaskFloatMath<POSINF, true /*IN_PLACE*/>, LAYOUT, ITERATIONS, TILE_SHAPE>::calculate(
                dst_index_in0, dst_index_in1, dst_index_out);
        } else {
            detail::DestLoop<2, MaskFloatMath<POSINF, false /*IN_PLACE*/>, LAYOUT, LAYOUT, ITERATIONS, TILE_SHAPE>::
                calculate(dst_index_in0, dst_index_in1, dst_index_out);
        }
    }
};

template <bool SIGN_MAGNITUDE_FORMAT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<MaskIntMath<false /*IN_PLACE*/, SIGN_MAGNITUDE_FORMAT>, sfpi::DataLayout::I32, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<
              MaskIntMath<false /*IN_PLACE*/, SIGN_MAGNITUDE_FORMAT>,
              sfpi::DataLayout::I32,
              ITERATIONS,
              TILE_SHAPE>,
          2> {
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        if (dst_index_out == dst_index_in0) {
            SfpuDestOp<
                MaskIntMath<true /*IN_PLACE*/, SIGN_MAGNITUDE_FORMAT>,
                sfpi::DataLayout::I32,
                ITERATIONS,
                TILE_SHAPE>::calculate(dst_index_in0, dst_index_in1, dst_index_out);
        } else {
            detail::DestLoop<
                2,
                MaskIntMath<false /*IN_PLACE*/, SIGN_MAGNITUDE_FORMAT>,
                sfpi::DataLayout::I32,
                sfpi::DataLayout::I32,
                ITERATIONS,
                TILE_SHAPE>::calculate(dst_index_in0, dst_index_in1, dst_index_out);
        }
    }
};

template <bool APPROXIMATION_MODE, int ITERATIONS = 8>
inline void calculate_mask_posinf() {
    const int mask_val_idx = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        vFloat mask = dst_reg[mask_val_idx];
        v_if(_sfpu_is_fp16_zero_(mask)) { dst_reg[0] = std::numeric_limits<float>::infinity(); }
        v_endif;
        dst_reg++;
    }
}

/** @brief Math of op::MaskPosinf (inputs: data, mask); float layouts only. In place or copying as op::Mask. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::MaskPosinf, LAYOUT> {
    using type = MaskFloatMath<true /*POSINF*/, false /*IN_PLACE*/>;
};

}  // namespace sfpu
}  // namespace ckernel
