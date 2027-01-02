// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_sfpu_conversions.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "cmath_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

// Hardmish math policy; a Float16_b result is rounded to bf16. ROWS == 2 (the Dest loop) interleaves a row pair.
template <bool IS_FP32, DataFormat DEST_16BIT_FORMAT, int ROWS>
struct HardmishMath {
    static_assert(ROWS == 1 || ROWS == 2, "one row, or the row pair of the Dest loop");
    using value_type = sfpi::vFloat;
    static constexpr int arity = 1;

    // 0.5 lives in a programmable constant register so the body does not re-load it per row.
    static void init_op() { sfpi::vConstFloatPrgm0 = 0.5f; }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Input& input, const Output& output, const int index) {
        if constexpr (ROWS == 2) {
            // The row chain MAD -> clamp (2x SFPSWAP) -> MUL is serial: the other row's statement fills its stall.
            sfpi::vFloat x0 = input.load(index);
            sfpi::vFloat x1 = input.load(index + 1);
            sfpi::vFloat scale0 = x0 * sfpi::vConstFloatPrgm0 + 1.0f;
            sfpi::vFloat scale1 = x1 * sfpi::vConstFloatPrgm0 + 1.0f;
            scale0 = sfpi::clamp(scale0, /*lower*/ 0.0f, /*upper*/ 1.0f);
            scale1 = sfpi::clamp(scale1, /*lower*/ 0.0f, /*upper*/ 1.0f);
            output.store_noinc(index, round_to_dest<IS_FP32, DEST_16BIT_FORMAT>(x0 * scale0));
            output.store(index + 1, round_to_dest<IS_FP32, DEST_16BIT_FORMAT>(x1 * scale1));
        } else {
            sfpi::vFloat x = input.load(index);
            sfpi::vFloat scale = x * sfpi::vConstFloatPrgm0 + 1.0f;
            scale = sfpi::clamp(scale, /*lower*/ 0.0f, /*upper*/ 1.0f);
            output.store(index, round_to_dest<IS_FP32, DEST_16BIT_FORMAT>(x * scale));
        }
    }
};

/** @brief Math of op::Hardmish on Dest and SrcS, one row per apply(); a Float16_b layout rounds to bf16. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Hardmish, LAYOUT> {
    using type = HardmishMath<
        LAYOUT == sfpi::DataLayout::F32,
        LAYOUT == sfpi::DataLayout::F32    ? DataFormat::Float32
        : LAYOUT == sfpi::DataLayout::F16a ? DataFormat::Float16
                                           : DataFormat::Float16_b,
        1 /*ROWS*/>;
};

// hardmish(x) = x * clamp(x + 2, 0, 2) / 2
//             = x * clamp(0.5 * x + 1.0, 0.0, 1.0)
//
// For finite x, the piecewise form is:
//   x <= -2  =>  0         (scale clamped to 0)
//   x >= 0   =>  x         (scale clamped to 1)
//   else     =>  x*(x+2)/2 (quadratic)
//
// Non-finite inputs follow IEEE 754 operations above.
// In particular, x = -inf clamps scale to 0, and (-inf) * 0 yields NaN.
//
// Constants 0.5 and 1.0 are exactly representable in IEEE 754.
// Clamping to [0, 1] gives exact boundary values (0 or 1),
// so the final multiply produces exact 0 or exact x at transitions.
inline void hardmish_init() {
    // The pair's second store advances Dest past both rows through ADDR_MOD_6, which the SFPU store names
    // directly on Quasar (as square does).
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * ckernel::math::SFP_ROWS}}.set(ADDR_MOD_6);
    math::_reset_counters_<p_setrwc::SET_ABD_F>();
    // 0.5 lives in a programmable constant register so the body does not re-load it per row.
    sfpi::vConstFloatPrgm0 = 0.5f;
}

// Whether BF16 DEST runs the generated hardmish kernel as one call over the whole tile.
inline constexpr bool hardmish_bf16_whole_tile = false;

/**
 * hardmish(x) on ITERATIONS Dest rows, two rows per iteration with the statements interleaved: each
 * row's MAD -> clamp (2x SFPSWAP) -> MUL chain is serial, so pairing two independent rows fills the
 * dependency stalls with the other row's work.
 *
 * @tparam APPROXIMATION_MODE: Unused; the kernel is exact in both modes.
 * @tparam is_fp32_dest_acc_en: When false and DEST_16BIT_FORMAT is Float16_b, results are rounded to bf16 nearest-even.
 * @tparam DEST_16BIT_FORMAT: The 16-bit Dest format used when is_fp32_dest_acc_en is false.
 * @tparam ITERATIONS: Number of Dest rows to process; must be even.
 * @note Call @ref hardmish_init after any other SFPU init that writes vConstFloatPrgm0 or ADDR_MOD_6;
 *       this reads 0.5 from vConstFloatPrgm0 and advances Dest through ADDR_MOD_6.
 */
template <bool APPROXIMATION_MODE, bool is_fp32_dest_acc_en, DataFormat DEST_16BIT_FORMAT, int ITERATIONS = 8>
inline void hardmish() {
    static_assert(ITERATIONS % 2 == 0, "hardmish processes two rows per iteration");
#pragma GCC unroll 4
    for (int d = 0; d < ITERATIONS / 2; d++) {
        sfpi::vFloat x0 = sfpi::dst_reg[0];
        sfpi::vFloat x1 = sfpi::dst_reg[1];
        sfpi::vFloat scale0 = x0 * sfpi::vConstFloatPrgm0 + 1.0f;
        sfpi::vFloat scale1 = x1 * sfpi::vConstFloatPrgm0 + 1.0f;

        scale0 = sfpi::clamp(scale0, /*lower*/ 0.0f, /*upper*/ 1.0f);
        scale1 = sfpi::clamp(scale1, 0.0f, 1.0f);

        sfpi::dst_reg[0] = round_to_dest<is_fp32_dest_acc_en, DEST_16BIT_FORMAT>(x0 * scale0);
        // Row 1's store also advances Dest past both rows (ADDR_MOD_6 from hardmish_init).
        sfpi::dst_reg[1].mode(ADDR_MOD_6) = round_to_dest<is_fp32_dest_acc_en, DEST_16BIT_FORMAT>(x1 * scale1);
    }
}

/** @brief Dest hardmish op type: the row-pair ADDR_MOD_6 loop. */
template <
    bool IS_FP32,
    DataFormat DEST_16BIT_FORMAT,
    sfpi::DataLayout LAYOUT,
    int ITERATIONS,
    trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<HardmishMath<IS_FP32, DEST_16BIT_FORMAT, 1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<
          SfpuDestOp<HardmishMath<IS_FP32, DEST_16BIT_FORMAT, 1 /*ROWS*/>, LAYOUT, ITERATIONS, TILE_SHAPE>,
          1 /*ARITY*/> {
    static_assert(
        std::is_same_v<sfpi::vFloat, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    // Program ADDR_MOD_6 (Dest += 2 * SFP_ROWS on store) and 0.5; call after any other init that writes either.
    static void init_op() {
        // The pair's second store advances Dest past both rows through ADDR_MOD_6, which the SFPU store names
        // directly on Quasar (as square does).
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2 * ckernel::math::SFP_ROWS}}.set(
            ADDR_MOD_6);
        math::_reset_counters_<p_setrwc::SET_ABD_F>();
        // The constant does not depend on the register width, the format or ROWS.
        HardmishMath<false /*IS_FP32*/, DataFormat::Float16_b, 1 /*ROWS*/>::init_op();
    }

    static void calculate() { row_loop(); }

    // The rows of one face. calculate() only calls it: run() takes the address of calculate(), and a calculate() that
    // holds the loop is also emitted out of line.
    static void row_loop() {
        static_assert(ITERATIONS % 2 == 0, "hardmish processes two rows per iteration");
        using Math = HardmishMath<IS_FP32, DEST_16BIT_FORMAT, 2 /*ROWS*/>;
        using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat>>;
        // ADDR_MOD_6 (init_op) advances Dest by the row pair on its last store, in place of a dst_reg += 2.
        using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<LAYOUT, sfpi::vFloat, ADDR_MOD_6>>;
#pragma GCC unroll 4
        for (int d = 0; d < ITERATIONS / 2; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(math_setup<Math>(), Output{}, Input{});
        }
    }
};

}  // namespace sfpu
}  // namespace ckernel
