// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_comp.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_defs.h"
#include "llk_math_eltwise_sfpu_common.h"
#include "sfpi.h"

namespace ckernel {
namespace sfpu {

/// Logical right-shift amount that moves the LREG sign bit down to bit 0, yielding 0/1.
constexpr std::uint32_t SIGNBIT_SHIFT = 31;

#ifndef DISABLE_SFPLOADMACRO
// Sequence 0 is the integer path (shift, store). Sequence 1 is the float path (shift, cast, store).
// @ref init_signbit programs both; @ref calculate_signbit selects one from FMT.
constexpr std::uint32_t SIGNBIT_MACRO_INT = 0;
constexpr std::uint32_t SIGNBIT_MACRO_FLOAT = 1;

// Eight bits per Load Macro slot, high to low: bit 7 retargets VB to VD (else VC=VD), bit 6 writes
// or reads the staging register, bits 5:3 are the issue delay, bits 2:0 are the template (4 + i),
// or 3 for the implicit SFPSTORE back to the load address.
constexpr std::uint32_t SIGNBIT_MACRO_VB_IS_VD = 0x80;
constexpr std::uint32_t SIGNBIT_MACRO_STAGING = 0x40;
constexpr std::uint32_t SIGNBIT_MACRO_SFPSTORE = 3;
#endif

/**
 * @brief Program the dest-increment addr mod used by @ref calculate_signbit.
 *
 * Signbit stores through the same @c ADDR_MOD_6 as the comparison-to-zero family, so it shares
 * that family's init verbatim. Also programs the two SFPLOADMACRO sequences (integer and float);
 * the per-row format stays on the SFPLOADMACRO itself, so this init is not format-templated.
 *
 * @note Call once after @ref _llk_math_eltwise_sfpu_init_ and before @ref calculate_signbit.
 */
inline void init_signbit() {
    init_zero_comp();

#ifndef DISABLE_SFPLOADMACRO
    // Template 4 (round slot): logical >> 31 of VD. SFPSHFT2 mode 6 is the round-unit bitwise
    // shift; modes 0-4 shuffle lanes and are illegal inside a LOADMACRO.
    TTI_SFPSHFT2((-SIGNBIT_SHIFT) & 0xfff, 0, p_sfpu::MACRO_CAPTURE_INSTR4, sfpi::SFPSHFT2_MOD1_SHFT_IMM);
    // Template 5 (simple slot): sign-magnitude int32 -> fp32, exact for 0 and 1.
    TTI_SFPCAST(0, p_sfpu::MACRO_CAPTURE_INSTR5, 0);

    // Sequence 0, integer. Shift result goes to staging; the store reads it one cycle later.
    //   t | Load | Round        | Store
    //   0 | [a]  |              |
    //   1 |      | [a] >> 31    |
    //   2 |      |              | [a]
    {
        constexpr std::uint32_t simple_bits = 0;
        constexpr std::uint32_t round_bits = SIGNBIT_MACRO_VB_IS_VD | SIGNBIT_MACRO_STAGING | (0 << 3) | 4;
        constexpr std::uint32_t store_bits = SIGNBIT_MACRO_STAGING | (1 << 3) | SIGNBIT_MACRO_SFPSTORE;
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, simple_bits);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, p_sfpconfig::MACRO_SEQ0, 0);
        TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: nothing may issue the cycle after SFPCONFIG
    }

    // Sequence 1, float. The shift stays in VD; the cast consumes it and lands in staging.
    //   t | Load | Simple           | Round     | Store
    //   0 | [a]  |                  |           |
    //   1 |      |                  | [a] >> 31 |
    //   2 |      | cast_fp32([a])   |           |
    //   3 |      |                  |           | [a]
    {
        constexpr std::uint32_t simple_bits = SIGNBIT_MACRO_STAGING | (1 << 3) | 5;
        constexpr std::uint32_t round_bits = SIGNBIT_MACRO_VB_IS_VD | (0 << 3) | 4;
        constexpr std::uint32_t store_bits = SIGNBIT_MACRO_STAGING | (2 << 3) | SIGNBIT_MACRO_SFPSTORE;
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, simple_bits);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, (store_bits << 8) | round_bits);
        TTI_SFPCONFIG(0, p_sfpconfig::MACRO_SEQ1, 0);
        TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: nothing may issue the cycle after SFPCONFIG
    }

    // [3:0] StoreMod0 unused. [5:4] both sequences store with the SFPLOADMACRO's format.
    // [9:8] WaitForElapsedInstructions, so a stall cannot let a later macro overtake an earlier one.
    constexpr std::uint32_t macro_ctrl = (0x3 << 4) | (0x3 << 8);
    TTI_SFPCONFIG(macro_ctrl, p_sfpconfig::MACRO_CTRL, 1);
    TTI_SFPNOP(0, 0, 0);  // SFPCONFIG hazard: nothing may issue the cycle after SFPCONFIG
#endif
}

/** @brief Sign-bit math policy: 1 (1.0f for vFloat) where bit 31 is set, else 0; -0.0 and a negative NaN give 1. */
template <typename VALUE>
struct SignbitMath {
    using value_type = VALUE;

    sfpi_inline static VALUE apply(VALUE in) {
        sfpi::vInt bits = sfpi::as<sfpi::vInt>(in);                    // sign sits at LREG bit 31 for every format
        sfpi::vUInt s = sfpi::as<sfpi::vUInt>(bits) >> SIGNBIT_SHIFT;  // logical shift -> 0/1
        if constexpr (std::is_same_v<VALUE, sfpi::vFloat>) {
            return sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(s), sfpi::RoundMode::Nearest);  // 0/1 -> 0.0f/1.0f
        } else {
            return sfpi::as<VALUE>(s);  // 0/1 identical in SM and 2's complement
        }
    }
};

/** @brief Math of op::Signbit on Dest and SrcS: float layouts give 0.0f / 1.0f, integer ones 0 / 1. */
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Signbit, LAYOUT> {
    using type = SignbitMath<layout_value_t<LAYOUT>>;
};

// Layout and vector type the SFPI path loads and stores FMT with (as zero_comp_traits); LAYOUT is the float path's.
template <DataFormat FMT, sfpi::DataLayout LAYOUT>
struct signbit_format {
    static constexpr sfpi::DataLayout layout = FMT == DataFormat::Int32    ? sfpi::DataLayout::I32
                                               : FMT == DataFormat::Int16  ? sfpi::DataLayout::SM16
                                               : FMT == DataFormat::UInt16 ? sfpi::DataLayout::U16
                                               : FMT == DataFormat::Int8   ? sfpi::DataLayout::SM8
                                               : FMT == DataFormat::UInt8  ? sfpi::DataLayout::U8
                                                                           : LAYOUT;
    // The 8-bit formats have no narrow container: UInt8 loads as vInt, Int8 (sign-magnitude) as vSMag.
    using value_type = std::conditional_t<
        FMT == DataFormat::Float32,
        sfpi::vFloat,
        std::conditional_t<
            FMT == DataFormat::Int16,
            sfpi::vSMag16,
            std::conditional_t<
                FMT == DataFormat::UInt16,
                sfpi::vUInt16,
                std::conditional_t<FMT == DataFormat::Int8, sfpi::vSMag, sfpi::vInt>>>>;
};

/**
 * @brief Element-wise sign-bit test over a tile, written as 1/0 in FMT's native encoding.
 *
 * A bit test, not a compare: the result is bit 31 of the element's LREG image, so @c -0.0 and a
 * negative NaN yield 1 where an IEEE @c <0 compare would yield 0. (Quasar's less_than_zero, see
 * @ref _zero_comp_pred_, is a sign test that excludes -0 via @c v>neg_zero, so on hardware signbit
 * differs from it only at @c -0.0.) Load, store and result encoding come
 * from @ref zero_comp_traits; the store rides @c ADDR_MOD_6 (dest.incr=2) to advance the dest
 * counter, so the loop needs no dst_reg++.
 *
 * The SFPLOADMACRO path issues one macro per row (logical >> 31, plus an int32->fp32 cast on the
 * float path) and drains the pipe before returning. @c DISABLE_SFPLOADMACRO keeps the sfpi loop.
 *
 * @tparam APPROXIMATION_MODE: Unused (a bit test is exact); retained for dispatcher signature
 *         symmetry.
 * @tparam FMT: SFPU DataFormat (sfpu_math): Int32/Int16/Int8/UInt16/UInt8, or Float32 for any float
 *         width — the caller must pass Float32 for Float16/Float16_b too, whose DEFAULT sfpmem mode
 *         resolves the actual width from the dest format config. Float16/Float16_b themselves are
 *         rejected: @ref zero_comp_traits only treats Float32 as float, so they would select the
 *         integer result encoding. Anything else is a compile error.
 * @tparam ITERATIONS: Number of SFP-row pairs to process (8 for a 32×16 face).
 * @note Requires @ref init_signbit to have programmed @c ADDR_MOD_6 and the LOADMACRO sequences.
 */
template <bool APPROXIMATION_MODE, DataFormat FMT, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_signbit() {
    constexpr bool is_int_fmt = FMT == DataFormat::Int32 || FMT == DataFormat::Int16 || FMT == DataFormat::Int8 ||
                                FMT == DataFormat::UInt16 || FMT == DataFormat::UInt8;
    // Every float width must arrive canonicalized to Float32: zero_comp_traits keys is_float on
    // Float32 alone, so Float16/Float16_b would silently take the integer result encoding.
    constexpr bool is_float_fmt = FMT == DataFormat::Float32;
    static_assert(
        is_int_fmt || is_float_fmt,
        "calculate_signbit: unsupported FMT (expected an integer format, or Float32 for any float width)");

    using traits = zero_comp_traits<FMT>;

#ifndef DISABLE_SFPLOADMACRO
    // Float rows arrive as Float32 and must load DEFAULT: that mode resolves Float16/Float16_b
    // from the dest format config. Integer rows need their own sfpmem mode; DEFAULT would
    // reinterpret them as float. The shifted 0/1 matches in sign-magnitude and two's complement.
    constexpr std::uint32_t seq = traits::is_float ? SIGNBIT_MACRO_FLOAT : SIGNBIT_MACRO_INT;
    constexpr std::uint32_t sfpmem = traits::is_float ? p_sfpu::sfpmem::DEFAULT : _sfpu_sfpmem_type_<FMT>();

    // One macro per row. LREG0-3 rotate so a row still in its shift/cast is not reloaded.
    // Unrolling constant-folds each SFPLOADMACRO encoding. The trailing NOPs are one fewer than
    // the sequence length (3 float, 2 integer), so the last store retires before return.
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        TT_SFPLOADMACRO(seq, d & 3, sfpmem, ADDR_MOD_6, 0, 0, 0);
    }
    TTI_SFPNOP(0, 0, 0);
    TTI_SFPNOP(0, 0, 0);
    if constexpr (traits::is_float) {
        TTI_SFPNOP(0, 0, 0);
    }
#else
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vInt bits = traits::load();                              // sign sits at LREG bit 31 for every format
        sfpi::vUInt s = sfpi::as<sfpi::vUInt>(bits) >> SIGNBIT_SHIFT;  // logical shift -> 0/1
        if constexpr (traits::is_float) {
            traits::store(
                sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(s), sfpi::RoundMode::Nearest));  // 0/1 -> 0.0f/1.0f
        } else {
            traits::store(sfpi::as<sfpi::vInt>(s));  // 0/1 identical in SM and 2's complement
        }
    }
#endif
}

/** @brief Dest signbit op type: one SFPLOADMACRO per row; init_op() programs its sequences. */
template <typename VALUE, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<SignbitMath<VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<SignbitMath<VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static_assert(
        std::is_same_v<VALUE, layout_value_t<LAYOUT>>, "this SFPU op does not take tiles of this Dest layout");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void init_op() { init_signbit(); }

    // Sign-bit test of a Dest span in place, 1 / 0 in the encoding of LAYOUT: the store of each SFPLOADMACRO advances
    // Dest through ADDR_MOD_6 (no dst_reg++).
    static void calculate() {
        // Any float width is Float32 plus its layout; an integer layout names its own format.
        constexpr bool is_float = std::is_same_v<VALUE, sfpi::vFloat>;
        constexpr DataFormat format = is_float                           ? DataFormat::Float32
                                      : LAYOUT == sfpi::DataLayout::I32  ? DataFormat::Int32
                                      : LAYOUT == sfpi::DataLayout::SM16 ? DataFormat::Int16
                                      : LAYOUT == sfpi::DataLayout::U16  ? DataFormat::UInt16
                                      : LAYOUT == sfpi::DataLayout::SM8  ? DataFormat::Int8
                                                                         : DataFormat::UInt8;
        constexpr sfpi::DataLayout float_layout = is_float ? LAYOUT : sfpi::DataLayout::Default;
        static_assert(
            float_layout == sfpi::DataLayout::Default || float_layout == sfpi::DataLayout::F16a ||
                float_layout == sfpi::DataLayout::F16b || float_layout == sfpi::DataLayout::F32,
            "the float path of signbit takes the Default, F16a, F16b or F32 layout");

#ifndef DISABLE_SFPLOADMACRO
        // Float rows load DEFAULT (width from the dest format config) unless LAYOUT names it. Integer rows need their
        // own sfpmem mode: DEFAULT would reinterpret them as float. The shifted 0/1 is the same in both integer
        // encodings.
        constexpr std::uint32_t seq = is_float ? SIGNBIT_MACRO_FLOAT : SIGNBIT_MACRO_INT;
        constexpr std::uint32_t float_sfpmem = float_layout == sfpi::DataLayout::F32    ? p_sfpu::sfpmem::FP32
                                               : float_layout == sfpi::DataLayout::F16a ? p_sfpu::sfpmem::FP16A
                                               : float_layout == sfpi::DataLayout::F16b ? p_sfpu::sfpmem::FP16B
                                                                                        : p_sfpu::sfpmem::DEFAULT;
        constexpr std::uint32_t sfpmem = is_float ? float_sfpmem : _sfpu_sfpmem_type_<format>();

        // One macro per row. LREG0-3 rotate so a row still in its shift/cast is not reloaded.
        // Unrolling constant-folds each SFPLOADMACRO encoding. The trailing NOPs are one fewer than
        // the sequence length (3 float, 2 integer), so the last store retires before return.
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            TT_SFPLOADMACRO(seq, d & 3, sfpmem, ADDR_MOD_6, 0, 0, 0);
        }
        TTI_SFPNOP(0, 0, 0);
        TTI_SFPNOP(0, 0, 0);
        if constexpr (is_float) {
            TTI_SFPNOP(0, 0, 0);
        }
#else
        using Format = signbit_format<format, float_layout>;
        using Value = typename Format::value_type;
        using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<Format::layout, Value>>;
        // ADDR_MOD_6 (init_signbit) advances the destination on the store, in place of a separate dst_reg++.
        using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<Format::layout, Value, ADDR_MOD_6>>;
        using Math = SignbitMath<Value>;
        const auto setup = math_setup<Math>();
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
        }
#endif
    }
};

// Compute API entry points (signbit_tile*, as named on Blackhole / Wormhole). The format is a
// template argument of the kernel above; any float width in Dest is passed as Float32.

inline void signbit_init() { init_signbit(); }

inline void signbit_int32_init() { init_signbit(); }

template <bool APPROXIMATION_MODE, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_signbit() {
    calculate_signbit<APPROXIMATION_MODE, DataFormat::Float32, ITERATIONS>();
}

template <bool APPROXIMATION_MODE, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_signbit_int32() {
    calculate_signbit<APPROXIMATION_MODE, DataFormat::Int32, ITERATIONS>();
}

}  // namespace sfpu
}  // namespace ckernel
