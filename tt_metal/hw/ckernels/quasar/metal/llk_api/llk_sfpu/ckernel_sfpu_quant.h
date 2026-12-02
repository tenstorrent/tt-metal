// SPDX-FileCopyrightText: (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>
#include <type_traits>

#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "ckernel_sfpu_converter.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "sfpi.h"

namespace ckernel::sfpu {

static_assert(
    p_sfpu::sfp_sfpcast_mod::SM32_TO_2SC == sfpi::SFPCAST_MOD1_SM32_TO_INT32,
    "SM32_TO_2SC must match SFPI's Quasar SFPCAST Mod1");
static_assert(
    p_sfpu::sfp_sfpcast_mod::TWO_SC_TO_SM == sfpi::SFPCAST_MOD1_INT32_TO_SM32,
    "TWO_SC_TO_SM must match SFPI's Quasar SFPCAST Mod1");

// The three quant-family binary ops, selected at compile time by one op-templated
// init/execute pair below (quant / requant / dequant).
enum class QuantVariant : std::uint8_t { Quant, Requant, Dequant };

// Round to nearest even, then saturate to the int8 range [-128, 127].
//
// SFP_STOCH_RND's fp32->int8 mode saturates at +/-127 and cannot represent -128, and a negative
// whose magnitude rounds to zero leaves it as sign-magnitude -0, which the following cast reads
// back as -1. Quant and requant therefore round the way Blackhole does. Adding the magic constant
// 1.5 * 2^23 puts the value where the fp32 spacing is 1, so the add itself is round-to-nearest-even
// for |v| < 2^22:
//     m = RNE(RNE_MAGIC + zp_hi + v) ,  t = RNE_MAGIC - zp_lo ,  bits(m) - bits(t) = RNE(v) + zp
// zp_hi is a multiple of 4 near zp, so zp_lo = zp - zp_hi stays in [-2, 2] and adding zp_hi before
// the rounding add does not change how a tie rounds. Exact for |zp| <= 2^24. Quant puts its zero
// point through this split, so it lands after the round: q = RNE(A * scale) + zp. Requant adds its
// input zero point before the round and puts its output zero point through the split. Both match
// the Blackhole contract, which the shared WH/BH golden pins at exact halves.
//
// The biased m is then clamped to [t - 128, t + 127] before the subtract, which is the full int8
// range. The bounds are fp32 bit patterns one integer step apart per unit, compared as fp32.
constexpr std::uint32_t RNE_MAGIC_FP32 = 0x4b400000u;  // 12582912.0f = 1.5 * 2^23
constexpr std::uint32_t ZP_SPLIT_FP32 = 0x4c400000u;   // 50331648.0f = 1.5 * 2^25
constexpr int QUANT_CLAMP_LO = -128;
constexpr int QUANT_CLAMP_HI = 127;

// Never-true predicate for the terminal `else` of an OP dispatch: keeps the static_assert
// dependent on OP so it only fires for a QuantVariant the dispatch does not handle.
template <QuantVariant>
inline constexpr bool quant_unhandled_variant = false;

// What the init leaves in the programmable constants for the row math. They are shared with every
// other op that programs them, so mixing ops means re-running the matching init.
//   vConstFloatPrgm0 = RNE_MAGIC + zp_hi of whichever zero point the bias carries
//   vConstIntPrgm1   = upper clamp bound, bits(t) + QUANT_CLAMP_HI
//   vConstFloatPrgm2 = the fp32 zero point added before the round (requant's input zp, or dequant's
//                      negated zp). Quant's zero point rides the bias instead, so quant leaves this free.
// vConstFloatPrgm3 is left alone; it holds the -1.0 SFPI reads.

// Programs one constant; nothing may issue the cycle after SFPCONFIG.
template <typename Const, typename Value>
sfpi_inline void _quant_program_(const Const& constant, const Value value) {
    constant = value;
    __builtin_rvtt_sfpnop();
}

// Splits the fp32 zero point zp_bits and programs the bias and the upper clamp bound from it.
sfpi_inline void _rne_clamp_init_(const std::uint32_t zp_bits) {
    sfpi::vFloat zp = Converter::as_float(zp_bits);
    // zp_hi = fl(zp + ZP_SPLIT) - ZP_SPLIT. The ulp at ZP_SPLIT is 4, so zp_hi is a multiple of 4.
    sfpi::vFloat zp_hi = (zp + Converter::as_float(ZP_SPLIT_FP32)) - Converter::as_float(ZP_SPLIT_FP32);
    // zp_lo = zp - zp_hi, then t = RNE_MAGIC - zp_lo.
    sfpi::vFloat zp_lo = zp - zp_hi;
    sfpi::vFloat t = Converter::as_float(RNE_MAGIC_FP32) - zp_lo;
    // RNE_MAGIC + zp_hi. The rounding add uses this on its own, not folded into A*B.
    _quant_program_(sfpi::vConstFloatPrgm0, zp_hi + Converter::as_float(RNE_MAGIC_FP32));
    // bits(t) + HI.
    _quant_program_(sfpi::vConstIntPrgm1, sfpi::as<sfpi::vInt>(t) + QUANT_CLAMP_HI);
}

// Quant-family math policy (inputs: operand A, fp32 scale B), shared by Dest and SrcS; quant_family_init programs the
// constants apply() reads. With zp the zero point and the integer result saturated to [-128, 127]:
//   Quant   : out = round_to_nearest_even(A_fp32 * B) + zp
//   Requant : out = round_to_nearest_even(int32_to_fp32(A) * B + zp) + out_zp
//   Dequant : out = (int32_to_fp32(A) + zp) * B   -- the init takes the bits of -zero_point
// SIGN_MAGNITUDE_FORMAT: Int32 values are sign-magnitude; false is two's complement, what unpack-to-dest delivers.
template <QuantVariant OP, bool SIGN_MAGNITUDE_FORMAT>
struct QuantMath {
    // Operand A: fp32 for Quant, int32 for Requant / Dequant. The result is fp32 for Dequant only.
    using value_type = std::conditional_t<OP == QuantVariant::Quant, sfpi::vFloat, sfpi::vInt>;
    using result_type = std::conditional_t<OP == QuantVariant::Dequant, sfpi::vFloat, sfpi::vInt>;

    // -bits(t), kept in a register across the rows. Dequant never rounds and leaves it unset.
    struct Setup {
        sfpi::vInt bias_neg;
    };

    sfpi_inline static Setup setup() {
        if constexpr (OP == QuantVariant::Dequant) {
            return {};
        } else {
            // The upper bound is bits(t) + HI.
            sfpi::vInt t_bits = sfpi::vConstIntPrgm1 + (-QUANT_CLAMP_HI);
            return {0 - t_bits};
        }
    }

    // Operand A as fp32: sign-magnitude int32 -> fp32, nearest even, after the 2's-comp -> sign-mag cast
    // unless A is sign-magnitude.
    sfpi_inline static sfpi::vFloat to_fp32(sfpi::vInt a) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            return sfpi::convert<sfpi::vFloat>(sfpi::as<sfpi::vSMag>(a), sfpi::RoundMode::NearestEven);
        } else {
            return sfpi::convert<sfpi::vFloat>(sfpi::convert<sfpi::vSMag>(a), sfpi::RoundMode::NearestEven);
        }
    }

    // Clamp of the biased fp32 value m down to a two's-complement int8.
    sfpi_inline static sfpi::vInt clamp(const Setup& setup, sfpi::vFloat m) {
        // The lower bound, bits(t) + LO. The second swap overwrites it, so every row rebuilds it; it
        // does not read the add's result, so it fills the slot a 2-cycle op needs before SFPSWAP
        // (TEN-4581).
        sfpi::vFloat lo = sfpi::as<sfpi::vFloat>(sfpi::vConstIntPrgm1 + (QUANT_CLAMP_LO - QUANT_CLAMP_HI));
        // min(m, hi), then max(m, lo), both compared as fp32.
        m = sfpi::min(m, sfpi::vFloat(sfpi::vConstFloatPrgm1));
        m = sfpi::max(m, lo);
        return sfpi::as<sfpi::vInt>(m) + setup.bias_neg;  // bits(m) - bits(t)
    }

    sfpi_inline static result_type apply([[maybe_unused]] const Setup& setup, value_type a, sfpi::vFloat b) {
        if constexpr (OP == QuantVariant::Dequant) {
            sfpi::vFloat value = to_fp32(a);
            // A + (-zp), then (A - zp) * B.
            value = value + sfpi::vConstFloatPrgm2;
            return value * b;
        } else if constexpr (OP == QuantVariant::Quant) {
            // One MAD, as on Blackhole: the product is added to the bias unrounded, so the single
            // rounding the result sees is the magic-constant one. q = RNE(A*B) + zp.
            sfpi::vInt result = clamp(setup, a * b + sfpi::vConstFloatPrgm0);
            if constexpr (SIGN_MAGNITUDE_FORMAT) {
                result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));  // 2's-comp -> sign-mag
            }
            return result;
        } else if constexpr (OP == QuantVariant::Requant) {
            sfpi::vFloat value = to_fp32(a);
            value = value * b + sfpi::vConstFloatPrgm2;  // A*B + zp
            sfpi::vInt result = clamp(setup, value + sfpi::vConstFloatPrgm0);
            if constexpr (SIGN_MAGNITUDE_FORMAT) {
                result = sfpi::as<sfpi::vInt>(sfpi::convert<sfpi::vSMag>(result));  // 2's-comp -> sign-mag
            }
            return result;
        } else {
            static_assert(quant_unhandled_variant<OP>, "QuantMath: unhandled QuantVariant");
        }
    }
};

// Math of op::Quant<TO> on Dest and SrcS: F32 operand and scale, Int32 result as TO says, I32 (two's complement) or
// SM32 (sign-magnitude, what a SrcS slice holds); TO has no default, so a SrcS use must state SM32. Call
// quant_family_init<QuantVariant::Quant> first: the op type's init() takes no values, so it cannot program the zero
// point.
template <sfpi::DataLayout TO, sfpi::DataLayout LAYOUT>
struct math_for<op::Quant<TO>, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::F32 && (TO == sfpi::DataLayout::I32 || TO == sfpi::DataLayout::SM32),
        QuantMath<QuantVariant::Quant, TO == sfpi::DataLayout::SM32>,
        NoMath>;
    static constexpr sfpi::DataLayout out_layout = TO;
};

// Math of op::Requant and op::Dequant on Dest: Int32 operand as LAYOUT says (I32 or SM32), fp32 scale tile. The scale
// has another layout than the operand, which only the Dest op type below loads; there is no SrcS form.
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Requant, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        QuantMath<QuantVariant::Requant, LAYOUT == sfpi::DataLayout::SM32>,
        NoMath>;
};
template <sfpi::DataLayout LAYOUT>
struct math_for<op::Dequant, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        QuantMath<QuantVariant::Dequant, LAYOUT == sfpi::DataLayout::SM32>,
        NoMath>;
    static constexpr sfpi::DataLayout out_layout = sfpi::DataLayout::F32;
};

// Programs the constants a quant-family op reads from the fp32 bit patterns of the zero point (Dequant: of its
// negation) and of Requant's output zero point. Call before quant_family, and again after any op that programs
// vConstFloatPrgm0..2.
template <QuantVariant OP, bool SIGN_MAGNITUDE_FORMAT = false>
inline void quant_family_init(const std::uint32_t zero_point, const std::uint32_t out_zero_point = 0) {
    if constexpr (OP == QuantVariant::Quant) {
        // The zero point is split into the bias, which puts it after the round: q = RNE(A*B) + zp.
        _rne_clamp_init_(zero_point);
    } else if constexpr (OP == QuantVariant::Requant) {
        // The input zero point is added before the round. The output zero point is what gets split
        // into the bias.
        _quant_program_(sfpi::vConstFloatPrgm2, sfpi::vFloat(Converter::as_float(zero_point)));
        _rne_clamp_init_(out_zero_point);
    } else if constexpr (OP == QuantVariant::Dequant) {
        _quant_program_(sfpi::vConstFloatPrgm2, sfpi::vFloat(Converter::as_float(zero_point)));
    } else {
        static_assert(quant_unhandled_variant<OP>, "quant_family_init: unhandled QuantVariant");
    }
}

// A quant-family op over Dest tiles, index-walked: operand A is loaded as fp32 for Quant and Int32 for Requant /
// Dequant, the scale B as fp32; the result is stored as Int32 for Quant / Requant and fp32 for Dequant. Call
// quant_family_init with the same OP first.
template <
    QuantVariant OP,
    int ITERATIONS = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void quant_family(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    using Math = QuantMath<OP, SIGN_MAGNITUDE_FORMAT>;
    constexpr sfpi::DataLayout A_LAYOUT = (OP == QuantVariant::Quant) ? sfpi::DataLayout::F32 : sfpi::DataLayout::I32;
    constexpr sfpi::DataLayout OUT_LAYOUT =
        (OP == QuantVariant::Dequant) ? sfpi::DataLayout::F32 : sfpi::DataLayout::I32;
    using InputA = SfpuOperand<SfpuReg::Dest, SfpiFormat<A_LAYOUT, typename Math::value_type>>;
    using InputB = SfpuOperand<SfpuReg::Dest, SfpiFormat<sfpi::DataLayout::F32, sfpi::vFloat>>;
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<OUT_LAYOUT, typename Math::result_type>>;
    constexpr std::uint32_t dst_tile_size_sfpi = 1U << (trisc::get_dest_tile_size_log2(TILE_SHAPE) - 1);
    calculate_operands<Math, ITERATIONS>(
        math_setup<Math>(),
        Output{static_cast<int>(dst_index_out * dst_tile_size_sfpi)},
        InputA{static_cast<int>(dst_index_in0 * dst_tile_size_sfpi)},
        InputB{static_cast<int>(dst_index_in1 * dst_tile_size_sfpi)});
    if constexpr (ITERATIONS == 1) {
        // The caller's face walk moves Dest with a raw instruction the compiler does not see: without this INCRWC
        // (no increment) it reuses the row stored here as the next call's load of the same address.
        sfpi::dst_reg += 0;
    }
}

/** @brief Dest quant-family op type: the index-walked, mixed-layout rows of @ref quant_family. No init_op. */
template <
    QuantVariant OP,
    bool SIGN_MAGNITUDE_FORMAT,
    sfpi::DataLayout LAYOUT,
    int ITERATIONS,
    trisc::DstTileShape TILE_SHAPE,
    sfpi::DataLayout OUT_LAYOUT>
struct SfpuDestOp<QuantMath<OP, SIGN_MAGNITUDE_FORMAT>, LAYOUT, ITERATIONS, TILE_SHAPE, OUT_LAYOUT>
    : SfpuDestOpBase<
          SfpuDestOp<QuantMath<OP, SIGN_MAGNITUDE_FORMAT>, LAYOUT, ITERATIONS, TILE_SHAPE, OUT_LAYOUT>,
          2 /*ARITY*/> {
    static_assert(
        LAYOUT == (OP == QuantVariant::Quant ? sfpi::DataLayout::F32 : sfpi::DataLayout::I32) &&
            OUT_LAYOUT == (OP == QuantVariant::Dequant ? sfpi::DataLayout::F32 : sfpi::DataLayout::I32),
        "the layouts of a Dest quant-family op are those quant_family loads and stores");

    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;

    static void calculate(
        const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
        quant_family<OP, ITERATIONS, SIGN_MAGNITUDE_FORMAT, TILE_SHAPE>(dst_index_in0, dst_index_in1, dst_index_out);
    }
};

// Compute API surface: api/compute/quantization.h names the same ckernel::sfpu functions on every architecture, so the
// wrappers below keep the WH/BH signatures. Quasar has neither an 8-bit pack nor an int8-input unbias kernel: the
// endpoints that need one reject the call at run time, so a portable kernel naming them still compiles.

template <
    bool APPROXIMATION_MODE /*unused*/,
    bool SIGN_MAGNITUDE_FORMAT = false,
    DataFormat OUTPUT_FORMAT = DataFormat::Int32>
inline void quant_init([[maybe_unused]] const std::uint32_t zero_point) {
    if constexpr (OUTPUT_FORMAT == DataFormat::Int32) {
        quant_family_init<QuantVariant::Quant, SIGN_MAGNITUDE_FORMAT>(zero_point);
    } else {
        LLK_ASSERT(false, "Quasar quant has an Int32 output only");
    }
}

template <
    bool APPROXIMATION_MODE /*unused*/,
    bool SIGN_MAGNITUDE_FORMAT = false,
    DataFormat OUTPUT_FORMAT = DataFormat::Int32,
    bool INT8_INPUT = false>
inline void requant_init(
    [[maybe_unused]] const std::uint32_t zero_point, [[maybe_unused]] const std::uint32_t out_zero_point = 0) {
    if constexpr (OUTPUT_FORMAT == DataFormat::Int32 && !INT8_INPUT) {
        quant_family_init<QuantVariant::Requant, SIGN_MAGNITUDE_FORMAT>(zero_point, out_zero_point);
    } else {
        LLK_ASSERT(false, "Quasar requant has an Int32 input and an Int32 output only");
    }
}

template <bool APPROXIMATION_MODE /*unused*/, bool SIGN_MAGNITUDE_FORMAT = false, bool INT8_INPUT = false>
inline void dequant_init([[maybe_unused]] const std::uint32_t zero_point) {
    if constexpr (!INT8_INPUT) {
        quant_family_init<QuantVariant::Dequant, SIGN_MAGNITUDE_FORMAT>(zero_point);
    } else {
        LLK_ASSERT(false, "Quasar dequant has an Int32 input only");
    }
}

template <
    bool APPROXIMATION_MODE /*unused*/,
    int ITERATIONS = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_quant_int32(
    const std::uint32_t dst_index_in0, const std::uint32_t dst_index_in1, const std::uint32_t dst_index_out) {
    quant_family<QuantVariant::Quant, ITERATIONS, SIGN_MAGNITUDE_FORMAT, TILE_SHAPE>(
        dst_index_in0, dst_index_in1, dst_index_out);
}

template <
    bool APPROXIMATION_MODE /*unused*/,
    int ITERATIONS = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT = false,
    bool INT8_INPUT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_requant_int32(
    [[maybe_unused]] const std::uint32_t dst_index_in0,
    [[maybe_unused]] const std::uint32_t dst_index_in1,
    [[maybe_unused]] const std::uint32_t dst_index_out) {
    if constexpr (!INT8_INPUT) {
        quant_family<QuantVariant::Requant, ITERATIONS, SIGN_MAGNITUDE_FORMAT, TILE_SHAPE>(
            dst_index_in0, dst_index_in1, dst_index_out);
    } else {
        LLK_ASSERT(false, "Quasar requant has no Int8 input path");
    }
}

template <
    bool APPROXIMATION_MODE /*unused*/,
    int ITERATIONS = SFPU_ITERATIONS,
    bool SIGN_MAGNITUDE_FORMAT = false,
    bool INT8_INPUT = false,
    trisc::DstTileShape TILE_SHAPE = trisc::DstTileShape::Tile32x32>
inline void calculate_dequant_int32(
    [[maybe_unused]] const std::uint32_t dst_index_in0,
    [[maybe_unused]] const std::uint32_t dst_index_in1,
    [[maybe_unused]] const std::uint32_t dst_index_out) {
    if constexpr (!INT8_INPUT) {
        quant_family<QuantVariant::Dequant, ITERATIONS, SIGN_MAGNITUDE_FORMAT, TILE_SHAPE>(
            dst_index_in0, dst_index_in1, dst_index_out);
    } else {
        LLK_ASSERT(false, "Quasar dequant has no Int8 input path");
    }
}

// The int8-output endpoints. Quasar's packer has no 8-bit path, so there is nothing for these to
// pack into; they exist so quant_int8_tile and the requant int8-out tiles stay declared here.
template <bool APPROXIMATION_MODE /*unused*/, int ITERATIONS = SFPU_ITERATIONS>
inline void calculate_quant_int32_int8_pack(
    [[maybe_unused]] const std::uint32_t dst_index_in0,
    [[maybe_unused]] const std::uint32_t dst_index_in1,
    [[maybe_unused]] const std::uint32_t dst_index_out) {
    LLK_ASSERT(false, "quant_int8_tile is not supported on Quasar");
}

template <bool APPROXIMATION_MODE /*unused*/, int ITERATIONS = SFPU_ITERATIONS, bool INT8_INPUT = false>
inline void calculate_requant_int32_int8_pack(
    [[maybe_unused]] const std::uint32_t dst_index_in0,
    [[maybe_unused]] const std::uint32_t dst_index_in1,
    [[maybe_unused]] const std::uint32_t dst_index_out) {
    LLK_ASSERT(false, "requant_int8_tile is not supported on Quasar");
}

}  // namespace ckernel::sfpu
