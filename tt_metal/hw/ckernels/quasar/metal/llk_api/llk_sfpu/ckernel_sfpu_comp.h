// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "ckernel_defs.h"
#include "ckernel_trisc_common.h"
#include "cmath_common.h"
#include "llk_assert.h"
#include "llk_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_dest.h"
#include "ckernel_sfpu_operand.h"
#include "ckernel_sfpu_srcs.h"

namespace ckernel {
namespace sfpu {

// sfpi container type of an integer Dest format: vInt for Int32, vSMag16 for Int16, vUInt16 for UInt16.
template <DataFormat FMT>
struct dst_container {
    using type = sfpi::vInt;
};  // Int32
template <>
struct dst_container<DataFormat::Int16> {
    using type = sfpi::vSMag16;
};
template <>
struct dst_container<DataFormat::UInt16> {
    using type = sfpi::vUInt16;
};

// Per-DataFormat container of the comparison-to-zero element; every float width is passed as Float32.
template <DataFormat FMT>
struct zero_comp_traits {
    static constexpr bool is_float = (FMT == DataFormat::Float32);

    // Vector type carrying FMT's width and encoding; unused for the 8-bit formats, which have no sfpi container.
    using container_t = std::conditional_t<is_float, sfpi::vFloat, typename dst_container<FMT>::type>;
};

// Whether COMP_MODE's predicate is the strict-negative one (ltz, and gtez as its complement).
template <SfpuType COMP_MODE>
inline constexpr bool _zero_comp_tests_negative_() {
    return COMP_MODE == SfpuType::less_than_zero || COMP_MODE == SfpuType::greater_than_equal_zero;
}

// Lanes of v (the element's raw word) that receive the written, non-default result of COMP_MODE; neg_zero is
// 0x80000000 in every lane, read only by the strict-negative modes. gtez / ltez return their strict complement
// (ltz / gtz): the loop defaults those lanes to 1 and writes 0.
// Every format has its sign in bit 31, so zero is the two words +0 and -0, and -0 is INT32_MIN to an integer compare.
// The magnitude must come from clearing the sign (SFPSETSGN), not abs(vInt): two's-complement abs leaves -0 nonzero.
// The compares must stay integer ones: a float compare misreads an Int32 whose magnitude is a NaN pattern; a float
// NaN is therefore signed like any other element (tt-metal#55273 tracks returning 0 for it).
template <SfpuType COMP_MODE>
inline __attribute__((always_inline)) sfpi::vBool _zero_comp_pred_(sfpi::vInt v, [[maybe_unused]] sfpi::vInt neg_zero) {
    static_assert(
        COMP_MODE == SfpuType::equal_zero || COMP_MODE == SfpuType::not_equal_zero ||
            COMP_MODE == SfpuType::less_than_zero || COMP_MODE == SfpuType::greater_than_zero ||
            COMP_MODE == SfpuType::less_than_equal_zero || COMP_MODE == SfpuType::greater_than_equal_zero,
        "_zero_comp_pred_: COMP_MODE must be one of the six comparison-to-zero SfpuType modes "
        "(equal_zero/not_equal_zero/less_than_zero/greater_than_zero/less_than_equal_zero/greater_than_equal_zero)");

    if constexpr (COMP_MODE == SfpuType::equal_zero || COMP_MODE == SfpuType::not_equal_zero) {
        // Clear bit 31 (sign) -> magnitude (±0 -> 0) in a single SFPSETSGN; the vInt<->vSMag
        // reinterprets are free (no instruction).
        const sfpi::vSMag mag = sfpi::setsgn(sfpi::as<sfpi::vSMag>(v), 0);
        if constexpr (COMP_MODE == SfpuType::equal_zero) {
            return mag == 0;  // ±0
        } else {
            return mag != 0;
        }
    } else if constexpr (_zero_comp_tests_negative_<COMP_MODE>()) {
        // ltz lanes; for gtez the loop defaults 1 and writes 0 here.
        return (v < 0) && (v > neg_zero);
    } else {
        // gtz lanes; for ltez the loop defaults 1 and writes 0 here.
        return v > 0;
    }
}

// Whether COMP_MODE defaults the result to 1 and writes 0 on its predicate: gtez / ltez, the lane-wise complements
// of ltz / gtz. One SFPU op fewer than an OR-combine; +0 and -0 are in neither strict set, so they keep the 1.
template <SfpuType COMP_MODE>
inline constexpr bool _zero_comp_writes_zero_() {
    return COMP_MODE == SfpuType::greater_than_equal_zero || COMP_MODE == SfpuType::less_than_equal_zero;
}

// Programs ADDR_MOD_6 (dest.incr=2), on which the last store of a calculate_zero_comp row advances Dest. Call once
// after _llk_math_eltwise_sfpu_init_.
inline void init_zero_comp() {
    addr_mod_t{
        .srca = {.incr = 0},
        .srcb = {.incr = 0},
        .dest = {.incr = 2},
    }
        .set(ADDR_MOD_6);
}

// Comparison-to-zero math policy: 1 where the element satisfies COMP_MODE, else 0, in the encoding of VALUE (0.0f /
// 1.0f for vFloat, integer 0 / 1 otherwise). Operand form: stores the default to every lane, then the other result.
template <SfpuType COMP_MODE, typename VALUE>
struct ZeroCompMath {
    using value_type = VALUE;
    static constexpr int arity = 1;

    // Result encoding: a float emits 0.0f/1.0f, every integer format emits integer 0/1.
    using result_t = std::conditional_t<std::is_same_v<VALUE, sfpi::vFloat>, sfpi::vFloat, sfpi::vInt>;

    // gtez / ltez default to 1 and write 0 on their strict-sign predicate; the other modes default to 0 and write 1.
    static constexpr bool writes_zero = _zero_comp_writes_zero_<COMP_MODE>();

    // The two results and -0 as a raw word, kept in registers across the rows.
    struct Setup {
        result_t default_result;
        result_t taken_result;
        sfpi::vInt neg_zero;
    };

    // neg_zero is one SFPLOADI per call; the modes that do not read it leave it at 0, which emits nothing.
    sfpi_inline static Setup setup() {
        return {
            writes_zero ? result_t(1) : result_t(0),
            writes_zero ? result_t(0) : result_t(1),
            _zero_comp_tests_negative_<COMP_MODE>() ? sfpi::as<sfpi::vInt>(sfpi::vFloat(-0.0f)) : sfpi::vInt(0)};
    }

    template <typename Input, typename Output>
    sfpi_inline static void apply(const Setup& setup, const Input& input, const Output& output, const int index) {
        // The element's raw word for the shared predicate; the reinterprets emit no instruction.
        const sfpi::vInt bits = sfpi::as<sfpi::vInt>(input.load(index));

        // TODO(tt-metal#67405): gtz/lez can store sfpi::mask(bits > 0) & one once ttsim models the
        // mask form of SFPGT/SFPLE.
        output.store_noinc(index, sfpi::as<VALUE>(setup.default_result));
        v_if(_zero_comp_pred_<COMP_MODE>(bits, setup.neg_zero)) {
            output.store(index, sfpi::as<VALUE>(setup.taken_result));
        }
        v_endif;
    }
};

// Comparison-to-zero of a Dest span in place, written as 1 / 0 in FMT's encoding; call init_zero_comp first.
// FMT: Int32 / Int16 / Int8 / UInt16 / UInt8, or Float32 for every float width (LAYOUT then names the width).
template <
    bool APPROXIMATION_MODE,
    DataFormat FMT,
    SfpuType COMP_MODE,
    int ITERATIONS = SFPU_ITERATIONS,
    sfpi::DataLayout LAYOUT = sfpi::DataLayout::Default>
inline void calculate_zero_comp() {
    constexpr bool is_int_fmt = FMT == DataFormat::Int32 || FMT == DataFormat::Int16 || FMT == DataFormat::Int8 ||
                                FMT == DataFormat::UInt16 || FMT == DataFormat::UInt8;
    constexpr bool is_float_fmt =
        FMT == DataFormat::Float32 || FMT == DataFormat::Float16 || FMT == DataFormat::Float16_b;
    static_assert(
        is_int_fmt || is_float_fmt,
        "calculate_zero_comp: unsupported FMT (expected an integer format or an IEEE float width)");

    using traits = zero_comp_traits<FMT>;
    static_assert(LAYOUT == sfpi::DataLayout::Default || traits::is_float, "LAYOUT applies to Float32 FMT only.");

    // The layout and the vector type FMT loads and stores as. The 8-bit formats have no sfpi container:
    // UInt8 moves as vInt, the sign-magnitude Int8 as vSMag, neither converted to or from 2's complement.
    constexpr sfpi::DataLayout layout = FMT == DataFormat::UInt8    ? sfpi::DataLayout::U8
                                        : FMT == DataFormat::Int8   ? sfpi::DataLayout::SM8
                                        : traits::is_float          ? LAYOUT
                                        : FMT == DataFormat::Int16  ? sfpi::DataLayout::SM16
                                        : FMT == DataFormat::UInt16 ? sfpi::DataLayout::U16
                                                                    : sfpi::DataLayout::I32;
    using Value = std::conditional_t<
        FMT == DataFormat::UInt8,
        sfpi::vInt,
        std::conditional_t<FMT == DataFormat::Int8, sfpi::vSMag, typename traits::container_t>>;

    using Math = ZeroCompMath<COMP_MODE, Value>;
    using Input = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, Value>>;
    // ADDR_MOD_6 (init_zero_comp) advances Dest on the row's last store, in place of a dst_reg++.
    using Output = SfpuOperand<SfpuReg::Dest, SfpiFormat<layout, Value, ADDR_MOD_6>>;
    const auto setup = math_setup<Math>();

#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        calculate_operands<Math, 1 /*ITERATIONS*/>(setup, Output{}, Input{});
    }
}

/** @brief Dest comparison-to-zero op type for float and sign-magnitude Int32: the ADDR_MOD_6 loop above. */
template <SfpuType COMP_MODE, typename VALUE, sfpi::DataLayout LAYOUT, int ITERATIONS, trisc::DstTileShape TILE_SHAPE>
struct SfpuDestOp<ZeroCompMath<COMP_MODE, VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>
    : SfpuDestOpBase<SfpuDestOp<ZeroCompMath<COMP_MODE, VALUE>, LAYOUT, ITERATIONS, TILE_SHAPE>, 1 /*ARITY*/> {
    static constexpr bool is_float = std::is_same_v<VALUE, sfpi::vFloat>;
    static_assert(
        std::is_same_v<VALUE, layout_value_t<LAYOUT>> && (is_float || LAYOUT == sfpi::DataLayout::I32),
        "this SFPU op does not take tiles of this Dest layout");
    static constexpr trisc::DstTileShape tile_shape = TILE_SHAPE;
    static void init_op() { init_zero_comp(); }
    static void calculate() {
        calculate_zero_comp<
            false /*APPROXIMATION_MODE*/,
            is_float ? DataFormat::Float32 : DataFormat::Int32,
            COMP_MODE,
            ITERATIONS,
            is_float ? LAYOUT : sfpi::DataLayout::Default>();
    }
};

// Int32 in Dest is two's complement: mixed signs decide by sign alone (no x - s overflow), and equality is
// two orderings because sfpi's vInt == compares sign-magnitude, where INT_MIN reads as -0.

// (x OP s) ? 1 : 0 for a scalar s, OP one of unary_eq/ne/gt/ge/lt/le; x and s two's complement.
template <SfpuType COMP_MODE>
inline __attribute__((always_inline)) sfpi::vInt _int32_scalar_comp_(sfpi::vInt x, int scalar) {
    static_assert(
        COMP_MODE == SfpuType::unary_eq || COMP_MODE == SfpuType::unary_ne || COMP_MODE == SfpuType::unary_gt ||
            COMP_MODE == SfpuType::unary_ge || COMP_MODE == SfpuType::unary_lt || COMP_MODE == SfpuType::unary_le,
        "_int32_scalar_comp_: COMP_MODE must be one of the six unary_* scalar compares");
    const sfpi::vInt s = scalar;
    sfpi::vInt result = 0;
    if constexpr (COMP_MODE == SfpuType::unary_eq) {
        v_if(x <= s && x >= s) { result = 1; }
        v_endif;
    } else if constexpr (COMP_MODE == SfpuType::unary_ne) {
        v_if(x < s || x > s) { result = 1; }
        v_endif;
    } else if constexpr (COMP_MODE == SfpuType::unary_gt) {
        v_if(x >= 0 && s < 0) { result = 1; }
        v_elseif(x < 0 && s >= 0) { result = 0; }
        v_elseif(x > s) { result = 1; }
        v_endif;
    } else if constexpr (COMP_MODE == SfpuType::unary_ge) {
        v_if(x >= 0 && s < 0) { result = 1; }
        v_elseif(x < 0 && s >= 0) { result = 0; }
        v_elseif(x >= s) { result = 1; }
        v_endif;
    } else if constexpr (COMP_MODE == SfpuType::unary_lt) {
        v_if(x >= 0 && s < 0) { result = 0; }
        v_elseif(x < 0 && s >= 0) { result = 1; }
        v_elseif(x < s) { result = 1; }
        v_endif;
    } else {  // unary_le
        v_if(x >= 0 && s < 0) { result = 0; }
        v_elseif(x < 0 && s >= 0) { result = 1; }
        v_elseif(x <= s) { result = 1; }
        v_endif;
    }
    return result;
}

// Int32 compare against a scalar math policy: (x OP scalar) ? 1 : 0. A sign-magnitude operand is cast to two's
// complement first; the scalar is two's complement, and the result, 0 or 1, is the same word in both encodings.
template <SfpuType COMP_MODE, bool SIGN_MAGNITUDE_FORMAT = false>
struct CompUnaryIntMath {
    using value_type = sfpi::vInt;

    // The comparand stays a scalar: _int32_scalar_comp_ loads it into a register on each row.
    struct Setup {
        int scalar;
    };

    // scalar: two's-complement Int32 comparand.
    sfpi_inline static Setup setup(const int scalar) { return {scalar}; }

    sfpi_inline static sfpi::vInt apply(const Setup& setup, sfpi::vInt x) {
        if constexpr (SIGN_MAGNITUDE_FORMAT) {
            x = sfpi::convert<sfpi::vInt>(sfpi::as<sfpi::vSMag>(x));
        }
        return _int32_scalar_comp_<COMP_MODE>(x, setup.scalar);
    }
};

/** @brief Math of op::CompUnaryInt on Dest and SrcS: I32 and SM32; values: the two's-complement scalar (int). */
template <SfpuType COMP_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::CompUnaryInt<COMP_MODE>, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        CompUnaryIntMath<COMP_MODE, LAYOUT == sfpi::DataLayout::SM32>,
        NoMath>;
};

// Int32 compare of a Dest span against a two's-complement scalar, written as 1 / 0: unary_{eq,ne,gt,ge,lt,le}.
template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void calculate_comp_unary_int(int scalar) {
    SfpuDestOp<CompUnaryIntMath<COMP_MODE>, sfpi::DataLayout::I32, ITERATIONS>::calculate(scalar);
}

// Same kernel under the tt-llk entry-point name the gt/ge/lt/le compute API calls on every arch.
template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void _calculate_comp_unary_int_(int scalar) {
    calculate_comp_unary_int<APPROXIMATION_MODE, COMP_MODE, ITERATIONS>(scalar);
}

/** @brief Int32 comparison-to-zero math policy: CompUnaryIntMath with the scalar 0; shared by Dest and SrcS. */
template <SfpuType COMP_MODE, bool SIGN_MAGNITUDE_FORMAT = false>
struct CompIntZeroMath {
    static_assert(
        COMP_MODE == SfpuType::equal_zero || COMP_MODE == SfpuType::not_equal_zero ||
            COMP_MODE == SfpuType::less_than_zero || COMP_MODE == SfpuType::greater_than_zero ||
            COMP_MODE == SfpuType::less_than_equal_zero || COMP_MODE == SfpuType::greater_than_equal_zero,
        "calculate_comp_int: COMP_MODE must be one of the six comparison-to-zero SfpuType modes");
    static constexpr SfpuType scalar_mode = COMP_MODE == SfpuType::equal_zero             ? SfpuType::unary_eq
                                            : COMP_MODE == SfpuType::not_equal_zero       ? SfpuType::unary_ne
                                            : COMP_MODE == SfpuType::less_than_zero       ? SfpuType::unary_lt
                                            : COMP_MODE == SfpuType::greater_than_zero    ? SfpuType::unary_gt
                                            : COMP_MODE == SfpuType::less_than_equal_zero ? SfpuType::unary_le
                                                                                          : SfpuType::unary_ge;
    using value_type = sfpi::vInt;

    sfpi_inline static sfpi::vInt apply(sfpi::vInt x) {
        using Scalar = CompUnaryIntMath<scalar_mode, SIGN_MAGNITUDE_FORMAT>;
        return Scalar::apply(Scalar::setup(0), x);
    }
};

// Math of op::ZeroComp on Dest and SrcS: ZeroCompMath on float layouts and on SM32, whose words its predicate reads
// as they are; two's-complement I32 takes CompIntZeroMath.
template <SfpuType COMP_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::ZeroComp<COMP_MODE>, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM32,
        ZeroCompMath<COMP_MODE, sfpi::vInt>,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::I32,
            CompIntZeroMath<COMP_MODE, false /*SIGN_MAGNITUDE_FORMAT*/>,
            std::conditional_t<
                std::is_same_v<layout_value_t<LAYOUT>, sfpi::vFloat>,
                ZeroCompMath<COMP_MODE, sfpi::vFloat>,
                NoMath>>>;
};

/** @brief Math of op::CompIntZero on Dest and SrcS: I32 (two's complement) and SM32 (cast to two's complement). */
template <SfpuType COMP_MODE, sfpi::DataLayout LAYOUT>
struct math_for<op::CompIntZero<COMP_MODE>, LAYOUT> {
    using type = std::conditional_t<
        LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
        CompIntZeroMath<COMP_MODE, LAYOUT == sfpi::DataLayout::SM32>,
        NoMath>;
};

// Two's-complement Int32 comparison-to-zero of a Dest span, written as 1 / 0: {eqz,nez,gtz,gez,ltz,lez}_tile_int32.
// The counterpart of calculate_zero_comp, whose integer path reads sign-magnitude.
template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void calculate_comp_int() {
    SfpuDestOp<CompIntZeroMath<COMP_MODE>, sfpi::DataLayout::I32, ITERATIONS>::calculate();
}

// Quasar has no UInt32 data format, so the UInt32 unary comparisons (unary_*_tile_uint32) reject the call here
// for the same reason as the Int32 ones above.
template <bool APPROXIMATION_MODE, SfpuType COMP_MODE, int ITERATIONS = 8>
inline void calculate_comp_unary_uint32([[maybe_unused]] const std::uint32_t scalar) {
    LLK_ASSERT(false, "UInt32 unary comparisons (unary_*_tile_uint32) are not supported on Quasar");
}

}  // namespace sfpu
}  // namespace ckernel
