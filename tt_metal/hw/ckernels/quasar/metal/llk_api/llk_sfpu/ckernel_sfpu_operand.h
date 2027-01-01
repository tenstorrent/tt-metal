// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>
#include <utility>

#include "ckernel.h"
#include "ckernel_defs.h"
#include "sfpi.h"
#include "ckernel_sfpu_ops.h"
#include "sfpu_reg.h"

namespace ckernel::sfpu {

namespace detail {

inline constexpr sfpi::SrcSView<0> srcs_reg{};

template <SfpuReg REG>
sfpi_inline auto sfpu_operand_access(int index) {
    static_assert(REG == SfpuReg::Dest || REG == SfpuReg::SrcS, "Unsupported SFPU register space");
    if constexpr (REG == SfpuReg::Dest) {
        return sfpi::dst_reg[index];
    } else {
        // SFPI's SrcS builtins select the register file (SFP_SRCSREG_BASE is 0); never add
        // SFPU_SRCS_BASE_ADDR here.
        return srcs_reg[index];
    }
}

// MATH::single_instruction: apply() is one SFPU instruction. False when the math policy does not declare it.
template <typename MATH, typename = void>
inline constexpr bool is_single_instruction_math = false;
template <typename MATH>
inline constexpr bool is_single_instruction_math<MATH, std::void_t<decltype(MATH::single_instruction)>> =
    MATH::single_instruction;

// MATH::init_values: the number of run-time values MATH::init() programs the constants of the math from; init() of
// an op type cannot pass them. 0 when the math policy does not declare it.
template <typename MATH, typename = void>
inline constexpr int init_values = 0;
template <typename MATH>
inline constexpr int init_values<MATH, std::void_t<decltype(MATH::init_values)>> = MATH::init_values;

// Argument count and result type of a plain function.
template <typename FUNCTION>
struct function_arity;
template <typename RESULT, typename... ARGS>
struct function_arity<RESULT (*)(ARGS...)> : std::integral_constant<int, sizeof...(ARGS)> {
    using result_type = RESULT;

    // True when VALUES are one per argument: a float where the argument is a float and nowhere else, and an integer
    // that is not a bool and no wider than the argument.
    template <typename... VALUES>
    static constexpr bool takes() {
        if constexpr (sizeof...(VALUES) == sizeof...(ARGS)) {
            return (
                (std::is_floating_point_v<VALUES> == std::is_floating_point_v<ARGS> &&
                 (std::is_floating_point_v<VALUES> ||
                  (!std::is_same_v<VALUES, bool> && sizeof(VALUES) <= sizeof(ARGS)))) &&
                ...);
        } else {
            return false;
        }
    }
};

// True when MATH has a member named init_op or setup, whatever its form. A struct that inherits the name from MATH
// and from a second base cannot name it, so the name is in MATH exactly when &Probe::name is ill-formed.
struct NamesInitOp {
    int init_op;
};
struct NamesSetup {
    int setup;
};
template <typename MATH>
struct InitOpNameProbe : MATH, NamesInitOp {};
template <typename MATH>
struct SetupNameProbe : MATH, NamesSetup {};
template <typename MATH, typename = void>
inline constexpr bool names_init_op = true;
template <typename MATH>
inline constexpr bool names_init_op<MATH, std::void_t<decltype(&InitOpNameProbe<MATH>::init_op)>> = false;
template <typename MATH, typename = void>
inline constexpr bool names_setup = true;
template <typename MATH>
inline constexpr bool names_setup<MATH, std::void_t<decltype(&SetupNameProbe<MATH>::setup)>> = false;

// True when &MATH::setup names one function: setup is neither a template nor overloaded.
template <typename MATH, typename = void>
inline constexpr bool has_plain_setup = false;
template <typename MATH>
inline constexpr bool has_plain_setup<MATH, std::void_t<decltype(&MATH::setup)>> = true;

// A setup() that is a template or has two forms would be skipped without a word: reject it.
template <typename MATH>
struct setup_hook {
    static_assert(
        names_setup<MATH> == has_plain_setup<MATH>,
        "MATH::setup must be one plain static function: not a template, not overloaded");
    static constexpr bool value = has_plain_setup<MATH>;
};

// MATH::setup(): the values a math policy keeps for a whole row loop. False when the policy has none.
template <typename MATH>
inline constexpr bool has_setup = setup_hook<MATH>::value;

struct NoSetup {};

// True when VALUES can be the run-time values of MATH: the arguments of MATH::setup, so a float is never converted
// to an fp32 bit pattern by value, nor the reverse. Not checked here: no values (setup() rejects a missing one
// itself), and a MATH with no setup() (math_setup rejects its values).
template <typename MATH, typename... VALUES>
constexpr bool setup_takes() {
    if constexpr (sizeof...(VALUES) == 0 || !has_setup<MATH>) {
        return true;
    } else {
        return function_arity<decltype(&MATH::setup)>::template takes<VALUES...>();
    }
}

// Type of the setup value: what MATH::setup returns, or NoSetup.
template <typename MATH, typename = void>
struct math_setup_type {
    using type = NoSetup;
};
template <typename MATH>
struct math_setup_type<MATH, std::void_t<decltype(&MATH::setup)>> {
    using type = typename function_arity<decltype(&MATH::setup)>::result_type;
};
template <typename MATH>
using math_setup_t = typename math_setup_type<MATH>::type;

// MATH::arity: the input count a math policy declares. False when it leaves the count to be deduced from apply.
template <typename MATH, typename = void>
inline constexpr bool has_arity = false;
template <typename MATH>
inline constexpr bool has_arity<MATH, std::void_t<decltype(MATH::arity)>> = true;

// True when &MATH::apply names one function: apply is neither a template nor overloaded.
template <typename MATH, typename = void>
inline constexpr bool has_plain_apply = false;
template <typename MATH>
inline constexpr bool has_plain_apply<MATH, std::void_t<decltype(&MATH::apply)>> = true;

// Input count deduced from the arguments of a plain MATH::apply, without the setup value.
template <typename MATH, bool PLAIN = has_plain_apply<MATH>>
struct math_arity_deduced {
    static_assert(PLAIN, "MATH::apply is a template or has two forms: declare static constexpr int arity in MATH");
    static constexpr int value = 0;
};
template <typename MATH>
struct math_arity_deduced<MATH, true>
    : std::integral_constant<int, function_arity<decltype(&MATH::apply)>::value - (has_setup<MATH> ? 1 : 0)> {};

// Input count: MATH::arity when declared; &MATH::apply is named only when it is not.
template <typename MATH, bool DECLARED = has_arity<MATH>>
struct math_arity_of : math_arity_deduced<MATH> {};
template <typename MATH>
struct math_arity_of<MATH, true> : std::integral_constant<int, MATH::arity> {};

// True when &MATH::init_op names one function: init_op is neither a template nor overloaded.
template <typename MATH, typename = void>
inline constexpr bool has_plain_init_op = false;
template <typename MATH>
inline constexpr bool has_plain_init_op<MATH, std::void_t<decltype(&MATH::init_op)>> = true;

// An init_op() that is a template or has two forms would be skipped without a word: reject it.
template <typename MATH>
struct init_op_hook {
    static_assert(
        names_init_op<MATH> == has_plain_init_op<MATH>,
        "MATH::init_op must be one plain static function: not a template, not overloaded");
    static constexpr bool value = has_plain_init_op<MATH>;
};

// MATH::init_op(): programs the constants apply() reads. False when the math policy has none.
template <typename MATH>
inline constexpr bool has_init_op = init_op_hook<MATH>::value;

// MATH::apply on one row; a policy with setup() takes its value as the first argument.
template <typename MATH, typename Setup, typename... Values>
sfpi_inline auto math_apply([[maybe_unused]] const Setup& setup, Values... values) {
    if constexpr (has_setup<MATH>) {
        return MATH::apply(setup, values...);
    } else {
        return MATH::apply(values...);
    }
}

// True when MATH::apply(args...) is a valid call.
template <typename AlwaysVoid, typename MATH, typename... Args>
inline constexpr bool can_apply = false;
template <typename MATH, typename... Args>
inline constexpr bool can_apply<std::void_t<decltype(MATH::apply(std::declval<Args>()...))>, MATH, Args...> = true;

// The operand form of MATH::apply: apply([setup,] inputs..., output, index) loads and stores the row itself.
template <typename MATH, typename Output, typename... Inputs>
inline constexpr bool has_operand_apply =
    has_setup<MATH> ? can_apply<void, MATH, const math_setup_t<MATH>&, const Inputs&..., const Output&, int>
                    : can_apply<void, MATH, const Inputs&..., const Output&, int>;

// math_for<OP, LAYOUT>::out_layout when the specialization declares it, else LAYOUT.
template <typename MATH_FOR, sfpi::DataLayout LAYOUT, typename = void>
inline constexpr sfpi::DataLayout out_layout_of = LAYOUT;
template <typename MATH_FOR, sfpi::DataLayout LAYOUT>
inline constexpr sfpi::DataLayout out_layout_of<MATH_FOR, LAYOUT, std::void_t<decltype(MATH_FOR::out_layout)>> =
    MATH_FOR::out_layout;

// math_for<OP, LAYOUT>::out_is_word when the specialization declares it: an I32 result that is a raw word, not an
// Int32 value.
template <typename MATH_FOR, typename = void>
inline constexpr bool out_is_word_of = false;
template <typename MATH_FOR>
inline constexpr bool out_is_word_of<MATH_FOR, std::void_t<decltype(MATH_FOR::out_is_word)>> = MATH_FOR::out_is_word;

}  // namespace detail

/** @brief SFPI vector type a register @p LAYOUT loads into and stores from. */
template <sfpi::DataLayout LAYOUT>
using layout_value_t = std::conditional_t<
    LAYOUT == sfpi::DataLayout::I32 || LAYOUT == sfpi::DataLayout::SM32,
    sfpi::vInt,
    std::conditional_t<
        LAYOUT == sfpi::DataLayout::SM16 || LAYOUT == sfpi::DataLayout::SM8,
        sfpi::vSMag,
        std::conditional_t<
            LAYOUT == sfpi::DataLayout::U16 || LAYOUT == sfpi::DataLayout::U8,
            sfpi::vUInt,
            sfpi::vFloat>>>;

/** @brief SFPLOAD/SFPSTORE layout of a math layout: SM32 tiles are loaded and stored as I32 (raw). */
template <sfpi::DataLayout LAYOUT>
inline constexpr sfpi::DataLayout register_layout = LAYOUT == sfpi::DataLayout::SM32 ? sfpi::DataLayout::I32 : LAYOUT;

/**
 * @brief SFPLOAD/SFPSTORE layout of SrcS for tiles unpacked from L1 in a format. MX formats exist only in L1 and
 *        unpack to Float16_b; a format with no SrcS layout is a compile error.
 *
 * @tparam L1_FMT: Format of the tiles in L1, values = <Float16/Float16_b/Float32/Int32/MX formats>
 */
template <DataFormat L1_FMT>
constexpr sfpi::DataLayout srcs_layout() {
    if constexpr (L1_FMT == DataFormat::Int32) {
        return sfpi::DataLayout::I32;
    } else if constexpr (L1_FMT == DataFormat::Float32) {
        return sfpi::DataLayout::F32;
    } else if constexpr (L1_FMT == DataFormat::Float16) {
        return sfpi::DataLayout::F16a;
    } else {
        static_assert(
            L1_FMT == DataFormat::Float16_b || is_mx_format(L1_FMT),
            "SrcS layouts exist for Float16, Float16_b, Float32, Int32 and the MX formats");
        return sfpi::DataLayout::F16b;
    }
}

/**
 * @brief The math policy of an op tag on a register layout, as math_for<OP, LAYOUT>::type. Specialized once per
 *        op, next to its math (ckernel_sfpu_<op>.h), for Dest and SrcS alike.
 *
 * @tparam OP: Op tag (ckernel::op).
 * @tparam LAYOUT: SFPLOAD/SFPSTORE format of the tiles. I32 is two's-complement Int32, SM32 sign-magnitude Int32.
 */
template <typename OP, sfpi::DataLayout LAYOUT>
struct math_for;
template <typename OP, sfpi::DataLayout LAYOUT>
using math_for_t = typename math_for<OP, LAYOUT>::type;

/** @brief The math of an op on a layout it does not take: math_for<OP, LAYOUT>::type = NoMath rejects that layout. */
struct NoMath {
    using value_type = void;
    static constexpr int arity = 0;
};

/** @brief True when the math of @p OP on @p LAYOUT computes on the vector type LAYOUT loads into. */
template <typename OP, sfpi::DataLayout LAYOUT>
inline constexpr bool op_takes_layout =
    std::is_same_v<typename math_for_t<OP, LAYOUT>::value_type, layout_value_t<LAYOUT>>;

/** @brief Result layout of @p OP on @p LAYOUT: math_for<OP, LAYOUT>::out_layout when declared, else LAYOUT. */
template <typename OP, sfpi::DataLayout LAYOUT>
inline constexpr sfpi::DataLayout op_out_layout = detail::out_layout_of<math_for<OP, LAYOUT>, LAYOUT>;

/** @brief Number of inputs of a math policy: MATH::arity when declared, else the argument count of MATH::apply. */
template <typename MATH>
inline constexpr int math_arity = detail::math_arity_of<MATH>::value;

/** @brief MATH::setup(params...), or an empty value when MATH has no setup(). Take it once before the rows. */
template <typename MATH, typename... Params>
sfpi_inline auto math_setup(const Params... params) {
    if constexpr (detail::has_setup<MATH>) {
        static_assert(
            detail::setup_takes<MATH, Params...>(),
            "the run-time values of this op: one per parameter of MATH::setup, a float only where it takes a float, an "
            "integer no wider than the parameter and not a bool");
        return MATH::setup(params...);
    } else {
        static_assert(sizeof...(Params) == 0, "run-time values reach a math policy through its setup()");
        return detail::NoSetup{};
    }
}

/**
 * @brief Load/store policy between a register LAYOUT and a VALUE vector type.
 *
 * @tparam STORE_ADDR_MODE: NOINC (default) or a Dest ADDR_MOD_*; SrcS stores must use NOINC.
 */
template <sfpi::DataLayout LAYOUT, typename VALUE, int STORE_ADDR_MODE = sfpi::SFPSTORE_ADDR_MODE_NOINC>
struct SfpiFormat {
    using value_type = VALUE;
    static constexpr sfpi::DataLayout layout = LAYOUT;

    template <SfpuReg REG>
    sfpi_inline static value_type load(int index) {
        return detail::sfpu_operand_access<REG>(index).template mode<LAYOUT>();
    }

    template <SfpuReg REG>
    sfpi_inline static void store(int index, value_type value) {
        static_assert(
            REG == SfpuReg::Dest || STORE_ADDR_MODE == sfpi::SFPSTORE_ADDR_MODE_NOINC,
            "SrcS requires no-increment addressing");
        detail::sfpu_operand_access<REG>(index).template mode<LAYOUT>(STORE_ADDR_MODE) = value;
    }

    // A store that never advances Dest, whatever STORE_ADDR_MODE is: for every store of a row but its last.
    template <SfpuReg REG>
    sfpi_inline static void store_noinc(int index, value_type value) {
        detail::sfpu_operand_access<REG>(index).template mode<LAYOUT>(sfpi::SFPSTORE_ADDR_MODE_NOINC) = value;
    }
};

/**
 * @brief One SFPU operand: register file, format and base offset.
 *
 * Indices are SFPI steps (SFP_ROWS rows each), not tile indices.
 */
template <SfpuReg REG, typename FORMAT>
class SfpuOperand {
    static_assert(REG == SfpuReg::Dest || REG == SfpuReg::SrcS, "Unsupported SFPU register space");

public:
    using value_type = typename FORMAT::value_type;

    sfpi_inline constexpr explicit SfpuOperand(int base_offset = 0) : base_offset_(base_offset) {}

    sfpi_inline value_type load(int index) const { return FORMAT::template load<REG>(base_offset_ + index); }

    sfpi_inline void store(int index, value_type value) const {
        FORMAT::template store<REG>(base_offset_ + index, value);
    }

    // For a row that stores more than once: every store but the last, so an advancing format steps Dest once.
    sfpi_inline void store_noinc(int index, value_type value) const {
        FORMAT::template store_noinc<REG>(base_offset_ + index, value);
    }

private:
    int base_offset_;
};

/**
 * @brief output[d] = MATH::apply(inputs[d]...) for d < ITERATIONS, any number of inputs; operands are Dest or SrcS.
 *        Operand form, apply([setup,] inputs..., output, index): the math loads and stores the row itself.
 */
template <typename MATH, int ITERATIONS, typename Setup, typename Output, typename... Inputs>
sfpi_inline void calculate_operands(const Setup& setup, const Output& output, const Inputs&... inputs) {
    static_assert(ITERATIONS > 0, "An SFPU op requires at least one SFPI access");
    static_assert(sizeof...(Inputs) == math_arity<MATH>, "MATH takes one input operand per input");
    if constexpr (detail::has_operand_apply<MATH, Output, Inputs...>) {
        static_assert(
            std::is_void_v<decltype(detail::math_apply<MATH>(setup, inputs..., output, 0))>,
            "the operand form of MATH::apply stores its result itself and returns nothing");
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            detail::math_apply<MATH>(setup, inputs..., output, d);
        }
    } else {
        static_assert(
            std::is_same_v<
                decltype(detail::math_apply<MATH>(setup, std::declval<typename Inputs::value_type>()...)),
                typename Output::value_type>,
            "MATH::apply must map the input operands' value types to the output operand's value type");
#pragma GCC unroll 8
        for (int d = 0; d < ITERATIONS; d++) {
            output.store(d, detail::math_apply<MATH>(setup, inputs.load(d)...));
        }
    }
}

/**
 * @brief Two rows per call, issued as load x4, op x2, store x2, so the second row's op fills the op -> store stall.
 *        Bit-identical to two @ref calculate_operands calls. MATH must be one instruction and the output store
 *        must not increment.
 */
template <typename MATH, typename Input0, typename Input1, typename Output>
sfpi_inline void calculate_binary_operands_two_rows(
    const Input0& a_input0,
    const Input1& a_input1,
    const Output& a_output,
    const Input0& b_input0,
    const Input1& b_input1,
    const Output& b_output) {
    static_assert(detail::is_single_instruction_math<MATH>, "two rows together need a single-instruction MATH");
    static_assert(
        std::is_same_v<
            decltype(MATH::apply(
                std::declval<typename Input0::value_type>(), std::declval<typename Input1::value_type>())),
            typename Output::value_type>,
        "MATH::apply must map the input operands' value types to the output operand's value type");
    const typename Input0::value_type a_in0 = a_input0.load(0);
    const typename Input1::value_type a_in1 = a_input1.load(0);
    const typename Input0::value_type b_in0 = b_input0.load(0);
    const typename Input1::value_type b_in1 = b_input1.load(0);
    const typename Output::value_type a_res = MATH::apply(a_in0, a_in1);
    const typename Output::value_type b_res = MATH::apply(b_in0, b_in1);
    a_output.store(0, a_res);
    b_output.store(0, b_res);
}

}  // namespace ckernel::sfpu
