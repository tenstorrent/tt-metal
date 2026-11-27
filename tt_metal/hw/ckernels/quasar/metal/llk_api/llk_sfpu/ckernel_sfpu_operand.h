// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>
#include <utility>

#include "sfpi.h"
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

// MATH::setup(): the values a math policy keeps for a whole row loop. False when the policy has none.
template <typename MATH, typename = void>
inline constexpr bool has_setup = false;
template <typename MATH>
inline constexpr bool has_setup<MATH, std::void_t<decltype(&MATH::setup)>> = true;

struct NoSetup {};

// The type of that value: MATH::Setup, or NoSetup.
template <typename MATH, typename = void>
struct math_setup_type {
    using type = NoSetup;
};
template <typename MATH>
struct math_setup_type<MATH, std::void_t<decltype(&MATH::setup)>> {
    using type = typename MATH::Setup;
};
template <typename MATH>
using math_setup_t = typename math_setup_type<MATH>::type;

// MATH::apply on one row; a policy with setup() takes its value as the first argument.
template <typename MATH, typename Setup, typename... Values>
sfpi_inline auto math_apply([[maybe_unused]] const Setup& setup, Values... values) {
    if constexpr (has_setup<MATH>) {
        return MATH::apply(setup, values...);
    } else {
        return MATH::apply(values...);
    }
}

}  // namespace detail

/**
 * @brief The value a math policy keeps for a row loop: MATH::setup(params...) when the policy has one, else an
 *        empty value.
 *
 * @param params: The op's runtime parameters, if it has any.
 * @note Take it once before the rows; apply() gets it as its first argument.
 */
template <typename MATH, typename... Params>
sfpi_inline auto math_setup(const Params... params) {
    if constexpr (detail::has_setup<MATH>) {
        return MATH::setup(params...);
    } else {
        static_assert(sizeof...(Params) == 0, "runtime parameters reach a math policy through its setup()");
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

private:
    int base_offset_;
};

/**
 * @brief output[d] = MATH::apply(input[d]) for d < ITERATIONS, on Dest or SrcS operands.
 *
 * @tparam MATH: Math policy with a static apply().
 * @param setup: The value of @ref math_setup for MATH, taken by the caller before its rows.
 */
template <typename MATH, int ITERATIONS, typename Setup, typename Input, typename Output>
sfpi_inline void calculate_unary_operands(const Setup& setup, const Input& input, const Output& output) {
    static_assert(ITERATIONS > 0, "A unary SFPU op requires at least one SFPI access");
    static_assert(std::is_same_v<Setup, detail::math_setup_t<MATH>>, "setup must be the value of math_setup<MATH>()");
    static_assert(
        std::is_same_v<
            decltype(detail::math_apply<MATH>(setup, std::declval<typename Input::value_type>())),
            typename Output::value_type>,
        "MATH::apply must map the input operand's value type to the output operand's value type");
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        output.store(d, detail::math_apply<MATH>(setup, input.load(d)));
    }
}

/** @brief @ref calculate_unary_operands that takes the setup itself; for a call that covers the whole row loop. */
template <typename MATH, int ITERATIONS, typename Input, typename Output>
sfpi_inline void calculate_unary_operands(const Input& input, const Output& output) {
    calculate_unary_operands<MATH, ITERATIONS>(math_setup<MATH>(), input, output);
}

/**
 * @brief output[d] = MATH::apply(input0[d], input1[d]) for d < ITERATIONS, on Dest or SrcS operands.
 *
 * @tparam MATH: Math policy with a static apply().
 * @param setup: The value of @ref math_setup for MATH, taken by the caller before its rows.
 */
template <typename MATH, int ITERATIONS, typename Setup, typename Input0, typename Input1, typename Output>
sfpi_inline void calculate_binary_operands(
    const Setup& setup, const Input0& input0, const Input1& input1, const Output& output) {
    static_assert(ITERATIONS > 0, "A binary SFPU op requires at least one SFPI access");
    static_assert(std::is_same_v<Setup, detail::math_setup_t<MATH>>, "setup must be the value of math_setup<MATH>()");
    static_assert(
        std::is_same_v<
            decltype(detail::math_apply<MATH>(
                setup, std::declval<typename Input0::value_type>(), std::declval<typename Input1::value_type>())),
            typename Output::value_type>,
        "MATH::apply must map the input operands' value types to the output operand's value type");
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        output.store(d, detail::math_apply<MATH>(setup, input0.load(d), input1.load(d)));
    }
}

/** @brief @ref calculate_binary_operands that takes the setup itself; for a call that covers the whole row loop. */
template <typename MATH, int ITERATIONS, typename Input0, typename Input1, typename Output>
sfpi_inline void calculate_binary_operands(const Input0& input0, const Input1& input1, const Output& output) {
    calculate_binary_operands<MATH, ITERATIONS>(math_setup<MATH>(), input0, input1, output);
}

}  // namespace ckernel::sfpu
