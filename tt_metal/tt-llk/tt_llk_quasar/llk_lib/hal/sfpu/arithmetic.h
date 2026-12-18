// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "ckernel_ops.h"
#include "types.h"

namespace hal::sfpu
{

/**
 * @brief Describe one absolute-value instruction (`SFPABS`): `dest = |source|`.
 *
 * Provide `.dest`, `.source` and `.format` explicitly. `Int32` clamps `INT32_MIN` to `INT32_MAX`;
 * `Fp32` clears the sign bit and passes a NaN through unchanged.
 *
 * @note Quasar A0 erratum: the `Int32` clamp does not raise the overflow flag.
 */
struct Abs
{
    LReg dest           = detail::UNSET_LREG;
    Source source       = {};
    NumberFormat format = detail::UNSET_NUMBER_FORMAT;
};

/** @brief Select the arithmetic performed by @ref IntAdd (`SFPIADD.InstrMod[1:0]`). */
enum class IntAddOperation : std::uint8_t
{
    Add          = 0u, ///< `dest = source + dest`.
    AddImmediate = 1u, ///< `dest = source + immediate`.
    Subtract     = 2u, ///< `dest = source - dest`.
};

/** @brief Select the CC Result update of @ref IntAdd from the sign of its result (`SFPIADD.InstrMod[3:2]`). */
enum class IntAddCc : std::uint8_t
{
    SetIfNegative    = 0x0u,
    None             = 0x4u,
    SetIfNonNegative = 0x8u,
};

/**
 * @brief Describe one two's complement integer add or subtract (`SFPIADD`).
 *
 * Provide `.operation`, `.dest` and `.source` explicitly. `immediate` is a signed 12-bit value used
 * only by `AddImmediate`. The default `cc` leaves the CC Result unchanged.
 *
 * @note The CC Result is only written on active lanes.
 * @note Quasar A0 erratum: when `SFPIADD` reads through `dest` the result of a 2-cycle instruction
 *       (such as any MAD-unit instruction) issued directly before it, issue another instruction,
 *       such as `hal::nop::vector()`, in between.
 */
struct IntAdd
{
    IntAddOperation operation = static_cast<IntAddOperation>(0xffu);
    LReg dest                 = detail::UNSET_LREG;
    Source source             = {};
    std::int32_t immediate    = 0;
    IntAddCc cc               = IntAddCc::None;
};

/** @brief Select the operands of @ref Shift (`SFPSHFT.InstrMod[2]` and `[0]`). */
enum class ShiftOperation : std::uint8_t
{
    ByRegister        = 0x0u, ///< `dest = dest << source` (per-lane amount).
    ByImmediate       = 0x1u, ///< `dest = dest << immediate`.
    SourceByImmediate = 0x5u, ///< `dest = source << immediate`.
};

/** @brief Select how @ref Shift fills vacated bits on a right shift (`SFPSHFT.InstrMod[1]`). */
enum class ShiftFill : std::uint8_t
{
    Logical    = 0u,
    Arithmetic = 1u,
};

/**
 * @brief Describe one per-lane bit shift (`SFPSHFT`).
 *
 * A positive amount shifts left and a negative amount shifts right; only the low 5 bits of the
 * magnitude are used. Provide `.operation` and `.dest` explicitly, `.source` for `ByRegister` and
 * `SourceByImmediate`, and a signed 12-bit `.immediate` for the immediate forms.
 *
 * @note Quasar A0 erratum: when `SFPSHFT` reads through `dest` the result of a 2-cycle instruction
 *       (such as any MAD-unit instruction) issued directly before it, issue another instruction,
 *       such as `hal::nop::vector()`, in between.
 */
struct Shift
{
    ShiftOperation operation = static_cast<ShiftOperation>(0xffu);
    LReg dest                = detail::UNSET_LREG;
    Source source            = {};
    std::int32_t immediate   = 0;
    ShiftFill fill           = ShiftFill::Logical;
};

/** @brief Select the comparison performed by @ref Compare (`SFPLE` or `SFPGT`). */
enum class Comparison : std::uint8_t
{
    LessEqual = 0u, ///< `lhs <= rhs` (`SFPLE`).
    Greater   = 1u, ///< `lhs > rhs` (`SFPGT`).
};

/** @brief Select how @ref Compare folds its outcome into the result of the top CC Stack entry (`InstrMod[2:1]`). */
enum class CompareStack : std::uint8_t
{
    None = 0x0u,
    And  = 0x2u, ///< `Top = Top && outcome`.
    Or   = 0x6u, ///< `Top = Top || outcome`.
};

/**
 * @brief Describe one per-lane comparison `lhs <op> rhs` (`SFPLE` or `SFPGT`).
 *
 * Provide `.comparison`, `.lhs`, `.rhs` and `.format` explicitly, and enable at least one effect:
 * `set_cc` writes the outcome to the CC Result, `stack` folds it into the top CC Stack entry, and
 * `write_mask` overwrites `lhs` with all ones (true) or all zeros (false).
 *
 * @note `Fp32` compares in sign-magnitude order (`-0 == +0`) and is false when either operand is NaN.
 */
struct Compare
{
    Comparison comparison = static_cast<Comparison>(0xffu);
    LReg lhs              = detail::UNSET_LREG;
    Source rhs            = {};
    NumberFormat format   = detail::UNSET_NUMBER_FORMAT;
    bool set_cc           = false;
    CompareStack stack    = CompareStack::None;
    bool write_mask       = false;
};

/**
 * @brief Select which rows of @ref Swap leave the smaller value in `dest` (`SFPSWAP.InstrMod`).
 *
 * `Unconditional` exchanges the registers without comparing. In every other mode the listed rows end
 * with `dest = min, source = max` and the remaining rows with `dest = max, source = min`; equal values
 * stay in place on a min row and are exchanged on a max row. `ControlRegister::swap_invert` inverts
 * the row selection.
 */
enum class SwapMode : std::uint8_t
{
    Unconditional = 0u,
    MinAllRows    = 1u,
    MinRows01     = 2u,
    MinRows02     = 3u,
    MinRows03     = 4u,
    MinRow0       = 5u,
    MinRow1       = 6u,
    MinRow2       = 7u,
    MinRow3       = 8u,
};

/**
 * @brief Describe one register exchange or per-lane min/max sort step (`SFPSWAP`).
 *
 * Both registers are written, so both must be LRegs. Provide `.mode`, `.dest` and `.source`
 * explicitly, and `.format` for every mode except `Unconditional`.
 *
 * @note Takes 2 cycles on ISA v4.0. With `ControlRegister::index_tracking`, `LREG4..7` follow the
 *       exchange of `LREG0..3`, so both operands must then be in `L0..L3`.
 * @note Quasar A0 erratum: when `SFPSWAP` directly follows a 2-cycle instruction (such as any
 *       MAD-unit instruction), issue another instruction, such as `hal::nop::vector()`, in between.
 */
struct Swap
{
    SwapMode mode       = static_cast<SwapMode>(0xffu);
    LReg dest           = detail::UNSET_LREG;
    Source source       = {};
    NumberFormat format = detail::UNSET_NUMBER_FORMAT;
};

/** @brief Select the function approximated by @ref Nonlinear (`SFPNONLINEAR.InstrMod`). */
enum class NonlinearFunction : std::uint8_t
{
    Reciprocal           = 0u, ///< `1 / x`.
    ReciprocalIfNegative = 1u, ///< `1 / x` when `x < 0`, else `x`.
    Relu                 = 2u,
    Sqrt                 = 3u,
    Exp                  = 4u,
    Tanh                 = 5u,
};

/**
 * @brief Describe one nonlinear function estimate (`SFPNONLINEAR`): `dest = f(source)` in FP32.
 *
 * Provide `.function`, `.dest` and `.source` explicitly. Estimates are accurate to FP16_B precision
 * (at most 3 ULP for the reciprocal, 2 for `Exp`, 1 for `Sqrt` and `Tanh`).
 *
 * @note Quasar A0 erratum: when an `SFPNONLINEAR` `Sqrt`, `Exp` or `Tanh` reads the result of a
 *       2-cycle instruction (such as any MAD-unit instruction) issued directly before it, issue
 *       another instruction, such as `hal::nop::vector()`, in between.
 */
struct Nonlinear
{
    NonlinearFunction function = static_cast<NonlinearFunction>(0xffu);
    LReg dest                  = detail::UNSET_LREG;
    Source source              = {};
};

namespace detail
{

inline constexpr std::uint32_t COMPARE_SET_CC     = 1u << 0;
inline constexpr std::uint32_t COMPARE_WRITE_MASK = 1u << 3;
inline constexpr std::uint32_t SHIFT_FILL_SHIFT   = 1u;

constexpr bool is_valid(const IntAddOperation operation)
{
    return hal::to_underlying(operation) <= hal::to_underlying(IntAddOperation::Subtract);
}

constexpr bool is_valid(const IntAddCc cc)
{
    return cc == IntAddCc::SetIfNegative || cc == IntAddCc::None || cc == IntAddCc::SetIfNonNegative;
}

constexpr bool is_valid(const ShiftOperation operation)
{
    return operation == ShiftOperation::ByRegister || operation == ShiftOperation::ByImmediate || operation == ShiftOperation::SourceByImmediate;
}

constexpr bool is_valid(const ShiftFill fill)
{
    return fill == ShiftFill::Logical || fill == ShiftFill::Arithmetic;
}

constexpr bool is_valid(const Comparison comparison)
{
    return comparison == Comparison::LessEqual || comparison == Comparison::Greater;
}

constexpr bool is_valid(const CompareStack stack)
{
    return stack == CompareStack::None || stack == CompareStack::And || stack == CompareStack::Or;
}

constexpr bool is_valid(const SwapMode mode)
{
    return hal::to_underlying(mode) <= hal::to_underlying(SwapMode::MinRow3);
}

constexpr bool is_valid(const NonlinearFunction function)
{
    return hal::to_underlying(function) <= hal::to_underlying(NonlinearFunction::Tanh);
}

constexpr std::uint32_t encode(const Abs desc)
{
    return TT_OP_SFPABS(desc.source.index, hal::to_underlying(desc.dest), hal::to_underlying(desc.format));
}

constexpr std::uint32_t encode(const IntAdd desc)
{
    const std::uint32_t mod = static_cast<std::uint32_t>(hal::to_underlying(desc.cc)) | hal::to_underlying(desc.operation);
    return TT_OP_SFPIADD(signed_imm12(desc.immediate), desc.source.index, hal::to_underlying(desc.dest), mod);
}

constexpr std::uint32_t encode(const Shift desc)
{
    const std::uint32_t mod = (static_cast<std::uint32_t>(hal::to_underlying(desc.fill)) << SHIFT_FILL_SHIFT) | hal::to_underlying(desc.operation);
    return TT_OP_SFPSHFT(signed_imm12(desc.immediate), index_or_zero(desc.source), hal::to_underlying(desc.dest), mod);
}

constexpr std::uint32_t encode(const Compare desc)
{
    const std::uint32_t mod    = (desc.set_cc ? COMPARE_SET_CC : 0u) | hal::to_underlying(desc.stack) | (desc.write_mask ? COMPARE_WRITE_MASK : 0u);
    const std::uint32_t format = hal::to_underlying(desc.format);
    const std::uint32_t lhs    = hal::to_underlying(desc.lhs);
    return desc.comparison == Comparison::LessEqual ? TT_OP_SFPLE(format, desc.rhs.index, lhs, mod) : TT_OP_SFPGT(format, desc.rhs.index, lhs, mod);
}

constexpr std::uint32_t encode(const Swap desc)
{
    const std::uint32_t format = desc.mode == SwapMode::Unconditional ? 0u : hal::to_underlying(desc.format);
    return TT_OP_SFPSWAP(format, desc.source.index, hal::to_underlying(desc.dest), hal::to_underlying(desc.mode));
}

constexpr std::uint32_t encode(const Nonlinear desc)
{
    return TT_OP_SFPNONLINEAR(desc.source.index, hal::to_underlying(desc.dest), hal::to_underlying(desc.function));
}

} // namespace detail

namespace operation
{

/** @brief Encode an absolute-value instruction (`SFPABS`). */
template <Abs Descriptor>
[[nodiscard]] constexpr hal::Operation abs()
{
    detail::check_dest<Descriptor.dest>();
    detail::check_source<Descriptor.source>();
    detail::check_number_format<Descriptor.format>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an integer add or subtract (`SFPIADD`). */
template <IntAdd Descriptor>
[[nodiscard]] constexpr hal::Operation int_add()
{
    static_assert(detail::is_valid(Descriptor.operation), "SFPU IntAdd operation must be Add, AddImmediate, or Subtract; set it explicitly");
    static_assert(detail::is_valid(Descriptor.cc), "SFPU IntAdd cc must be SetIfNegative, None, or SetIfNonNegative");
    detail::check_dest<Descriptor.dest>();
    detail::check_source<Descriptor.source>();
    if constexpr (Descriptor.operation == IntAddOperation::AddImmediate)
    {
        detail::check_signed_imm12<Descriptor.immediate>();
    }
    else
    {
        detail::check_unused_immediate<Descriptor.immediate>();
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a per-lane bit shift (`SFPSHFT`). */
template <Shift Descriptor>
[[nodiscard]] constexpr hal::Operation shift()
{
    static_assert(detail::is_valid(Descriptor.operation), "SFPU Shift operation must be ByRegister, ByImmediate, or SourceByImmediate; set it explicitly");
    static_assert(detail::is_valid(Descriptor.fill), "SFPU Shift fill must be Logical or Arithmetic");
    detail::check_dest<Descriptor.dest>();
    if constexpr (Descriptor.operation == ShiftOperation::ByImmediate)
    {
        detail::check_unused_source<Descriptor.source>();
        detail::check_signed_imm12<Descriptor.immediate>();
    }
    else if constexpr (Descriptor.operation == ShiftOperation::SourceByImmediate)
    {
        detail::check_source<Descriptor.source>();
        detail::check_signed_imm12<Descriptor.immediate>();
    }
    else if constexpr (Descriptor.operation == ShiftOperation::ByRegister)
    {
        detail::check_source<Descriptor.source>();
        detail::check_unused_immediate<Descriptor.immediate>();
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a per-lane comparison (`SFPLE` or `SFPGT`). */
template <Compare Descriptor>
[[nodiscard]] constexpr hal::Operation compare()
{
    static_assert(detail::is_valid(Descriptor.comparison), "SFPU Compare comparison must be LessEqual or Greater; set it explicitly");
    static_assert(detail::is_valid(Descriptor.stack), "SFPU Compare stack must be None, And, or Or");
    static_assert(detail::is_valid(Descriptor.lhs), "SFPU Compare lhs must be an LReg in [L0, L7]; set it explicitly");
    static_assert(detail::is_valid(Descriptor.rhs), "SFPU Compare rhs must be an LReg or Constant; set it explicitly");
    detail::check_number_format<Descriptor.format>();
    static_assert(
        Descriptor.set_cc || Descriptor.write_mask || Descriptor.stack != CompareStack::None,
        "SFPU Compare has no effect; enable set_cc, stack, or write_mask");
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a register exchange or min/max sort step (`SFPSWAP`). */
template <Swap Descriptor>
[[nodiscard]] constexpr hal::Operation swap()
{
    static_assert(detail::is_valid(Descriptor.mode), "SFPU Swap mode must be a SwapMode enumerator; set it explicitly");
    detail::check_dest<Descriptor.dest>();
    detail::check_writable_source<Descriptor.source>();
    if constexpr (Descriptor.mode == SwapMode::Unconditional)
    {
        static_assert(Descriptor.format == detail::UNSET_NUMBER_FORMAT, "SFPU Swap format is not used by SwapMode::Unconditional; leave it unset");
    }
    else if constexpr (detail::is_valid(Descriptor.mode))
    {
        detail::check_number_format<Descriptor.format>();
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a nonlinear function estimate (`SFPNONLINEAR`). */
template <Nonlinear Descriptor>
[[nodiscard]] constexpr hal::Operation nonlinear()
{
    static_assert(
        detail::is_valid(Descriptor.function), "SFPU Nonlinear function must be Reciprocal, ReciprocalIfNegative, Relu, Sqrt, Exp, or Tanh; set it explicitly");
    detail::check_dest<Descriptor.dest>();
    detail::check_source<Descriptor.source>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

/** @brief Issue one absolute-value instruction immediately (`SFPABS`). */
template <Abs Descriptor>
inline __attribute__((always_inline)) void abs()
{
    hal::detail::run_immediate<operation::abs<Descriptor>()>();
}

/** @brief Issue one integer add or subtract immediately (`SFPIADD`). */
template <IntAdd Descriptor>
inline __attribute__((always_inline)) void int_add()
{
    hal::detail::run_immediate<operation::int_add<Descriptor>()>();
}

/** @brief Issue one per-lane bit shift immediately (`SFPSHFT`). */
template <Shift Descriptor>
inline __attribute__((always_inline)) void shift()
{
    hal::detail::run_immediate<operation::shift<Descriptor>()>();
}

/** @brief Issue one per-lane comparison immediately (`SFPLE` or `SFPGT`). */
template <Compare Descriptor>
inline __attribute__((always_inline)) void compare()
{
    hal::detail::run_immediate<operation::compare<Descriptor>()>();
}

/** @brief Issue one register exchange or min/max sort step immediately (`SFPSWAP`). */
template <Swap Descriptor>
inline __attribute__((always_inline)) void swap()
{
    hal::detail::run_immediate<operation::swap<Descriptor>()>();
}

/** @brief Issue one nonlinear function estimate immediately (`SFPNONLINEAR`). */
template <Nonlinear Descriptor>
inline __attribute__((always_inline)) void nonlinear()
{
    hal::detail::run_immediate<operation::nonlinear<Descriptor>()>();
}

} // namespace hal::sfpu
