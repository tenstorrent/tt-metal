// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"

namespace hal
{

class Operation;

namespace detail
{
constexpr Operation make_operation(std::uint32_t word);
} // namespace detail

/**
 * @brief One Tensix instruction encoded by a HAL encoder, to issue later with @ref run.
 *
 * Only HAL encoders construct an Operation, so a kernel cannot issue a raw instruction word. It is one
 * 32-bit word, so a constexpr table of Operations selected at run time costs what a table of raw words does.
 * The public immutable word makes Operation a structural template argument for hal::sequence.
 * Conversion to a raw word is explicit: an instruction is never an implicit count, mask or index.
 *
 * @code
 * constexpr hal::Operation table[] = {
 *     hal::replay::operation(hal::replay::Range<4, 6> {}),
 *     hal::replay::operation(hal::replay::Range<10, 2> {})};
 * hal::run(table[index]);
 * @endcode
 */
class [[nodiscard]] Operation
{
public:
    const std::uint32_t word;

    explicit constexpr operator std::uint32_t() const
    {
        return word;
    }

    friend constexpr bool operator==(Operation lhs, Operation rhs)
    {
        return lhs.word == rhs.word;
    }

    friend constexpr bool operator==(Operation lhs, std::uint32_t rhs)
    {
        return lhs.word == rhs;
    }

    friend constexpr bool operator==(std::uint32_t lhs, Operation rhs)
    {
        return lhs == rhs.word;
    }

private:
    constexpr explicit Operation(const std::uint32_t encoding) : word(encoding)
    {
    }

    friend constexpr Operation detail::make_operation(std::uint32_t word);
};

namespace detail
{
/** @brief Wrap a word a HAL encoder produced; only HAL encoders may call this. */
constexpr Operation make_operation(const std::uint32_t word)
{
    return Operation {word};
}

/** @brief Issue a compile-time word as an immediate instruction. */
template <std::uint32_t Word>
inline __attribute__((always_inline)) void run_immediate()
{
    TTI_INSN(Word);
}

template <Operation Op>
inline __attribute__((always_inline)) void run_immediate()
{
    run_immediate<Op.word>();
}
} // namespace detail

/**
 * @brief Issue an encoded operation.
 *
 * Issued through the instruction buffer, as production's TT_* macros. The compiler's ttinsn builtin already emits
 * an immediate instruction when the word folds to a constant, so no compile-time check is needed here; one
 * (__builtin_constant_p) kept GCC from hoisting runtime encodings out of unrolled tile loops.
 */
inline __attribute__((always_inline)) void run(const Operation operation)
{
    TT_INSN(operation.word);
}

} // namespace hal
