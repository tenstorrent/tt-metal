// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel.h"
#include "issue.h"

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
 * It converts to std::uint32_t for MOP programs and comparisons.
 *
 * @code
 * constexpr hal::Operation table[] = {
 *     hal::replay::get_operation(hal::replay::BufferRange {4, 6}),
 *     hal::mop::Runner<hal::mop::MopTemplate::Template0> {.count = 1, .mask = 0x1}.operation()};
 * hal::run(table[index]);
 * @endcode
 */
class Operation
{
public:
    constexpr operator std::uint32_t() const
    {
        return word_;
    }

private:
    constexpr explicit Operation(const std::uint32_t word) : word_(word)
    {
    }

    std::uint32_t word_;

    friend constexpr Operation detail::make_operation(std::uint32_t word);
    friend void run(Operation operation);
};

namespace detail
{
/** @brief Wrap a word a HAL encoder produced; only HAL encoders may call this. */
constexpr Operation make_operation(const std::uint32_t word)
{
    return Operation {word};
}

/** @brief Issue a compile-time word as an immediate instruction (through its builtin when the compiler has one,
 *         see issue.h). */
template <std::uint32_t Word>
inline __attribute__((always_inline)) void run_immediate()
{
    ::hal::detail::issue<Word>();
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
    // Exactly TT_INSN unless the compiler models Tensix state (see issue.h).
    ::hal::detail::issue_buffered(operation.word_);
}

} // namespace hal
