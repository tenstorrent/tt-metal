// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace hal
{
namespace detail
{
inline constexpr std::uint32_t GprCount = 64u;
} // namespace detail

/**
 * @brief Identify one compile-time-selected 32-bit Tensix GPR.
 *
 * This type carries only 32-bit GPR identity. Transfer width, completion policy, and
 * destination semantics belong to the operation consuming it; use @ref GprHalf for
 * 16-bit half-word addressing.
 *
 * @tparam Index: Compile-time 32-bit GPR index in [0, 63].
 */
template <std::uint32_t Index>
class Gpr
{
    static_assert(Index < detail::GprCount, "GPR index must be in [0, 63]");

public:
    static constexpr std::uint32_t index = Index;
};

/**
 * @brief Identify one compile-time-selected 16-bit half-word Tensix GPR slot.
 *
 * Carries only the half-word slot identity (32-bit word @p Word and low/high half @p High).
 * Kept distinct from @ref Gpr so 16-bit half-word indices [0, 127] cannot be confused with
 * 32-bit word GPR indices [0, 63].
 *
 * @tparam Word: Compile-time 32-bit GPR index in [0, 63].
 * @tparam High: False for the low 16 bits, true for the high 16 bits.
 */
template <std::uint32_t Word, bool High>
class GprHalf
{
    static_assert(Word < detail::GprCount, "GPR index must be in [0, 63]");

public:
    static constexpr std::uint32_t index = Word * 2u + (High ? 1u : 0u);
};

/**
 * @brief Construct a compile-time-indexed 32-bit Tensix GPR operand.
 *
 * @tparam Index: Compile-time GPR index in [0, 63].
 */
template <std::uint32_t Index>
inline constexpr auto gpr()
{
    return Gpr<Index> {};
}

/**
 * @brief Construct the low 16-bit half-word operand of 32-bit GPR @p Word.
 *
 * @tparam Word: Compile-time 32-bit GPR index in [0, 63].
 */
template <std::uint32_t Word>
inline constexpr auto gpr_low()
{
    return GprHalf<Word, false> {};
}

/**
 * @brief Construct the high 16-bit half-word operand of 32-bit GPR @p Word.
 *
 * @tparam Word: Compile-time 32-bit GPR index in [0, 63].
 */
template <std::uint32_t Word>
inline constexpr auto gpr_high()
{
    return GprHalf<Word, true> {};
}

} // namespace hal
