// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "utils/operation.h"

namespace hal
{

/** @brief A flat, nonempty program. The type carries every encoded word in issue order. */
template <Operation... Ops>
struct Sequence
{
    static_assert(sizeof...(Ops) != 0, "A HAL sequence must not be empty");
    static constexpr std::uint32_t count = sizeof...(Ops);
};

namespace detail
{
template <Operation... Left, Operation... Right>
constexpr auto operator+(Sequence<Left...>, Sequence<Right...>)
{
    return Sequence<Left..., Right...> {};
}

template <typename T, T Step>
constexpr auto as_sequence(std::integral_constant<T, Step>)
{
    if constexpr (std::is_same_v<T, Operation>)
    {
        return Sequence<Step> {};
    }
    else
    {
        static_assert(std::is_same_v<T, Operation>, "Sequence requires a HAL Operation, Sequence or supported descriptor");
    }
}

template <Operation... Ops, Sequence<Ops...> Body>
constexpr auto as_sequence(std::integral_constant<Sequence<Ops...>, Body>)
{
    return Body;
}

template <auto... Steps>
constexpr auto compose()
{
    if constexpr ((std::is_same_v<std::remove_cv_t<decltype(Steps)>, Operation> && ...))
    {
        return Sequence<Steps...> {};
    }
    else
    {
        // ADL finds each planner's as_sequence overload. The tag keeps the descriptor
        // a template argument so its expansion can determine the result type.
        return (as_sequence(std::integral_constant<std::remove_cv_t<decltype(Steps)>, Steps> {}) + ...);
    }
}
} // namespace detail

/**
 * @brief Compose static steps without materializing an instruction buffer or inserting synchronization.
 *
 * Pass constant Operations, planner descriptors or other sequences. Composition flattens
 * them into one Sequence. Issue directly with `hal::run` or record with `hal::replay::record`.
 *
 * @code
 * constexpr auto release = hal::tensix_registers::SrcB.operation().clear_dvalid();
 * constexpr auto body = hal::sequence<setup_counters, copy_rows, release>;
 * const auto image = hal::replay::record<0>(body);
 * hal::replay::run(image);
 * @endcode
 */
template <auto... Steps>
inline constexpr auto sequence = detail::compose<Steps...>();

/** @brief Issue a sequence directly. Replay bank limits apply only when recording. */
template <Operation... Ops>
inline __attribute__((always_inline)) void run(Sequence<Ops...>)
{
    (detail::run_immediate<Ops.word>(), ...);
}

} // namespace hal
