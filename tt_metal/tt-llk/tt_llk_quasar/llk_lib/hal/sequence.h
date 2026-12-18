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

template <typename T>
inline constexpr bool is_sequence_v = false;

template <Operation... Ops>
inline constexpr bool is_sequence_v<Sequence<Ops...>> = true;

/** @brief Lift one step to a Sequence: an Operation becomes a one-instruction Sequence. */
template <auto Step>
constexpr auto lift()
{
    using T = std::remove_cv_t<decltype(Step)>;
    if constexpr (std::is_same_v<T, Operation>)
    {
        return Sequence<Step> {};
    }
    else if constexpr (is_sequence_v<T>)
    {
        return Step;
    }
    else
    {
        static_assert(std::is_same_v<T, Operation>, "Sequence requires a HAL Operation or Sequence; encode descriptors with their operation:: encoder");
        // A placeholder keeps the rejected step's diagnostic from cascading into the composition.
        return Sequence<make_operation(0u)> {};
    }
}

template <auto... Steps>
constexpr auto compose()
{
    if constexpr (sizeof...(Steps) == 0)
    {
        return Sequence<Steps...> {}; // Dependent, so only an empty composition reports the empty Sequence.
    }
    else
    {
        return (lift<Steps>() + ...);
    }
}
} // namespace detail

/**
 * @brief Compose static steps without materializing an instruction buffer or inserting synchronization.
 *
 * Pass constant Operations (single-instruction encoders) or Sequences (planned encoders).
 * Composition flattens them into one Sequence. Issue directly with `hal::run` or record with `hal::replay::record`.
 *
 * @code
 * constexpr auto release = hal::tensix_registers::SrcB.operation().clear_dvalid();
 * constexpr auto body = hal::sequence<hal::rwc::operation::set<counters>(), copy_rows, release>;
 * const auto image = hal::replay::record<0>(body);
 * image.run();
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
