// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <type_traits>

#include "../field.h"

namespace hal::cfg::detail
{

/**
 * @brief Detect whether a field group provides a Field descriptor named Raw for its complete register storage.
 *
 * @tparam T: Candidate field-group type, without reference or cv qualifiers.
 */
template <typename T, typename = void>
inline constexpr bool has_raw_anchor_v = false;

/** @brief Check the type of an existing Raw member (static or non-static), ignoring cv/ref qualifiers. */
template <typename T>
inline constexpr bool has_raw_anchor_v<T, std::void_t<decltype(std::declval<const T&>().Raw)>> =
    std::is_same_v<std::remove_cv_t<std::remove_reference_t<decltype(std::declval<const T&>().Raw)>>, Field>;

/**
 * @brief Resolve a Field or field-group object with a Raw member to its starting Field descriptor.
 */
template <typename AnchorType>
inline constexpr Field resolve_runtime_word_anchor(const AnchorType& anchor)
{
    using CleanType = std::remove_cv_t<std::remove_reference_t<AnchorType>>;
    if constexpr (std::is_same_v<CleanType, Field>)
    {
        return anchor;
    }
    else
    {
        static_assert(has_raw_anchor_v<CleanType>, "whole-word CFG access requires a Field or a field group with a Raw anchor");
        return anchor.Raw;
    }
}

/** @brief Resolved starting Field descriptor for a compile-time whole-word CFG access. */
template <auto Anchor>
inline constexpr Field word_anchor = resolve_runtime_word_anchor(Anchor);

/**
 * @brief Determine how many consecutive 32-bit CFG words an anchor occupies.
 *
 * Single-word and sub-word descriptors occupy 1 word; multi-word Raw descriptors occupy
 * the exact number of 32-bit words covering their bit span.
 */
inline constexpr std::uint32_t anchor_word_limit(const Field& field)
{
    if (field.width <= CfgWordBits)
    {
        return 1u;
    }
    const std::uint64_t bits = std::uint64_t {field.shamt} + field.width;
    return static_cast<std::uint32_t>((bits + CfgWordBits - 1u) / CfgWordBits);
}

} // namespace hal::cfg::detail
