// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// A value's kind in its type: ct<V> is a compile-time value (an empty object), rt<T> a run-time one. One loop body
// serves both: `for (i = 0; i < value(n); i++)` folds to a constant trip count for ct.

#include <cstdint>
#include <type_traits>

namespace llk
{

template <std::uint32_t V>
struct ct
{
    static constexpr std::uint32_t value = V;
    static constexpr bool is_runtime     = false;

    constexpr operator std::uint32_t() const
    {
        return V;
    }
};

template <class T = std::uint32_t>
struct rt
{
    T value;
    static constexpr bool is_runtime = true;

    constexpr operator T() const
    {
        return value;
    }
};

template <std::uint32_t V>
constexpr std::uint32_t value(const ct<V>)
{
    return V;
}

template <class T>
constexpr T value(const rt<T> v)
{
    return v.value;
}

// A plain count (already read).
constexpr std::uint32_t value(const std::uint32_t v)
{
    return v;
}

template <class T>
inline constexpr bool is_ct_v = false;

template <std::uint32_t V>
inline constexpr bool is_ct_v<ct<V>> = true;

} // namespace llk
