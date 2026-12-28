// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstddef>
#include <cstdint>

namespace ckernel {
// True when every entry of a per-CB descriptor array is the same.
template <typename T, std::size_t N>
constexpr bool is_uniform_descriptor(const T (&values)[N]) {
    for (std::size_t i = 1; i < N; i++) {
        if (values[i] != values[0]) {
            return false;
        }
    }
    return true;
}

// Reads a per-CB descriptor array, which must be constexpr, at a valid CB id. When all entries agree, the result is a
// compile-time constant even for a runtime id, so branches on tile geometry fold away. Unconfigured CBs hold the 32x32
// defaults and count as entries.
template <const auto& values>
constexpr auto read_descriptor(const std::uint32_t id) {
    if constexpr (is_uniform_descriptor(values)) {
        return values[0];
    } else {
        return values[id];
    }
}

namespace descriptor_read_checks {
inline constexpr std::uint8_t uniform[] = {4, 4, 4};
inline constexpr std::uint8_t mixed[] = {4, 4, 2};
static_assert(is_uniform_descriptor(uniform) && read_descriptor<uniform>(2) == 4);
static_assert(!is_uniform_descriptor(mixed) && read_descriptor<mixed>(0) == 4 && read_descriptor<mixed>(2) == 2);
}  // namespace descriptor_read_checks
}  // namespace ckernel
