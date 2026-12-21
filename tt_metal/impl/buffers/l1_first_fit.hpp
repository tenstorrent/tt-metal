// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <ranges>

#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>

namespace tt::tt_metal {

// First aligned gap in [begin, end); `taken` sorted by base.
template <std::ranges::input_range Ranges>
std::optional<DeviceAddr> l1_first_fit(
    Ranges&& taken, DeviceAddr begin, DeviceAddr end, uint32_t size, uint32_t alignment) {
    DeviceAddr candidate = tt::align(begin, alignment);
    for (const auto& range : taken) {
        if (range.base >= candidate + size) {
            break;
        }
        if (candidate < range.base + range.size) {
            candidate = tt::align(range.base + range.size, alignment);
        }
    }
    if (candidate + size > end) {
        return std::nullopt;
    }
    return candidate;
}

}  // namespace tt::tt_metal
