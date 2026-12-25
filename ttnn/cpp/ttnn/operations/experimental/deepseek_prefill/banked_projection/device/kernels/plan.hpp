// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace banked_projection {
constexpr uint32_t banks = 8, mt = 5;
constexpr uint32_t input = 0, weight = 1, partial = 2, output = 16;
constexpr uint32_t ready = 0, valid = 1;

// WQ-B assigns consecutive column ranges to banks. WO-A assigns one group per bank.
// Within a bank the first lanes each get one of the remainder columns.
struct Plan {
    bool query;
    uint32_t kt = query ? 40u : 128u;
    uint32_t columns = query ? 128u : 32u;
    uint32_t lanes = query ? 11u : 10u;
    uint32_t pitch = (columns + lanes - 1) / lanes;
    uint32_t block = query ? 4u : 2u;
    uint32_t depth = query ? 3u : 4u;
    uint32_t inflight = query ? 1u : 2u;
    constexpr uint32_t width(uint32_t lane) const { return columns / lanes + (lane < columns % lanes); }
};
}  // namespace banked_projection
