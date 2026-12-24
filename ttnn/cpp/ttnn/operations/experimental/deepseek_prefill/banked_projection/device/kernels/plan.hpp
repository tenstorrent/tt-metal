// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace banked_projection {
constexpr uint32_t banks = 8, mt = 5;
constexpr uint32_t input = 0, weight = 1, partial = 2, output = 16;
constexpr uint32_t ready = 0, valid = 1;

// WQ-B and Engram assign consecutive column ranges to banks. WO-A assigns one group per bank.
// Within a bank the first lanes each get one of the remainder columns.
struct Plan {
    uint32_t kt;
    bool dense = kt != 128;
    uint32_t columns = kt == 192 ? 100u : (dense ? 128u : 32u);
    uint32_t lanes = dense ? 11u : 10u;
    uint32_t pitch = (columns + lanes - 1) / lanes;
    uint32_t block = dense ? 4u : 2u;
    uint32_t depth = dense ? 3u : 4u;
    uint32_t inflight = dense ? 1u : 2u;
    constexpr uint32_t width(uint32_t lane) const { return columns / lanes + (lane < columns % lanes); }
};
}  // namespace banked_projection
