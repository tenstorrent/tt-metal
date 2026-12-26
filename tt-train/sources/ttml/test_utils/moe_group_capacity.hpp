// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/utils/math.hpp>

// The size of moe_group's output buffer, computed apart from the op so that a test can check the op against it and a
// benchmark can size its inputs like the op's output.

namespace ttml::test_utils {

// Rows of the buffer moe_group allocates for `tokens` tokens, each routed to `k` of the experts, `e_local` of which
// are local. Mirrors the T_cap formula of ttml_moe_group in moe_group_device_operation.cpp: the most rows that can
// be routed here, plus one tile per expert, rounded up to a tile.
inline uint32_t moe_group_capacity_rows(uint32_t e_local, uint32_t k, uint32_t tokens) {
    return tt::round_up(
        std::min(e_local, k) * tokens + e_local * tt::constants::TILE_HEIGHT, tt::constants::TILE_HEIGHT);
}

}  // namespace ttml::test_utils
