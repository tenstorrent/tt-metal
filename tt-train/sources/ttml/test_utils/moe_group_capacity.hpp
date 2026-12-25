// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/utils/math.hpp>

#include "autograd/auto_context.hpp"

// The size of moe_group's output buffer, computed apart from the op so that a test can check the op against it and a
// benchmark can size its inputs like the op's output.

namespace ttml::test_utils {

// Entries that moe_group rounds one core's rows of one expert up to. Mirrors ttml_moe_group in
// moe_group_device_operation.cpp.
inline uint32_t moe_group_cursor_align() {
    return tt::tt_metal::hal::get_l1_alignment() / sizeof(uint16_t);
}

// Rows of the buffer moe_group allocates on the open device for `tokens` tokens, each routed to `k` of the experts,
// `e_local` of which are local. Mirrors the T_cap formula of ttml_moe_group: the most rows that can be routed here,
// plus one tile of padding per expert and up to moe_group_cursor_align() - 1 rows per core and expert, rounded up to
// a tile.
inline uint32_t moe_group_capacity_rows(uint32_t e_local, uint32_t k, uint32_t tokens) {
    const auto grid = ttml::autograd::ctx().get_device().compute_with_storage_grid_size();
    const auto cores = static_cast<uint32_t>(grid.x * grid.y);
    const uint32_t unaligned = std::min(e_local, k) * tokens +
                               e_local * (tt::constants::TILE_HEIGHT + (moe_group_cursor_align() - 1U) * cores);
    return tt::round_up(unaligned, tt::constants::TILE_HEIGHT);
}

}  // namespace ttml::test_utils
