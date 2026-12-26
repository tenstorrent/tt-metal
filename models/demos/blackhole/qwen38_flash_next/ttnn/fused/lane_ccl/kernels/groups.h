// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// lane_ccl: how a device's 20 hidden tiles travel. Link l carries tiles 10 l .. 10 l + 9 in four packets (3, 3, 2 and 2
// tiles); packet p of link l is group 4 l + p.
#pragma once
#include <cstdint>

constexpr uint32_t devices = 4, slice_tiles = 20, link_tiles = 10, link_groups = 4, group_tiles = 3;
constexpr uint32_t cb_stage = 0, cb_in = 1, cb_out = 2;

constexpr uint32_t group_size(uint32_t group) { return group % link_groups < 2 ? 3 : 2; }
// the group's first tile among its link's, and among the slice's
constexpr uint32_t packet_first(uint32_t packet) { return packet < 3 ? 3 * packet : 8; }
constexpr uint32_t group_first(uint32_t group) {
    return group / link_groups * link_tiles + packet_first(group % link_groups);
}
