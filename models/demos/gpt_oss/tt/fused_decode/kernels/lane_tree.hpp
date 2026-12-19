// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// (DFLASH_LANE_TREE, dflash/batched.py) the 8-row draft tree of a block-8 lane user: slots [t0, a, a2, a3, a3', a2',
// b, b2] (slot s's token at verify row s U + u, its K / V at position start + s):
//   t0 -> a -> a2 -> a3          a ~ q1, a2 ~ q2, a3 ~ q3 (the drafter's chain draws)
//                \-> a3'         a3' ~ q3 without a3
//         \-> a2'                a2' ~ q2 without a2
//   t0 -> b -> b2                b ~ q1 without a, b2 ~ q2 (a draw of its own)
// Slot s sits at depth LT_DEPTH[s] (its logical position start + depth: RoPE, the sampler's uniforms) and attends its
// ancestors only (LT_EXCL[s]: the earlier slots it must not see). A tree user's position word pos[8 u] (the block
// attention's user-major positions, a copy) carries LT_FLAG.
#pragma once
#include <stdint.h>

constexpr uint32_t LT_FLAG = 0x40000000u;
constexpr uint8_t LT_DEPTH[8] = {0, 1, 2, 3, 3, 2, 1, 2};
constexpr uint8_t LT_EXCL[8] = {0, 0, 0, 0, 0x08, 0x1C, 0x3E, 0x3E};
constexpr uint8_t LT_PARENT[8] = {0xFF, 0, 1, 2, 2, 1, 0, 6};
// the children of a node (first, second; 0xFF none): node 0 (a, b), 1 (a2, a2'), 2 (a3, a3'), 6 (b2)
constexpr uint8_t LT_C1[8] = {1, 2, 3, 0xFF, 0xFF, 0xFF, 7, 0xFF};
constexpr uint8_t LT_C2[8] = {6, 5, 4, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF};
