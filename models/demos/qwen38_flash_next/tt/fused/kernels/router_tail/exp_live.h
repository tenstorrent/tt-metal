// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Router tail: exp over a tile, with the live-row interface of upstream's exp_live.h.
//
// Upstream issues the precise exp only on the SFPU vector pairs that hold the core's own token rows, through LLK
// internals this fork's Blackhole LLK does not have (_llk_math_eltwise_sfpu_inc_dst_face_addr_). Upstream holds
// pair_mask 0xFF bit-exact to exp_tile<false>, and a row the core never produces is never read, so the full
// exp_tile<false> gives the live rows the same bits; the cost is the exp of the other rows of the tile.

#pragma once

#include <cstdint>

#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_unary/exp.h"

// exp_tile<false>(idst) on the whole tile; pair_mask (the live vector pairs) is accepted and unused.
ALWI void exp_tile_live(uint32_t idst, uint32_t /*pair_mask*/) { exp_tile<false>(idst); }

// The vector pairs of a tile that carry a live token row: token r lives in pair (r % 16) / 4 of faces r / 16 * 2 and
// + 1.
ALWI uint32_t exp_live_pairs(uint32_t token_mask) {
    uint32_t pairs = 0;
    for (uint32_t p = 0; p < 4; ++p) {
        if ((token_mask >> (4 * p)) & 0xFu) {
            pairs |= 1u << p;
        }
        if ((token_mask >> (16 + 4 * p)) & 0xFu) {
            pairs |= 1u << (4 + p);
        }
    }
    return pairs;
}
