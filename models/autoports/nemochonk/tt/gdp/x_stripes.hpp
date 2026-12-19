// SPDX-License-Identifier: Apache-2.0
#pragma once

// A page has 32 groups of three K tiles. Within each fixed stripe
// the helper map is a permutation of all 32 workers, so the original
// (page, byte) address is still unique. Consecutive tile rows in a
// 64-row wave use disjoint sets of helpers for a given 12-tile block.
static_assert(NEMO_X_STRIPES == 2 || NEMO_X_STRIPES == 3);
constexpr uint32_t x_stripe_bytes = 6144 / NEMO_X_STRIPES;
inline uint32_t x_helper(uint32_t group, uint32_t page, uint32_t stripe) {
    return (group + 4 * stripe + 16 * (page % 2) + 8 * (page / 2)) % 32;
}
