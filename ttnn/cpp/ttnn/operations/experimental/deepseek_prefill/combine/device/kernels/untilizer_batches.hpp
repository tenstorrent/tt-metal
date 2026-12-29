// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The dispatch buffer's tile rows go round robin over all untilizers, across expert boundaries, so an
// expert with fewer batches than untilizers does not always load the first ones. Returns this
// untilizer's first batch of the expert whose region starts at expert_tile_row. The untilizer's
// reader, compute and writer kernels must walk the same batches.
constexpr uint32_t first_untilizer_batch(
    uint32_t expert_tile_row, uint32_t untilizer_global_pos, uint32_t total_untilizers) {
    return (untilizer_global_pos + total_untilizers - expert_tile_row % total_untilizers) % total_untilizers;
}
