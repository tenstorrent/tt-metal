// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Where an operand's tiles are, for the kernels of the matmuls fused with a CCL:
// all_gather_minimal_matmul_outer_dim_async and minimal_matmul_row_reduce_scatter_async.

#pragma once

#include <cstdint>

// Page of tile (outer, k) of a matmul operand, where outer is its row (in0) or its column (in1): the operand is stored
// [outer, K] (outer_first) or [K, outer].
template <bool outer_first>
inline uint32_t operand_page(uint32_t outer, uint32_t k, uint32_t K_tiles, uint32_t outer_tiles) {
    if constexpr (outer_first) {
        return (outer * K_tiles) + k;
    } else {
        return (k * outer_tiles) + outer;
    }
}

// The rows of a batched in0 are split over the ring entry by entry: every device holds a part of each batch entry.
// The kernels count the rows device after device, while a tensor with every device's rows holds them batch entry
// after batch entry. Returns such a tensor's row for the kernels' row `row`.
template <uint32_t stripe_tiles, uint32_t batch, uint32_t ring_size>
constexpr uint32_t entry_major_row(uint32_t row) {
    constexpr uint32_t entry_stripe_tiles = stripe_tiles / batch;  // a device's rows of one entry
    const uint32_t in_stripe = row % stripe_tiles;
    return ((in_stripe / entry_stripe_tiles) * entry_stripe_tiles * ring_size) +
           ((row / stripe_tiles) * entry_stripe_tiles) + (in_stripe % entry_stripe_tiles);
}
