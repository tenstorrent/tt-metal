// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "internal/tensor/const.h"
#include "internal/tensor/page_coord.h"

namespace tensor_accessor {

// The layout of a tensor's pages in one node's L1 region, as a LocalTensorAccessor sees it.
// Plain data, so that an LLK operand can carry a copy.
// Invariant: for a sharded tensor, rank <= MAX_RANK, and every shape dim is nonzero.
struct LtaLayout {
    uint32_t rank = 0;
    uint32_t num_banks = 0;
    // This node's bank index; kNoBankIndex when the node holds no bank of the tensor.
    uint32_t bank_index = 0;
    // Shards are packed into banks in contiguous runs (true) or spread round-robin across banks (false).
    bool is_shard_contiguous = false;
    uint32_t tensor_shape_in_pages[MAX_RANK] = {};
    uint32_t shard_shape_in_pages[MAX_RANK] = {};
    // An interleaved tensor: only num_valid_pages is used.
    bool is_interleaved = false;
    // For an interleaved tensor, the number of this node's local pages that hold data: they are the first ones.
    uint32_t num_valid_pages = 0;
};

// Returns whether page `local_page` of this node's L1 region holds tensor data.
// A page holds no tensor data when it is padding of a partial shard, when its shard is past the last shard, or, for an
// interleaved tensor, when it is past the bank's last page.
constexpr bool is_local_page_valid(const LtaLayout& layout, uint32_t local_page) {
    if (layout.is_interleaved) {
        return local_page < layout.num_valid_pages;
    }
    if (layout.bank_index >= layout.num_banks) {
        return false;
    }
    uint32_t shard_grid[MAX_RANK] = {};
    uint32_t shard_volume = 1;
    uint32_t num_shards = 1;
    for (uint32_t i = 0; i < layout.rank; ++i) {
        const uint32_t shard_dim = layout.shard_shape_in_pages[i];
        shard_grid[i] = (layout.tensor_shape_in_pages[i] + shard_dim - 1) / shard_dim;
        shard_volume *= shard_dim;
        num_shards *= shard_grid[i];
    }
    // The bank's slot that holds the page, and the shard in that slot (as TensorAccessor maps shards to banks).
    const uint32_t slot = local_page / shard_volume;
    uint32_t shard_id = 0;
    if (layout.is_shard_contiguous) {
        const uint32_t shards_per_bank = num_shards / layout.num_banks;
        if (slot >= shards_per_bank) {
            return false;
        }
        shard_id = layout.bank_index * shards_per_bank + slot;
    } else {
        shard_id = layout.bank_index + slot * layout.num_banks;
    }
    if (shard_id >= num_shards) {
        return false;
    }
    uint32_t shard_coord[MAX_RANK] = {};
    uint32_t local_coord[MAX_RANK] = {};
    uint32_t global_coord[MAX_RANK] = {};
    detail::unflatten_row_major(shard_id, shard_grid, layout.rank, shard_coord);
    detail::unflatten_row_major(local_page % shard_volume, layout.shard_shape_in_pages, layout.rank, local_coord);
    return detail::shard_page_in_tensor(
        layout.rank, shard_coord, local_coord, layout.shard_shape_in_pages, layout.tensor_shape_in_pages, global_coord);
}

}  // namespace tensor_accessor
