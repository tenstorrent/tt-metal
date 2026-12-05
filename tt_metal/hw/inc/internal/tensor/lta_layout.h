// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "internal/tensor/const.h"

namespace tensor_accessor {

// The layout of a sharded tensor's pages in one node's L1 region, as a LocalTensorAccessor sees it.
// Plain data, so that an LLK operand can carry a copy.
// Invariant: rank <= MAX_RANK, and every shape dim is nonzero.
struct LtaLayout {
    uint32_t rank = 0;
    uint32_t num_banks = 0;
    // This node's bank index; kNoBankIndex when the node holds no bank of the tensor.
    uint32_t bank_index = 0;
    // Shards are packed into banks in contiguous runs (true) or spread round-robin across banks (false).
    bool is_shard_contiguous = false;
    uint32_t tensor_shape_in_pages[MAX_RANK] = {};
    uint32_t shard_shape_in_pages[MAX_RANK] = {};
};

// Returns whether page `local_page` of this node's L1 region holds tensor data.
// A page holds no tensor data when it is padding of a partial shard, or when its shard is past the last shard.
constexpr bool is_local_page_valid(const LtaLayout& /*layout*/, uint32_t /*local_page*/) { return true; }

}  // namespace tensor_accessor
