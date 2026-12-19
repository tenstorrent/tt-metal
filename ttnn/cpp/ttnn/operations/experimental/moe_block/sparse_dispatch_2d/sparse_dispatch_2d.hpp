// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// ttnn.experimental.moe_block.sparse_dispatch_2d: the sparse 2D dispatch of the routed rows (multi-hop unicast trees
// over the port cores). See README.md.

#pragma once

#include <cstdint>

#include "ttnn/operations/experimental/moe_block/common/moe_block_resources.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d {

// Opaque in Python. The head's BF16 allocation now holds BFP8 exponent and mantissa
// planes in each valid slot. Only the paired indexed expert reader understands this layout.
struct PackedExpertRows {
    Tensor storage;
};

// The L1 plan limits the reader group size. The dispatch may choose a smaller group for wide rows.
uint32_t dispatch_group(const MoEBlockResources& resources);

// Consumes the owner rows in place. Refresh them from the head before the next dispatch.
PackedExpertRows sparse_dispatch_2d(
    const Tensor& xbuf, const Tensor& route, MoEBlockResources& resources, const Tensor& arena);

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
