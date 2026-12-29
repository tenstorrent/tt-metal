// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_routed_expert_device_operation_types.hpp"

#include <fmt/format.h>

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

std::vector<uint32_t> FlatLayoutOptions::key() const {
    // (the cache key of a layout without the split stays what it was)
    std::vector<uint32_t> fields{static_cast<uint32_t>(arena_bytes), x_bf16 ? 1u : 0u, h_bf16 ? 1u : 0u};
    if (down_projection_k_split != 1) {
        fields.push_back(down_projection_k_split);
    }
    return fields;
}

std::string FlatLayoutOptions::str() const {
    return fmt::format(
        "arena_bytes {}, x {}, h {}{}",
        arena_bytes,
        x_bf16 ? "bf16" : "bfp8",
        h_bf16 ? "bf16" : "bfp8",
        down_projection_k_split == 1 ? ""
        : down_projection_k_split == kAutoDownProjectionKSplit
            ? ", down_projection_k_split auto"
            : fmt::format(", down_projection_k_split {}", down_projection_k_split));
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
