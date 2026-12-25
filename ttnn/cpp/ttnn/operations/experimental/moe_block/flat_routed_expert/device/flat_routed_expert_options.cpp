// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_routed_expert_device_operation_types.hpp"

#include <fmt/format.h>

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

std::vector<uint32_t> FlatLayoutOptions::key() const {
    // Preserve the cache key of the three-matrix layouts.
    std::vector<uint32_t> fields{static_cast<uint32_t>(arena_bytes), x_bf16 ? 1u : 0u, h_bf16 ? 1u : 0u};
    if (relu2_softcap || split_down_k || pin_two_experts || up_residual_experts || up_residual_k_blocks ||
        down_residual_k_blocks) {
        fields.push_back((relu2_softcap ? 1u : 0u) | (split_down_k ? 2u : 0u) | (pin_two_experts ? 4u : 0u));
    }
    if (up_residual_experts || up_residual_k_blocks || down_residual_k_blocks) {
        fields.push_back(up_residual_experts);
    }
    if (up_residual_k_blocks || down_residual_k_blocks) {
        fields.push_back(up_residual_k_blocks);
    }
    if (down_residual_k_blocks) {
        fields.push_back(down_residual_k_blocks);
    }
    return fields;
}

std::string FlatLayoutOptions::str() const {
    return fmt::format(
        "arena_bytes {}, x {}, h {}{}{}{}{}{}{}",
        arena_bytes,
        x_bf16 ? "bf16" : "bfp8",
        h_bf16 ? "bf16" : "bfp8",
        relu2_softcap ? ", relu2_softcap" : "",
        split_down_k ? ", split_down_k" : "",
        pin_two_experts ? ", pin_two_experts" : "",
        up_residual_experts ? fmt::format(", up_residual_experts {}", up_residual_experts) : "",
        up_residual_k_blocks ? fmt::format(", up_residual_k_blocks {}", up_residual_k_blocks) : "",
        down_residual_k_blocks ? fmt::format(", down_residual_k_blocks {}", down_residual_k_blocks) : "");
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
