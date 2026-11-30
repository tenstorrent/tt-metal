// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_routed_expert_device_operation_types.hpp"

#include <fmt/format.h>

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

std::vector<uint32_t> FlatLayoutOptions::key() const {
    return {
        static_cast<uint32_t>(arena_bytes),
        x_bf16 ? 1u : 0u,
        h_bf16 ? 1u : 0u,
        x_ring_fill ? 1u : 0u,
        preload_loads,
        preload_only ? 1u : 0u,
        pin_min_ratio,
        pin_cold_sub_blocks,
        pin_hot_experts};
}

std::string FlatLayoutOptions::str() const {
    return fmt::format(
        "arena_bytes {}, x {}, h {}, x ring {}, preload {}{}, pin ratio {} cold {} hot {}",
        arena_bytes,
        x_bf16 ? "bf16" : "bfp8",
        h_bf16 ? "bf16" : "bfp8",
        x_ring_fill ? "growth on" : "growth off",
        preload_loads,
        preload_only ? " (only)" : "",
        pin_min_ratio,
        pin_cold_sub_blocks,
        pin_hot_experts);
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
