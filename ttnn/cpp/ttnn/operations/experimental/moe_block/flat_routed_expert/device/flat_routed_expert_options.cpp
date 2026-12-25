// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_routed_expert_device_operation_types.hpp"

#include <fmt/format.h>

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

std::vector<uint32_t> FlatLayoutOptions::key() const {
    std::vector<uint32_t> fields{static_cast<uint32_t>(arena_bytes), x_bf16, h_bf16};
    if (weights_nk || x_min_piece_bytes || !down_banks_nearest) {
        fields.insert(fields.end(), {weights_nk, x_min_piece_bytes, down_banks_nearest});
    }
    return fields;
}

std::string FlatLayoutOptions::str() const {
    return fmt::format(
        "arena_bytes {}, x {}, h {}, weights_nk {}, x_min_piece_bytes {}, down_banks_nearest {}",
        arena_bytes,
        x_bf16 ? "bf16" : "bfp8",
        h_bf16 ? "bf16" : "bfp8",
        weights_nk,
        x_min_piece_bytes,
        down_banks_nearest);
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
