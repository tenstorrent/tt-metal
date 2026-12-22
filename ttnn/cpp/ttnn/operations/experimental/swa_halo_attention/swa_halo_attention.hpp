// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>

#include <tt-metalium/program_descriptors.hpp>
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental {

Tensor swa_halo_attention(
    const Tensor& q,
    const Tensor& kv,
    const Tensor& key_ring,
    const Tensor& value_ring,
    const Tensor& sink,
    const Tensor& slot,
    const Tensor& start,
    const Tensor& end,
    uint32_t num_q_heads = 16,
    uint32_t num_kv_heads = 2,
    uint32_t head_dim = 192,
    uint32_t v_head_dim = 128,
    float scale = 0.07216878364870322f,
    uint32_t window = 128,
    uint32_t chunk = 5120,
    uint32_t cluster_axis = 0,
    uint32_t num_links = 2,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn::experimental
