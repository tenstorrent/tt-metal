// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/types.hpp"

namespace ttnn::experimental::deepseek {

// MLA's value projection of a decode step in one program: input @ W_uv per head, the heads side by side @ W_o, and the
// sum of the chips' partials along `cluster_axis`. See the nanobind docstring for the layouts.
ttnn::Tensor value_proj_decode(
    const ttnn::Tensor& input,
    const ttnn::Tensor& w_uv,
    const ttnn::Tensor& w_o,
    uint32_t cluster_axis,
    uint32_t num_links = 1,
    uint32_t max_packet_bytes = 2048,
    std::optional<tt::tt_fabric::Topology> topology = std::nullopt,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt);

}  // namespace ttnn::experimental::deepseek
