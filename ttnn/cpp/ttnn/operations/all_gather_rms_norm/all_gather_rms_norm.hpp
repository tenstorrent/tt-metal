// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <string>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// Fused all-gather + RMSNorm / LayerNorm along cluster_axis: every device of a group holds its (..., M, W_local)
// slice and returns the full normalized (..., M, G * W_local) row.
//
//   gamma / beta           optional, interleaved; TILE [1, 1, 1, W] or ROW_MAJOR [1, 1, ceil(W / 32), 32]
//   norm_type              "rms_norm" or "layer_norm" (beta only with layer_norm)
//   num_links              default min(usable links per hop, 2)
//   compute_kernel_config  a ComputeConfigDescriptor (math_fidelity, fp32_dest_acc_en and math_approx_mode are
//                          read); default HiFi4, fp32 DEST accumulation, exact math
//   memory_config          output placement, default DRAM interleaved
//   output_tensor          preallocated output, written in place and returned
//   scratch_tensor         the W_local % 32 != 0 staging scratch (all_gather_rms_norm_scratch_tensor); allocated per
//                          call when absent
Tensor all_gather_rms_norm(
    const Tensor& input_tensor,
    uint32_t cluster_axis,
    const std::optional<Tensor>& gamma = std::nullopt,
    const std::optional<Tensor>& beta = std::nullopt,
    const std::string& norm_type = "rms_norm",
    std::optional<double> epsilon = 1e-6,
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear,
    std::optional<uint32_t> num_links = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt,
    const std::optional<Tensor>& scratch_tensor = std::nullopt);

// The scratch tensor a call with these arguments uses (only the input and cluster_axis shape it; the other
// arguments are the op's own and are accepted so a caller can pass the same keywords).
Tensor all_gather_rms_norm_scratch_tensor(
    const Tensor& input_tensor,
    uint32_t cluster_axis,
    const std::optional<Tensor>& gamma = std::nullopt,
    const std::optional<Tensor>& beta = std::nullopt,
    const std::string& norm_type = "rms_norm",
    std::optional<double> epsilon = 1e-6,
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear,
    std::optional<uint32_t> num_links = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<MemoryConfig>& memory_config = std::nullopt,
    const std::optional<Tensor>& output_tensor = std::nullopt);

}  // namespace ttnn
