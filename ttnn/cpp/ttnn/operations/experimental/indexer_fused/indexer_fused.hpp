// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <variant>
#include <vector>

#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include "ttnn/operations/experimental/indexer_fused/device/indexer_fused_device_operation_types.hpp"

namespace ttnn::experimental {

using IndexerFusedResources = operations::experimental::indexer_fused::IndexerFusedResources;

// A cache position (slot_idx, kv_actual_global, valid_global): a uint32 tensor whose element 0 the kernels read on
// device every call (a trace replay sees what the caller writes into it), or the value as a host int (written into the
// program on every call, baked into a trace at capture). All three positions of a call take the same form.
using IndexerFusedPosition = std::variant<Tensor, uint32_t>;

// The resources indexer_fused needs on `mesh_device` (zeroed counters and mailboxes). Writes the device: create them
// outside trace capture, keep them for every call on that mesh. buffer_type: L1 (default) or L1_SMALL, for a caller
// that sized its L1_SMALL region to hold them (the op only takes their addresses).
IndexerFusedResources indexer_fused_resources(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    tt::tt_metal::BufferType buffer_type = tt::tt_metal::BufferType::L1);

// The fused DSA indexer stem. Per device (s, t), D = 128, r = S / G:
//   k       = layer_norm(sum_t' hidden @ wk, eps) * k_norm_weight + k_norm_bias -> index_kv_cache (bf8)
//   weights = (sum_t' hidden @ weights_proj)[t * r : (t + 1) * r]               (1, 1, r, H) bf16
//   q       = heads(qr @ wq_b)                                                  (1, H, r, 128) bf8
// rope_hadamard (rope_tensors {cos_matrix, sin_matrix, trans_matrix} + rotation): interleaved RoPE then @ rotation.
//
// resources: the mesh's indexer_fused_resources.
// slot_idx / kv_actual_global / valid_global: all tensors or all host ints (IndexerFusedPosition); a mix is refused.
// output_tensors: preallocated [q, weights], either may be None.
// The TP collectives follow the open fabric: a ring where it wraps tp_axis with its closing link wired (a group of 3 or
// more devices), a line otherwise.
// row_blocks: run the rows in this many passes (it must divide S / (32 * G)); the fewest that fit L1 when absent.
// Returns (q, weights). Refusals: UnsupportedAxisValue (support contract), std::invalid_argument (ValueError).
std::tuple<Tensor, Tensor> indexer_fused(
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& index_kv_cache,
    const IndexerFusedPosition& slot_idx,
    const IndexerFusedPosition& kv_actual_global,
    const IndexerFusedPosition& valid_global,
    const IndexerFusedResources& resources,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon = 1e-6,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors = std::nullopt,
    const std::optional<Tensor>& rotation = std::nullopt,
    std::optional<int32_t> num_links = std::nullopt,
    const std::optional<ttnn::DeviceComputeKernelConfig>& compute_kernel_config = std::nullopt,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors = std::nullopt,
    std::optional<int32_t> row_blocks = std::nullopt);

}  // namespace ttnn::experimental
