// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"

namespace ttnn {

// The fused DSA indexer stem. Per device (s, t), D = 128, r = S / G:
//   k       = layer_norm(sum_t' hidden @ wk, eps) * k_norm_weight + k_norm_bias -> index_kv_cache (bf8)
//   weights = (sum_t' hidden @ weights_proj)[t * r : (t + 1) * r]               (1, 1, r, H) bf16
//   q       = heads(qr @ wq_b)                                                  (1, H, r, 128) bf8
// rope_hadamard (rope_tensors {cos_matrix, sin_matrix, trans_matrix} + rotation): interleaved RoPE then @ rotation.
//
// output_tensors: preallocated [q, weights], either may be None.
// scratch_tensor: the exchange scratch (indexer_fused_scratch_tensor); allocated per call when absent.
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
    const Tensor& slot_idx,
    const Tensor& kv_actual_global,
    const Tensor& valid_global,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon = 1e-6,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors = std::nullopt,
    const std::optional<Tensor>& rotation = std::nullopt,
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear,
    std::optional<int32_t> num_links = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt,
    const std::optional<std::vector<std::optional<Tensor>>>& output_tensors = std::nullopt,
    const std::optional<Tensor>& scratch_tensor = std::nullopt);

// The exchange scratch a call with these arguments uses, for passing as scratch_tensor on later calls.
Tensor indexer_fused_scratch_tensor(
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& index_kv_cache,
    const Tensor& slot_idx,
    const Tensor& kv_actual_global,
    const Tensor& valid_global,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon = 1e-6,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors = std::nullopt,
    const std::optional<Tensor>& rotation = std::nullopt,
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear,
    std::optional<int32_t> num_links = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt);

// The checks of ttnn.indexer_fused (the support contract and the caller errors) without planning, allocating or
// dispatching: what the Python package's validate function did. Throws what ttnn.indexer_fused throws for those checks.
void indexer_fused_check_call(
    const Tensor& hidden_states,
    const Tensor& qr,
    const Tensor& wk,
    const Tensor& k_norm_weight,
    const Tensor& k_norm_bias,
    const Tensor& wq_b,
    const Tensor& weights_proj,
    const Tensor& index_kv_cache,
    const Tensor& slot_idx,
    const Tensor& kv_actual_global,
    const Tensor& valid_global,
    int32_t layer_idx,
    int32_t num_layers,
    int32_t sp_axis,
    int32_t tp_axis,
    double epsilon = 1e-6,
    const std::optional<std::map<std::string, Tensor>>& rope_tensors = std::nullopt,
    const std::optional<Tensor>& rotation = std::nullopt,
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear,
    std::optional<int32_t> num_links = std::nullopt,
    const std::optional<tt::tt_metal::ComputeConfigDescriptor>& compute_kernel_config = std::nullopt);

}  // namespace ttnn
