// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "matmul_decode.hpp"

#include "device/matmul_decode_device_operation.hpp"
#include "device/matmul_decode_large_k_device_operation.hpp"

namespace ttnn::experimental {

Tensor matmul_decode(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    bool partial_width_sharded,
    std::optional<const DataType> dtype,
    const std::optional<MemoryConfig>& output_mem_config,
    const ttnn::PrefetcherPipeList& prefetcher_pipes,
    uint32_t prefetch_k_blocks,
    const std::optional<PackedWeightSpec>& packed_weight,
    bool all_gather,
    const std::optional<std::vector<ttnn::MeshCoordinate>>& mesh_coords,
    bool ring_gather,
    const std::optional<tt::tt_metal::CoreRangeSet>& output_core_grid,
    bool output_mcast_two_hub,
    bool rms_norm,
    const std::optional<std::variant<float, Tensor>>& rms_norm_gamma,
    float rms_norm_epsilon,
    uint32_t rms_norm_group_size,
    const std::optional<tt::tt_metal::CoreRangeSet>& weight_core_grid,
    bool swiglu,
    std::optional<tt::tt_metal::MathFidelity> math_fidelity,
    const std::optional<std::vector<uint32_t>>& weight_shard_order) {
    return ttnn::prim::matmul_decode(
        input_tensor_a,
        input_tensor_b,
        partial_width_sharded,
        dtype,
        output_mem_config,
        prefetcher_pipes,
        prefetch_k_blocks,
        packed_weight,
        all_gather,
        mesh_coords,
        ring_gather,
        output_core_grid,
        output_mcast_two_hub,
        rms_norm,
        rms_norm_gamma,
        rms_norm_epsilon,
        rms_norm_group_size,
        weight_core_grid,
        swiglu,
        math_fidelity,
        weight_shard_order);
}

Tensor matmul_decode_large_k(
    const Tensor& input_tensor_a,
    const Tensor& input_tensor_b,
    std::optional<const DataType> dtype,
    uint32_t reduce_fan_in,
    bool rms_norm,
    float rms_norm_epsilon,
    uint32_t fold_rows) {
    return ttnn::prim::matmul_decode_large_k(
        input_tensor_a, input_tensor_b, dtype, reduce_fan_in, rms_norm, rms_norm_epsilon, fold_rows);
}

}  // namespace ttnn::experimental
