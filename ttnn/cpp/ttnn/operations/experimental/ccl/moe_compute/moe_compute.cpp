// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <optional>

#include <tt-umd/types/arch.hpp>

#include "moe_compute.hpp"
#include "device/moe_compute_device_operation.hpp"

namespace ttnn::experimental {

namespace {
// Matmul ring size the public moe_compute API uses, auto-detected from the device.
// On Blackhole up to one DRAM bank can be fused off, so the live bank count is 7 or 8.
// On Wormhole harvesting does not affect DRAM banks, so the ring is always 12.
// One matmul core is used per DRAM-bank-adjacent worker. bh_ring_size is intentionally not
// exposed on the public API. Single source of truth so the op and its mcast-bbox helper
// can never disagree about the ring the kernel actually runs.
uint32_t effective_matmul_ring_size(ttnn::MeshDevice* mesh_device) {
    if (mesh_device->arch() == tt::ARCH::BLACKHOLE) {
        return mesh_device->get_optimal_dram_bank_to_logical_worker_assignment(tt::tt_metal::NOC::RISCV_0_default)
            .size();
    }
    return 12u;
}
}  // namespace

std::vector<ttnn::Tensor> moe_compute(
    const ttnn::Tensor& tilize_input_tensor,
    const ttnn::Tensor& tilize_expert_indices_tensor,
    const ttnn::Tensor& tilize_expert_scores_tensor,
    const ttnn::Tensor& tilize_expert_mapping_tensor,
    const ttnn::Tensor& matmul_w0_w1_tensor,
    const ttnn::Tensor& matmul_w2_tensor,
    const uint32_t layer_id,
    const uint32_t output_height_shard_dim,
    const uint32_t intermediate_size,
    const bool has_bias,
    const std::optional<uint32_t>& cluster_axis,
    const std::optional<tt::tt_fabric::Topology>& topology,
    const std::optional<uint32_t>& num_links,
    const std::optional<ttnn::CoreRangeSet>& mux_core_range_set,
    const std::optional<ttnn::MemoryConfig>& output_memory_config,
    const std::optional<ttnn::Tensor>& optional_output_tensor,
    const std::optional<ttnn::GlobalSemaphore>& optional_cross_device_semaphore,
    const std::optional<ttnn::experimental::prim::detail::MoEActivationFunction>& activation_type,
    const bool compute_only,
    const std::optional<uint32_t>& num_shared_experts_per_device,
    const std::optional<float>& activation_limit,
    const tt::tt_metal::MathFidelity math_fidelity,
    const bool fp32_dest_acc_en,
    const std::optional<tt::tt_metal::DataType>& w2_gguf_dtype,
    const std::optional<tt::tt_metal::DataType>& w0_w1_gguf_dtype) {
    // bh_ring_size is intentionally not exposed on the public API; it remains a tunable knob on
    // the ttnn::prim::moe_compute entry point. The matmul ring is auto-detected from the live
    // DRAM-bank count (12 on WH, 7/8 on BH).
    const std::optional<uint32_t> bh_ring_size = effective_matmul_ring_size(tilize_input_tensor.device());
    return ttnn::prim::moe_compute(
        tilize_input_tensor,
        tilize_expert_indices_tensor,
        tilize_expert_scores_tensor,
        tilize_expert_mapping_tensor,
        matmul_w0_w1_tensor,
        matmul_w2_tensor,
        layer_id,
        output_height_shard_dim,
        intermediate_size,
        has_bias,
        cluster_axis,
        topology,
        num_links,
        mux_core_range_set,
        output_memory_config,
        optional_output_tensor,
        optional_cross_device_semaphore,
        activation_type,
        compute_only,
        bh_ring_size,
        num_shared_experts_per_device,
        activation_limit,
        math_fidelity,
        fp32_dest_acc_en,
        w2_gguf_dtype,
        w0_w1_gguf_dtype);
}

std::vector<ttnn::CoreCoord> get_moe_combine_cores(
    ttnn::MeshDevice* mesh_device,
    const uint32_t combine_token_parallel_cores,
    const uint32_t combine_data_parallel_cores,
    const uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set) {
    // Ring is auto-detected from the live DRAM-bank count — same source as moe_compute — so the
    // combine core placement always matches the ring the op actually runs (no caller-supplied value to drift).
    return ttnn::prim::get_moe_combine_cores(
        mesh_device,
        combine_token_parallel_cores,
        combine_data_parallel_cores,
        hidden_size,
        mux_core_range_set,
        effective_matmul_ring_size(mesh_device));
}

ttnn::CoreCoord get_moe_tilize_drain_core(
    ttnn::MeshDevice* mesh_device,
    const uint32_t combine_token_parallel_cores,
    const uint32_t combine_data_parallel_cores,
    const uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set) {
    // Ring is auto-detected from the live DRAM-bank count — same source as moe_compute — so the
    // tilize drain core always matches the ring the op actually runs (no caller-supplied value to drift).
    return ttnn::prim::get_moe_tilize_drain_core(
        mesh_device,
        combine_token_parallel_cores,
        combine_data_parallel_cores,
        hidden_size,
        mux_core_range_set,
        effective_matmul_ring_size(mesh_device));
}

ttnn::CoreRange get_moe_worker_mcast_bounding_box(
    ttnn::MeshDevice* mesh_device,
    const uint32_t combine_token_parallel_cores,
    const uint32_t combine_data_parallel_cores,
    const uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set) {
    // Ring is auto-detected from the live DRAM-bank count — same source as moe_compute — so the
    // bounding box always matches the ring the op actually runs (no caller-supplied value to drift).
    return ttnn::prim::get_moe_worker_mcast_bounding_box(
        mesh_device,
        combine_token_parallel_cores,
        combine_data_parallel_cores,
        hidden_size,
        mux_core_range_set,
        effective_matmul_ring_size(mesh_device));
}
}  // namespace ttnn::experimental
