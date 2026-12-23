// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/transformer/sdpa/sol_sdpa.hpp"

#include <cmath>
#include <cstdlib>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>

#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/experimental/ccl/all_gather_async/all_gather_async.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_pool_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_sdpa_device_operation.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_threshold_device_operation.hpp"

namespace ttnn::transformer {

namespace {

std::vector<std::pair<uint32_t, uint32_t>> resolve_sink_ranges(
    uint32_t sink_tokens, const std::optional<std::vector<std::pair<uint32_t, uint32_t>>>& sink_ranges) {
    if (sink_ranges.has_value()) {
        return *sink_ranges;
    }
    if (sink_tokens > 0) {
        return {{0u, sink_tokens}};
    }
    return {};
}

}  // namespace

ttnn::Tensor sol_sdpa(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    float tau,
    const std::string& thresh_type,
    std::optional<float> scale,
    std::optional<std::size_t> logical_n,
    const std::optional<ttnn::Tensor>& logical_n_tensor,
    int32_t band,
    uint32_t sink_tokens,
    const std::optional<std::vector<std::pair<uint32_t, uint32_t>>>& sink_ranges,
    bool dense_prefix_queries,
    const std::optional<ttnn::Tensor>& exact_block_mask,
    uint32_t block_size,
    const std::optional<operations::transformer::SDPAProgramConfig>& program_config,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    const std::optional<tt::tt_metal::MemoryConfig>& memory_config,
    const std::optional<ttnn::Tensor>& density_stats) {
    const auto& q_shape = input_tensor_q.logical_shape();
    TT_FATAL(q_shape.rank() == 4, "sol_sdpa expects 4D tensors [1, H, R, D], got rank {}", q_shape.rank());
    const uint32_t seq_len = static_cast<uint32_t>(q_shape[2]);
    const uint32_t head_dim = static_cast<uint32_t>(q_shape[3]);
    const std::size_t eff_logical_n = logical_n.value_or(static_cast<std::size_t>(seq_len));
    const float eff_scale = scale.value_or(1.0f / std::sqrt(static_cast<float>(head_dim)));
    const auto resolved_sinks = resolve_sink_ranges(sink_tokens, sink_ranges);

    auto* mesh_device = input_tensor_q.device();
    TT_FATAL(mesh_device != nullptr, "sol_sdpa requires input_tensor_q on device");
    operations::transformer::SDPAProgramConfig prog_cfg = program_config.value_or(
        operations::transformer::SDPAProgramConfig{
            .compute_with_storage_grid_size = mesh_device->compute_with_storage_grid_size(),
            .q_chunk_size = block_size,
            .k_chunk_size = 256,
        });
    const tt::tt_metal::MemoryConfig out_mem_cfg = memory_config.value_or(input_tensor_q.memory_config());

    auto pooled = ttnn::prim::sol_pool(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        eff_logical_n,
        block_size,
        std::nullopt,
        logical_n_tensor,
        prog_cfg.compute_with_storage_grid_size);

    auto thresholds = ttnn::prim::sol_threshold(
        pooled[ttnn::prim::SOL_POOL_Q_BAR_IDX],
        pooled[ttnn::prim::SOL_POOL_KC_IDX],
        seq_len,
        eff_logical_n,
        /*ring_size=*/1u,
        tau,
        eff_scale,
        thresh_type,
        block_size,
        logical_n_tensor,
        prog_cfg.compute_with_storage_grid_size);

    pooled[ttnn::prim::SOL_POOL_Q_BAR_IDX].deallocate(/*force=*/false);

    auto outputs = ttnn::prim::sol_sdpa_prim(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        pooled[ttnn::prim::SOL_POOL_KC_IDX],
        pooled[ttnn::prim::SOL_POOL_VC_IDX],
        thresholds,
        std::nullopt,
        std::nullopt,
        eff_logical_n,
        std::move(prog_cfg),
        eff_scale,
        compute_kernel_config,
        band,
        resolved_sinks,
        dense_prefix_queries,
        block_size,
        exact_block_mask,
        logical_n_tensor,
        density_stats,
        out_mem_cfg,
        /*ring_size=*/1u);

    pooled[ttnn::prim::SOL_POOL_KC_IDX].deallocate(/*force=*/false);
    pooled[ttnn::prim::SOL_POOL_VC_IDX].deallocate(/*force=*/false);
    thresholds.deallocate(/*force=*/false);
    return outputs[ttnn::prim::SOL_SDPA_OUTPUT_IDX];
}

ttnn::Tensor sol_ring_sdpa(
    const ttnn::Tensor& input_tensor_q,
    const ttnn::Tensor& input_tensor_k,
    const ttnn::Tensor& input_tensor_v,
    ttnn::Tensor& persistent_output_buffer_k,
    ttnn::Tensor& persistent_output_buffer_v,
    std::size_t logical_n,
    operations::transformer::SDPAProgramConfig program_config,
    int32_t dim,
    const std::vector<GlobalSemaphore>& multi_device_global_semaphore,
    uint32_t num_links,
    uint32_t cluster_axis,
    const MeshDevice& mesh_device,
    ttnn::ccl::Topology topology,
    std::optional<tt::tt_metal::SubDeviceId> subdevice_id,
    CoreCoord ccl_core_grid_offset,
    std::optional<float> scale,
    std::optional<DeviceComputeKernelConfig> compute_kernel_config,
    ttnn::ccl::CoreAllocationStrategy core_allocation_strategy,
    float tau,
    const std::string& thresh_type,
    int32_t band,
    uint32_t sink_tokens,
    const std::optional<std::vector<std::pair<uint32_t, uint32_t>>>& sink_ranges,
    bool dense_prefix_queries,
    const std::optional<ttnn::Tensor>& exact_block_mask,
    const std::optional<ttnn::Tensor>& logical_n_tensor,
    uint32_t block_size,
    const std::optional<std::vector<GlobalSemaphore>>& pooled_ag_semaphores,
    const std::optional<ttnn::Tensor>& density_stats) {
    const auto& q_shape = input_tensor_q.logical_shape();
    TT_FATAL(q_shape.rank() == 4, "sol_ring_sdpa expects 4D tensors [1, H, R, D], got rank {}", q_shape.rank());
    const uint32_t local_seq_len = static_cast<uint32_t>(q_shape[2]);
    const uint32_t head_dim = static_cast<uint32_t>(q_shape[3]);
    const float eff_scale = scale.value_or(1.0f / std::sqrt(static_cast<float>(head_dim)));
    const auto resolved_sinks = resolve_sink_ranges(sink_tokens, sink_ranges);

    const auto& mesh_shape = mesh_device.shape();
    TT_FATAL(cluster_axis < mesh_shape.dims(), "cluster_axis {} out of range for mesh", cluster_axis);
    const uint32_t ring_size = static_cast<uint32_t>(mesh_shape[cluster_axis]);

    const bool pack_kvc = (ring_size > 1);
    auto pooled = ttnn::prim::sol_pool(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        logical_n,
        block_size,
        cluster_axis,
        logical_n_tensor,
        program_config.compute_with_storage_grid_size,
        pack_kvc);

    ttnn::Tensor q_bar = std::move(pooled[ttnn::prim::SOL_POOL_Q_BAR_IDX]);
    ttnn::Tensor kc = std::move(pooled[ttnn::prim::SOL_POOL_KC_IDX]);
    ttnn::Tensor vc = pack_kvc ? ttnn::Tensor() : std::move(pooled[ttnn::prim::SOL_POOL_VC_IDX]);
    if (ring_size > 1) {
        std::vector<GlobalSemaphore> owned_sems;
        std::vector<GlobalSemaphore> sems_kv;
        std::optional<GlobalSemaphore> barrier_kv;
        auto* mutable_mesh = input_tensor_q.device();
        const auto make_barrier = [&]() -> GlobalSemaphore {
            const auto grid = mutable_mesh->compute_with_storage_grid_size();
            CoreRangeSet all_cores(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1)));
            owned_sems.push_back(ttnn::global_semaphore::create_global_semaphore(mutable_mesh, all_cores, 0));
            return owned_sems.back();
        };
        if (pooled_ag_semaphores.has_value() && !pooled_ag_semaphores->empty()) {
            TT_FATAL(
                pooled_ag_semaphores->size() >= 2,
                "pooled_ag_semaphores must contain at least 2 semaphores (3 recommended: s0, s1, barrier; "
                "5-6 semaphore sets from legacy callers are also accepted)");
            sems_kv = {(*pooled_ag_semaphores)[0], (*pooled_ag_semaphores)[1]};
            if (pooled_ag_semaphores->size() >= 5) {
                // Backward-compatible with legacy 5/6-semaphore callers (k0, k1, v0, v1, k_barrier[, v_barrier]).
                barrier_kv = (*pooled_ag_semaphores)[4];
            } else if (pooled_ag_semaphores->size() >= 3) {
                barrier_kv = (*pooled_ag_semaphores)[2];
            } else {
                barrier_kv = make_barrier();
            }
        } else {
            const auto grid = mutable_mesh->compute_with_storage_grid_size();
            CoreRangeSet all_cores(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1)));
            for (int i = 0; i < 3; ++i) {
                owned_sems.push_back(ttnn::global_semaphore::create_global_semaphore(mutable_mesh, all_cores, 0));
            }
            sems_kv = {owned_sems[0], owned_sems[1]};
            barrier_kv = owned_sems[2];
        }

        std::optional<uint32_t> pooled_num_workers = 1u;
        if (const char* env_w = std::getenv("SOL_POOLED_AG_WORKERS")) {
            const int w = std::atoi(env_w);
            pooled_num_workers = (w > 0) ? std::optional<uint32_t>(static_cast<uint32_t>(w)) : std::nullopt;
        }
        std::optional<uint32_t> pooled_num_buffers = std::nullopt;
        if (const char* env_b = std::getenv("SOL_POOLED_AG_BUFFERS")) {
            const int b = std::atoi(env_b);
            if (b > 0) {
                pooled_num_buffers = static_cast<uint32_t>(b);
            }
        }

        const auto ag_topology = ttnn::ccl::convert_2d_to_1d_topology(topology);
        auto kvc_gathered = ttnn::experimental::all_gather_async(
            kc,
            /*dim=*/2,
            cluster_axis,
            mesh_device,
            ag_topology,
            sems_kv,
            /*persistent_output_tensor=*/std::nullopt,
            /*memory_config=*/std::nullopt,
            /*num_preferred_links=*/static_cast<size_t>(num_links),
            subdevice_id,
            /*use_optimal_ccl_for_llama=*/false,
            /*use_all_gather_async_via_broadcast=*/false,
            /*barrier_semaphore=*/barrier_kv,
            /*reverse_order=*/false,
            /*sub_core_grid=*/std::nullopt,
            /*num_workers_per_link=*/pooled_num_workers,
            /*num_buffers_per_channel=*/pooled_num_buffers);
        kc.deallocate(/*force=*/false);
        kc = std::move(kvc_gathered);
    }

    auto thresholds = ttnn::prim::sol_threshold(
        q_bar,
        kc,
        local_seq_len,
        logical_n,
        ring_size,
        tau,
        eff_scale,
        thresh_type,
        block_size,
        logical_n_tensor,
        program_config.compute_with_storage_grid_size);

    q_bar.deallocate(/*force=*/false);

    auto outputs = ttnn::prim::sol_sdpa_prim(
        input_tensor_q,
        input_tensor_k,
        input_tensor_v,
        kc,
        pack_kvc ? std::nullopt : std::optional<ttnn::Tensor>(vc),
        thresholds,
        persistent_output_buffer_k,
        persistent_output_buffer_v,
        logical_n,
        std::move(program_config),
        eff_scale,
        compute_kernel_config,
        band,
        resolved_sinks,
        dense_prefix_queries,
        block_size,
        exact_block_mask,
        logical_n_tensor,
        density_stats,
        input_tensor_q.memory_config(),
        ring_size,
        dim,
        multi_device_global_semaphore,
        num_links,
        cluster_axis,
        &mesh_device,
        ttnn::ccl::convert_2d_to_1d_topology(topology),
        ccl_core_grid_offset,
        subdevice_id,
        core_allocation_strategy);

    kc.deallocate(/*force=*/false);
    if (!pack_kvc) {
        vc.deallocate(/*force=*/false);
    }
    thresholds.deallocate(/*force=*/false);
    return outputs[ttnn::prim::SOL_SDPA_OUTPUT_IDX];
}

}  // namespace ttnn::transformer
