// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "moe_compute_device_operation_types.hpp"
#include "ttnn/operations/experimental/ccl/moe/selective_reduce_combine/device/selective_reduce_combine_program_factory.hpp"

#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/workload_descriptor.hpp>

namespace ttnn::experimental::prim {

struct MoEComputeMeshWorkloadFactory {
    using operation_attributes_t = MoEComputeParams;
    using tensor_args_t = MoEComputeInputs;
    using tensor_return_value_t = std::vector<ttnn::Tensor>;

    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const operation_attributes_t& args,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const operation_attributes_t& args,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& coord = std::nullopt);
};

std::vector<ttnn::CoreCoord> get_moe_combine_cores(
    ttnn::MeshDevice* mesh_device,
    uint32_t combine_token_parallel_cores,
    uint32_t combine_data_parallel_cores,
    uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set,
    uint32_t bh_ring_size);

ttnn::CoreCoord get_moe_tilize_drain_core(
    ttnn::MeshDevice* mesh_device,
    uint32_t combine_token_parallel_cores,
    uint32_t combine_data_parallel_cores,
    uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set,
    uint32_t bh_ring_size);

ttnn::CoreRange get_moe_worker_mcast_bounding_box(
    ttnn::MeshDevice* mesh_device,
    uint32_t combine_token_parallel_cores,
    uint32_t combine_data_parallel_cores,
    uint32_t hidden_size,
    const CoreRangeSet& mux_core_range_set,
    uint32_t bh_ring_size);

// The fused combine's final barrier (combine_fabric.hpp finish()): the link-sync core of each link (logical, in link
// order) receives expected_increments atomic increments on the final semaphore from the other devices of its replicate
// group. With MOE_COMBINE_DEFER_BARRIER on, the consumer waits for them and resets the semaphore.
struct MoECombineBarrierInfo {
    std::vector<ttnn::CoreCoord> link_sync_cores;
    uint32_t expected_increments = 0;
};

// combine_cores as the op selects them (get_moe_combine_cores); the rest as resolved in the op's combine params.
MoECombineBarrierInfo moe_combine_barrier_info(
    const ttnn::MeshDevice& mesh_device,
    const std::vector<ttnn::CoreCoord>& combine_cores,
    uint32_t combine_token_parallel_cores,
    uint32_t combine_data_parallel_cores,
    uint32_t cluster_axis,
    uint32_t num_links,
    tt::tt_fabric::Topology topology);

}  // namespace ttnn::experimental::prim
