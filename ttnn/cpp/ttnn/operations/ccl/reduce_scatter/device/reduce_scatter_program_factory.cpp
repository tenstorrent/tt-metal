// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "reduce_scatter_device_operation.hpp"
#include <tt-metalium/utils/work_split.hpp>
#include <vector>
#include "ttnn/distributed/types.hpp"
#include "ttnn/global_semaphore.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_ring_program_factory.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_line_program_factory.hpp"

namespace ttnn::operations::ccl {

ttnn::device_operation::MeshWorkloadArtifacts
ReduceScatterDeviceOperation::ReduceScatterProgram::create_mesh_workload_artifacts(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    ttnn::device_operation::MeshWorkloadArtifacts artifacts;

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& intermediate_tensor = tensor_return_value.at(0);
    const auto& output_tensor = tensor_return_value.at(1);
    auto* mesh_device = input_tensor.device();
    const auto sd_id = operation_attributes.subdevice_id.value_or(mesh_device->get_sub_device_ids().at(0));
    const auto subdevice_core_range_set =
        mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sd_id);
    const auto sem_buffer_type = operation_attributes.use_l1_small_for_semaphores ? tt::tt_metal::BufferType::L1_SMALL
                                                                                  : tt::tt_metal::BufferType::L1;
    // 3 semaphores used for within op synchronizations, then 1 barrier semaphore used to ensure that all the buffers
    // are allocated.
    constexpr uint32_t num_op_semaphores = 3;
    artifacts.global_semaphores.reserve(num_op_semaphores + 1);
    for (uint32_t i = 0; i < num_op_semaphores + 1; i++) {
        artifacts.global_semaphores.push_back(
            ttnn::global_semaphore::create_global_semaphore(mesh_device, subdevice_core_range_set, 0, sem_buffer_type));
    }
    const ttsl::Span<const tt::tt_metal::GlobalSemaphore> op_semaphores(
        artifacts.global_semaphores.data(), num_op_semaphores);
    const auto& barrier_semaphore = artifacts.global_semaphores.back();
    const ttsl::SmallVector<tt::tt_metal::SubDeviceId> subdevice_ids = {sd_id};
    tt::tt_metal::distributed::Synchronize(
        *mesh_device, std::nullopt, subdevice_ids);  // interaction with subdevice needs to be investigated

    const uint32_t target_ring_size =
        ::ttnn::ccl::get_topological_dimension(input_tensor, operation_attributes.cluster_axis);
    // First core in the subdevice is our offset as we don't use this version for fusions.
    const auto core_grid_offset = subdevice_core_range_set.bounding_box().start_coord;

    const auto coords = tensor_coords.coords();
    artifacts.programs.reserve(coords.size());
    for (const auto& mesh_coordinate : coords) {
        const std::optional<MeshCoordinate> forward_coordinate = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            input_tensor, mesh_coordinate, 1, operation_attributes.topology, operation_attributes.cluster_axis);
        const std::optional<MeshCoordinate> backward_coordinate =
            ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
                input_tensor, mesh_coordinate, -1, operation_attributes.topology, operation_attributes.cluster_axis);
        TT_FATAL(
            forward_coordinate.has_value() || backward_coordinate.has_value(),
            "DEBUG: forward_coord or backward_coord is null");

        const uint32_t device_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
            input_tensor, mesh_coordinate, operation_attributes.cluster_axis);
        log_debug(tt::LogOp, "Device index for {} is {}", mesh_coordinate, device_index);

        if (operation_attributes.topology == ttnn::ccl::Topology::Ring) {
            artifacts.programs.push_back(ttnn::experimental::prim::build_ring_reduce_scatter_program(
                input_tensor,
                intermediate_tensor,
                /*penult_intermediate_tensor=*/nullptr,  // accessible via the reduce_scatter_minimal_async path
                output_tensor,
                mesh_coordinate,
                forward_coordinate,
                backward_coordinate,
                operation_attributes.dim,
                operation_attributes.num_links,
                target_ring_size,
                device_index,
                op_semaphores,
                &barrier_semaphore,
                operation_attributes.subdevice_id,
                operation_attributes.chunks_per_sync,
                operation_attributes.num_workers_per_link,
                operation_attributes.num_buffers_per_channel,
                core_grid_offset,
                operation_attributes.compute_kernel_config));
        } else {
            artifacts.programs.push_back(ttnn::experimental::prim::build_line_reduce_scatter_program(
                input_tensor,
                intermediate_tensor,
                output_tensor,
                mesh_coordinate,
                forward_coordinate,
                backward_coordinate,
                operation_attributes.dim,
                operation_attributes.num_links,
                target_ring_size,
                device_index,
                op_semaphores[0],
                &barrier_semaphore,
                operation_attributes.subdevice_id,
                operation_attributes.chunks_per_sync,
                operation_attributes.num_workers_per_link,
                operation_attributes.num_buffers_per_channel,
                core_grid_offset,
                operation_attributes.compute_kernel_config));
        }
    }
    return artifacts;
}

}  // namespace ttnn::operations::ccl
