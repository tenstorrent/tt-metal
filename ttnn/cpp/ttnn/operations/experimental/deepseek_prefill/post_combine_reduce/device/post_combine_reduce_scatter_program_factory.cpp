// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <optional>
#include <vector>

#include "post_combine_reduce_scatter_device_operation.hpp"
#include "post_combine_reduce_program_factory.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/mesh/sub_device.hpp>
#include "ttnn/global_semaphore.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/experimental/ccl/reduce_scatter_minimal_async/device/reduce_scatter_ring_program_factory.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce {

tt::tt_metal::WorkloadDescriptor PostCombineReduceScatterDeviceOperation::Program::create_workload_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    const auto& combine_output = tensor_args.combine_output;
    auto& reduced = tensor_return_value.at(0);
    auto& intermediate = tensor_return_value.at(1);
    auto& output = tensor_return_value.at(2);
    auto* mesh_device = combine_output.device();
    const auto sub_device_id = mesh_device->get_sub_device_ids().at(0);
    const auto worker_cores = mesh_device->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sub_device_id);

    // The ring's three op semaphores, then its barrier.
    const std::vector<tt::tt_metal::GlobalSemaphore> op_semaphores = {
        ttnn::global_semaphore::create_global_semaphore(mesh_device, worker_cores, 0),
        ttnn::global_semaphore::create_global_semaphore(mesh_device, worker_cores, 0),
        ttnn::global_semaphore::create_global_semaphore(mesh_device, worker_cores, 0),
    };
    tt::tt_metal::WorkloadDescriptor workload_descriptor;
    workload_descriptor.semaphores = op_semaphores;
    workload_descriptor.semaphores.push_back(
        ttnn::global_semaphore::create_global_semaphore(mesh_device, worker_cores, 0));
    const auto& barrier_semaphore = workload_descriptor.semaphores.back();
    const ttsl::SmallVector<tt::tt_metal::SubDeviceId> sub_device_ids = {sub_device_id};
    tt::tt_metal::distributed::Synchronize(*mesh_device, std::nullopt, sub_device_ids);

    const uint32_t ring_size =
        ::ttnn::ccl::get_topological_dimension(combine_output, operation_attributes.cluster_axis);
    const auto compute_kernel_config =
        ::ttnn::ccl::resolve_fp32_acc_compute_kernel_config(std::nullopt, reduced.dtype());

    workload_descriptor.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        tt::tt_metal::ProgramDescriptor program;
        const auto forward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            combine_output, coord, 1, operation_attributes.topology, operation_attributes.cluster_axis);
        const auto backward_coord = ::ttnn::ccl::get_physical_neighbor_from_physical_coord(
            combine_output, coord, -1, operation_attributes.topology, operation_attributes.cluster_axis);
        const uint32_t ring_index = ::ttnn::ccl::get_linearized_index_from_physical_coord(
            combine_output, coord, operation_attributes.cluster_axis);

        std::optional<ttnn::experimental::ccl::ReduceScatterFusedOpSignaler> reduce_scatter_signaler =
            ttnn::experimental::ccl::ReduceScatterFusedOpSignaler();
        reduce_scatter_signaler->init_fused_op();
        ttnn::experimental::prim::build_ring_reduce_scatter_minimal_async_program_descriptor(
            program,
            reduced,
            intermediate,
            /*penult_intermediate_tensor=*/std::nullopt,
            coord,
            forward_coord,
            backward_coord,
            output,
            /*dim=*/3,
            operation_attributes.num_links,
            ring_size,
            ring_index,
            operation_attributes.topology,
            op_semaphores,
            barrier_semaphore,
            /*using_persistent_buffers=*/false,
            /*sub_device_id=*/std::nullopt,
            reduce_scatter_signaler,
            /*chunks_per_sync=*/std::nullopt,
            /*num_workers_per_direction_opt=*/std::nullopt,
            /*num_buffers_per_channel=*/std::nullopt,
            worker_cores.bounding_box().start_coord,
            compute_kernel_config);

        // The reduce takes the cores RS left.
        tt::tt_metal::CoreRangeSet reduce_scatter_cores;
        for (const auto& kernel : program.kernels) {
            reduce_scatter_cores = reduce_scatter_cores.merge(kernel.core_ranges);
        }
        std::optional<ttnn::experimental::ccl::MatmulFusedOpSignaler> row_batch_signaler =
            ttnn::experimental::ccl::MatmulFusedOpSignaler(
                ttnn::experimental::ccl::MatmulFusedOpSignalerType::REDUCE_SCATTER);
        row_batch_signaler->init_reduce_scatter(
            reduce_scatter_signaler->fused_op_receiver_cores_noc,
            reduce_scatter_signaler->fused_op_receiver_signal_semaphores,
            reduce_scatter_signaler->fused_op_signaler_mode);
        append_post_combine_reduce_program(
            program,
            operation_attributes.reduce,
            tensor_args,
            reduced,
            worker_cores.subtract(reduce_scatter_cores),
            operation_attributes.num_row_batches,
            row_batch_signaler);

        workload_descriptor.programs.push_back({ttnn::MeshCoordinateRange(coord), std::move(program)});
    }
    return workload_descriptor;
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::post_combine_reduce
