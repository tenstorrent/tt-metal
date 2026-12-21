// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_pool_device_operation_types.hpp"

namespace ttnn::prim {

namespace sol_pool_detail {

struct SolPoolDescriptorAdapterOperation {
    using operation_attributes_t = SolPoolParams;
    using tensor_args_t = SolPoolInputs;
    using spec_return_value_t = SolPoolResultSpec;
    using tensor_return_value_t = SolPoolResult;
};

}  // namespace sol_pool_detail

struct SolPoolProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const SolPoolParams& args,
        const SolPoolInputs& tensor_args,
        SolPoolResult& output_tensors,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

struct SolPoolMeshWorkloadFactory {
    using descriptor_adapter_t = ttnn::device_operation::MeshDeviceOperationAdapter<
        sol_pool_detail::SolPoolDescriptorAdapterOperation>::DescriptorMeshWorkloadAdapter<SolPoolProgramFactory>;
    using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

    static cached_mesh_workload_t create_mesh_workload(
        const SolPoolParams& args,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const SolPoolInputs& tensor_args,
        SolPoolResult& output_tensors);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const SolPoolParams& args,
        const SolPoolInputs& tensor_args,
        SolPoolResult& output_tensors);
};

static_assert(ttnn::device_operation::MeshWorkloadFactoryConcept<SolPoolMeshWorkloadFactory>);

}  // namespace ttnn::prim
