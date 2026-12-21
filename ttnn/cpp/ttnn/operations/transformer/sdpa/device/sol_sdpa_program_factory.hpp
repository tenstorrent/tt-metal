// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_sdpa_device_operation_types.hpp"

namespace ttnn::prim {

namespace sol_sdpa_detail {

struct SolSDPADescriptorAdapterOperation {
    using operation_attributes_t = SolSDPAParams;
    using tensor_args_t = SolSDPAInputs;
    using spec_return_value_t = SolSDPAResultSpec;
    using tensor_return_value_t = SolSDPAResult;
};

}  // namespace sol_sdpa_detail

struct SolSDPAProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const SolSDPAParams& args,
        const SolSDPAInputs& tensor_args,
        SolSDPAResult& output_tensors,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

struct SolSDPAMeshWorkloadFactory {
    using descriptor_adapter_t = ttnn::device_operation::MeshDeviceOperationAdapter<
        sol_sdpa_detail::SolSDPADescriptorAdapterOperation>::DescriptorMeshWorkloadAdapter<SolSDPAProgramFactory>;
    using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

    static cached_mesh_workload_t create_mesh_workload(
        const SolSDPAParams& args,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const SolSDPAInputs& tensor_args,
        SolSDPAResult& output_tensors);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const SolSDPAParams& args,
        const SolSDPAInputs& tensor_args,
        SolSDPAResult& output_tensors);
};

static_assert(ttnn::device_operation::MeshWorkloadFactoryConcept<SolSDPAMeshWorkloadFactory>);

}  // namespace ttnn::prim
