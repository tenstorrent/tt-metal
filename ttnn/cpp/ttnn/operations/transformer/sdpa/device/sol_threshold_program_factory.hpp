// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"
#include "ttnn/operations/transformer/sdpa/device/sol_threshold_device_operation_types.hpp"

namespace ttnn::prim {

namespace sol_threshold_detail {

struct SolThresholdDescriptorAdapterOperation {
    using operation_attributes_t = SolThresholdParams;
    using tensor_args_t = SolThresholdInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = ttnn::Tensor;
};

}  // namespace sol_threshold_detail

struct SolThresholdProgramFactory {
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const SolThresholdParams& args,
        const SolThresholdInputs& tensor_args,
        ttnn::Tensor& output_tensor,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);
};

struct SolThresholdMeshWorkloadFactory {
    using descriptor_adapter_t = ttnn::device_operation::MeshDeviceOperationAdapter<
        sol_threshold_detail::SolThresholdDescriptorAdapterOperation>::
        DescriptorMeshWorkloadAdapter<SolThresholdProgramFactory>;
    using cached_mesh_workload_t = typename descriptor_adapter_t::cached_mesh_workload_t;

    static cached_mesh_workload_t create_mesh_workload(
        const SolThresholdParams& args,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const SolThresholdInputs& tensor_args,
        ttnn::Tensor& output_tensor);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const SolThresholdParams& args,
        const SolThresholdInputs& tensor_args,
        ttnn::Tensor& output_tensor);
};

static_assert(ttnn::device_operation::MeshWorkloadFactoryConcept<SolThresholdMeshWorkloadFactory>);

}  // namespace ttnn::prim
