// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::operations::experimental::deepseek::value_proj_decode {

struct operation_attributes_t {
    uint32_t cluster_axis = 0;
    uint32_t ring_size = 0;
    uint32_t num_links = 1;
    uint32_t max_packet_bytes = 0;
    tt::tt_fabric::Topology topology = tt::tt_fabric::Topology::Linear;
    DeviceComputeKernelConfig compute_kernel_config;
};

struct tensor_args_t {
    Tensor input;
    Tensor w_uv;
    Tensor w_o;
};

struct ValueProjDecodeDeviceOperation {
    using operation_attributes_t = value_proj_decode::operation_attributes_t;
    using tensor_args_t = value_proj_decode::tensor_args_t;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using topology_return_value_t = std::vector<tt::tt_metal::TensorTopology>;
    using tensor_return_value_t = Tensor;

    // One program per chip: its fabric neighbours differ.
    struct WorkloadFactory {
        static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
            const operation_attributes_t& args,
            const tensor_args_t& tensor_args,
            tensor_return_value_t& output,
            const ttnn::MeshCoordinateRangeSet& tensor_coords);
    };
    using program_factory_t = std::variant<WorkloadFactory>;
    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return WorkloadFactory{};
    }

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);
    static topology_return_value_t compute_output_topologies(const operation_attributes_t&, const tensor_args_t&);
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::operations::experimental::deepseek::value_proj_decode

namespace ttnn::prim {
ttnn::Tensor value_proj_decode(
    const ttnn::Tensor& input,
    const ttnn::Tensor& w_uv,
    const ttnn::Tensor& w_o,
    uint32_t cluster_axis,
    uint32_t num_links,
    uint32_t max_packet_bytes,
    tt::tt_fabric::Topology topology,
    const std::optional<const ttnn::DeviceComputeKernelConfig>& compute_kernel_config);
}  // namespace ttnn::prim
