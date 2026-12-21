// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <tt-metalium/experimental/program_descriptor_patching.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "kv_cache_linearization.hpp"

#include "ttnn/distributed/types.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache {

// Reader and writer both use common word zero for the linear SP/TP rank.
// Set it once per device. Cache hits only patch buffers and the per-call scalars.
template <typename DescriptorAdapter, typename ProgramFactory, typename Args, typename TensorArgs, typename Output>
typename DescriptorAdapter::cached_mesh_workload_t create_kv_mesh_workload(
    const Args& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const TensorArgs& tensor_args,
    Output& output,
    uint32_t num_dataflow_kernels) {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, typename DescriptorAdapter::shared_variables_t> shared_variables;
    const tt::tt_metal::WorkloadDescriptor no_workload_descriptor;
    auto& mesh_device = *ttnn::device_operation::mesh_device_operation_utils::get_mesh_device(args, tensor_args);
    for (const auto& range : tensor_coords.ranges()) {
        if (!tt::tt_metal::distributed::ArePerDeviceRuntimeArgsSupported(mesh_device, range)) {
            return DescriptorAdapter::create_mesh_workload(args, tensor_coords, tensor_args, output);
        }
    }
    for (const auto& range : tensor_coords.ranges()) {
        auto desc = ProgramFactory::create_descriptor(args, tensor_args, output, range.start_coord());
        tt::tt_metal::Program program{mesh_device, desc};
        auto collected = DescriptorAdapter::collect_tensor_buffers(tensor_args, output, no_workload_descriptor);
        auto bindings = tt::tt_metal::resolve_bindings(program, desc, collected.buffers, collected.num_input_buffers);
        workload.add_program(range, std::move(program));
        if (range.shape().mesh_size() > 1) {
            std::vector<uint32_t> ranks;
            ranks.reserve(range.shape().mesh_size());
            for (const auto& coord : range) {
                ranks.push_back(kv_cache_linear_coord(tensor_args.cache, coord, args.cluster_axis, args.tp_axis));
            }
            for (uint32_t kernel = 0; kernel < num_dataflow_kernels; ++kernel) {
                tt::tt_metal::distributed::SetRuntimeArgsPerDevice(workload, range, kernel, std::nullopt, 0, 1, ranks);
            }
        }
        shared_variables[range] =
            typename DescriptorAdapter::shared_variables_t{.resolved_bindings = std::move(bindings)};
    }
    return typename DescriptorAdapter::cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache
