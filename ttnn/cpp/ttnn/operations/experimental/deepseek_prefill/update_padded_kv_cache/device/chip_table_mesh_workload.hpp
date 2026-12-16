// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <unordered_map>
#include <utility>

#include <tt-metalium/experimental/program_descriptor_patching.hpp>

#include "ttnn/distributed/types.hpp"
#include "ttnn/mesh_device_operation_adapter.hpp"

namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache {

// The mesh workload of a KV cache op whose program covers every chip through a chip table
// (update_padded_kv_cache, read_padded_kv_cache): one program per mesh-coordinate range instead of the descriptor
// adapter's one per coordinate. Each program is built and bound to its mesh as the adapter builds its own, so the
// adapter's cache-hit path patches it unchanged.
template <typename DescriptorAdapter, typename ProgramFactory, typename Args, typename TensorArgs, typename Output>
typename DescriptorAdapter::cached_mesh_workload_t create_chip_table_mesh_workload(
    const Args& args,
    const ttnn::MeshCoordinateRangeSet& tensor_coords,
    const TensorArgs& tensor_args,
    Output& output) {
    tt::tt_metal::distributed::MeshWorkload workload;
    std::unordered_map<ttnn::MeshCoordinateRange, typename DescriptorAdapter::shared_variables_t> shared_variables;
    const tt::tt_metal::WorkloadDescriptor no_workload_descriptor;
    auto& mesh_device = *ttnn::device_operation::mesh_device_operation_utils::get_mesh_device(args, tensor_args);
    for (const auto& range : tensor_coords.ranges()) {
        auto desc = ProgramFactory::create_descriptor(args, tensor_args, output, range.start_coord());
        tt::tt_metal::Program program{mesh_device, desc};
        auto collected = DescriptorAdapter::collect_tensor_buffers(tensor_args, output, no_workload_descriptor);
        auto bindings = tt::tt_metal::resolve_bindings(program, desc, collected.buffers, collected.num_input_buffers);
        workload.add_program(range, std::move(program));
        shared_variables[range] =
            typename DescriptorAdapter::shared_variables_t{.resolved_bindings = std::move(bindings)};
    }
    return typename DescriptorAdapter::cached_mesh_workload_t{std::move(workload), std::move(shared_variables)};
}

}  // namespace ttnn::operations::experimental::deepseek_prefill::update_padded_kv_cache
