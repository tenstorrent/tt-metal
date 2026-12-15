// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <string>
#include <unordered_set>

#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

#include "impl/metal2_host_api/helpers.hpp"
#include "impl/metal2_host_api/program_spec/validation/resource/resource.hpp"

namespace tt::tt_metal {

void ValidateMeshSocketBindings(const KernelSpec& kernel) {
    if (kernel.advanced_options.mesh_socket_bindings.empty()) {
        return;
    }
    TT_FATAL(
        kernel.is_data_movement_kernel(),
        "Kernel '{}' binds a MeshSocket, but only data-movement kernels can bind a MeshSocket",
        kernel.unique_id);
    // The socket state on an endpoint core belongs to one thread.
    TT_FATAL(
        kernel.num_threads == 1,
        "Kernel '{}' binds a MeshSocket with {} threads, but only single-threaded kernels can bind a MeshSocket",
        kernel.unique_id,
        kernel.num_threads);

    std::unordered_set<std::string> accessor_names;
    std::unordered_set<experimental::MeshSocketParamName> parameter_names;
    for (const auto& binding : kernel.advanced_options.mesh_socket_bindings) {
        TT_FATAL(
            parameter_names.insert(binding.mesh_socket_parameter_name).second,
            "Kernel '{}' binds MeshSocketParameter '{}' more than once",
            kernel.unique_id,
            binding.mesh_socket_parameter_name);
        TT_FATAL(
            accessor_names.insert(binding.accessor_name).second,
            "Kernel '{}' has duplicate MeshSocket accessor_name '{}'",
            kernel.unique_id,
            binding.accessor_name);
        TT_FATAL(
            IsValidCppIdentifier(binding.accessor_name),
            "Kernel '{}' MeshSocket accessor_name '{}' must be a valid C++ identifier",
            kernel.unique_id,
            binding.accessor_name);
        ValidateAccessorNameLength(kernel.unique_id, "MeshSocket", binding.accessor_name);
    }
}

void ValidateMeshSocketParametersUsed(const ValidationContext& ctx) {
    for (const auto& parameter : ctx.spec.advanced_options.mesh_socket_parameters) {
        const auto binders = ctx.collected.mesh_socket_binders.find(parameter.unique_id);
        TT_FATAL(
            binders != ctx.collected.mesh_socket_binders.end(),
            "MeshSocketParameter '{}' is defined but not bound by any kernel",
            parameter.unique_id);
        // The socket state on an endpoint core belongs to one kernel instance.
        NodeRangeSet binder_nodes;
        for (const KernelSpec* kernel : binders->second) {
            const NodeRangeSet& kernel_nodes = ctx.collected.kernel_node_set.at(kernel->unique_id);
            TT_FATAL(
                !binder_nodes.intersects(kernel_nodes),
                "MeshSocketParameter '{}' is bound by more than one kernel on a node (kernel '{}' is one of them)",
                parameter.unique_id,
                kernel->unique_id);
            binder_nodes = binder_nodes.merge(kernel_nodes);
        }
    }
}

}  // namespace tt::tt_metal
