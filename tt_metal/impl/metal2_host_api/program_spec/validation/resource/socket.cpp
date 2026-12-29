// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <set>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <variant>

#include <tt_stl/assert.hpp>
#include <tt_stl/fmt.hpp>

#include "impl/metal2_host_api/helpers.hpp"
#include "impl/metal2_host_api/program_spec/validation/resource/resource.hpp"
#include "impl/metal2_host_api/socket_bindings.hpp"

namespace tt::tt_metal {

void ValidateSocketBindings(const KernelSpec& kernel, tt::ARCH arch) {
    // Accessor names are unique per socket type, because each type has a token namespace of its own.
    std::set<std::pair<std::string_view, std::string>> accessor_names;
    std::unordered_set<SocketParamName> parameter_names;
    for (const SocketBinding& binding : SocketBindings(kernel)) {
        const std::string_view socket_type = SocketTypeName(binding.parameter_name);
        TT_FATAL(
            std::holds_alternative<experimental::MeshSocketParamName>(binding.parameter_name) || !is_gen2_arch(arch),
            "Kernel '{}' binds a HostDeviceSocket, but host-device socket bindings are not supported on 2nd-gen "
            "architectures yet",
            kernel.unique_id);
        TT_FATAL(
            kernel.is_data_movement_kernel(),
            "Kernel '{}' binds a {}, but only data-movement kernels can bind a {}",
            kernel.unique_id,
            socket_type,
            socket_type);
        // The socket state on an endpoint core belongs to one thread.
        TT_FATAL(
            kernel.num_threads == 1,
            "Kernel '{}' binds a {} with {} threads, but only single-threaded kernels can bind a {}",
            kernel.unique_id,
            socket_type,
            kernel.num_threads,
            socket_type);
        TT_FATAL(
            parameter_names.insert(binding.parameter_name).second,
            "Kernel '{}' binds {}Parameter '{}' more than once",
            kernel.unique_id,
            socket_type,
            SocketParamString(binding.parameter_name));
        TT_FATAL(
            accessor_names.emplace(socket_type, binding.accessor_name).second,
            "Kernel '{}' has duplicate {} accessor_name '{}'",
            kernel.unique_id,
            socket_type,
            binding.accessor_name);
        TT_FATAL(
            IsValidCppIdentifier(binding.accessor_name),
            "Kernel '{}' {} accessor_name '{}' must be a valid C++ identifier",
            kernel.unique_id,
            socket_type,
            binding.accessor_name);
        ValidateAccessorNameLength(kernel.unique_id, socket_type, binding.accessor_name);
    }
}

void ValidateSocketParametersUsed(const ValidationContext& ctx) {
    for (const SocketParameter& parameter : SocketParameters(ctx.spec)) {
        const SocketParamName& name = parameter.name;
        const auto binders = ctx.collected.socket_binders.find(name);
        TT_FATAL(
            binders != ctx.collected.socket_binders.end(),
            "{}Parameter '{}' is defined but not bound by any kernel",
            SocketTypeName(name),
            SocketParamString(name));
        // The socket state on an endpoint core belongs to one kernel instance.
        NodeRangeSet binder_nodes;
        for (const KernelSpec* kernel : binders->second) {
            const NodeRangeSet& kernel_nodes = ctx.collected.kernel_node_set.at(kernel->unique_id);
            TT_FATAL(
                !binder_nodes.intersects(kernel_nodes),
                "{}Parameter '{}' is bound by more than one kernel on a node (kernel '{}' is one of them)",
                SocketTypeName(name),
                SocketParamString(name),
                kernel->unique_id);
            binder_nodes = binder_nodes.merge(kernel_nodes);
        }
        TT_FATAL(
            std::holds_alternative<experimental::MeshSocketParamName>(name) || binder_nodes.num_cores() == 1,
            "HostDeviceSocketParameter '{}' is bound on {} nodes, but a host-device socket has one endpoint core",
            SocketParamString(name),
            binder_nodes.num_cores());
    }
}

}  // namespace tt::tt_metal
