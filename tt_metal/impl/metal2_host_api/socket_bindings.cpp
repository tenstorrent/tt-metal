// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "impl/metal2_host_api/socket_bindings.hpp"

#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

namespace tt::tt_metal {

std::string_view SocketTypeName(const SocketParamName& name) {
    return std::holds_alternative<experimental::MeshSocketParamName>(name) ? "MeshSocket" : "HostDeviceSocket";
}

const std::string& SocketParamString(const SocketParamName& name) {
    return std::visit([](const auto& typed_name) -> const std::string& { return typed_name.get(); }, name);
}

SocketTokenType TokenTypeOf(const SocketParameter& parameter) {
    if (!parameter.host_device_type.has_value()) {
        return SocketTokenType::MESH_SOCKET;
    }
    return std::holds_alternative<experimental::HostDeviceSocketParameter::H2D>(*parameter.host_device_type)
               ? SocketTokenType::H2D_SOCKET
               : SocketTokenType::D2H_SOCKET;
}

std::vector<SocketParameter> SocketParameters(const ProgramSpec& spec) {
    std::vector<SocketParameter> parameters;
    for (const auto& parameter : spec.advanced_options.mesh_socket_parameters) {
        parameters.push_back({.name = parameter.unique_id, .host_device_type = std::nullopt});
    }
    for (const auto& parameter : spec.advanced_options.host_device_socket_parameters) {
        parameters.push_back({.name = parameter.unique_id, .host_device_type = parameter.type});
    }
    return parameters;
}

std::vector<SocketBinding> SocketBindings(const KernelSpec& kernel) {
    std::vector<SocketBinding> bindings;
    for (const auto& binding : kernel.advanced_options.mesh_socket_bindings) {
        bindings.push_back(
            {.parameter_name = binding.mesh_socket_parameter_name, .accessor_name = binding.accessor_name});
    }
    for (const auto& binding : kernel.advanced_options.host_device_socket_bindings) {
        bindings.push_back(
            {.parameter_name = binding.host_device_socket_parameter_name, .accessor_name = binding.accessor_name});
    }
    return bindings;
}

}  // namespace tt::tt_metal
