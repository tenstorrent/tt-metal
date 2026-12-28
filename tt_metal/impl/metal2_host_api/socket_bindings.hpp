// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <tt-metalium/experimental/metal2_host_api/host_device_socket_parameter.hpp>
#include <tt-metalium/experimental/metal2_host_api/mesh_socket_parameter.hpp>

namespace tt::tt_metal {

struct KernelSpec;
struct ProgramSpec;

// The name of a socket parameter of either type. Parameters of different types can have the same name.
using SocketParamName = std::variant<experimental::MeshSocketParamName, experimental::HostDeviceSocketParamName>;

// A kernel's binding of a socket parameter of either type.
struct SocketBinding {
    SocketParamName parameter_name;
    std::string accessor_name;
};

// The type of socket that the parameter declares: "MeshSocket" or "HostDeviceSocket".
std::string_view SocketTypeName(const SocketParamName& name);

// The name of the parameter, without its type.
const std::string& SocketParamString(const SocketParamName& name);

// The names of all socket parameters that `spec` declares.
std::vector<SocketParamName> SocketParameterNames(const ProgramSpec& spec);

// All socket bindings of `kernel`: the MeshSocket bindings, then the host-device socket bindings, each in spec order.
std::vector<SocketBinding> SocketBindings(const KernelSpec& kernel);

}  // namespace tt::tt_metal
