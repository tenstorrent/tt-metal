// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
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

// The type of host-device socket that a HostDeviceSocketParameter declares.
using HostDeviceSocketType = decltype(experimental::HostDeviceSocketParameter::type);

// A socket parameter of either type.
struct SocketParameter {
    // Invariant: host_device_type has a value only when name is a HostDeviceSocketParamName.
    SocketParamName name;
    std::optional<HostDeviceSocketType> host_device_type;
};

// The type of token that a kernel gets for its binding of a socket parameter.
enum class SocketTokenType : uint8_t { MESH_SOCKET, H2D_SOCKET, D2H_SOCKET };

// A kernel's binding of a socket parameter of either type.
struct SocketBinding {
    SocketParamName parameter_name;
    std::string accessor_name;
};

// The type of socket that the parameter declares: "MeshSocket" or "HostDeviceSocket".
std::string_view SocketTypeName(const SocketParamName& name);

// The name of the parameter, without its type.
const std::string& SocketParamString(const SocketParamName& name);

// The type of token that a kernel gets for its binding of `parameter`.
SocketTokenType TokenTypeOf(const SocketParameter& parameter);

// All socket parameters that `spec` declares.
std::vector<SocketParameter> SocketParameters(const ProgramSpec& spec);

// All socket bindings of `kernel`: the MeshSocket bindings, then the host-device socket bindings, each in spec order.
std::vector<SocketBinding> SocketBindings(const KernelSpec& kernel);

}  // namespace tt::tt_metal
