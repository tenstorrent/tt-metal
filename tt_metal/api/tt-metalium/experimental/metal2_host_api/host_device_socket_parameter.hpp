// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <variant>

#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal::distributed {
enum class H2DMode : uint8_t;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_metal::experimental {

// ============================================================================
//  HostDeviceSocketParameter API
// ============================================================================
//
// A host-device socket is a streaming FIFO channel that carries data between the host and one node:
//   - An H2DSocket (tt-metalium/experimental/sockets/h2d_socket.hpp) carries data from the host to the node.
//   - A D2HSocket (tt-metalium/experimental/sockets/d2h_socket.hpp) carries data from the node to the host.
//
// Unlike Program-local resources (like DFBs and semaphores), a host-device socket is a user-managed
// resource. Its lifetime is not bound to the Program, and its state is kept across Program
// executions.
//
// A HostDeviceSocketParameter declares that a Program uses a host-device socket of a given type. The
// H2DSocket or D2HSocket object is supplied at Program execution time, via
// AdvancedProgramRunArgs::host_device_socket_args.
// A different socket of the declared type may be supplied for each Program execution; switching sockets
// does not recompile the kernels.
//
// A host-device socket has one endpoint core. Thus, a Program that uses one runs on one device, and one
// kernel binds the parameter, on one node.
//
// NOTE: Host-device sockets are not supported on 2nd-gen (2xx) architectures.
//
// KERNEL ACCESS: A data-movement kernel binds the parameter via
//   KernelAdvancedOptions::host_device_socket_bindings. The kernel builds the interface that matches the
//   declared type:
//     For an H2DSocket:
//       SocketReceiverInterface receiver = create_receiver_socket_interface(host_device_socket::<accessor_name>);
//     For a D2HSocket:
//       SocketSenderInterface sender = create_sender_socket_interface(host_device_socket::<accessor_name>);
//   The kernel then uses the socket API (api/socket_api.h) on the interface.
//   A kernel that uses an H2DSocket must also match the declared H2DMode: in DEVICE_PULL mode, the kernel reads each
//   page from host memory.
//
// ============================================================================

// A name identifying a HostDeviceSocketParameter within a ProgramSpec.
using HostDeviceSocketParamName = ttsl::StrongType<std::string, struct HostDeviceSocketParamNameTag>;

struct HostDeviceSocketParameter {
    // An H2DSocket in the given H2DMode.
    struct H2D {
        distributed::H2DMode mode;
    };

    // A D2HSocket.
    struct D2H {};

    // Socket identifier: used to reference this host-device socket within the ProgramSpec
    HostDeviceSocketParamName unique_id;

    // The type of socket that the kernel is written for. Each socket supplied for this parameter must be of this type.
    std::variant<H2D, D2H> type;
};

}  // namespace tt::tt_metal::experimental
