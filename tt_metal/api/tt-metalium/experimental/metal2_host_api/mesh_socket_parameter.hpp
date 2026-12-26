// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>

#include <tt_stl/strong_type.hpp>

namespace tt::tt_metal::experimental {

// ============================================================================
//  MeshSocketParameter API
// ============================================================================
//
// A MeshSocket (tt-metalium/experimental/sockets/mesh_socket.hpp) is one end of a point-to-point
// streaming FIFO channel that carries data between nodes of the same or different MeshDevices.
// A host socket is the same type of channel between the host and one node:
//   - H2DSocket (tt-metalium/experimental/sockets/h2d_socket.hpp) carries data from the host to a node.
//   - D2HSocket (tt-metalium/experimental/sockets/d2h_socket.hpp) carries data from a node to the host.
//
// Unlike Program-local resources (like DFBs and semaphores), a socket is a user-managed
// resource. Its lifetime is not bound to the Program, and its state is kept across Program
// executions.
//
// A MeshSocketParameter declares that a Program uses a MeshSocket, an H2DSocket or a D2HSocket.
// The socket object is supplied at Program execution time, via AdvancedProgramRunArgs::mesh_socket_args.
// A different socket may be supplied for each Program execution; switching sockets
// does not recompile the kernels.
//
// KERNEL ACCESS: A data-movement kernel binds the parameter via
//   KernelAdvancedOptions::mesh_socket_bindings. The kernel code looks like:
//     SocketSenderInterface sender = create_sender_socket_interface(mesh_socket::<accessor_name>);
//     SocketReceiverInterface receiver = create_receiver_socket_interface(mesh_socket::<accessor_name>);
//   The sender interface is for a sender MeshSocket or a D2HSocket. The receiver interface is for a receiver
//   MeshSocket or an H2DSocket. The kernel must build the interface that matches the supplied socket.
//   A kernel that uses an H2DSocket must also match its H2DMode: in DEVICE_PULL mode, the kernel reads each page
//   from host memory.
//   The kernel then uses the socket API (api/socket_api.h) on the interface.
//
// ============================================================================

// A name identifying a MeshSocketParameter within a ProgramSpec.
using MeshSocketParamName = ttsl::StrongType<std::string, struct MeshSocketParamNameTag>;

struct MeshSocketParameter {
    // Socket identifier: used to reference this socket within the ProgramSpec
    MeshSocketParamName unique_id;
};

}  // namespace tt::tt_metal::experimental
