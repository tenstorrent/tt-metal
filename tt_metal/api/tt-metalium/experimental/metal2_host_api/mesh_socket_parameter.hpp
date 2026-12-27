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
//
// Unlike Program-local resources (like DFBs and semaphores), a MeshSocket is a user-managed
// resource. Its lifetime is not bound to the Program, and its state is kept across Program
// executions.
//
// A MeshSocketParameter declares that a Program uses a MeshSocket. The MeshSocket object is
// supplied at Program execution time, via AdvancedProgramRunArgs::mesh_socket_args.
// A different MeshSocket may be supplied for each Program execution; switching MeshSockets
// does not recompile the kernels.
//
// KERNEL ACCESS: A data-movement kernel binds the parameter via
//   KernelAdvancedOptions::mesh_socket_bindings. The kernel code looks like:
//     SocketSenderInterface sender = create_sender_socket_interface(mesh_socket::<accessor_name>);
//     SocketReceiverInterface receiver = create_receiver_socket_interface(mesh_socket::<accessor_name>);
//   The kernel then uses the socket API (api/socket_api.h) on the interface.
//
// ============================================================================

// A name identifying a MeshSocketParameter within a ProgramSpec.
using MeshSocketParamName = ttsl::StrongType<std::string, struct MeshSocketParamNameTag>;

struct MeshSocketParameter {
    // MeshSocket identifier: used to reference this MeshSocket within the ProgramSpec
    MeshSocketParamName unique_id;
};

}  // namespace tt::tt_metal::experimental
