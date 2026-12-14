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
// A MeshSocketParameter declares that a Program uses one endpoint (sender or receiver)
// of a MeshSocket.
//
// The MeshSocket is a user-managed resource whose lifetime is not bound to the Program.
// The ProgramSpec names the parameter in ProgramAdvancedOptions::mesh_socket_parameters;
// the actual MeshSocket object is supplied at execution time via
// AdvancedProgramRunArgs::mesh_socket_args.
//
// KERNEL ACCESS: A data-movement kernel binds a socket via
//   KernelAdvancedOptions::mesh_socket_bindings and builds the socket interface from the
//   emitted token, with the function that matches the endpoint of the supplied socket:
//     SocketSenderInterface sender = create_sender_socket_interface(mesh_socket::<accessor_name>);
//     SocketReceiverInterface receiver = create_receiver_socket_interface(mesh_socket::<accessor_name>);
//   The kernel then uses the socket API (api/socket_api.h) as with an interface built
//   from a config address: it sets the page size, moves the data, and notifies the peer.
//
// ============================================================================

// A name identifying a MeshSocketParameter within a ProgramSpec.
using MeshSocketParamName = ttsl::StrongType<std::string, struct MeshSocketParamNameTag>;

struct MeshSocketParameter {
    // MeshSocket identifier: used to reference this MeshSocket within the ProgramSpec
    MeshSocketParamName unique_id;
};

}  // namespace tt::tt_metal::experimental
