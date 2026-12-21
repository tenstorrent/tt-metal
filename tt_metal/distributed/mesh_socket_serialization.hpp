// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "tt_metal/distributed/mesh_socket_utils.hpp"

namespace tt::tt_metal::distributed {
namespace flatbuffer {
enum class SocketCoreType : uint8_t;
}  // namespace flatbuffer

// A socket endpoint's core type in a descriptor, and back.
flatbuffer::SocketCoreType to_socket_core_type(CoreType core_type);
CoreType from_socket_core_type(flatbuffer::SocketCoreType core_type);

// Utility functions to serialize and deserialize SocketPeerDescriptor to/from bytes.
std::vector<uint8_t> serialize_to_bytes(const SocketPeerDescriptor& socket_peer_desc);
SocketPeerDescriptor deserialize_from_bytes(const std::vector<uint8_t>& data);

}  // namespace tt::tt_metal::distributed
