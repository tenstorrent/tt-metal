// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

// One part of the manifest refers to a router or a sender channel elsewhere by its path, e.g. "M0/C7/E0": its mesh,
// chip and router keys (fabric_manifest_names.hpp). The writer writes each path below and the reader parses it back,
// so each pair must stay inverses.
namespace tt::tt_fabric::manifest {

// Paths: the reference strings stored as values in the manifest. A router's is its mesh, chip and router keys, e.g.
// "M0/C7/E0"; a chip's is the first two of those, e.g. "M0/C7"; a sender channel's is its router's path, then
// channels/senders/vc<v>/ch<c>, e.g. "M0/C7/N0/channels/senders/vc0/ch1". Each parse_ function reads back what the
// matching function above it writes.
std::string router_path(const RouterRef& router);
std::string chip_path(FabricNodeId node);
RouterRef parse_router_path(std::string_view path);
std::string sender_channel_path(const SenderChannelRef& channel);
SenderChannelRef parse_sender_channel_path(std::string_view path);

// Pointers: the JSON pointer text of where a chip's or a router's node sits in the manifest document, e.g.
// "/meshes/M0/chips/C7" and "/meshes/M0/chips/C7/local/routers/E0". Validation errors name their location with these.
std::string chip_node_pointer(FabricNodeId node);
std::string router_node_pointer(const RouterRef& router);

}  // namespace tt::tt_fabric::manifest
