// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

// One part of the manifest refers to a router or a sender channel elsewhere by its path, e.g. "M0/C7/E0": its mesh,
// chip and router keys (fabric_manifest_names.hpp). The writer writes each path below and the reader parses it back,
// so each pair must stay inverses. A path's fixed parts, such as "vcs" and "senders", are the model's member names
// (visualizer::get_member_name), so they're the keys the serializer writes those members under.
namespace tt::tt_fabric::manifest {

// The key of every typed fields block: the member name a router's, a VC's, a sender or receiver channel's, and an
// edge's `fields` share. Region paths find the blocks by it.
inline constexpr std::string_view k_fields_member_name = visualizer::get_member_name<&Router::fields>();
static_assert(
    visualizer::get_member_name<&RouterVc::fields>() == k_fields_member_name &&
        visualizer::get_member_name<&SenderChannel::fields>() == k_fields_member_name &&
        visualizer::get_member_name<&ReceiverChannel::fields>() == k_fields_member_name &&
        visualizer::get_member_name<&DownstreamEdge::fields>() == k_fields_member_name,
    "Every fields block has the same key, which region paths find it by");

// Paths: the reference strings stored as values in the manifest. A router's is its mesh, chip and router keys, e.g.
// "M0/C7/E0"; a chip's is the first two of those, e.g. "M0/C7"; a sender channel's is its router's path, then
// vcs/vc<v>/senders/ch<c>, e.g. "M0/C7/N0/vcs/vc0/senders/ch1". Each parse_ function reads back what the matching
// function above it writes.
std::string router_path(const RouterRef& router);
std::string chip_path(FabricNodeId node);
FabricNodeId parse_chip_path(std::string_view path);
RouterRef parse_router_path(std::string_view path);
std::string sender_channel_path(const SenderChannelRef& channel);
SenderChannelRef parse_sender_channel_path(std::string_view path);

// Pointers: the JSON pointer text of where a chip's or a router's node sits in the manifest document, e.g.
// "/meshes/M0/chips/C7" and "/meshes/M0/chips/C7/local/routers/E0". Validation errors name their location with these.
std::string chip_node_pointer(FabricNodeId node);
std::string router_node_pointer(const RouterRef& router);

// Region paths: where for_each_router_region (fabric_manifest_regions.hpp) puts each region of a router, below the
// router without a leading slash, e.g. "vcs/vc0/senders/ch1/ring_buffer" or "fields/erisc0/edm_status". Each format_
// function writes one part of a region path, and the find_ function beside it reads that part back from a whole region
// path, or gives null when the path has no such part.

// "vcs/vc<v>", which starts the path of every region owned by VC `vc` (its channels, edges, and VC fields).
std::string format_vc_region_path(uint32_t vc);
std::optional<uint32_t> find_region_path_vc(std::string_view path);

// A sender or receiver channel of a router, as its region paths name it.
struct RegionPathChannel {
    bool is_receiver = false;
    uint32_t vc = 0;
    uint32_t channel = 0;

    bool operator==(const RegionPathChannel&) const = default;
};

// "vcs/vc<v>/senders/ch<c>" or "vcs/vc<v>/receivers/ch<c>", which starts the path of each region in the channel.
std::string format_channel_region_path(const RegionPathChannel& channel);
std::optional<RegionPathChannel> find_region_path_channel(std::string_view path);

// An intra-chip downstream edge of a router, as its region paths name it: its VC and the kernel's EDGE_<n>.
struct RegionPathEdge {
    uint32_t vc = 0;
    uint32_t number = 0;

    bool operator==(const RegionPathEdge&) const = default;
};

// "vcs/vc<v>/intra_chip_downstream_edges/edge<n>", which starts the path of each region in the edge.
std::string format_edge_region_path(const RegionPathEdge& edge);
std::optional<RegionPathEdge> find_region_path_edge(std::string_view path);

// A member of one ERISC's typed fields: "<owner_path>/fields/erisc<N>/<member>", where `owner_path` is the VC's,
// channel's, or edge's path, or empty for the router's own fields, which gives "fields/erisc<N>/<member>".
// find_region_path_erisc gives back the ERISC.
std::string format_fields_member_region_path(std::string_view owner_path, size_t erisc, std::string_view member);
std::optional<uint32_t> find_region_path_erisc(std::string_view path);

}  // namespace tt::tt_fabric::manifest
