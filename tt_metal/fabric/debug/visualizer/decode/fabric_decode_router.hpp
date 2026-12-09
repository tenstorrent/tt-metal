// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The router stage: one router decoded from its capture in one walk of its regions. Each region is read as its type,
// written as its `decoded`, counted in the router's coverage, and checked for the findings a region can have. Then the
// router's analyses: activity, directions, handshakes, code profiling timers, telemetry statistics and header slots.

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_reflect.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_activity.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_findings.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_packet_path.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_router_analysis.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_routing.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_uncredited_at_peer.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

// What decode adds to the manifest's nodes. Each member is a key of the node, under the member's name, and placing one
// (make_decoded_json) puts its members on the node.

// A region's value, on its region node and on each arch area of a router's l1_areas.
struct RegionNodeValue {
    // make_decoded_region_json's.
    json decoded;
};

// A node's analysis: a region's, a channel's or a chip's.
template <typename Analysis>
struct NodeAnalysis {
    Analysis analysis;
};

// One region's value, and where it goes below its router's node.
struct DecodedRegion {
    // for_each_router_region's path, such as "fields/erisc0/edm_status".
    std::string path;
    RegionNodeValue value;
};

// One arch area's value on one router core. The decoded file gives each router an l1_areas node, at the arch block's
// keys, for it.
struct DecodedArchArea {
    // for_each_arch_area's name, such as "heartbeat".
    std::string name;
    RegionNodeValue value;
};

// The router's analysis: what decode concludes about the router as a whole. Each member is a block of its node's
// analysis, under the member's name.
struct RouterAnalysis {
    CaptureCoverage capture;
    // Null when capture read nothing of the router. A router whose full read failed has one from its rounds.
    std::optional<RouterActivityVerdict> activity;
    // Null in 1D.
    std::optional<std::vector<VcDirections>> directions;
    // Which of its chip's routing table copies holds the router's table, from the rank's routing analysis. Null when
    // the router has no full read of its table.
    std::optional<RouterRoutingTable> routing_table;
};

// A sender channel's analysis. Each member is a block of its node's analysis, under the member's name.
struct SenderChannelAnalysis {
    // From the rank's uncredited at peer analysis. Null where the channel isn't fed by a sibling of this rank, or it
    // has none.
    std::optional<UncreditedAtPeer> uncredited_at_peer;
};

// What decode adds to a router's node: its copy of the arch areas, and its analysis.
struct RouterNodeAdditions {
    // The arch block's l1_areas, each area with the router's own value.
    json l1_areas;
    RouterAnalysis analysis;
};
static_assert(
    visualizer::get_member_name<&RouterNodeAdditions::l1_areas>() ==
        visualizer::get_member_name<&manifest::Arch::l1_areas>(),
    "A router's l1_areas has the arch block's key, which make_arch_area_path builds the areas' paths from");

// One router, decoded: only its own results. What needs other routers too is the rank's (DecodedRank).
struct DecodedRouter {
    manifest::RouterRef ref;
    // Such as "M0/C7/E0".
    std::string path;
    // The router's manifest entry, in the facts the rank was decoded from.
    const manifest::Router* router = nullptr;
    // In for_each_router_region's order.
    std::vector<DecodedRegion> regions;
    // In for_each_arch_area's order.
    std::vector<DecodedArchArea> arch_areas;
    // decode_router fills all but routing_table, which decode_rank fills once the rank's routing analysis has run.
    RouterAnalysis analysis;
    // Each sender channel's analysis, by VC, then channel, as the router's manifest entry has them. decode_rank fills
    // each uncredited_at_peer once the rank's analysis has run.
    std::vector<std::vector<SenderChannelAnalysis>> sender_channel_analyses;
    // Each ERISC's handshake whose region capture read in full.
    std::vector<EriscHandshake> handshakes;
    // Each ERISC's code profiling timers that are on, where it has a code_profiling region.
    std::vector<EriscCodeProfilingTimers> code_profiling_timers;
    // Which telemetry statistics the router's ERISCs write.
    TelemetryAnalysis telemetry;
    // Each ring buffer's slots that capture read in full: whether each was written, and its packet's path.
    std::vector<RingBufferHeaderSlots> header_slots;
    // What decode found about the router: what capture recorded, then its regions', then its directions'. decode_rank
    // moves them into the rank's findings.
    std::vector<Finding> findings;
};

// Decodes one router from its capture: every region's and arch area's `decoded`, its coverage, its analyses, and its
// findings. `rank` is the rank the capture's router is from.
DecodedRouter decode_router(const RouterCapture& capture, const RankContext& rank);

}  // namespace tt::tt_fabric::decode
