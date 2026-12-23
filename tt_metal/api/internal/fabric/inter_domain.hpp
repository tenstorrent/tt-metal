// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <hostdevcommon/fabric_common.h>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>

namespace tt::tt_metal::distributed {
class MeshDevice;
}  // namespace tt::tt_metal::distributed

namespace tt::tt_fabric::internal {

struct InterDomainPort {
    FabricNodeId node{MeshId{0}, 0};
    chan_id_t eth_chan = 0;
    RoutingDirection direction = RoutingDirection::N;
    uint32_t plane = 0;
    bool link_trained = true;
    bool has_router = true;
    uint64_t peer_asic = 0;
    chan_id_t peer_chan = 0;
    int context = 0;
    // its chip has a domain router on its plane (else an aux router: more live links than the domain has planes)
    bool owns_plane = true;
    // an aux router that takes a split: the eth channel of the same-side router owning a plane that splits onto it
    std::optional<chan_id_t> split_owner_chan;
};

// What two peers swap before they connect.
struct InterDomainMetadata {
    uint32_t domain_id = 0;
    uint32_t vc2_receiver_channel_addr = 0;
    uint32_t vc2_receiver_channel_slots = 0;
    // A router channel slot, header included. The two domains' may differ (their headers may not): a router sends a
    // unicast write too large for its peer's slots, fused with an atomic increment or not, as several; it drops any
    // other packet too large and warns of it at disconnect.
    uint32_t max_packet_size_bytes = 0;
    uint32_t layout_fingerprint = 0;
    uint32_t completion_region_base = 0;
    uint32_t assigned_domain_credit_slot = 0;
    uint32_t flows_per_domain = 0;
    uint32_t completion_core_x = 0;
    uint32_t completion_core_y = 0;
    // The stream register a sender bumps to tell the VC2 receiver above that a packet arrived, and the Ethernet
    // endpoint (ASIC, channel) the record describes
    uint32_t vc2_receiver_register = 0;
    uint32_t endpoint_chan = 0;
    uint64_t endpoint_asic = 0;
};

// What a router checks its peer's record against before connecting
struct InterDomainLocalEnd {
    uint32_t register_bumped = 0;  // the register this router's device bumps on its peer's VC2 receiver
    uint64_t peer_asic = 0;        // the port's peer; 0: unknown, not checked
    uint32_t peer_chan = 0;
};

// Why a peer's record cannot be connected to (empty: it can):
//   - it describes another endpoint than this port's peer;
//   - its VC2 receiver has no storage, or a ring the device's progress word cannot hold at the peer's slot size
//     (inter_domain_peer::encodable);
//   - its receiver counts packets on another register than this router bumps: the link would stall silently.
std::vector<std::string> inter_domain_peer_problems(const InterDomainLocalEnd& local, const InterDomainMetadata& peer);

// This host's inter-domain ports on the fabric `mesh_device` runs on.
std::vector<InterDomainPort> get_inter_domain_ports(const tt::tt_metal::distributed::MeshDevice& mesh_device);

uint64_t get_inter_domain_port_asic(const InterDomainPort& port);

InterDomainMetadata get_inter_domain_metadata(const InterDomainPort& port, uint32_t domain_id);

InterDomainState get_inter_domain_state(const InterDomainPort& port);

// The packets too large for the peer's slots the router dropped since its last connect.
uint32_t get_inter_domain_oversized_drops(const InterDomainPort& port);

// Both sides must connect. Throws on a failed connect, leaving the router in DRAIN: among others, when the peer's
// receiver has too few slots for the pieces of one of this router's packets and the slots its senders keep free.
void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Waits for the peer's disconnect unless `force` or past the timeout. Returns with the router in DRAIN.
void disconnect_inter_domain(
    const InterDomainPort& port, bool force = false, std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Read on device with WorkerToFabricEdmSender::build_from_args.
void append_inter_domain_connection_rt_args(
    const InterDomainPort& port,
    tt::tt_metal::Program& program,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& rt_args);

}  // namespace tt::tt_fabric::internal
