// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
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
};

// This host's inter-domain ports on the fabric `mesh_device` runs on.
std::vector<InterDomainPort> get_inter_domain_ports(const tt::tt_metal::distributed::MeshDevice& mesh_device);

uint64_t get_inter_domain_port_asic(const InterDomainPort& port);

InterDomainMetadata get_inter_domain_metadata(const InterDomainPort& port, uint32_t domain_id);

// Reads the control block in one L1 transfer. Fields can change during the read. During CONNECT, peer_domain_id
// identifies the attempted peer. Throws std::runtime_error if inter-domain fabric is disabled.
InterDomainRouterControl get_inter_domain_control(const InterDomainPort& port);

// Packets the sender could not split to fit the peer's slots since its last connect attempt.
uint32_t get_inter_domain_oversized_drops(const InterDomainPort& port);

// Connect and disconnect calls on the same port must not overlap.
// Both hosts must confirm success before sending. If only one connects, disconnect that end.
// Requires a live router in DRAIN, a timeout of 1 to 2^32 - 1 ms, matching layout fingerprints and no pending request.
// A failed precondition throws std::runtime_error without modifying the port.
// Both routers must finish initialization before either host calls. The application supplies the same nonzero
// connection_id on both ends of the link, fresh for every attempt including retries and relaunches.
// Before connecting, wait for all sends on the port's chip to finish. A worker may stay open if it has
// recovered every credit and cannot publish again until both hosts confirm success. Packets published
// after the last drain pass can reach the new peer.
//
// On timeout, requests ABORT and waits up to 5 s. Without acknowledgment, throws std::runtime_error with the
// outcome unresolved. After acknowledgment, SERVICE_TRAFFIC means success even after ABORT. In DRAIN, the call
// restores the previous peer ID and throws std::runtime_error: among others, when the peer's receiver has too few
// slots for the pieces of one of this router's packets and the slots its senders keep free. Success enables any
// auxiliary split.
void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    uint32_t connection_id,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Requires a live router. Disables any auxiliary split and returns in DRAIN with no pending request.
// An idle port needs no command. Otherwise waits up to `timeout` for the peer's marker unless `force` is set.
// On timeout, forces disconnect and throws std::runtime_error if the router has not reached DRAIN within 5 s.
//
// Link reset preserves worker connections and returns outstanding credits. In DRAIN, the router discards
// packets from workers and forwarding channels, returns their credits and counts them in sender_drained_packets.
// Stop producers before a graceful disconnect.
void disconnect_inter_domain(
    const InterDomainPort& port, bool force = false, std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Read on device with WorkerToFabricEdmSender::build_from_args.
void append_inter_domain_connection_rt_args(
    const InterDomainPort& port,
    tt::tt_metal::Program& program,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& rt_args);

}  // namespace tt::tt_fabric::internal
