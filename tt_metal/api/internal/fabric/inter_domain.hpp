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
    uint32_t max_packet_size_bytes = 0;
    uint32_t layout_fingerprint = 0;
    uint32_t completion_region_base = 0;
    uint32_t assigned_domain_credit_slot = 0;
    uint32_t flows_per_domain = 0;
};

// This host's inter-domain ports on the fabric `mesh_device` runs on.
std::vector<InterDomainPort> get_inter_domain_ports(const tt::tt_metal::distributed::MeshDevice& mesh_device);

uint64_t get_inter_domain_port_asic(const InterDomainPort& port);

InterDomainMetadata get_inter_domain_metadata(const InterDomainPort& port, uint32_t domain_id);

// Reads the control block in one L1 transfer. Fields can change during the read. During CONNECT, peer_domain_id
// identifies the attempted peer. Throws std::runtime_error if inter-domain fabric is disabled.
InterDomainRouterControl get_inter_domain_control(const InterDomainPort& port);

// Both hosts must connect. Serialize commands on this port. Throws std::runtime_error before writing if the port
// has no live router, the layout fingerprints differ, the router is outside DRAIN, a request or drain wave is
// pending, or drop counts have changed since confirmation. For changed counts, repeat cleanup for the peer ID
// in the control block. The receiver can count additional drops during the handshake.
//
// Waits for CONNECT acknowledgment for `timeout`, then requests ABORT on timeout and waits up to 5 s for its
// acknowledgment. If ABORT times out, throws with the outcome unresolved. After acknowledgment, DRAIN restores
// the previous peer ID and throws. SERVICE_TRAFFIC clears any drain wave and enables splitting onto an auxiliary
// router, even if CONNECT raced with ABORT.
//
// A peer can abort after sending its flag. Check both results before sending traffic and clean up the other end
// if either connection fails.
void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Serialize commands on this port. Throws std::runtime_error before writing if the router is absent or the link
// is down. Disables splitting onto an auxiliary router even if it is already idle in DRAIN.
//
// Returns once the router is in DRAIN with no pending request. A router leaving service normally exchanges
// disconnect markers. A router outside service can acknowledge without that exchange, including when DISCONNECT
// interrupts CONNECT after the peer has received a flag.
//
// If the router is still undrained on the final read after `timeout`, throws std::runtime_error without forcing
// a disconnect. A late marker can complete the disconnect. Use force_disconnect_inter_domain_peer for a failed
// peer.
void disconnect_inter_domain(const InterDomainPort& port, std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Use the full mesh and serialize commands on the affected ports. Cleanup scans all live routers in the mesh's
// fabric context, including those outside a submesh view, but uses mesh_device.num_devices() as the marker target.
// For routers naming `peer_domain_id`, it forces unfinished requests and non-DRAIN states back to DRAIN, resumes
// pending waves and starts a new wave if confirmed drop counts changed. It disables splitting onto affected
// auxiliary routers. Packets already in the owner's receive relay are excluded from the drain.
//
// Each new wave starts with one count for the exit chip. Other chips' counts must be supplied separately.
// Returns the ports forced or checked for marker completion, or an empty vector if no work was needed.
// Each forced router gets its own `timeout`. A timeout throws std::runtime_error and stops the scan at that port.
// The marker waits share a separate `timeout`. Cleanup records the drop counts for completed waves and throws
// std::runtime_error listing timed-out ports. A retry reuses pending waves.
std::vector<InterDomainPort> force_disconnect_inter_domain_peer(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Read on device with WorkerToFabricEdmSender::build_from_args.
void append_inter_domain_connection_rt_args(
    const InterDomainPort& port,
    tt::tt_metal::Program& program,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& rt_args);

}  // namespace tt::tt_fabric::internal
