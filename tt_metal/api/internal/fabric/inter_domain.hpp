// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <span>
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

// Connect and disconnect calls on the same port must not overlap.
// Both hosts must confirm success before sending. If only one connects, disconnect that end.
// Requires a live router in DRAIN, a timeout of 1 to 2^32 - 1 ms, matching layout fingerprints and no pending request.
// A failed precondition throws std::runtime_error without modifying the port.
// Before connecting, wait for senders on the port's chip to finish. Packets published after the last drain
// pass can reach the new peer.
//
// On timeout, requests ABORT and waits up to 5 s. Without acknowledgment, throws std::runtime_error with the
// outcome unresolved. After acknowledgment, SERVICE_TRAFFIC means success even after ABORT. In DRAIN, the call
// restores the previous peer ID and throws std::runtime_error. Success enables any auxiliary split.
void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Requires a live router. Disables any auxiliary split and returns in DRAIN with no pending request.
// An idle port needs no command. Otherwise waits up to `timeout` for the peer's marker unless `force` is set.
// On timeout, forces disconnect and throws std::runtime_error if the router has not reached DRAIN within 5 s.
//
// Link reset preserves worker connections and returns outstanding credits. In DRAIN, the router discards
// packets from workers and forwarding channels, returns their credits and counts them in sender_drained_packets.
// Stop producers before a graceful disconnect. Call stop_inter_domain_requests for each handler and wait for
// already accepted requests to finish.
void disconnect_inter_domain(
    const InterDomainPort& port, bool force = false, std::chrono::milliseconds timeout = std::chrono::seconds(30));

// A core that runs the inter-domain request handler, and its InterDomainRequestGate.
struct InterDomainRequestHandler {
    FabricNodeId node{MeshId{0}, 0};
    tt::tt_metal::CoreCoord virtual_core;
    // Where the host reads and writes the gate on that core: nonzero and 16-byte aligned, any NoC offset of the core
    // included; a call given another address throws std::runtime_error. The caller zeroes the gate before the
    // handler first runs and keeps it allocated while a call can name it.
    uint64_t gate_addr = 0;
};

// The handler's gate, in one L1 read: its entries and its counts of accepted and rejected requests. The counts
// can move during the read. Throws std::runtime_error when inter-domain fabric is off.
InterDomainRequestGate get_inter_domain_request_gate(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, const InterDomainRequestHandler& handler);

// Allows new requests toward `peer_domain_id` on each of `handlers`: a request the handler looks up after the call
// is accepted. A handler already open toward that domain is left untouched, so a repeated call writes nothing.
// The gate follows no port's state: a handler stays open toward the domain across a disconnect and a reconnect,
// until stop_inter_domain_requests names it, and a request it accepts while its exit's router is in DRAIN is
// discarded there and counted in sender_drained_packets.
// A handler is open toward at most INTER_DOMAIN_GATE_ENTRIES domains at once; one more throws std::runtime_error
// with no gate written. One gate read and at most two flushed 4-byte writes per handler; does not wait on a
// handler. Throws std::runtime_error when inter-domain fabric is off. Serialize the calls that name one handler.
void allow_inter_domain_requests(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::span<const InterDomainRequestHandler> handlers);

// Stops new requests toward `peer_domain_id` on each of `handlers`: closes its entry for that domain, so the next
// request it looks up is rejected and counted. A request already past its lookup is sent whole; the call does not
// wait for it. A handler not open toward that domain is left untouched, so a repeated call writes nothing.
// A handler not named stays open. One gate read per handler and one flushed 4-byte write per handler open toward
// that domain. Throws std::runtime_error when inter-domain fabric is off. Serialize the calls that name one handler.
void stop_inter_domain_requests(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::span<const InterDomainRequestHandler> handlers);

// Read on device with WorkerToFabricEdmSender::build_from_args.
void append_inter_domain_connection_rt_args(
    const InterDomainPort& port,
    tt::tt_metal::Program& program,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& rt_args);

}  // namespace tt::tt_fabric::internal
