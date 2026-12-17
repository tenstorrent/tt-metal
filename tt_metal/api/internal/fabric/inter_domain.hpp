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

// Connect, disconnect and cleanup calls on the same port must not overlap.
// Both hosts must confirm success before sending. If only one connects, clean up that end.
// Requires a live router in DRAIN, a timeout of 1 to 2^32 - 1 ms, matching layout fingerprints and no pending request.
// A failed precondition throws std::runtime_error without modifying the port.
// An existing drain wave requires all markers and recorded drop counts. Repeat cleanup for the recorded peer
// if the router has since dropped more packets from workers, forwarding channels or the cable.
// Before connecting, wait for senders on the port's chip to finish. Packets published after the last drain
// pass can reach the new peer.
//
// On timeout, requests ABORT and waits up to 5 s. Without acknowledgment, throws std::runtime_error with the
// outcome unresolved. After acknowledgment, SERVICE_TRAFFIC means success even after ABORT. In DRAIN, the call
// restores the previous peer ID and throws std::runtime_error. Success clears the wave and enables any auxiliary split.
void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Requires a live router. Disables any auxiliary split and returns in DRAIN with no pending request.
// An idle port needs no command. The timeout must be 1 to 2^32 - 1 ms. A failed precondition throws
// std::runtime_error without modifying the port.
//
// A graceful disconnect from service requires the peer's marker within `timeout`, which the router times. Without it
// the router enters NOTIFY_HOST, which a late marker does not leave, and the call throws std::runtime_error naming that
// state, without forcing a disconnect. A router already waiting for a marker restarts its wait with `timeout`; one in
// NOTIFY_HOST stays there and the call throws the same error. A router that has not finished the request 5 s after
// `timeout` makes the call throw std::runtime_error with the outcome unresolved. For a failed peer, or to leave
// NOTIFY_HOST, use force_disconnect_inter_domain_peer.
//
// Link reset preserves worker connections and returns outstanding credits. In DRAIN, the router discards
// packets from workers and forwarding channels, returns their credits and counts them in sender_drained_packets.
// Stop producers before a graceful disconnect. Call stop_inter_domain_requests for each handler and wait for
// already accepted requests to finish.
void disconnect_inter_domain(const InterDomainPort& port, std::chrono::milliseconds timeout = std::chrono::seconds(30));

// A core that runs the inter-domain request handler, and its InterDomainExitTable.
struct InterDomainRequestHandler {
    FabricNodeId node{MeshId{0}, 0};
    tt::tt_metal::CoreCoord virtual_core;
    // Where the host reads and writes the table on that core: nonzero and 16-byte aligned, any NoC offset of the core
    // included; a call given another address throws std::runtime_error. The caller zeroes the table before the
    // handler first runs and keeps it allocated while a call can name it.
    uint64_t table_addr = 0;
};

// The handler's table, in one L1 read: its entries and its counts of accepted and rejected requests. The counts
// can move during the read. Throws std::runtime_error when inter-domain fabric is off.
InterDomainExitTable get_inter_domain_exit_table(
    const tt::tt_metal::distributed::MeshDevice& mesh_device, const InterDomainRequestHandler& handler);

// Opens `port` as the exit toward its connected domain on each of `handlers`: a request the handler looks up after
// the call is accepted and leaves by `port`. Loads the entry, or reopens it after a stop; an entry the handler
// already holds for that domain is replaced. First it closes, as stop_inter_domain_requests does, every other open
// entry whose exit is `port` (its chip and cable direction), so a request for a domain the port served before is
// rejected. A sender that already holds a connection to another port's router keeps
// sending on that connection, so replace an entry only while no such sender runs. Call it once both hosts have
// confirmed the connect.
// Requires a live router in SERVICE_TRAFFIC with no unfinished request, and a free entry in every table; a failed
// precondition throws std::runtime_error with no table written. One block read, then one table read, one flushed
// write per entry closed and at most two more flushed writes per handler; does not wait on a handler. Serialize the
// calls that name one handler.
void set_inter_domain_exit(const InterDomainPort& port, std::span<const InterDomainRequestHandler> handlers);

// Stops new requests toward `peer_domain_id` on each of `handlers`: clears its exit for that domain, so the next
// request it looks up is rejected and counted. A request already past its lookup is sent whole; the call does not
// wait for it. A handler with no exit for that domain is left untouched, so a repeated call writes nothing.
// A handler not named keeps its exit. One table read and one flushed 4-byte write per open entry for that domain
// (one, when only set_inter_domain_exit loads the table). Throws std::runtime_error when inter-domain fabric is off.
// Serialize the calls that name one handler.
void stop_inter_domain_requests(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::span<const InterDomainRequestHandler> handlers);

// Use the root mesh device of all of this process's chips: port discovery covers the fabric context and the marker
// target counts the mesh device's chips.
// A submesh (a mesh device with a parent, unit meshes included) throws std::runtime_error before any port changes.
// Serialize commands on the affected ports. Cleanup returns the ports that required a forced disconnect or drain
// confirmation for `peer_domain_id`. It disables splitting onto affected auxiliary routers. The drain excludes
// packets already in the owner's receive relay.
// Confirmation covers outbound traffic. Incoming writes already forwarded beyond the receiver can still land.
// Success alone does not establish that their destination buffers or completion counters are safe to reuse.
//
// Each wave requires one count per chip. The host supplies the exit chip's count only. A retry resumes pending
// waves and confirms a wave whose markers arrived after the previous call stopped waiting. Drops after confirmation
// require a new wave.
//
// A sender on a forced port's own chip keeps its connection and is credited for every slot it had in flight or
// waiting, so it runs on; the router drops and counts what it sends after. A confirmed wave does not show that such a
// sender finished: the caller waits for every one before it treats the drain as confirmed.
//
// Each forced router gets its own `timeout`, 1 to 2^32 - 1 ms; any other value throws std::runtime_error before any
// handler or port changes. A timeout throws std::runtime_error and stops the scan at that port.
// Marker waits share a separate `timeout`. Completed waves retain their recorded counts when cleanup throws
// std::runtime_error listing ports with missing markers.
//
// Stops new requests toward the peer on `handlers` (stop_inter_domain_requests) before it touches a router; a handler
// not named is not stopped.
std::vector<InterDomainPort> force_disconnect_inter_domain_peer(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::chrono::milliseconds timeout = std::chrono::seconds(30),
    std::span<const InterDomainRequestHandler> handlers = {});

// Where one chip's drain marker for `port`'s wave is written. Fixed for the life of the fabric.
struct InterDomainDrainMarker {
    FabricNodeId exit_node{MeshId{0}, 0};  // the port's chip: the marker's fabric destination
    tt::tt_metal::CoreCoord router_core;   // the port's router on that chip, virtual NoC coordinates
    uint32_t payload_addr = 0;             // 16 bytes of any value are written here
    uint32_t count_addr = 0;               // then this 32-bit counter is incremented by 1 over the NoC
};

// The marker of `port`. A chip other than `exit_node` posts it as one fused write and flushed atomic increment,
// routed to `exit_node` for local delivery (not out the cable), on the connection and routing plane its requests
// toward `port` use, after its last such request and only while the port's wave is pending. One per chip per wave:
// a count above the target makes the cleanup and connect calls throw. The exit chip posts none; the cleanup counts
// it. Reads no device memory. Throws std::runtime_error when inter-domain fabric is off or the port has no router.
InterDomainDrainMarker get_inter_domain_drain_marker(const InterDomainPort& port);

// Read on device with WorkerToFabricEdmSender::build_from_args.
void append_inter_domain_connection_rt_args(
    const InterDomainPort& port,
    tt::tt_metal::Program& program,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& rt_args);

}  // namespace tt::tt_fabric::internal
