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
// Poll while traffic is active, including while waiting for work to finish. A nonzero invalid_source_fault is
// the first invalid source channel from the peer. Service stops without crediting that slot. Coordinate cleanup
// on both hosts to release outstanding sends. The fault remains readable through DRAIN and clears at the next
// connect attempt's receiver handoff.
InterDomainRouterControl get_inter_domain_control(const InterDomainPort& port);

// Packets the sender could not split to fit the peer's slots since its last connect attempt.
uint32_t get_inter_domain_oversized_drops(const InterDomainPort& port);

// Connect, disconnect and cleanup calls on the same port must not overlap.
// Both hosts must confirm success before sending. If only one connects, clean up that end.
// Requires a live router in DRAIN, a timeout of 1 to 2^32 - 1 ms, matching layout fingerprints and no pending request.
// A failed precondition throws std::runtime_error without modifying the port.
// Both routers must finish initialization before either host calls. The application supplies the same nonzero
// connection_id on both ends of the link, fresh for every attempt including retries and relaunches.
// An existing drain wave requires all markers and recorded drop counts. Repeat cleanup for the recorded peer
// if the router has since dropped more packets from workers, forwarding channels or the cable.
// Before connecting, wait for all sends on the port's chip to finish. A worker may stay open if it has
// recovered every credit and cannot publish again until both hosts confirm success. Packets published
// after the last drain pass can reach the new peer.
//
// On timeout, requests ABORT and waits up to 5 s. Without acknowledgment, throws std::runtime_error with the
// outcome unresolved. After acknowledgment, SERVICE_TRAFFIC means success even after ABORT. In DRAIN, the call
// restores the previous peer ID and throws std::runtime_error: among others, when the peer's receiver has too few
// slots for the pieces of one of this router's packets and the slots its senders keep free. Success clears the wave
// and enables any auxiliary split.
void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    uint32_t connection_id,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Requires a live router. Disables any auxiliary split and returns in DRAIN with no pending request.
// An idle port needs no command. The timeout must be 1 to 2^32 - 1 ms. A failed precondition throws
// std::runtime_error without modifying the port.
//
// An invalid peer source channel ends service in NOTIFY_HOST without a marker exchange. The call throws
// std::runtime_error naming the port, peer domain and source channel even if the fault races this request.
// A graceful disconnect from service requires the peer's marker within `timeout`, which the router times. Without it
// the router enters NOTIFY_HOST, which a late marker does not leave, and the call throws std::runtime_error naming that
// state, without forcing a disconnect. A router already waiting for a marker restarts its wait with `timeout`; one in
// NOTIFY_HOST stays there and the call throws the same error. A router that has not finished the request 5 s after
// `timeout` makes the call throw std::runtime_error with the outcome unresolved. For a failed peer, or to leave
// NOTIFY_HOST, use force_disconnect_inter_domain_peer.
//
// Link reset preserves worker connections and returns outstanding credits. In DRAIN, the router discards
// packets from workers and forwarding channels, returns their credits and counts them in sender_drained_packets.
// Stop producers before a graceful disconnect.
void disconnect_inter_domain(const InterDomainPort& port, std::chrono::milliseconds timeout = std::chrono::seconds(30));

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
// waiting, so it runs on; the router drops and counts what it sends after. A confirmed wave does not show that
// such a sender has finished its sends. Before relying on the drain, wait for each sender to close or hold it
// with all credits returned as required by connect_inter_domain. Repeat cleanup if drop counts have changed.
//
// Each forced router gets its own `timeout`, 1 to 2^32 - 1 ms; any other value throws std::runtime_error before any
// port changes. A timeout throws std::runtime_error and stops the scan at that port.
// Marker waits share a separate `timeout`. Completed waves retain their recorded counts when cleanup throws
// std::runtime_error listing ports with missing markers.
std::vector<InterDomainPort> force_disconnect_inter_domain_peer(
    const tt::tt_metal::distributed::MeshDevice& mesh_device,
    uint32_t peer_domain_id,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Where one chip's drain marker for `port`'s wave is written. Fixed for the life of the fabric.
struct InterDomainDrainMarker {
    FabricNodeId exit_node{MeshId{0}, 0};  // the port's chip: the marker's fabric destination
    tt::tt_metal::CoreCoord router_core;   // the port's router on that chip, virtual NoC coordinates
    uint32_t payload_addr = 0;             // 16 bytes of scratch, first word replaced with the count before increment
    uint32_t count_addr = 0;               // then this 32-bit counter is incremented by 1 over the NoC
};

// The marker of `port`. A chip other than `exit_node` posts it as one fused 16-byte write and flushed increment by 1,
// routed to `exit_node` for local delivery (not out the cable), on the connection and routing plane its requests
// toward `port` use, after its last such request and only while the port's wave is pending. One per chip per wave:
// a count above the target makes the cleanup and connect calls throw. The exit chip posts none; the cleanup counts
// it. The final ingress router reads count_addr on its forwarding VC before local delivery. The response proves
// earlier data and doorbell writes to the port have committed. The port can still be consuming those slots.
// Reads no device memory. Throws std::runtime_error when inter-domain fabric is off or the port has no router.
InterDomainDrainMarker get_inter_domain_drain_marker(const InterDomainPort& port);

// Read on device with WorkerToFabricEdmSender::build_from_args.
void append_inter_domain_connection_rt_args(
    const InterDomainPort& port,
    tt::tt_metal::Program& program,
    const tt::tt_metal::CoreCoord& worker_core,
    std::vector<uint32_t>& rt_args);

}  // namespace tt::tt_fabric::internal
