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

// The router's control block: its state, the peer domain of its current or last connection, its counters and its
// drain-marker wave. One read of device L1; throws std::runtime_error when the inter-domain fabric is off.
InterDomainRouterControl get_inter_domain_control(const InterDomainPort& port);

// Connects the router to domain `peer.domain_id`; both sides must connect. Refuses (throws std::runtime_error, router
// untouched) a peer whose layout fingerprint differs, a router not in DRAIN, one with an unfinished request, one whose
// drain-marker wave is not confirmed and
// one whose drop counters have moved since it was confirmed. Otherwise writes the peer's parameters and a CONNECT
// request and blocks until the router finishes it or `timeout` passes, then requests ABORT and blocks up to 5 s more.
// Returns with the router in SERVICE_TRAFFIC, also when the connect completed before the ABORT, and the wave's words
// cleared. Throws std::runtime_error naming the port when the router ends in DRAIN ("no peer within" after an ABORT,
// "connect ... failed" otherwise), its peer_domain_id then restored; or when the router has not finished the ABORT
// within 5 s ("router did not answer"), the router then left as it is, possibly in SERVICE_TRAFFIC with the CONNECT
// finished. The router counts what the peer still sends while it
// connects as drops, so after a failed connect a router with a confirmed wave can be refused until
// force_disconnect_inter_domain_peer has run again, called with the peer id the router's block names after the
// failure (the restored one), not `peer.domain_id`. A connect can succeed at this end alone, when the peer gives up
// after its own flag went out: whoever runs the two ends treats a failed connect at either end as a failure of both
// and runs the cleanup at the other end. Not safe to run concurrently with another call on the same port. Also refuses,
// writing nothing, a port with no router or whose link is down (a relaying router). On success the owner of an aux
// router is set splitting onto it.
void connect_inter_domain(
    const InterDomainPort& port,
    uint32_t domain_id,
    const InterDomainMetadata& peer,
    std::chrono::milliseconds timeout = std::chrono::seconds(30));

// The healthy disconnect: the router and its peer exchange disconnect markers. Returns with the router in DRAIN. It
// also returns, with no marker exchanged, for a router the request takes out of CONNECT (whose peer may then be in
// SERVICE_TRAFFIC alone, if this end's flag went out), RESET or LOCAL_HANDSHAKE, for one in DRAIN with an unfinished
// request, and when the fabric terminates while it waits for the marker. A
// router already in DRAIN with no unfinished request returns at once with nothing written to its block, whether it
// disconnected
// before, was forced, or never connected. Throws std::runtime_error naming the port when it has no router, and naming
// its state as well when the router is not drained at `timeout`; nothing is forced and the router is left in that
// state (waiting for the peer's marker, paused, blocked in a send, or stopped by termination). It still reaches DRAIN
// if the marker lands later; until then connect_inter_domain refuses it. The caller then treats the peer as failed:
// force_disconnect_inter_domain_peer forces the router and confirms its drain. Not safe to run concurrently with
// another call on the same port. Before anything else the owner of an aux router stops splitting onto it, a write to
// the owner's block also for a drained router. Throws std::runtime_error, writing nothing, for a port whose link is
// down.
void disconnect_inter_domain(const InterDomainPort& port, std::chrono::milliseconds timeout = std::chrono::seconds(30));

// Cleans up after peer domain `peer_domain_id` has failed. Force-disconnects every inter-domain router of
// `mesh_device` that is connected to that domain, including one disconnect_inter_domain left waiting for its peer,
// then confirms the drain with one marker wave. Skips a port with no router or whose link is down (a relaying router);
// the owner of an aux router stops splitting onto it before the aux router is touched. The wave does not cover what an
// aux router relayed into its owner's receive relay before the call: the owner delivers that in its next session,
// uncounted.
// Returns the ports it disconnected or waited on, each with its router in DRAIN; empty when no router needed it, so a
// repeated call is safe. `timeout` bounds each router's disconnect and the wave.
// Throws std::runtime_error naming the routers when the drain is not confirmed within `timeout`; the routers are then
// in DRAIN and nothing else in the domain is touched but the split word of an aux router's owner. A later call for the
// same peer resumes that wave: it posts no
// marker again and waits on the same counters. A router whose drop counters moved after its wave was confirmed gets a
// new wave. Throws std::runtime_error naming the router when a forced router does not reach DRAIN within `timeout`;
// every router the call forced has its wave, so a later call resumes them. Not safe to run concurrently with a connect
// or disconnect on the same ports.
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
