// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The fabric router's shape: how many sender channels and downstream connections it has, and which VCs and modes it
// runs. The builder decides it (FabricEriscDatamoverBuilder::get_router_shape) and passes it to the router as named
// compile-time args. Every other user reads it back from those args with read_router_shape, the one place that maps
// args to the shape.
//
// The router's runtime args are sized by the shape (fabric_router_runtime_args.h).

#include <cstdint>

namespace tt::tt_fabric {

struct RouterShape {
    // Sender channel positions: the length of each per-sender-channel runtime-arg block.
    uint32_t max_sender_channels;
    // Downstream routers this router forwards to, per VC: the size of that VC's downstream block. VC0 always has a
    // block, possibly with no downstreams.
    uint32_t downstreams_vc0;
    uint32_t downstreams_vc1;
    uint32_t downstreams_vc2;
    // The router has VC1 sender channels, and then VC1's downstream block.
    bool has_vc1;
    // VC2 forwards, and then has VC2's downstream block. A router can have VC2 channels that only deliver (neighbour
    // exchange).
    bool vc2_forwards;
    // UDM mode: the router has the relay block.
    bool udm_mode;
    // An inter-domain router with a connection into a same-side router's relay sender, and so the inter-domain relay
    // block: one whose link is down relays all it sends there (scenario 1), and one owning a plane splits part of what
    // it sends there, onto an aux router's link (scenario 3).
    bool inter_domain_relay;
    // An inter-domain router in a receive relay (scenario 4), and so the inter-domain receive relay block: an aux router
    // (a live link on no routing plane) hands what it receives to a same-side router owning a plane, which credits it.
    bool inter_domain_receive_relay;
    // The router has no stream registers, and so each downstream block has the downstream sender channels'
    // producer-cursor blocks, where this router publishes what it has written.
    bool software_credits;
};

// The shape, read from the router's named compile-time args. `read(name)` returns an arg's value and `has(name)`
// whether the router was given it.
template <typename ReadArg, typename HasArg>
constexpr RouterShape read_router_shape(const ReadArg& read, const HasArg& has) {
    RouterShape shape{};
    shape.max_sender_channels = read("MAX_NUM_SENDER_CHANNELS");
    shape.downstreams_vc0 = read("NUM_DOWNSTREAM_SENDERS_VC0");
    shape.downstreams_vc1 = read("NUM_DOWNSTREAM_SENDERS_VC1");
    shape.has_vc1 = read("ACTUAL_VC1_SENDER_CHANNELS") > 0;
    // VC2 forwards when the builder emits VC2_DOWNSTREAM_EDM_SIZE, and only then NUM_DOWNSTREAM_SENDERS_VC2.
    shape.vc2_forwards = has("VC2_DOWNSTREAM_EDM_SIZE");
    shape.downstreams_vc2 = shape.vc2_forwards ? read("NUM_DOWNSTREAM_SENDERS_VC2") : 0;
    shape.udm_mode = read("UDM_MODE") != 0;
    // only a relaying router is given INTER_DOMAIN_RELAY, and only a splitting one INTER_DOMAIN_SPLIT
    shape.inter_domain_relay = (has("INTER_DOMAIN_RELAY") && read("INTER_DOMAIN_RELAY") != 0) ||
                               (has("INTER_DOMAIN_SPLIT") && read("INTER_DOMAIN_SPLIT") != 0);
    // only an aux router is given INTER_DOMAIN_RX_RELAY, and only its owner INTER_DOMAIN_RX_RELAYED
    shape.inter_domain_receive_relay = (has("INTER_DOMAIN_RX_RELAY") && read("INTER_DOMAIN_RX_RELAY") != 0) ||
                                       (has("INTER_DOMAIN_RX_RELAYED") && read("INTER_DOMAIN_RX_RELAYED") != 0);
    // only a router with stream registers may leave STREAM_REGISTERS_AVAILABLE out
    shape.software_credits = has("STREAM_REGISTERS_AVAILABLE") && read("STREAM_REGISTERS_AVAILABLE") == 0;
    return shape;
}

}  // namespace tt::tt_fabric
