// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Uncredited at peer: a rank analysis over two routers' registers. A sibling-fed sender channel's packets sent over
// Ethernet whose credits haven't come back to the producer yet, from the producer's edge into the channel and the
// channel's own free slots, each read from its router's capture.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_findings.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"

namespace tt::tt_fabric::decode {

// A sibling-fed sender channel's packets sent over Ethernet whose credits haven't come back to the producer yet: in
// the peer's receiver, or their credits still on the wire. The producer's uncredited slots in the channel, from its
// edge into it, less the channel's packets not sent yet, from its own free slots. Capture reads the two registers at
// different times, so on routers that are moving it can be off, even negative.
struct UncreditedAtPeer {
    int32_t value = 0;
    // The producer's edge register: its router's path, then the register's path below the router.
    std::string producer_edge;
    uint32_t producer_uncredited = 0;
    uint32_t unsent = 0;
    // How far apart capture read the two registers.
    uint64_t read_apart_ns = 0;
};

// uncredited_at_peer for sender channel `channel` on VC `vc` of `consumer`, whose producer is the sibling `producer`.
// Null when `producer` has no edge on the VC landing on the channel (or it lands on the tensix mux), the channel has
// no slots, or either free_slots register has no full read with a count in range.
std::optional<UncreditedAtPeer> find_uncredited_at_peer(
    const RouterCapture& consumer, uint32_t vc, uint32_t channel, const RouterCapture& producer);

// One sender channel's uncredited_at_peer. Null where the channel isn't fed by a sibling of this rank, or
// find_uncredited_at_peer has none.
struct SenderChannelUncredited {
    manifest::SenderChannelRef channel;
    std::optional<UncreditedAtPeer> uncredited_at_peer;
};

// Every sender channel of every router in `rank_capture`, in the manifest's order, with its uncredited_at_peer. Adds
// a finding to `findings` for each that's negative.
std::vector<SenderChannelUncredited> analyze_uncredited_at_peer(
    const RankCapture& rank_capture, std::vector<Finding>& findings);

// A sender channel's analysis.uncredited_at_peer: null, or its value and what it's made from.
nlohmann::ordered_json make_uncredited_at_peer_json(const std::optional<UncreditedAtPeer>& uncredited_at_peer);

}  // namespace tt::tt_fabric::decode
