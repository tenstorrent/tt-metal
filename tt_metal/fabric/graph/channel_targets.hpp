// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// The hardware's facts: how deep a channel's buffer needs to be, by what the channel does and the fabric it is in.
// Every measured number of the allocator is here. They come from experiments, not from choices: what to do when a
// router cannot meet them is the policy's (slot_policy.hpp).
//
// A channel's target is the depth at which one flow of the fabric's largest packets runs at full rate. Bigger packets
// take longer on the wire, so fewer of them cover a credit's round trip.

#pragma once

#include <cstdint>
#include <map>
#include <string>

#include "channel_inventory.hpp"
#include "depth_needs.hpp"
#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/fabric/builder/fabric_slot_allocator.hpp"

namespace tt::tt_fabric::graph {

// A ring keeps some of its receivers' slots free, which the targets, measured on a mesh, leave out: with fewer than
// this every flow on the ring is slower.
inline constexpr uint32_t kRingReceiverSlots = slot_allocator::Limits{}.min_bubble_flow_control_receiver_slots;
// The deepest receiver measured.
inline constexpr uint32_t kMostReceiverSlots = slot_allocator::Limits{}.max_receiver_slots_from_leftovers;
// On a ring, what a sender entering it uses; past it the receiver's transaction IDs are shared too.
inline constexpr uint32_t kMostRingReceiverSlots =
    builder_config::bubble_flow_control_injection_max_far_receiver_occupancy;

struct TargetConditions {
    uint32_t max_payload_bytes = 0;
    bool is_2d = true;
    // A ring or torus: some of its routers are on rings, not always all.
    bool has_rings = false;
};

// Fails for a channel the wiring never builds (such as a VC1 injection channel), so a new kind of channel cannot get
// another kind's target unnoticed.
uint32_t full_rate_target(const ChannelFacts& facts, const TargetConditions& conditions);

// All of a channel's needs, given its target.
DepthNeeds needs_at(const ChannelKey& key, bool on_ring, uint32_t full_rate, const TargetConditions& conditions);

// The needs of every channel that gets slots from this build.
std::map<ChannelKey, DepthNeeds> depth_needs(const ChannelInventory& inventory, const TargetConditions& conditions);

// Where these conditions' targets come from, for the log: measured at this packet size, or taken from another.
std::string describe_targets(const TargetConditions& conditions);

}  // namespace tt::tt_fabric::graph
