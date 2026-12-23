// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Sizes each router's channels: how many buffer slots every channel that router actually has gets from that router's
// own buffer region.
//
// Each channel has a target, the depth at which one flow alone runs at full rate through it (channel_targets.hpp). The
// channels share the region in proportion to their targets, and none falls below the protocol's minimum. Where the
// region holds more than the targets, the rest is shared the same way: several flows at once run faster with more.
// Except on a ring, where the receiver is what holds the rate back: it gets its target before its VC's senders share,
// unless that would leave one of them shallow. The result depends only on the channels and their targets, never on the
// order they are given in, so every host sizes a router the same way.

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "channel_inventory.hpp"
#include "channel_targets.hpp"
#include "tt_metal/fabric/builder/fabric_slot_allocator.hpp"

namespace tt::tt_fabric::graph {

// A ring receiver gets at least this (or its target, if less) while every other channel has the minimum: below it the
// slots the ring keeps free cost throughput (measured with 14,400 B packets; slot_allocator::Limits).
inline constexpr uint32_t kRingReceiverSlots = 8;
// A ring receiver takes its whole target only while every sender of its VC keeps this many (or its target, if less).
// Measured: worth 7% with senders at 12 and up, a loss on turns with senders at 9 to 11. Between is not measured.
inline constexpr uint32_t kRingSenderSlots = 12;

// Leftover slots deepen a receiver no further than this, the deepest measured; the rest goes to the senders.
inline constexpr uint32_t kMaxReceiverSlotsPastTarget = slot_allocator::Limits{}.max_receiver_slots_from_leftovers;

struct AllocatedChannel {
    ChannelKey key;
    uint32_t target = 0;
    bool on_ring = false;
    uint32_t slots = 0;
};

struct RouterAllocation {
    RouterKey router;
    std::vector<AllocatedChannel> channels;                    // in channel_order()
    std::vector<std::pair<ChannelKey, std::string>> excluded;  // the router's channels without storage, and why
};

// Shares `budget` slots among one router's channels (all set but their slots), and leaves them in channel_order().
// Fails, naming the channels, when the minimums do not fit.
void share_slots(std::vector<AllocatedChannel>& channels, uint32_t budget);

// Every router this build owns, each with `budget` slots.
std::map<RouterKey, RouterAllocation> allocate_routers(
    const ChannelInventory& inventory, const TargetConditions& conditions, uint32_t budget);

// How far short of full rate the allocation leaves the fabric, for the log: how many routers have a channel under its
// target, and the channel furthest under, in proportion.
std::string describe_shortfall(const std::map<RouterKey, RouterAllocation>& routers);

}  // namespace tt::tt_fabric::graph
