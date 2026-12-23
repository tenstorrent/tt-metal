// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Sizes each router's channels: how many buffer slots every channel that router actually has gets from that router's
// own buffer region. The numbers come from elsewhere: what each channel needs from the hardware's facts
// (channel_targets.hpp), and how a router's slots are shared from the policy (slot_policy.hpp).

#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

#include "channel_inventory.hpp"
#include "depth_needs.hpp"

namespace tt::tt_fabric::graph {

struct AllocatedChannel {
    ChannelKey key;
    DepthNeeds needs;
    uint32_t slots = 0;
};

struct RouterAllocation {
    RouterKey router;
    std::vector<AllocatedChannel> channels;  // in channel_order()
};

// Shares `budget` slots among one router's channels (all set but their slots), and leaves them in channel_order(), so
// the order they are given in doesn't matter. Fails, naming the channels, when the minimums do not fit.
void allocate_router(std::vector<AllocatedChannel>& channels, uint32_t budget);

// Every router this build owns, each with `budget` slots. `needs` has every channel that holds storage.
std::map<RouterKey, RouterAllocation> allocate_routers(
    const ChannelInventory& inventory, const std::map<ChannelKey, DepthNeeds>& needs, uint32_t budget);

// How far short of full rate the allocation leaves the fabric, for the log: how many routers have a channel under its
// target, and the channel furthest under, in proportion.
std::string describe_shortfall(const std::map<RouterKey, RouterAllocation>& routers);

}  // namespace tt::tt_fabric::graph
