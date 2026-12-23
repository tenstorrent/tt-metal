// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Lays out one router's allocated channels in its buffer region, as the rest of the fabric sees them: each channel's
// base, slots and the stream register its producer writes.

#pragma once

#include <cstdint>
#include <map>

#include "channel_allocator.hpp"
#include "channel_inventory.hpp"
#include "tt_metal/fabric/builder/router_channel_layouts.hpp"

namespace tt::tt_fabric {
class StreamAssignment;
}

namespace tt::tt_fabric::graph {

// A router's channel buffer region (the router config's), and the fabric's one slot size.
struct RouterBudget {
    uint32_t buffer_base = 0;
    uint32_t buffer_end = 0;  // exclusive
    uint32_t slot_bytes = 0;

    uint32_t slots() const { return slot_bytes == 0 ? 0 : (buffer_end - buffer_base) / slot_bytes; }
};

struct SizedRouter {
    RouterChannelLayout layout;
    std::map<ChannelKey, uint32_t> sender_index;  // each sender's index in its VC
};

// Packs the channels from the region's start, senders before receivers, each in channel_order(). So a VC's worker is
// its sender 0, as non-Tensix cores, mux mode and the worker connection table assume of VC0's.
//
// A receiver takes the register of its VC's wire position, which is the same on both ends of a link. A receive relay's
// queue runs as the router's VC0 receiver, on the register of the first of VC0's and VC1's wire positions the router
// has no receiver of its own at.
//
// Fatal on what the device can't hold (router_limits.hpp): a channel past the region or its slot limits, a channel
// without a register, or a second receiver of a VC.
SizedRouter lay_out(
    const RouterAllocation& allocation,
    const WirePositions& wire,
    const RouterBudget& budget,
    const StreamAssignment& registers);

}  // namespace tt::tt_fabric::graph
