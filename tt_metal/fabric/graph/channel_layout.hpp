// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "channel_inventory.hpp"
#include "channel_placement.hpp"
#include "tt_metal/fabric/builder/router_channel_layouts.hpp"

namespace tt::tt_fabric {
class StreamAssignment;
}

namespace tt::tt_fabric::graph {

// A placed router as the rest of the fabric sees it: each channel's slots and the register its producer writes, from
// its mesh's table by role. A receiver takes the register of its wire position, so both ends of a link agree. A receive
// relay's queue runs as the router's VC0 receiver, on the register of the lowest VC0 or VC1 wire position the router
// has no receiver of its own at. Fatal when a channel has no register, or a router has a VC0 receiver and a queue.
RouterChannelLayout to_channel_layout(
    const RouterLayout& placed, const ChannelInventory& inventory, const StreamAssignment& registers);

}  // namespace tt::tt_fabric::graph
