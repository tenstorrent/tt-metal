// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Fabric port cores next to their link's Ethernet core. The Ethernet core comes from tt_fabric::get_forwarding_eth_core
// and the hop count from main's experimental Device API (as high_bw_all_gather places its link workers):
// hops(worker -> eth) = hops(worker -> closest worker to eth) + hops(closest -> eth). Ties go to the lower logical row,
// then column.

#pragma once

#include <compare>
#include <cstdint>
#include <map>
#include <optional>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "mesh_routing.hpp"

namespace tt::tt_metal::distributed {
class MeshDevice;
}

namespace ttnn::operations::experimental::moe_block {

struct PortKey {
    ChipCoord chip;
    Dir dir;
    uint32_t link_index = 0;  // index into MeshPort::links (not the fabric link id)
    auto operator<=>(const PortKey&) const = default;
};
using PortCores = std::map<PortKey, tt::tt_metal::CoreCoord>;  // logical worker core per port

// One port core per (chip, direction, link), from `allowed` (logical cores, e.g. the ones another op leaves free;
// nullopt: the whole grid), each core used at most once: near its link's Ethernet core (in NoC1 hops - the sender is on
// NoC1), with the ports spread over the core columns, since a port's rows go north up its column first
// (port_placement.cpp). first_hops: the fabric's first hops for plan.topo when the caller has them
// (MoEBlockResources::first_hops()); nullptr: queried here.
PortCores place_ports(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const MeshPlan& plan,
    const std::optional<std::vector<tt::tt_metal::CoreCoord>>& allowed = std::nullopt,
    const FirstHops* first_hops = nullptr);

// Four equally loaded senders on row zero. Minimize worst, total, then squared NoC distances.
PortCores place_ports(
    tt::tt_metal::distributed::MeshDevice& mesh_device,
    const MeshPlan& plan,
    const std::optional<std::vector<tt::tt_metal::CoreCoord>>& allowed,
    const FirstHops* first_hops,
    bool joint_row);

}  // namespace ttnn::operations::experimental::moe_block
