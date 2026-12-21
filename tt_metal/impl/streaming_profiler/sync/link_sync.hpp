// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>

#include "hostdev/streaming_profiler_common.h"
#include "impl/context/context_types.hpp"

namespace tt {
class Cluster;
}
namespace tt::tt_fabric {
class ControlPlane;
class FabricContext;
class FabricNodeId;
}  // namespace tt::tt_fabric

namespace tt::tt_metal {

class Device;
class Hal;

// The link sync measures the offset and rate between two chips' refclks over an eth link between them, as part of the
// clock sync between chips. Its ports are the active eth cores on the two sides of the link. They exchange timestamped
// frames, and the host fits a line to their stamps. Without fabric, each port runs as a resident kernel on its eth
// core. With fabric, the eth relay tile runs every port of its chip over the NoC (relay_link_sync.cpp) instead.
namespace streaming_profiler::link_sync {

struct Link {
    CoreCoord eth_a, eth_b;  // eth_a is on the lower chip id, whose port is the transmitter
};
// Returns every connected eth pair between the two chips. With fabric on (`control_plane` non-null), returns only the
// pairs on its active channels.
std::vector<Link> links_between(
    const tt::Cluster& cluster, const tt_fabric::ControlPlane* control_plane, uint32_t chip_x, uint32_t chip_y);

// Returns the address of a port's LinkSyncL1, which sits at the top of every active eth core's unreserved L1. A port
// that runs as its own kernel (no fabric) uses all of it.
uint32_t l1_addr(const Hal& hal);
// Returns the address of a port's frame slots, which end its LinkSyncL1. With fabric up, the eth relay tile drives the
// port and uses only these.
uint32_t slots_addr(const Hal& hal);
// Returns the end of the L1 a fabric router may use: on Blackhole, below the port's frame slots (the top 128 B of the
// eth core's unreserved L1) in every run, profiler on or off, so profiling never changes the routers' channel buffers.
// Otherwise `router_limit`.
uint32_t router_l1_limit(const tt_fabric::FabricContext& fabric, uint32_t router_limit);
// Returns the named compile-time args that the link sync kernel reads. LINK_SYNC_ROLE is the role of the port,
// LINK_SYNC_L1_ADDR is the address of its LinkSyncL1, and LINK_SYNC_CHECK is whether the sync check runs.
std::unordered_map<std::string, uint32_t> compile_args(
    kernel_profiler::LinkSyncRole role, uint32_t link_l1, bool sync_check);
// Zeroes a port's frame slots and its control and done words on the eth core at `virt`, so the port doesn't act on a
// command or frame an earlier process left there.
void clear_port_state(const Hal& hal, tt::Cluster& cluster, uint32_t chip, const CoreCoord& virt);
// When this process profiles its mesh devices, clears the port state of every active eth core on `devices`, before any
// port kernel or eth relay starts.
void clear_port_state(std::span<Device* const> devices, ContextId context_id);

}  // namespace streaming_profiler::link_sync
}  // namespace tt::tt_metal
