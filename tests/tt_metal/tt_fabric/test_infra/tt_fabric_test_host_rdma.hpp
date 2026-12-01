// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>  // ChipId

namespace tt::tt_fabric::fabric_tests {

// One stream of host RDMA requests: the host asks the service on `src_chip` to copy `request_bytes` at a time from
// the stimulus core's ring to the receiver's ring on `dst_node`, and to add 1 to the receiver's counter once each
// request has landed.
//
// The stimulus kernel fills its ring and publishes how many requests are ready at `wrptr_addr`; the host publishes
// how many have completed at `rdptr_addr`, which frees their slots for the kernel to refill.
struct HostRdmaFlow {
    // Source: the stimulus core. Cores are virtual coordinates, addresses are L1 addresses on that core.
    ChipId src_chip = 0;
    tt_metal::CoreCoord stimulus_core;
    uint32_t stimulus_ring_base = 0;
    uint32_t stimulus_ring_bytes = 0;
    uint32_t wrptr_addr = 0;
    uint32_t rdptr_addr = 0;

    // Destination: the receiver core.
    FabricNodeId dst_node{MeshId{0}, 0};
    ChipId dst_chip = 0;
    tt_metal::CoreCoord receiver_core;
    uint32_t receiver_ring_base = 0;
    uint32_t receiver_ring_bytes = 0;
    uint32_t counter_addr = 0;

    // Schedule.
    uint32_t request_bytes = 0;
    uint32_t num_requests = 0;

    // Progress.
    uint32_t issued = 0;
    uint32_t completed = 0;
};

// Issues a test's host RDMA requests while its kernels run.
class HostRdmaDriver {
public:
    void add_flow(const HostRdmaFlow& flow) { flows_.push_back(flow); }
    void clear_flows() { flows_.clear(); }
    bool has_flows() const { return !flows_.empty(); }

    // Returns once every request of every flow has completed. Does nothing without flows.
    void drive();

private:
    std::vector<HostRdmaFlow> flows_;
};

}  // namespace tt::tt_fabric::fabric_tests
