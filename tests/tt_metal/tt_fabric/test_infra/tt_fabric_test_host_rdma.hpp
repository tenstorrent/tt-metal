// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>  // ChipId

namespace tt::tt_fabric::host_rdma {
class HostRdmaService;
}  // namespace tt::tt_fabric::host_rdma

namespace tt::tt_fabric::fabric_tests {

// Why a test group with `host_rdma: true` cannot run on this system, or nullopt when it can. `needs_service` is true
// when the group has `source: host_rdma` traffic, which also needs a DRAM core for the service and a single-host run.
// Callable before the devices are opened.
std::optional<std::string> host_rdma_unsupported_reason(
    tt::tt_fabric::Topology topology, tt::tt_fabric::FabricTensixConfig fabric_tensix_config, bool needs_service);

// One stream of host RDMA requests: the host asks the service on `src_chip` to copy `request_bytes` at a time from
// the stimulus core's ring to the receiver's ring on `dst_node`. Each request counts on its flow's completion counter
// at the destination's service once it has landed; the host then adds `counter_increment` to the receiver's counter.
//
// The stimulus kernel fills its ring and publishes how many requests are ready at `wrptr_addr`; the host publishes
// how many have completed at `rdptr_addr`, which frees their slots for the kernel to refill.
//
// The receiver checks a request's payload some time after the request has completed, and publishes how many it has
// checked at `validated_addr`. The host issues a request only when the receiver's ring has a checked slot for it, so
// a flow can be longer than the ring.
//
// A receiver built without packet validation (`skip_packet_validation`) reads nothing from its ring and publishes no
// such count. `receiver_checks` is false for it, and the host then issues a request once the one that was in its slot
// has completed.
struct HostRdmaFlow {
    // Source: the stimulus core. Cores are virtual coordinates, addresses are L1 addresses on that core.
    ChipId src_chip = 0;
    tt_metal::distributed::MeshCoordinate src_coord{0, 0};
    tt_metal::CoreCoord stimulus_core;
    uint32_t stimulus_ring_base = 0;
    uint32_t stimulus_ring_bytes = 0;
    uint32_t wrptr_addr = 0;
    uint32_t rdptr_addr = 0;

    // Destination: the receiver core.
    FabricNodeId dst_node{MeshId{0}, 0};
    ChipId dst_chip = 0;
    tt_metal::distributed::MeshCoordinate dst_coord{0, 0};
    tt_metal::CoreCoord receiver_core;
    uint32_t receiver_ring_base = 0;
    uint32_t receiver_ring_bytes = 0;
    uint32_t counter_addr = 0;
    uint32_t counter_increment = 1;
    uint32_t validated_addr = 0;
    bool receiver_checks = true;

    // Schedule.
    uint32_t request_bytes = 0;
    uint32_t num_requests = 0;

    // Progress.
    uint32_t completion_flow = 0;  // the destination counts this flow's requests apart from the others into it
    uint32_t issued = 0;
    uint32_t completed = 0;
    uint32_t validated = 0;
    uint32_t stimulus_offset = 0;
    uint32_t receiver_offset = 0;
};

// Issues a test's host RDMA requests while its kernels run.
class HostRdmaDriver {
public:
    HostRdmaDriver();
    ~HostRdmaDriver();

    void add_flow(const HostRdmaFlow& flow) { flows_.push_back(flow); }
    bool has_flows() const { return !flows_.empty(); }

    // Starts the host_rdma service on every chip a flow sends from, each on a one-chip submesh of `mesh_device`. Call
    // with the fabric up and before the test's programs are launched. Does nothing without flows.
    void start_services(tt_metal::distributed::MeshDevice& mesh_device);

    // Returns once every request of every flow has completed, then stops the services. Does nothing without flows.
    void drive();

    // Stops the services and forgets the flows.
    void reset();

private:
    struct Service {
        std::shared_ptr<tt_metal::distributed::MeshDevice> submesh;
        std::shared_ptr<host_rdma::HostRdmaService> service;
    };

    void stop_services();

    std::vector<HostRdmaFlow> flows_;
    std::map<ChipId, Service> services_;
};

}  // namespace tt::tt_fabric::fabric_tests
