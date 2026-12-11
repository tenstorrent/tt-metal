// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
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
#include <internal/fabric/inter_domain.hpp>
#include "tt_fabric_test_common_types.hpp"            // HostRdmaSchedule

namespace tt::tt_fabric::host_rdma {
class HostRdmaService;
struct WriteRequest;
}  // namespace tt::tt_fabric::host_rdma

namespace tt::tt_fabric::fabric_tests {

// Why a test group with `host_rdma: true` cannot run on this system, or nullopt when it can. `needs_service` is true
// when the group has `source: host_rdma` traffic, which also needs a DRAM core for the service and a single-host run.
// Callable before the devices are opened.
std::optional<std::string> host_rdma_unsupported_reason(
    tt::tt_fabric::Topology topology, tt::tt_fabric::FabricTensixConfig fabric_tensix_config, bool needs_service);

// One stream of host RDMA requests: the host asks the service on `src_chip` to copy `request_bytes` at a time from
// the stimulus core's ring to the receiver's ring on `dst_node`, and to add `counter_increment` to the receiver's
// counter once each request has landed.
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
    // exp 14 (two domains, measurement only). Local: both ends here. Out: into the peer domain, leaving by `exit`; the
    // host cannot read the receiver, so it posts without feedback (rings must hold the whole flow) and the flow counts
    // as done at the peer barrier. In: the peer's flow into this domain; only its receiver is here: the host watches
    // its counter, posts nothing and has no service for it.
    XdRole role = XdRole::Local;
    std::optional<tt::tt_fabric::internal::InterDomainPort> exit;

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
    // exp 09: posted on a schedule (benchmark mode) by the host or by a Tensix kernel on the stimulus core, which then
    // takes its args at `poster_args_addr`. Laps follow the beacon (a paced stream sender's live lap count) when
    // beacon_addr is set, else the poster's own clock.
    std::optional<HostRdmaSchedule> schedule;
    tt_metal::CoreCoord beacon_core;
    uint32_t beacon_addr = 0;
    uint32_t poster_args_addr = 0;
    uint32_t flow_uid = 0;

    // Progress.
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
    // exp 14: called once every Out flow's requests are posted and every In flow has completed; returns once the peer
    // domain is there too (so every Out flow has landed).
    void set_peer_barrier(std::function<void()> barrier) { peer_barrier_ = std::move(barrier); }
    // exp 14: opens the start gate of every Out flow's Tensix poster (call once both domains have launched).
    void release_posters();
    bool has_flows() const { return !flows_.empty(); }

    // Starts the host_rdma service on every chip a flow sends from, each on a one-chip submesh of `mesh_device`. Call
    // with the fabric up and before the test's programs are launched. Does nothing without flows.
    void start_services(tt_metal::distributed::MeshDevice& mesh_device);
    // exp 09: sets up a service on Tensix `logical_core` of the flow's source chip whose kernel the test adds to its
    // own program (host_rdma::ServiceCore::TensixInCallerProgram). Returns the kernel's runtime arg (layout address).
    // Call before the test's programs are built; start_services then keeps it.
    uint32_t create_in_program_service(
        tt_metal::distributed::MeshDevice& mesh_device,
        ChipId src_chip,
        const tt_metal::distributed::MeshCoordinate& src_coord,
        tt_metal::CoreCoord logical_core);

    // Returns once every request of every flow has completed, then stops the services. Does nothing without flows.
    // Returns whether it passed the peer barrier (exp 14: it does when it has flows across domains).
    bool drive();

    // Stops the services and forgets the flows.
    void reset();

private:
    struct Service {
        std::shared_ptr<tt_metal::distributed::MeshDevice> submesh;
        std::shared_ptr<host_rdma::HostRdmaService> service;
    };

    void stop_services();
    bool drive_scheduled();
    static host_rdma::WriteRequest example_request(const HostRdmaFlow& flow);

    std::vector<HostRdmaFlow> flows_;
    std::map<ChipId, Service> services_;
    std::function<void()> peer_barrier_;
};

}  // namespace tt::tt_fabric::fabric_tests
