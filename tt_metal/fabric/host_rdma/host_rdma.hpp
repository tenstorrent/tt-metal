// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include <hostdevcommon/fabric_common.h>  // chan_id_t
#include <internal/fabric/inter_domain.hpp>
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma_client.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>  // ChipId

namespace tt {
class Cluster;
}

namespace tt::tt_metal {
class MetalContext;
namespace distributed {
class CoreWriter;
class MeshDevice;
}  // namespace distributed
}  // namespace tt::tt_metal

namespace tt::tt_fabric::host_rdma {

// Where the request service runs. For Dram, `logical_core` is a DRAM-logical coordinate (x = bank, y = endpoint).
// TensixInCallerProgram: a Tensix core whose service kernel the caller adds to its own program (kKernelSource, runtime
// args {layout_address()}, one data-movement RISC) instead of the service launching it. The destructor still tells it
// to terminate; the caller's own wait for its program then ends it. For callers whose fast-dispatch programs use the
// device while the service runs: a separately enqueued persistent workload (Tensix) would sit ahead of them on the
// same command queue, and slow dispatch beside fast dispatch is allowed for DRAM-only programs only
// (slow_dispatch.cpp, program_targets_only_dram_cores).
enum class ServiceCore { Tensix, Dram, TensixInCallerProgram };
inline constexpr const char* kServiceKernelSource = "tt_metal/fabric/impl/kernels/host_rdma_service.cpp";
// Measurement only (fabric_domains_perf exp 13; must never ship): TT_FDP_TEST_SERVICE=data|l1|replay runs the test
// service (tests/tt_metal/tt_fabric/test_infra/kernels/host_rdma_test_service.cpp) in place of kServiceKernelSource.
// Its switches: TT_FDP_TEST_SERVICE_GROUP (slots per group), _FLUSH=0|1|2 (write flush before a completion: never, to
// another core as the library, always), _ROUTE_EACH_REQUEST=1, _PMC=<ev3>,<ev4>, _ICOUNT=1|2. Counters are logged as
// TESTSVC, TESTPMC, TESTICOUNT.
const char* service_kernel_source();
std::map<std::string, std::string> service_kernel_extra_defines();

// The running service kernel, as launched on either kind of core.
struct ServiceKernel;

// A channel handed to a device core, which then posts on it instead of the host: it writes encoded requests into the
// channel's queue and bumps `produced` over the NoC, exactly as the host does over PCIe (the service only polls its
// own L1). The host never posts on a handed-over channel; drain() waits on the device's own `produced`.
//
// Reach the channel at its plain L1 address on the NoC whose NIU on the service core is in stream mode (every address
// maps to L1 mod 128 KB). On a DRAM core that NoC is the routers' credit NoC (the service is placed so). On the other
// NoC a DRAM core's NIU may be in NOC2AXI mode, where the same address is GDDR (dev_mem_map.h,
// MEM_DRISC_L1_NOC_OFFSET), so a poster on the wrong NoC would write DRAM, not the queue.
struct DevicePostingChannel {
    tt_metal::CoreCoord service_virtual_core;  // the service's core, for NoC addressing
    uint32_t channel_l1_addr = 0;              // service_abi::Channel on that core (plain L1 address)
    service_abi::Request request{};            // the example request, encoded
};

// Launches the service on one core of a chip and opens its channels; owns that core's L1 from the unreserved base.
// Posting goes through a HostRdmaClient, its own (write, drain) or one another process attaches with info().
// One per chip; not thread safe.
class HostRdmaService : public std::enable_shared_from_this<HostRdmaService> {
public:
    static std::shared_ptr<HostRdmaService> create(
        std::shared_ptr<tt_metal::distributed::MeshDevice> mesh_device,
        tt_metal::CoreCoord logical_core,
        ServiceCore core = ServiceCore::Dram);
    // Does not wait for posted requests: drain() first.
    ~HostRdmaService() noexcept;

    HostRdmaService(const HostRdmaService&) = delete;
    HostRdmaService& operator=(const HostRdmaService&) = delete;

    // Blocks while the queue is full. Returns once posted, not once the data has landed (see Completion).
    void write(const WriteRequest& request);
    void write_batch(std::span<const WriteRequest> requests);
    void drain();
    // Hands the channel that `example` would use to a device core (see DevicePostingChannel). The channel must not have
    // carried host requests, and no later host request may use it.
    DevicePostingChannel hand_channel_to_device(const WriteRequest& example);

    // Opens a channel on every router that forwards toward each of `destinations`. A client attached afterwards
    // can then post to all of them, spreading flows over the routers.
    void open_channels_toward(std::span<const FabricNodeId> destinations);
    // What a client needs to attach. Covers the channels open when it is called.
    ServiceInfo info() const { return client_->info(); }

    FabricNodeId node() const { return node_; }
    std::string describe() const;
    // The service layout's L1 address: the runtime arg of a TensixInCallerProgram service kernel.
    uint32_t layout_address() const { return layout_addr_; }

private:
    struct Channel {
        uint32_t entry = 0;
        chan_id_t eth_chan = 0;
        bool device_posts = false;  // handed to a device core: never registered with the client
    };

    HostRdmaService(
        std::shared_ptr<tt_metal::distributed::MeshDevice> mesh_device,
        tt_metal::CoreCoord logical_core,
        ServiceCore core);
    void barrier_service_core() const;
    void channel_toward(FabricNodeId dst);
    uint32_t channel_on(chan_id_t eth_chan);
    // channel_on for a channel the host posts on (not one handed to a device core).
    uint32_t host_channel_on(chan_id_t eth_chan);
    // On the exit chip, the link's own router; elsewhere the router toward the exit chip on the link's plane.
    uint32_t channel_out_by(const internal::InterDomainPort& exit);
    uint32_t channel_addr(uint32_t entry) const;
    uint32_t read_word(uint32_t addr) const;
    void log_test_service_counters() const;  // exp 13, measurement only
    void publish_word(uint32_t addr, uint32_t value);

    std::shared_ptr<tt_metal::distributed::MeshDevice> mesh_device_;
    tt::tt_metal::MetalContext& context_;
    std::unique_ptr<tt_metal::distributed::CoreWriter> writer_;
    const tt::Cluster& cluster_;
    ChipId chip_ = 0;
    FabricNodeId node_{MeshId{0}, 0};
    tt_metal::CoreCoord virtual_core_;
    ServiceCore core_ = ServiceCore::Tensix;
    uint64_t l1_noc_offset_ = 0;
    std::unique_ptr<ServiceKernel> kernel_;
    uint32_t layout_addr_ = 0;
    std::vector<Channel> channels_;
    std::unique_ptr<HostRdmaClient> client_;
};

}  // namespace tt::tt_fabric::host_rdma
