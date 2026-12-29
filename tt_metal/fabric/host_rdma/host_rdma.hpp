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
class IDevice;
class MetalContext;
namespace distributed {
class CoreWriter;
class MeshDevice;
}  // namespace distributed
}  // namespace tt::tt_metal

namespace tt::tt_fabric::internal {
struct InterDomainMetadata;
}  // namespace tt::tt_fabric::internal

namespace tt::tt_fabric::host_rdma {

// Where the request service runs. For Dram, `logical_core` is a DRAM-logical coordinate (x = bank, y = endpoint).
enum class ServiceCore { Tensix, Dram };

// The running service kernel, as launched on either kind of core.
struct ServiceKernel;

// The row that counts the transfers from `node` on every chip: its place among the mesh graph's chips, which every
// process of the domain counts the same. None past the last row.
std::optional<uint32_t> link_row(const MeshGraph& mesh_graph, FabricNodeId node);

// The service on one core of a chip, with its channels; owns that core's L1 from the unreserved base. Posting goes
// through a HostRdmaClient, its own (write, drain) or one another process attaches with info(). Not thread safe.
class HostRdmaService : public std::enable_shared_from_this<HostRdmaService> {
public:
    // Launches the service on every chip of `mesh_device` this process holds, one per chip, keyed by chip. Blackhole
    // only: another architecture is an error. On a DRAM core it takes the first one metal takes whose NIU is in stream
    // mode on the NoC the fabric routers credit the service on (see TT_METAL_DRAM_KERNEL_SEATS). DRAM launches and
    // stops are local to each chip. Tensix uses `tensix_core` and requires a single-device mesh in a single-process
    // environment. Its queue must remain idle.
    static std::map<ChipId, std::shared_ptr<HostRdmaService>> create(
        const std::shared_ptr<tt_metal::distributed::MeshDevice>& mesh_device,
        ServiceCore core = ServiceCore::Dram,
        DomainId domain = 0,
        tt_metal::CoreCoord tensix_core = {0, 0});
    // Does not wait for posted requests: drain() first.
    ~HostRdmaService() noexcept;

    HostRdmaService(const HostRdmaService&) = delete;
    HostRdmaService& operator=(const HostRdmaService&) = delete;

    // Blocks while the queue is full. Returns once posted, not once the data has landed (see WriteRequest::flow).
    // write_batch counts runs over the whole batch, as HostRdmaClient::write_batch does.
    void write(const WriteRequest& request);
    void write_batch(std::span<const WriteRequest> requests);
    void drain();
    // A transfer over both links toward each destination, and whether one of its fences has been met on this chip: see
    // HostRdmaClient.
    std::vector<LinkFence> write_transfer(std::span<const WriteRequest> writes);
    bool landed(const LinkFence& fence) const { return client_->landed(fence); }
    // Zeroes this chip's link counters. Clients count their transfers from 0, while the counts are kept on the chips
    // they write to: old counts there would report new transfers landed too early. So clear every chip of the domain
    // - before another client posts transfers through a service,
    // - after any service of the domain has restarted: it zeroed its own chip's counters only,
    // - after write_transfer has thrown because the service took no request.
    // Then every client that goes on must restart_transfers(); the services' own do so here. No transfer may still be
    // on its way: every fence has been met. If a client died with its fences, attach another, drain(), and post a write
    // on a flow over each link to each chip: once these are counted, all before them have landed.
    void clear_transfers();

    // Opens a channel on every router that forwards toward each of `destinations`. A client attached afterwards
    // can then post to all of them, spreading flows over the routers.
    void open_channels_toward(std::span<const FabricNodeId> destinations);
    // Lets writes go into `domain`, another domain, counting completions in `completions` there. Every chip of the
    // service's domain adds the same.
    void add_domain(DomainId domain, const DomainCompletions& completions);
    // Call once no write into `domain` is outstanding.
    void remove_domain(DomainId domain);

    // This chip counts the writes from `source`, another domain, in `slot` of its completion counters. Every chip of
    // the service's domain gives the source the same slot (CompletionSlots), which the source learns at connect.
    void add_source(DomainId source, uint32_t slot);
    // Call once no write from `source` is outstanding: zeroes its counters, so the slot can go to another domain.
    void remove_source(DomainId source);

    // How many writes from `source` on `flow` have landed on this chip.
    uint32_t completions(DomainId source, uint32_t flow) const { return client_->completions(source, flow); }
    CompletionRegion completion_region() const { return client_->info().completions(); }

    // What a client needs to attach. Covers the channels open when it is called.
    ServiceInfo info() const { return client_->info(); }

    FabricNodeId node() const { return node_; }
    std::string describe() const;

private:
    struct Channel {
        uint32_t entry = 0;
        chan_id_t eth_chan = 0;
    };

    HostRdmaService(
        std::shared_ptr<tt_metal::distributed::MeshDevice> mesh_device,
        tt_metal::IDevice* device,
        tt_metal::CoreCoord logical_core,
        ServiceCore core,
        DomainId domain);
    void barrier_service_core() const;
    // Opens every channel toward `dst` on the first write there.
    void ensure_channels_toward(FabricNodeId dst);
    uint32_t channel_on(chan_id_t eth_chan);
    uint32_t channel_addr(uint32_t entry) const;
    void clear_completions(uint32_t slot);
    void zero_counters(uint32_t addr, size_t bytes);
    uint32_t read_word(uint32_t addr) const;
    void publish_word(uint32_t addr, uint32_t value);

    // The mesh the service was launched from, and the chip of it the service runs on.
    std::shared_ptr<tt_metal::distributed::MeshDevice> mesh_device_;
    tt_metal::IDevice* device_ = nullptr;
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
    uint32_t max_payload_ = 0;  // of a packet: sabi::Header::max_payload
    std::vector<Channel> channels_;
    std::unique_ptr<HostRdmaClient> client_;
};

// Adds where this domain counts completions, and the slot it gave `peer` (add_source), to the metadata for `peer`.
void add_completions_to_metadata(
    internal::InterDomainMetadata& metadata, const HostRdmaService& service, DomainId peer);

// Where this domain's writes into the peer count their completions, from the metadata the peer sent.
DomainCompletions completions_from_metadata(const internal::InterDomainMetadata& peer);

}  // namespace tt::tt_fabric::host_rdma
