// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <vector>

#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/experimental/fabric/mesh_graph.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>  // ChipId

namespace tt::umd {
class Cluster;
}

namespace tt::tt_fabric::host_rdma {

using DomainId = uint32_t;

inline constexpr uint32_t FLOWS_PER_DOMAIN = service_abi::FLOWS_PER_DOMAIN;
// Source domains a chip counts completions for, its own included.
inline constexpr uint32_t MAX_DOMAINS = service_abi::MAX_DOMAINS;
// A domain counts its own writes in this slot.
inline constexpr uint32_t OWN_DOMAIN_SLOT = 0;

struct DeviceEndpoint {
    tt_metal::CoreCoord virtual_core;
    uint32_t addr = 0;
};

// Addresses and the size are 16 B aligned. A source on a DRAM core is aligned to ServiceInfo::dram_read_alignment.
struct WriteRequest {
    DeviceEndpoint src;
    FabricNodeId dst{MeshId{0}, 0};
    DeviceEndpoint dst_at;
    uint32_t size = 0;
    // Unset: the service's own domain.
    std::optional<DomainId> dst_domain;
    // Once every packet has landed, the write adds one to this flow's completion counter for the service's domain on
    // the destination chip. Consecutive writes of a batch to one chip, domain and flow add their count at once, when
    // the last of them lands. The flow also keeps the write on one router. A transfer's writes (write_transfer) have
    // none.
    uint32_t flow = 0;
};

// The part of a transfer that took one link to chip `dst` has landed once `counter`, one of that chip's link counters,
// reaches `target`. The poster hands a transfer's fences to the destination, which checks them with landed().
struct LinkFence {
    FabricNodeId dst{MeshId{0}, 0};
    uint32_t counter = 0;
    uint32_t target = 0;

    bool operator==(const LinkFence&) const = default;
};

// Where a domain counts completions: the same core and L1 address on every chip of the domain.
struct CompletionRegion {
    tt_metal::CoreCoord virtual_core;
    uint32_t addr = 0;

    bool operator==(const CompletionRegion&) const = default;
};

// Where the service's writes into another domain count their completions: that domain's region, and the slot it gave
// the service's domain there.
struct DomainCompletions {
    CompletionRegion region;
    uint32_t slot = 0;
};

// Everything a client needs of a running service. Fixed once the service's owner has opened its channels.
struct ServiceInfo {
    FabricNodeId node{MeshId{0}, 0};
    DomainId domain = 0;
    tt_metal::CoreCoord virtual_core;
    bool on_dram = false;
    // Added to an L1 address to reach the service core's L1 over the NoC (non-zero on a DRAM core).
    uint64_t l1_noc_offset = 0;
    uint32_t layout_addr = 0;
    // The channel entries whose routers forward toward each destination.
    std::unordered_map<FabricNodeId, std::vector<uint32_t>> channels_toward;
    // The chip's NoC read alignment for DRAM (Hal::get_read_alignment(HalMemType::DRAM)).
    uint32_t dram_read_alignment = 0;
    // The chip's DRAM cores, in the virtual coordinates requests use.
    std::vector<tt_metal::CoreCoord> dram_cores;

    // Where each other domain the service writes into counts those writes. Its own: completions(), in OWN_DOMAIN_SLOT.
    std::unordered_map<DomainId, DomainCompletions> domains;
    // Source domain -> its slot in this chip's completion counters.
    std::unordered_map<DomainId, uint32_t> sources;
    // The row that counts this chip's transfers on every chip of its domain. Unset: past the rows a chip has, so the
    // chip can't post transfers.
    std::optional<uint32_t> link_row;

    // This chip's completion counters.
    CompletionRegion completions() const;
    // This chip's link counters, a row per source chip of the domain.
    CompletionRegion link_completions() const;
};

// The service core's L1, by L1 address (an implementation adds any NoC offset).
class ServiceL1 {
public:
    virtual ~ServiceL1() = default;
    // Must write only the given bytes: other processes write those beside a channel's posted count.
    virtual void write(uint32_t addr, const void* src, size_t bytes) = 0;
    virtual void read(uint32_t addr, void* dst, size_t bytes) const = 0;
    // Orders every earlier write before every later one.
    virtual void fence() = 0;
};

// ServiceL1 over a UMD cluster, for a process that attaches to a service another process runs and opens no Metal
// device of its own.
class UmdServiceL1 final : public ServiceL1 {
public:
    UmdServiceL1(tt::umd::Cluster& cluster, ChipId chip, const ServiceInfo& info);
    void write(uint32_t addr, const void* src, size_t bytes) override;
    void read(uint32_t addr, void* dst, size_t bytes) const override;
    void fence() override;

private:
    tt::umd::Cluster& cluster_;
    ChipId chip_;
    uint32_t x_;
    uint32_t y_;
    bool on_dram_;
    uint64_t l1_noc_offset_;
};

// Posts write requests into a running service's channels and waits for them to be taken. Takes over each channel's
// request counter from wherever the service left it; one poster per channel at a time. Not thread safe.
class HostRdmaClient {
public:
    HostRdmaClient(std::unique_ptr<ServiceL1> l1, ServiceInfo info);

    // Posts requests up to the first that finds its channel's queue full, without waiting; returns how many. A
    // request's flow picks among the channels toward its destination. Each channel gets its share in order; there is no
    // order between channels. Runs of writes to one counter (see WriteRequest::flow) are counted within what this call
    // posts, so every posted write counts even when the call stops part way.
    size_t try_write_batch(std::span<const WriteRequest> requests);
    // Posts every request, waiting for room. Returns once posted, not once the data has landed (see
    // WriteRequest::flow). Throws after 10 s in which the service took nothing, and writes it had posted may then never
    // count: a caller that must account for each uses try_write_batch.
    void write_batch(std::span<const WriteRequest> requests);

    // Posts a transfer's writes, to chips of the service's own domain, over the links toward each destination (the
    // first TRANSFER_LINKS of them). Each write goes whole over one link, the one with the fewest bytes of this call;
    // from call to call the links take turns, whatever the sizes. Leave the writes' flow and dst_domain alone. The
    // transfer has landed once every fence returned has, in any order. Transfers may overlap freely.
    // The client counts its transfers itself, from 0, so only one at a time may post them through a service: another
    // throws until the counters are cleared (HostRdmaService::clear_transfers).
    // Waits for room. Throws once the service has taken no request for 10 s, and no transfer after that lands until the
    // counters are cleared.
    std::vector<LinkFence> write_transfer(std::span<const WriteRequest> writes);
    // Posts the transfer's writes up to the first that finds no link with room, without waiting; returns how many.
    // `fences` then covers what it covered before and these: pass the same ones to post the rest of a transfer.
    size_t try_write_transfer(std::span<const WriteRequest> writes, std::vector<LinkFence>& fences);
    // Whether the writes behind `fence` have landed on this chip, its destination. Touches nothing posting changes.
    bool landed(const LinkFence& fence) const;
    // Counts this client's transfers from 0 again and catches up with what other clients have posted meanwhile. Only
    // after the counters were cleared: see HostRdmaService::clear_transfers.
    void restart_transfers();

    // Whether the service has taken every posted request.
    bool drained();
    // Throws once the service has taken no request for 10 s.
    void drain();

    // How many writes from `source` on `flow` have landed on this chip.
    uint32_t completions(DomainId source, uint32_t flow) const;

    const ServiceInfo& info() const { return info_; }
    // The owner registers what it opened or added after the client was made.
    void add_channel(FabricNodeId dst, uint32_t entry);
    void add_domain(DomainId domain, const DomainCompletions& completions) { info_.domains[domain] = completions; }
    void remove_domain(DomainId domain) { info_.domains.erase(domain); }
    void add_source(DomainId source, uint32_t slot) { info_.sources[source] = slot; }
    void remove_source(DomainId source) { info_.sources.erase(source); }

private:
    struct Channel {
        uint32_t produced = 0;
        uint32_t consumed = 0;  // when last read
        uint32_t room() const { return service_abi::QUEUE_DEPTH - (produced - consumed); }
    };
    Channel& channel(uint32_t entry);
    // Reads where the channel's queue stands.
    void read_positions(uint32_t entry, Channel& ch) const;
    bool is_dram_core(const tt_metal::CoreCoord& core) const;
    DomainCompletions domain_completions(const WriteRequest& request) const;
    // Where a write on a flow, or a transfer's write on the `link`th channel toward its destination, is counted.
    CompletionRegion flow_counter(const WriteRequest& request) const;
    CompletionRegion link_counter(const WriteRequest& write, uint32_t link) const;
    const std::vector<uint32_t>& channels_toward(FabricNodeId dst) const;
    uint32_t channel_addr(uint32_t entry) const;
    uint32_t posted_addr(uint32_t entry) const;
    void read_consumed(uint32_t entry, Channel& ch) const;
    service_abi::Request encode(const WriteRequest& request, const CompletionRegion& counter) const;
    // Splits the requests into each channel's share, up to the first that finds no room if `only_with_room`. Adds the
    // requests to `shares`, by channel entry, and returns how many it took. With `transfer`, the requests are a
    // transfer's: each takes the link with the fewest bytes, and `transfer` gets the number of writes behind each
    // counter as its target.
    using Shares = std::array<std::vector<service_abi::Request>, service_abi::MAX_CHANNELS>;
    size_t split(
        std::span<const WriteRequest> requests,
        bool only_with_room,
        Shares& shares,
        std::vector<LinkFence>* transfer = nullptr);
    // Posts shares that split found room for, or waits for room.
    void post(Shares& shares);
    void post_all(Shares& shares);
    // Counts the writes `posting` has (split's `transfer`) as posted, and brings `fences` up to them.
    void add_to_fences(std::span<const LinkFence> posting, std::vector<LinkFence>& fences);
    // Posts requests the entry's queue has room for, with one update of its posted count.
    void post(uint32_t entry, std::span<const service_abi::Request> requests);

    std::unique_ptr<ServiceL1> l1_;
    ServiceInfo info_;
    std::unordered_map<uint32_t, Channel> channels_;
    // Which of the channels toward a destination its next transfer write takes if they are level, so that single
    // writes take turns.
    std::unordered_map<FabricNodeId, uint32_t> next_link_;
    // How many transfer writes this client has posted to each chip over each link: what the link's counter there
    // reaches once they have all landed.
    std::unordered_map<FabricNodeId, std::array<uint32_t, service_abi::TRANSFER_LINKS>> transfer_writes_;
    // Row-major over [0, dram_grid_width_) x [0, dram_grid_height_): whether each virtual core is a DRAM core.
    std::vector<uint8_t> dram_grid_;
    size_t dram_grid_width_ = 0;
    size_t dram_grid_height_ = 0;
};

}  // namespace tt::tt_fabric::host_rdma
