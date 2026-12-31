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
    // the destination chip. Consecutive writes to one counter over one link add their count at once, when the last of
    // them lands. A flow's writes may take several links and land in any order, so a count of N does not say which N
    // landed: give a flow one transfer at a time, or wait for all of its writes (FlowTracker). The counters outlive the
    // client: one that starts over and counts its writes from 0 would see them landed too early.
    uint32_t flow = 0;
    // The link toward `dst` to take, modulo their number: the writes of one link count in order. Unset: the client
    // picks, and gives every link about the same number of bytes.
    std::optional<uint32_t> link;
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

    // This chip's completion counters.
    CompletionRegion completions() const;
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

// Posts write requests into a running service's channels and waits for them to be taken. Not thread safe.
// Only one client may post to a service. A new one takes over each channel's request counter from where the last one
// left it; after that, the last one (the service's own client included) must never post again: it would overwrite
// requests and make the service run old ones.
class HostRdmaClient {
public:
    HostRdmaClient(std::unique_ptr<ServiceL1> l1, ServiceInfo info);

    // Posts requests up to the first that finds no link with room, without waiting; returns how many. Each goes whole
    // over WriteRequest::link, or else over the link with room that has the fewest bytes of this call; there is no
    // order between links. Every posted write counts, even when the call stops part way.
    size_t try_write_batch(std::span<const WriteRequest> requests);
    // Waits for room. Returns once posted, not once the data has landed (see WriteRequest::flow). Throws after 10 s in
    // which the service took nothing, and writes it had posted may then never count: a caller that must account for
    // each uses try_write_batch.
    void write_batch(std::span<const WriteRequest> requests);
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
    bool is_dram_core(const tt_metal::CoreCoord& core) const;
    DomainCompletions domain_completions(const WriteRequest& request) const;
    const std::vector<uint32_t>& channels_toward(FabricNodeId dst) const;
    uint32_t channel_addr(uint32_t entry) const;
    uint32_t posted_addr(uint32_t entry) const;
    void read_consumed(uint32_t entry, Channel& ch) const;
    service_abi::Request encode(const WriteRequest& request) const;
    // Encodes the requests into each channel's share, up to the first that finds no room if `only_with_room`; returns
    // how many.
    using Shares = std::array<std::vector<service_abi::Request>, service_abi::MAX_CHANNELS>;
    size_t split(std::span<const WriteRequest> requests, bool only_with_room, Shares& shares);
    // post() needs room for all of `shares`; post_all() waits for it.
    void post(Shares& shares);
    void post_all(Shares& shares);
    // Posting: enqueue() what the queues have room for, then publish() the posted counts of those channels, a bit each.
    // All queues come before any count: a queue write right behind a count stalls the host.
    void enqueue(uint32_t entry, std::span<const service_abi::Request> requests);
    void publish(uint32_t entries);

    std::unique_ptr<ServiceL1> l1_;
    ServiceInfo info_;
    std::unordered_map<uint32_t, Channel> channels_;
    // The link a destination's next write takes if they are level, so that single writes take turns.
    std::unordered_map<FabricNodeId, uint32_t> next_link_;
    // Row-major over [0, dram_grid_width_) x [0, dram_grid_height_): whether each virtual core is a DRAM core.
    std::vector<uint8_t> dram_grid_;
    size_t dram_grid_width_ = 0;
    size_t dram_grid_height_ = 0;
};

}  // namespace tt::tt_fabric::host_rdma
