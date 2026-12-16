// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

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

// Added to the 32-bit counter at `addr` on the destination chip once every packet of the write has landed.
struct Completion {
    tt_metal::CoreCoord virtual_core;
    uint64_t addr = 0;
    uint32_t increment = 1;
};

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
    std::optional<Completion> completion;
};

// Everything a client needs of a running service. Fixed once the service's owner has opened its channels.
struct ServiceInfo {
    FabricNodeId node{MeshId{0}, 0};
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
};

// The service core's L1, by L1 address (an implementation adds any NoC offset).
class ServiceL1 {
public:
    virtual ~ServiceL1() = default;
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

    // Posts requests in order until one finds its channel's queue full, without waiting; returns how many were
    // posted. `flow` picks among the channels toward a request's destination, so a caller can keep one transfer on
    // one router.
    size_t try_write_batch(std::span<const WriteRequest> requests, uint32_t flow = 0);
    // Waits for room. Returns once posted, not once the data has landed (see Completion).
    void write_batch(std::span<const WriteRequest> requests, uint32_t flow = 0);
    // Whether the service has taken every posted request.
    bool drained();
    void drain();

    const ServiceInfo& info() const { return info_; }
    // The owner registers a channel it opened after the client was made.
    void add_channel(FabricNodeId dst, uint32_t entry);

private:
    struct Channel {
        uint32_t produced = 0;
        uint32_t consumed = 0;
    };

    Channel& channel(uint32_t entry);
    bool is_dram_core(const tt_metal::CoreCoord& core) const;
    service_abi::Request encode(const WriteRequest& request) const;
    uint32_t channel_entry(const WriteRequest& request, uint32_t flow) const;
    uint32_t channel_addr(uint32_t entry) const;
    uint32_t read_consumed(uint32_t entry, Channel& ch) const;

    std::unique_ptr<ServiceL1> l1_;
    ServiceInfo info_;
    std::unordered_map<uint32_t, Channel> channels_;
    // Row-major over [0, dram_grid_width_) x [0, dram_grid_height_): whether each virtual core is a DRAM core.
    std::vector<uint8_t> dram_grid_;
    size_t dram_grid_width_ = 0;
    size_t dram_grid_height_ = 0;
};

}  // namespace tt::tt_fabric::host_rdma
