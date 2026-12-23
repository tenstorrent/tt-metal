// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <string>
#include <optional>
#include <cstdint>
#include <memory>
#include <vector>

#include <tt-metalium/mesh/mesh_device.hpp>

namespace tt::tt_fabric::bench {
inline constexpr uint32_t kDefaultPacketPayload = 4096;
// Device posters wait a pseudo-random 0-255 cycles before polling a blocked queue (see the poster kernel).
inline constexpr uint32_t kPosterDitherCycles = 256;

enum class Poster { Host, Tensix };
enum class Source { L1, Dram };
// How a device poster's writes count completions: none, once per batch (the batch's writes to one counter add their
// count with the last of them, as the host client does), or once per write.
enum class Completion { None, Batch, Request };

struct InjectionCase {
    Poster poster = Poster::Tensix;
    Source source = Source::L1;
    // Device posters; the host client always counts once per run (Batch).
    Completion completion = Completion::Request;
    uint32_t request_bytes = 4352;
    uint32_t batch_size = 8;
    uint32_t outstanding = 64;
    uint8_t depth = 16;
    uint32_t warmup_per_sink = 0;
    std::vector<uint32_t> writes_per_sink;
    // Channels open beside the busy ones and never given a request.
    uint32_t idle_channels = 0;
    std::vector<uint32_t> credit_rtt_per_sink;
    // Nonzero: each sink holds every credit for a pseudo-random time around its RTT (see FabricDrainer::add_kernel).
    uint32_t credit_dither_cycles = 0;
    uint32_t poster_dither_cycles = kPosterDitherCycles;
    uint32_t dither_seed = 1;
    uint32_t calibration_delay = 0;
    bool change_routes = false;
};

struct InjectionResult {
    double host_issue_us = 0;
    double host_retire_us = 0;
    tt_metal::CoreCoord service_core{};
    uint32_t noc = 0;
    uint32_t slot_bytes = 0;
    uint32_t clock_mhz = 0;
    // The service's staging slots, which bound the packets it can have in flight, and their size.
    uint32_t staging_slots = 0;
    uint32_t staging_stride = 0;
    // NUMA node the host thread was pinned to (the chip's), or -1 if pinning failed.
    int host_numa_node = -1;
    struct SinkInterval {
        uint64_t start;
        uint64_t end;
    };
    std::vector<SinkInterval> sinks;
    uint64_t elapsed_cycles = 0;
};

// Why this system cannot run the benchmark, or nothing if it can: the service needs Blackhole with DRAM programmable
// cores (firmware bundle 19.12.0 or later), and the fabric a second chip.
std::optional<std::string> unsupported_reason();

class HostRdmaBenchmark {
public:
    // Opens the fabric with this maximum packet payload.
    explicit HostRdmaBenchmark(uint32_t packet_payload = kDefaultPacketPayload);
    ~HostRdmaBenchmark();
    HostRdmaBenchmark(const HostRdmaBenchmark&) = delete;
    HostRdmaBenchmark& operator=(const HostRdmaBenchmark&) = delete;

    InjectionResult run(const InjectionCase& test) const;
    uint32_t packet_payload() const { return packet_payload_; }
    // Slots a real router gives the host_rdma channel at this packet size.
    uint32_t router_slots() const { return router_slots_; }
    // Whether the source chip has two distinct neighbours, which changing routes needs.
    bool has_two_neighbors() const;

private:
    uint32_t packet_payload_;
    uint32_t router_slots_ = 0;
    std::shared_ptr<tt_metal::distributed::MeshDevice> mesh_;
    std::shared_ptr<tt_metal::distributed::MeshDevice> unit_;
    int host_numa_node_ = -1;
};
}  // namespace tt::tt_fabric::bench
