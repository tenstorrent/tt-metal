// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "host_rdma_benchmark_program.hpp"
#include "fabric_ubench_drainer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <sched.h>
#include <span>
#include <thread>
#include <utility>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>

#include "distributed/mesh_device_impl.hpp"
#include "impl/allocator/allocator.hpp"
#include "hostdev/fabric_edm_packet_header.hpp"
#include <hostdevcommon/fabric_common.h>
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/builder/connection_writer_adapter.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma_client.hpp"

namespace tt::tt_fabric::bench {
namespace {
namespace abi = host_rdma::service_abi;
namespace dist = tt_metal::distributed;
using tt_metal::CoreCoord;
using tt_metal::NOC;

struct Sink {
    CoreCoord core;
    CoreCoord poster;
    uint32_t entry;
    uint32_t packets;
    std::vector<uint32_t> source;
    std::vector<host_rdma::WriteRequest> writes;
    // Each descriptor's completion increment.
    std::vector<uint8_t> increments;
};

uint32_t read_word(tt_metal::IDevice* device, CoreCoord core, uint32_t addr) {
    std::vector<uint32_t> words;
    tt_metal::detail::ReadFromDeviceL1(device, core, addr, sizeof(uint32_t), words);
    return words.at(0);
}

// Pins the calling thread, and the threads it starts later, to the CPUs of the chip's NUMA node. Host posting goes
// over PCIe: on a two-socket host, a thread on the far socket was 24-31% slower on small requests, and an unpinned
// process lands on either socket. Returns the node, or -1 when it cannot pin.
int pin_to_numa_node(ChipId chip) {
    const auto node = tt_metal::MetalContext::instance().get_cluster().get_numa_node_for_device(chip);
    std::ifstream file("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist");
    std::string list;
    cpu_set_t cpus;
    CPU_ZERO(&cpus);
    if (std::getline(file, list)) {
        // Comma-separated CPUs and ranges, for example "0-15,32-47".
        for (size_t at = 0; at < list.size();) {
            const auto end = std::min(list.find(',', at), list.size());
            const auto range = list.substr(at, end - at);
            const auto dash = range.find('-');
            const int first = std::stoi(range.substr(0, dash));
            const int last = dash == std::string::npos ? first : std::stoi(range.substr(dash + 1));
            for (int cpu = std::max(first, 0); cpu <= last && cpu < CPU_SETSIZE; ++cpu) {
                CPU_SET(cpu, &cpus);
            }
            at = end + 1;
        }
    }
    if (CPU_COUNT(&cpus) == 0 || sched_setaffinity(0, sizeof(cpus), &cpus) != 0) {
        log_warning(tt::LogTest, "Could not pin the host thread to NUMA node {} of chip {}", node, chip);
        return -1;
    }
    return static_cast<int>(node);
}

constexpr uint32_t kDescriptorCount = 8;

// Each descriptor's completion increment. Batch: within a batch, a run of writes to one counter counts with its last.
std::vector<uint8_t> increments(const std::vector<host_rdma::WriteRequest>& writes, Completion mode, uint32_t batch) {
    std::vector<uint8_t> out(writes.size(), mode == Completion::Request ? 1 : 0);
    if (mode != Completion::Batch) {
        return out;
    }
    const auto same_counter = [](const host_rdma::WriteRequest& a, const host_rdma::WriteRequest& b) {
        return a.dst == b.dst && a.dst_domain == b.dst_domain && a.flow == b.flow;
    };
    for (size_t first = 0; first < writes.size();) {
        size_t end = first + 1;
        while (end < writes.size() && end % batch != 0 && same_counter(writes[first], writes[end])) {
            ++end;
        }
        out[end - 1] = static_cast<uint8_t>(end - first);
        first = end;
    }
    return out;
}

// Keep eight descriptors for batching even when eight distinct payloads would exceed worker L1.
// Use the same source footprint for the DRAM comparison.
constexpr uint32_t source_regions(uint32_t request_bytes) {
    constexpr uint32_t budget = 1u << 20;
    return request_bytes <= budget / kDescriptorCount ? kDescriptorCount : 1;
}

constexpr uint32_t kDramAlignment = 64;
constexpr auto kTimeout = std::chrono::seconds(10);

uint32_t channel_address(const host_rdma::ServiceInfo& info, uint32_t index) {
    return info.layout_addr + offsetof(abi::Layout, channels) + index * sizeof(abi::ChannelEntry);
}

uint32_t posted_address(const host_rdma::ServiceInfo& info, uint32_t index) {
    return info.layout_addr + offsetof(abi::Layout, header) + offsetof(abi::Header, posted) + index;
}

// Only the attached client knows about synthetic channels. No real router
// channels may be opened by the owner during this run.
void install_sink(
    host_rdma::ServiceInfo& info,
    host_rdma::ServiceL1& l1,
    ChipId chip,
    FabricNodeId dst,
    uint32_t index,
    const SenderWorkerAdapterSpec& spec) {
    const auto& control_plane = tt_metal::MetalContext::instance().get_control_plane();
    auto& entries = info.channels_toward[dst];
    const auto addr = channel_address(info, index);
    abi::ChannelEntry ch{};
    ch.direction = control_plane.routing_direction_to_eth_direction(
        control_plane.get_forwarding_direction(info.node, dst).value());
    ch.router_x = spec.edm_noc_x;
    ch.router_y = spec.edm_noc_y;
    ch.slots_base = spec.edm_buffer_base_addr;
    ch.num_slots = spec.num_buffers_per_channel;
    ch.slot_bytes = spec.buffer_size_bytes;
    ch.free_slots_stream = FabricDrainer::credit_stream();
    ch.connection_semaphore_addr = spec.edm_connection_handshake_addr;
    ch.connection_info_addr = spec.edm_worker_location_info_addr;
    ch.producer_cursor_addr = spec.buffer_index_semaphore_id;
    l1.write(addr, &ch, offsetof(abi::ChannelEntry, queue));
    tt_metal::MetalContext::instance().get_cluster().l1_barrier(chip);
    const auto active_addr = info.layout_addr + offsetof(abi::Layout, header) + offsetof(abi::Header, active_channels);
    uint32_t active = 0;
    l1.read(active_addr, &active, sizeof(active));
    active |= 1u << index;
    l1.fence();
    l1.write(active_addr, &active, sizeof(active));
    l1.fence();
    entries.push_back(index);
}

// Decode the source table one action at a time, independently of the kernel's route writer.
void verify_route(const HybridMeshPacketHeader& header, FabricNodeId dst, const routing_l1_info_t& table) {
    TT_FATAL(
        header.dst_start_chip_id == dst.chip_id && header.dst_start_mesh_id == *dst.mesh_id &&
            header.routing_fields.value == 0 && header.mcast_params_64 == 0,
        "Wrong unicast destination");
    const auto y = table.mesh_y_size;
    const auto x = table.mesh_x_size;
    TT_FATAL(y && x && x + y <= sizeof(header.route_buffer) && dst.chip_id < x * y, "Invalid route dimensions");
    const auto* vectors = table.route_table_2d.action_vectors;
    const auto* row_y = Routing2DCodec::y_row(vectors, y, dst.chip_id / x);
    const auto* row_x = Routing2DCodec::x_row(vectors, y, x, dst.chip_id % x);
    for (uint32_t i = 0; i < y; ++i) {
        const auto action = Routing2DCodec::widen(Fabric2DAxis::Y, Routing2DCodec::get_action_2bit(row_y, i));
        TT_FATAL(header.route_buffer[i] == action, "Wrong Y action at {}", i);
    }
    for (uint32_t i = 0; i < x; ++i) {
        auto action = Routing2DCodec::widen(Fabric2DAxis::X, Routing2DCodec::get_action_2bit(row_x, i));
        if (i == dst.chip_id % x) {
            action |= Routing2DCodec::ACTION_LOCAL_DELIVER;
        }
        TT_FATAL(header.route_buffer[y + i] == action, "Wrong X action at {}", i);
    }
}

void verify_sink(
    tt_metal::IDevice* device,
    const FabricDrainer& layout,
    const Sink& sink,
    const routing_l1_info_t& table,
    const host_rdma::CompletionRegion& completions,
    uint32_t packet_payload) {
    auto read = [&](uint32_t addr) { return read_word(device, sink.core, addr); };
    const auto spec = layout.connection(device->worker_core_from_logical_core(sink.core));
    const auto cursor = spec.buffer_index_semaphore_id;
    const auto depth = spec.num_buffers_per_channel;
    TT_FATAL(read(layout.status_address()) == EDMStatus::TERMINATED, "Sink did not terminate");
    TT_FATAL(
        read(cursor + offsetof(SenderChannelProducerCursor, write_counter)) == sink.packets, "Wrong producer count");
    TT_FATAL(
        read(cursor + offsetof(SenderChannelProducerCursor, write_index)) == sink.packets % depth, "Wrong write index");
    TT_FATAL(
        read(spec.edm_worker_location_info_addr + offsetof(EDMChannelWorkerLocationInfo, edm_read_counter)) ==
            sink.packets,
        "Wrong credit count");
    const auto request_bytes = sink.writes.front().size;
    const auto packets_per_request = tt::div_up(request_bytes, packet_payload);
    // A sink returns credits without executing the NoC commands. Check all retained slots after wraparound.
    const auto header_bytes = get_tt_fabric_packet_header_size_bytes();
    TT_FATAL(header_bytes == sizeof(HybridMeshPacketHeader), "Expected the default 2D packet header");
    const auto& hal = tt_metal::MetalContext::instance().hal();
    for (uint32_t p = sink.packets - depth; p < sink.packets; ++p) {
        const auto addr = spec.edm_buffer_base_addr + (p % depth) * spec.buffer_size_bytes;
        const auto slot = (p / packets_per_request) % sink.writes.size();
        const auto part = p % packets_per_request;
        const auto offset = (slot % source_regions(request_bytes)) * request_bytes + part * packet_payload;
        const auto bytes = std::min(packet_payload, request_bytes - part * packet_payload);
        std::vector<uint32_t> actual;
        tt_metal::detail::ReadFromDeviceL1(device, sink.core, addr, header_bytes + bytes, actual);
        TT_FATAL(actual.size() * sizeof(uint32_t) == header_bytes + bytes, "Short slot read");
        std::array<uint32_t, sizeof(HybridMeshPacketHeader) / sizeof(uint32_t)> words;
        std::copy_n(actual.begin(), words.size(), words.begin());
        const auto header = std::bit_cast<HybridMeshPacketHeader>(words);
        const auto& write = sink.writes[slot];
        verify_route(header, write.dst, table);
        // A write's last packet carries its completion increment, if it has one.
        const auto increment = sink.increments[slot];
        const bool fused = part + 1 == packets_per_request && increment != 0;
        TT_FATAL(
            header.payload_size_bytes == bytes &&
                header.noc_send_type == (fused ? NOC_FUSED_UNICAST_ATOMIC_INC : NOC_UNICAST_WRITE),
            "Wrong header at sink {} packet {}",
            sink.core.str(),
            p);
        const auto address = fused ? header.command_fields.unicast_seminc_fused.noc_address
                                   : header.command_fields.unicast_write.noc_address;
        TT_FATAL(
            hal.get_noc_ucast_addr_x(address) == write.dst_at.virtual_core.x &&
                hal.get_noc_ucast_addr_y(address) == write.dst_at.virtual_core.y &&
                hal.get_noc_local_addr(address) == write.dst_at.addr + part * packet_payload,
            "Wrong write destination");
        if (fused) {
            const auto& cmd = header.command_fields.unicast_seminc_fused;
            const auto counter = completions.addr + host_rdma::OWN_DOMAIN_SLOT * sizeof(abi::CompletionRow) +
                                 write.flow * sizeof(uint32_t);
            TT_FATAL(
                hal.get_noc_ucast_addr_x(cmd.semaphore_noc_address) == completions.virtual_core.x &&
                    hal.get_noc_ucast_addr_y(cmd.semaphore_noc_address) == completions.virtual_core.y &&
                    hal.get_noc_local_addr(cmd.semaphore_noc_address) == counter && cmd.val == increment && cmd.flush,
                "Wrong completion command for flow {}",
                write.flow);
        }
        TT_FATAL(
            std::equal(
                actual.begin() + header_bytes / sizeof(uint32_t),
                actual.end(),
                sink.source.begin() + offset / sizeof(uint32_t)),
            "Wrong payload at sink {} packet {}",
            sink.core.str(),
            p);
    }
}

std::optional<FabricNodeId> find_neighbor(
    const dist::MeshDevice& mesh, const dist::MeshDevice& unit, std::optional<FabricNodeId> exclude = std::nullopt) {
    const auto& cp = tt_metal::MetalContext::instance().get_control_plane();
    const auto src = cp.get_fabric_node_id_from_physical_chip_id(unit.get_devices().front()->id());
    for (const auto* other : mesh.get_devices()) {
        const auto node = cp.get_fabric_node_id_from_physical_chip_id(other->id());
        if (node != src && node != exclude && are_intra_mesh_neighbors(unit, src, node)) {
            return node;
        }
    }
    return std::nullopt;
}

FabricNodeId neighbor(
    const dist::MeshDevice& mesh, const dist::MeshDevice& unit, std::optional<FabricNodeId> exclude = std::nullopt) {
    const auto node = find_neighbor(mesh, unit, exclude);
    TT_FATAL(node.has_value(), "Requires a valid intra-mesh neighbor for header generation");
    return *node;
}

void validate(const InjectionCase& test, uint32_t packet_payload) {
    TT_FATAL(
        !test.writes_per_sink.empty() && test.writes_per_sink.size() + test.idle_channels <= abi::MAX_CHANNELS &&
            test.depth,
        "Invalid sink count or depth");
    TT_FATAL(
        test.request_bytes && test.request_bytes <= (1u << 20) && test.request_bytes % abi::NOC_ALIGNMENT == 0,
        "Invalid request size");
    TT_FATAL(
        test.batch_size && kDescriptorCount % test.batch_size == 0 && abi::QUEUE_DEPTH % test.batch_size == 0,
        "Batch must divide both rings");
    TT_FATAL(test.outstanding >= test.batch_size && test.outstanding <= abi::QUEUE_DEPTH, "Invalid outstanding limit");
    TT_FATAL(
        !test.change_routes || (test.poster == Poster::Tensix && test.writes_per_sink.size() == 1),
        "Changing routes requires one synthetic device-posted channel");
    TT_FATAL(test.warmup_per_sink % kDescriptorCount == 0, "Warmup must end at the start of the descriptor ring");
    TT_FATAL(
        !test.calibration_delay || (test.poster == Poster::Tensix && test.writes_per_sink.size() == 1 &&
                                    test.writes_per_sink.front() % (2 * test.batch_size) == 0),
        "Calibration needs one device poster with a batch-aligned midpoint");
    for (auto count : test.writes_per_sink) {
        const uint64_t total = static_cast<uint64_t>(count) + test.warmup_per_sink;
        const auto parts = tt::div_up(test.request_bytes, packet_payload);
        TT_FATAL(
            count > 1 && count % test.batch_size == 0 && count * uint64_t{parts} >= test.depth,
            "Need whole batches and a full ring");
        TT_FATAL(total * parts <= std::numeric_limits<uint32_t>::max(), "Packet counter overflow");
    }
}

// Each channel's source regions, in one place per channel: worker (0, 0)'s L1, one after another, or one page of an
// interleaved DRAM buffer, so channel c reads from DRAM bank c, as a migration reads different pages.
struct SourceStorage {
    std::shared_ptr<dist::MeshBuffer> buffer;
    std::vector<CoreCoord> core;
    std::vector<uint32_t> base;
};

SourceStorage allocate_source(
    dist::MeshDevice& mesh,
    tt_metal::IDevice* device,
    NOC noc,
    Source source,
    uint32_t channels,
    uint32_t channel_bytes,
    uint32_t l1_base) {
    const auto& context = tt_metal::MetalContext::instance();
    SourceStorage storage;
    if (source == Source::L1) {
        const auto& hal = context.hal();
        const auto end = hal.get_dev_addr(tt_metal::HalProgrammableCoreType::TENSIX, tt_metal::HalL1MemAddrType::BASE) +
                         hal.get_dev_size(tt_metal::HalProgrammableCoreType::TENSIX, tt_metal::HalL1MemAddrType::BASE);
        TT_FATAL(l1_base + channels * channel_bytes <= end, "Source exceeds L1");
        for (uint32_t c = 0; c < channels; ++c) {
            storage.core.push_back(mesh.worker_core_from_logical_core({0, 0}));
            storage.base.push_back(l1_base + c * channel_bytes);
        }
        return storage;
    }
    storage.buffer = dist::MeshBuffer::create(
        dist::ReplicatedBufferConfig{.size = channels * channel_bytes},
        dist::DeviceLocalBufferConfig{.page_size = channel_bytes, .buffer_type = tt_metal::BufferType::DRAM},
        &mesh);
    const auto& soc = context.get_cluster().get_soc_desc(device->id());
    for (uint32_t bank = 0; bank < channels; ++bank) {
        const auto view = device->allocator_impl()->get_dram_channel_from_bank_id(bank);
        storage.core.push_back(soc.get_preferred_worker_core_for_dram_view(view, static_cast<uint8_t>(noc)));
        storage.base.push_back(
            storage.buffer->address() + device->allocator()->get_bank_offset(tt_metal::BufferType::DRAM, bank));
        TT_FATAL(
            storage.base.back() % kDramAlignment == 0,
            "DRAM source 0x{:x} is off the read alignment",
            storage.base.back());
    }
    return storage;
}

void add_poster(
    tt_metal::Program& program,
    tt_metal::IDevice* device,
    const Sink& sink,
    NOC noc,
    uint32_t base,
    const host_rdma::ServiceInfo& info,
    uint32_t index,
    const InjectionCase& test) {
    std::vector<uint32_t> words((abi::LAYOUT_ALIGNMENT + sink.writes.size() * sizeof(abi::Request)) / sizeof(uint32_t));
    for (uint32_t j = 0; j < sink.writes.size(); ++j) {
        const auto& w = sink.writes[j];
        abi::Request req{};
        const auto core = [](const CoreCoord& c) { return abi::noc_core(c.x, c.y); };
        const auto counters = info.completions();
        req.source = {.addr = w.src.addr, .core = core(w.src.virtual_core), .size = w.size};
        req.target = {
            .addr = w.dst_at.addr,
            .node = abi::fabric_node(static_cast<uint16_t>(*w.dst.mesh_id), static_cast<uint16_t>(w.dst.chip_id)),
            .core = core(w.dst_at.virtual_core),
            .counter_core = core(counters.virtual_core),
            .counter_addr = static_cast<uint32_t>(
                counters.addr + host_rdma::OWN_DOMAIN_SLOT * sizeof(abi::CompletionRow) + w.flow * sizeof(uint32_t)),
            .increment = sink.increments[j]};
        std::memcpy(words.data() + (abi::LAYOUT_ALIGNMENT + j * sizeof(req)) / sizeof(uint32_t), &req, sizeof(req));
    }
    tt_metal::detail::WriteToDeviceL1(device, sink.poster, base, words);
    std::map<std::string, std::string> defines;
    if (test.poster_dither_cycles != 0) {
        defines.emplace("POSTER_DITHER_CYCLES", std::to_string(test.poster_dither_cycles));
    }
    auto kernel = tt_metal::CreateKernel(
        program,
        "tests/tt_metal/tt_metal/perf_microbenchmark/routing/kernels/tt_fabric_host_rdma_poster.cpp",
        sink.poster,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0, .noc = noc, .defines = std::move(defines)});
    const auto count = test.writes_per_sink[index];
    const auto pause_after = test.calibration_delay ? test.warmup_per_sink + count / 2 : 0;
    tt_metal::SetRuntimeArgs(
        program,
        kernel,
        sink.poster,
        {static_cast<uint32_t>(info.virtual_core.x),
         static_cast<uint32_t>(info.virtual_core.y),
         channel_address(info, sink.entry),
         base,
         static_cast<uint32_t>(sink.writes.size()),
         test.batch_size,
         test.outstanding,
         count + test.warmup_per_sink,
         pause_after,
         test.calibration_delay,
         test.dither_seed * 2654435761u + index,
         posted_address(info, sink.entry)});
}

void post_host(
    host_rdma::HostRdmaClient& client,
    host_rdma::ServiceL1& l1,
    const std::vector<Sink>& sinks,
    const InjectionCase& test,
    InjectionResult& result) {
    using Clock = std::chrono::steady_clock;
    auto post = [&](const std::vector<uint32_t>& counts, uint32_t initial) {
        const auto max_count = *std::max_element(counts.begin(), counts.end());
        for (uint32_t i = 0; i < max_count; i += test.batch_size) {
            for (uint32_t c = 0; c < sinks.size(); ++c) {
                if (i >= counts[c]) {
                    continue;
                }
                if (test.outstanding < abi::QUEUE_DEPTH) {
                    const auto deadline = Clock::now() + kTimeout;
                    uint32_t consumed = 0;
                    do {
                        l1.read(
                            channel_address(client.info(), sinks[c].entry) + offsetof(abi::ChannelEntry, consumed),
                            &consumed,
                            sizeof(consumed));
                        TT_FATAL(Clock::now() < deadline, "Channel {} stalled at {}", c, consumed);
                    } while (initial + i + test.batch_size - consumed > test.outstanding);
                }
                client.write_batch(std::span(sinks[c].writes).subspan(i % kDescriptorCount, test.batch_size));
            }
        }
    };
    post(std::vector<uint32_t>(sinks.size(), test.warmup_per_sink), 0);
    client.drain();
    const auto start = Clock::now();
    post(test.writes_per_sink, test.warmup_per_sink);
    const auto issued = Clock::now();
    client.drain();
    result.host_retire_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    result.host_issue_us = std::chrono::duration<double, std::micro>(issued - start).count();
}

void post_device(
    tt_metal::IDevice* device,
    uint32_t base,
    host_rdma::ServiceL1& l1,
    const host_rdma::ServiceInfo& info,
    const std::vector<Sink>& sinks,
    const InjectionCase& test) {
    std::vector<uint32_t> go{1};
    for (const auto& sink : sinks) {
        tt_metal::detail::WriteToDeviceL1(device, sink.poster, base, go);
    }
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    for (uint32_t c = 0; c < sinks.size(); ++c) {
        const auto expected = test.writes_per_sink[c] + test.warmup_per_sink;
        uint32_t consumed = 0;
        do {
            l1.read(
                channel_address(info, sinks[c].entry) + offsetof(abi::ChannelEntry, consumed),
                &consumed,
                sizeof(consumed));
            TT_FATAL(
                std::chrono::steady_clock::now() < deadline, "Channel {} retired {}/{} writes", c, consumed, expected);
            if (consumed != expected) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        } while (consumed != expected);
    }
}
}  // namespace

InjectionResult HostRdmaBenchmark::run(const InjectionCase& test) const {
    validate(test, packet_payload_);
    auto& context = tt_metal::MetalContext::instance();
    auto* device = unit_->get_devices().front();
    const auto chip = device->id();
    const auto& fabric = context.get_control_plane().get_fabric_context();
    const auto& router = fabric.get_builder_context().get_fabric_router_config();
    const auto noc = router.requires_forced_assignment_to_noc1() ? NOC::NOC_1 : NOC::NOC_0;
    const auto dst = neighbor(*mesh_, *unit_);
    static_assert(2 * abi::MAX_CHANNELS <= abi::FLOWS_PER_DOMAIN);
    const auto channels = static_cast<uint32_t>(test.writes_per_sink.size());
    const auto grid = unit_->compute_with_storage_grid_size();
    const uint32_t open_channels = channels + test.idle_channels;
    TT_FATAL(grid.x >= open_channels && grid.y >= 3, "Need independent poster, source and sink cores");
    const uint32_t base = device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);
    TT_FATAL(fabric.get_fabric_max_payload_size_bytes() == packet_payload_, "Unexpected payload size");
    FabricDrainer drainer(*unit_, test.depth, fabric.get_fabric_channel_buffer_size_bytes(), base);
    const uint32_t stride = tt::align(test.request_bytes, kDramAlignment);
    const uint32_t regions = source_regions(test.request_bytes);
    const uint32_t channel_bytes = regions * stride;
    auto source = allocate_source(*unit_, device, noc, test.source, channels, channel_bytes, base);
    std::vector<uint32_t> data(channels * channel_bytes / sizeof(uint32_t), 0xbad0bad0);
    const auto destination = unit_->worker_core_from_logical_core({0, 0});
    const auto parts = tt::div_up(test.request_bytes, packet_payload_);
    std::vector<Sink> sinks;
    for (uint32_t c = 0; c < channels; ++c) {
        const uint32_t total = test.warmup_per_sink + test.writes_per_sink[c];
        auto& sink = sinks.emplace_back(Sink{
            {c, 1},
            {c, 2},
            c,
            total * parts,
            std::vector<uint32_t>(regions * test.request_bytes / sizeof(uint32_t)),
            {}});
        std::iota(sink.source.begin(), sink.source.end(), 0x11000000u * (c + 1));
        const auto channel_offset = c * channel_bytes;
        for (uint32_t j = 0; j < regions; ++j) {
            const auto offset = channel_offset + j * stride;
            std::copy_n(
                sink.source.data() + j * test.request_bytes / sizeof(uint32_t),
                test.request_bytes / sizeof(uint32_t),
                data.data() + offset / sizeof(uint32_t));
        }
        for (uint32_t j = 0; j < kDescriptorCount; ++j) {
            const auto offset = (j % regions) * stride;
            host_rdma::WriteRequest w{
                .src = {source.core[c], source.base[c] + offset},
                .dst = dst,
                .dst_at = {destination, base + channel_offset + offset},
                .size = test.request_bytes,
                .dst_domain = std::nullopt,
                // Any flow but the channel's index: it only names the counter.
                .flow = channels + c,
                .link = c};
            sink.writes.push_back(w);
        }
        if (test.change_routes) {
            // A period of eight one-packet writes would always hit the same route on slot reuse.
            // Revisit every source with the opposite destination in the second period.
            const auto other = neighbor(*mesh_, *unit_, dst);
            for (uint32_t j = 0; j < kDescriptorCount; ++j) {
                auto w = sink.writes[j];
                if (j % 2) {
                    sink.writes[j].dst = other;
                } else {
                    w.dst = other;
                }
                // Exercise the other end of the completion row on slot reuse.
                w.flow = abi::FLOWS_PER_DOMAIN - 1;
                sink.writes.push_back(w);
            }
        }
        sink.increments =
            increments(sink.writes, test.poster == Poster::Host ? Completion::Batch : test.completion, test.batch_size);
    }
    auto& queue = unit_->mesh_command_queue(0);
    if (source.buffer) {
        dist::EnqueueWriteMeshBuffer(queue, source.buffer, data, true);
    } else {
        tt_metal::detail::WriteToDeviceL1(device, {0, 0}, base, data);
    }
    // The service picks the first DRAM core metal takes whose NIU is in stream mode on the routers' credit NoC.
    auto services = host_rdma::HostRdmaService::create(unit_, host_rdma::ServiceCore::Dram);
    auto info = services.at(chip)->info();
    auto l1 = std::make_unique<host_rdma::UmdServiceL1>(*context.get_cluster().get_driver(), chip, info);
    auto program = tt_metal::CreateProgram(*unit_);
    std::vector<uint32_t> poison(
        test.depth * fabric.get_fabric_channel_buffer_size_bytes() / sizeof(uint32_t), 0xdeadbeef);
    for (uint32_t c = 0; c < channels; ++c) {
        const auto& sink = sinks[c];
        drainer.reset(device, sink.core);
        const auto spec = drainer.connection(unit_->worker_core_from_logical_core(sink.core));
        tt_metal::detail::WriteToDeviceL1(device, sink.core, spec.edm_buffer_base_addr, poison);
        const uint32_t credit_rtt = (c < test.credit_rtt_per_sink.size()) ? test.credit_rtt_per_sink[c] : 0u;
        drainer.add_kernel(
            program,
            sink.core,
            sink.packets,
            noc,
            test.warmup_per_sink * parts,
            credit_rtt,
            test.credit_dither_cycles,
            test.dither_seed * 2246822519u + c);
        if (test.poster == Poster::Tensix) {
            add_poster(program, device, sink, noc, base, info, c, test);
        }
    }
    // An idle channel's sink only opens and closes its connection.
    std::vector<CoreCoord> sink_cores;
    for (uint32_t c = 0; c < open_channels; ++c) {
        sink_cores.push_back(c < channels ? sinks[c].core : CoreCoord{c, 1});
        if (c >= channels) {
            drainer.reset(device, sink_cores[c]);
            drainer.add_kernel(program, sink_cores[c], /*packets=*/0, noc);
        }
    }
    dist::MeshWorkload workload;
    workload.add_program(dist::MeshCoordinateRange(unit_->shape()), std::move(program));
    dist::EnqueueMeshWorkload(queue, workload, false);
    const auto deadline = std::chrono::steady_clock::now() + kTimeout;
    for (uint32_t c = 0; c < open_channels; ++c) {
        const auto& core = sink_cores[c];
        while (read_word(device, core, drainer.status_address()) != EDMStatus::READY_FOR_TRAFFIC) {
            TT_FATAL(std::chrono::steady_clock::now() < deadline, "Sink {} never ready", core.str());
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        install_sink(info, *l1, chip, dst, c, drainer.connection(unit_->worker_core_from_logical_core(core)));
    }
    InjectionResult result;
    result.service_core = info.virtual_core;
    result.noc = static_cast<uint32_t>(noc);
    result.slot_bytes = fabric.get_fabric_channel_buffer_size_bytes();
    result.host_numa_node = host_numa_node_;
    result.clock_mhz = context.get_cluster().get_device_aiclk(chip);
    TT_FATAL(result.clock_mhz > 0, "Missing device clock");
    {
        host_rdma::UmdServiceL1 header_reader(*context.get_cluster().get_driver(), chip, info);
        abi::Header header{};
        header_reader.read(info.layout_addr, &header, sizeof(header));
        TT_FATAL(
            header.max_payload == packet_payload_,
            "The service sends {} B a packet, not {} B",
            header.max_payload,
            packet_payload_);
    }
    if (test.poster == Poster::Host) {
        auto& transport = *l1;
        host_rdma::HostRdmaClient client(std::move(l1), info);
        post_host(client, transport, sinks, test, result);
    } else {
        post_device(device, base, *l1, info, sinks, test);
    }

    // The service has finished copying its routing table by the time it retires the last request.
    host_rdma::UmdServiceL1 reader(*context.get_cluster().get_driver(), chip, info);
    abi::Header layout{};
    reader.read(info.layout_addr, &layout, sizeof(layout));
    routing_l1_info_t table{};
    reader.read(layout.routing_table_addr, &table, sizeof(table));
    result.staging_slots = layout.staging_slots;
    result.staging_stride = layout.staging_stride;
    // Drainers terminate only after acknowledging the service's close requests.
    services.clear();
    dist::Finish(queue);
    uint64_t first = std::numeric_limits<uint64_t>::max();
    uint64_t last = 0;
    for (const auto& sink : sinks) {
        verify_sink(device, drainer, sink, table, info.completions(), packet_payload_);
        const auto t = drainer.timestamps(device, sink.core);
        TT_FATAL(t.first > 0 && t.last > t.first, "Invalid timestamps on sink {}", sink.core.str());
        first = std::min(first, t.first);
        last = std::max(last, t.last);
        result.sinks.push_back({t.first, t.last});
    }
    for (auto& interval : result.sinks) {
        interval.start -= first;
        interval.end -= first;
    }
    result.elapsed_cycles = last - first;
    return result;
}

std::optional<std::string> unsupported_reason() {
    auto& context = tt_metal::MetalContext::instance();
    if (context.get_cluster().arch() != tt::ARCH::BLACKHOLE) {
        return "Blackhole only";
    }
    if (!context.hal().has_programmable_core_type(tt_metal::HalProgrammableCoreType::DRAM)) {
        return "no DRAM programmable cores (Blackhole firmware bundle 19.12.0 or later)";
    }
    if (context.get_cluster().number_of_devices() < 2) {
        return "needs two chips joined by the fabric";
    }
    return std::nullopt;
}

HostRdmaBenchmark::HostRdmaBenchmark(uint32_t packet_payload) : packet_payload_(packet_payload) {
    auto& context = tt_metal::MetalContext::instance();
    context.rtoptions().set_enable_fabric_host_rdma(true);
    FabricRouterConfig config;
    config.max_packet_payload_size_bytes = packet_payload_;
    SetFabricConfig(
        FabricConfig::FABRIC_2D,
        FabricReliabilityMode::STRICT_SYSTEM_HEALTH_SETUP_MODE,
        std::nullopt,
        FabricTensixConfig::DISABLED,
        FabricUDMMode::DISABLED,
        FabricManagerMode::DEFAULT,
        config);
    TT_FATAL(context.get_cluster().arch() == tt::ARCH::BLACKHOLE, "Requires Blackhole");
    // Pin before opening the mesh, so host buffers are allocated on the chip's node from the start.
    const auto planned = context.get_system_mesh().get_mapped_devices(dist::MeshShape(1, 1)).device_ids.at(0);
    if (planned.is_local()) {
        host_numa_node_ = pin_to_numa_node(planned.value());
    }
    mesh_ = dist::MeshDevice::create(dist::MeshDeviceConfig(context.get_system_mesh().shape()));
    unit_ = mesh_->create_submesh(dist::MeshShape(1, 1), dist::MeshCoordinate(0, 0));
    const auto chip = unit_->get_devices().front()->id();
    if (!planned.is_local() || planned.value() != chip) {
        host_numa_node_ = pin_to_numa_node(chip);
    }
    const auto& cp = context.get_control_plane();
    const auto src = cp.get_fabric_node_id_from_physical_chip_id(chip);
    const auto eth_chans = cp.get_forwarding_eth_chans_to_chip(src, neighbor(*mesh_, *unit_));
    TT_FATAL(!eth_chans.empty(), "No router forwards toward the neighbour");
    router_slots_ = cp.get_host_rdma_connection_info(src, eth_chans.front()).num_buffers_per_channel;
}

bool HostRdmaBenchmark::has_two_neighbors() const {
    return find_neighbor(*mesh_, *unit_, neighbor(*mesh_, *unit_)).has_value();
}

HostRdmaBenchmark::~HostRdmaBenchmark() {
    unit_.reset();
    mesh_->close();
}
}  // namespace tt::tt_fabric::bench
