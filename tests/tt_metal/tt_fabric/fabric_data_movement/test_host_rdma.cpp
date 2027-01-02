// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <random>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <fmt/ranges.h>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/utils/math.hpp>

#include "fabric_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "tt_metal/distributed/core_writer.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma_completions.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_interface.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"
#include <tt-umd-workload/cluster.hpp>

namespace tt::tt_fabric::fabric_router_tests {

namespace {

using tt::tt_fabric::host_rdma::FlowTracker;
using tt::tt_fabric::host_rdma::HostRdmaClient;
using tt::tt_fabric::host_rdma::ServiceInfo;
using tt::tt_fabric::host_rdma::WriteRequest;
namespace sabi = tt::tt_fabric::host_rdma::service_abi;

constexpr uint32_t kDataOffset = 64;
constexpr uint32_t kSrcOffset = 768 * 1024;

// PACKET_BYTES: the fabric's largest payload; 0: its default.
template <tt_fabric::FabricConfig CONFIG, size_t PACKET_BYTES = 0>
class HostRdmaFixture : public BaseFabricFixture {
public:
    static void SetUpTestSuite() {
        tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_host_rdma(true);
        tt_fabric::FabricRouterConfig router_config;
        if constexpr (PACKET_BYTES != 0) {
            router_config.max_packet_payload_size_bytes = PACKET_BYTES;
        } else if (const char* payload = std::getenv("HOST_RDMA_PACKET_PAYLOAD")) {
            // For the bandwidth runs.
            router_config.max_packet_payload_size_bytes = std::stoul(payload);
        }
        BaseFabricFixture::DoSetUpTestSuite(
            CONFIG,
            std::nullopt,
            tt_fabric::FabricTensixConfig::DISABLED,
            tt_fabric::FabricUDMMode::DISABLED,
            DEFAULT_WORKER_L1_SIZE,
            router_config);
    }
    static void TearDownTestSuite() {
        BaseFabricFixture::DoTearDownTestSuite();
        tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_host_rdma(false);
    }

    void SetUp() override {
        BaseFabricFixture::SetUp();
        if (IsSkipped()) {
            return;
        }
        if (arch_ != tt::ARCH::BLACKHOLE) {
            GTEST_SKIP() << "Host-initiated RDMA is Blackhole only";
        }
        auto& context = tt::tt_metal::MetalContext::instance();
        if (!context.hal().has_programmable_core_type(tt::tt_metal::HalProgrammableCoreType::DRAM)) {
            GTEST_SKIP() << "The host_rdma service runs on a DRAM programmable core";
        }
        const auto& control_plane = context.get_control_plane();
        l1_base_ = static_cast<uint32_t>(context.hal().get_dev_addr(
            tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED));
        for (const auto& [chip, mesh_device] : devices_map_) {
            const FabricNodeId node = control_plane.get_fabric_node_id_from_physical_chip_id(chip);
            chips_.push_back(
                Chip{.chip = chip, .node = node, .core = mesh_device->worker_core_from_logical_core({0, 0})});
        }
    }

    void TearDown() override {
        for (auto& [chip, svc] : services_) {
            svc->drain();
        }
        services_.clear();
        chips_.clear();
    }

protected:
    struct Chip {
        ChipId chip;
        FabricNodeId node;
        tt::tt_metal::CoreCoord core;
    };

    struct DeviceSource {
        tt::tt_metal::CoreCoord core;
        uint64_t view_addr;  // within the DRAM view, as Cluster::write_dram_vec takes it
        uint32_t noc_addr;
    };

    // The NoC the fabric routers credit the service on, which the service also reads its sources on.
    static uint32_t service_noc() {
        const auto& router_config = tt::tt_metal::MetalContext::instance()
                                        .get_control_plane()
                                        .get_fabric_context()
                                        .get_builder_context()
                                        .get_fabric_router_config();
        return router_config.requires_forced_assignment_to_noc1() ? 1 : 0;
    }

    tt::tt_fabric::host_rdma::HostRdmaService& service(const Chip& chip) {
        auto it = services_.find(chip.chip);
        if (it == services_.end()) {
            // The fixture's mesh for the chip holds only that chip, so this starts one service.
            it = services_
                     .emplace(
                         chip.chip,
                         tt::tt_fabric::host_rdma::HostRdmaService::create(devices_map_.at(chip.chip)).at(chip.chip))
                     .first;
        }
        return *it->second;
    }

    void write_l1(const Chip& chip, uint32_t addr, const std::vector<uint32_t>& words) {
        tt::tt_metal::MetalContext::instance().get_cluster().write_core(
            words.data(), words.size() * sizeof(uint32_t), tt_cxy_pair(chip.chip, chip.core), addr);
        tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(chip.chip, {chip.core});
    }

    std::vector<uint32_t> read_l1(const Chip& chip, uint32_t addr, size_t num_words) {
        std::vector<uint32_t> words(num_words);
        tt::tt_metal::MetalContext::instance().get_cluster().read_core(
            words.data(), num_words * sizeof(uint32_t), tt_cxy_pair(chip.chip, chip.core), addr);
        return words;
    }

    uint32_t counter(const Chip& chip, uint32_t flow = 0) { return service(chip).completions(/*source=*/0, flow); }

    void wait_for_counter(const Chip& chip, uint32_t expected, uint32_t flow = 0) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        uint32_t value = 0;
        while (std::chrono::steady_clock::now() < deadline) {
            value = counter(chip, flow);
            if (value == expected) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        std::string service_states;
        for (const auto& [service_chip, svc] : services_) {
            service_states += "\n  " + svc->describe();
        }
        FAIL() << "Completion counter of flow " << flow << " on chip " << chip.chip << " is " << value << ", expected "
               << expected << service_states;
    }

    void reset_destination(const Chip& chip, size_t data_words) {
        write_l1(chip, l1_base_ + kDataOffset, std::vector<uint32_t>(data_words, 0xDEADBEEF));
    }

    static std::vector<uint32_t> pattern(size_t num_words, uint32_t seed) {
        std::mt19937 gen(seed);
        std::vector<uint32_t> words(num_words);
        for (auto& w : words) {
            w = gen();
        }
        return words;
    }

    void write_and_check(
        Chip& src, const Chip& dst, size_t num_words, uint32_t seed, uint32_t src_offset = kSrcOffset) {
        reset_destination(dst, num_words);
        const auto data = pattern(num_words, seed);
        const uint32_t flow = seed % tt::tt_fabric::host_rdma::FLOWS_PER_DOMAIN;
        const uint32_t before = counter(dst, flow);
        write_l1(src, l1_base_ + src_offset, data);
        service(src).write(WriteRequest{
            .src = {src.core, l1_base_ + src_offset},
            .dst = dst.node,
            .dst_at = {dst.core, l1_base_ + kDataOffset},
            .size = static_cast<uint32_t>(num_words * sizeof(uint32_t)),
            .flow = flow});
        wait_for_counter(dst, before + 1, flow);
        EXPECT_EQ(read_l1(dst, l1_base_ + kDataOffset, num_words), data)
            << "chip " << src.chip << " -> chip " << dst.chip << ", " << num_words * 4 << " B";
    }

    void check_one_worker_channel_per_routing_plane() {
        auto& context = tt::tt_metal::MetalContext::instance();
        const auto& control_plane = context.get_control_plane();
        const auto& cluster = context.get_cluster();
        const auto& edm_config = control_plane.get_fabric_context().get_builder_context().get_fabric_router_config();
        const auto table_addr = context.hal().get_dev_addr(
            tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::TENSIX_FABRIC_CONNECTIONS);
        size_t routers = 0;
        for (const auto& chip : chips_) {
            const auto any_worker = devices_map_.at(chip.chip)->worker_core_from_logical_core({2, 2});
            tt::tt_fabric::tensix_fabric_connections_l1_info_t table{};
            cluster.read_core(&table, sizeof(table), tt_cxy_pair(chip.chip, any_worker), table_addr);
            uint32_t routing_planes = 0;
            for (const auto direction :
                 {RoutingDirection::N, RoutingDirection::E, RoutingDirection::S, RoutingDirection::W}) {
                const auto eth_chans = control_plane.get_active_fabric_eth_channels_in_direction(chip.node, direction);
                EXPECT_EQ(
                    eth_chans.size(),
                    control_plane.get_active_fabric_eth_routing_planes_in_direction(chip.node, direction).size())
                    << "chip " << chip.chip << " direction " << static_cast<int>(direction);
                for (const chan_id_t eth_chan : eth_chans) {
                    routing_planes++;
                    const auto host_rdma = control_plane.get_host_rdma_connection_info(chip.node, eth_chan);
                    ASSERT_NE((table.valid_connections_mask >> eth_chan) & 1u, 0u)
                        << "chip " << chip.chip << " eth chan " << eth_chan << " has no worker connection";
                    const auto& entry = table.read_only[eth_chan];
                    EXPECT_EQ(
                        entry.edm_worker_location_info_addr,
                        edm_config.sender_channels_worker_conn_info_base_address[0]);
                    EXPECT_EQ(
                        entry.edm_connection_handshake_addr,
                        edm_config.sender_channels_connection_semaphore_address[0]);
                    EXPECT_NE(entry.edm_worker_location_info_addr, host_rdma.edm_worker_location_info_addr);
                    EXPECT_NE(entry.edm_connection_handshake_addr, host_rdma.edm_connection_handshake_addr);
                    EXPECT_NE(entry.buffer_index_semaphore_id, host_rdma.buffer_index_semaphore_id);
                    EXPECT_NE(entry.edm_buffer_base_addr, host_rdma.edm_buffer_base_addr);
                    EXPECT_NE(entry.worker_free_slots_stream_id, host_rdma.worker_free_slots_stream_id);
                    routers++;
                }
            }
            EXPECT_EQ(static_cast<uint32_t>(std::popcount(table.valid_connections_mask)), routing_planes)
                << "chip " << chip.chip << ": worker connections, one per routing plane";
        }
        log_info(tt::LogTest, "host_rdma: {} routers, one worker sender channel each", routers);
        EXPECT_GT(routers, 0u);
    }

    bool neighbours(const Chip& a, const Chip& b) const {
        return tt::tt_fabric::are_intra_mesh_neighbors(*devices_map_.at(a.chip), a.node, b.node);
    }

    std::vector<const Chip*> neighbours_of(const Chip& chip) const {
        std::vector<const Chip*> near;
        for (const auto& c : chips_) {
            if (c.chip != chip.chip && neighbours(chip, c)) {
                near.push_back(&c);
            }
        }
        return near;
    }

    // Opens or closes a channel entry as its owner does, and waits for the router's connection word to follow.
    void set_channel_active(const Chip& src, uint32_t entry, bool active) {
        auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
        const auto info = service(src).info();
        tt::tt_fabric::host_rdma::UmdServiceL1 l1(*cluster.get_driver(), src.chip, info);
        const uint32_t channel = info.layout_addr + static_cast<uint32_t>(offsetof(sabi::Layout, channels)) +
                                 entry * static_cast<uint32_t>(sizeof(sabi::ChannelEntry));
        const uint32_t mask_addr = info.layout_addr + static_cast<uint32_t>(offsetof(sabi::Layout, header)) +
                                   static_cast<uint32_t>(offsetof(sabi::Header, active_channels));
        uint32_t mask = 0;
        l1.read(mask_addr, &mask, sizeof(mask));
        mask = active ? (mask | (1u << entry)) : (mask & ~(1u << entry));
        l1.write(mask_addr, &mask, sizeof(mask));
        l1.fence();
        sabi::ChannelEntry ch{};
        l1.read(channel, &ch, offsetof(sabi::ChannelEntry, queue));
        const tt::tt_metal::CoreCoord router{ch.router_x, ch.router_y};
        const uint32_t expected = active ? tt::tt_fabric::connection_interface::open_connection_value
                                         : tt::tt_fabric::connection_interface::unused_connection_value;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        uint32_t value = 0;
        do {
            cluster.read_core(&value, sizeof(value), tt_cxy_pair(src.chip, router), ch.connection_semaphore_addr);
            if (value == expected) {
                return;
            }
        } while (std::chrono::steady_clock::now() < deadline);
        FAIL() << "channel " << entry << " on chip " << src.chip << " never " << (active ? "reopened" : "closed")
               << ": router connection word " << value;
    }

    void run_a_to_b(bool neighbours_only) {
        const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
        const size_t max_payload_words = [&] {
            const auto& fabric_context = control_plane.get_fabric_context();
            return fabric_context.get_fabric_max_payload_size_bytes() / sizeof(uint32_t);
        }();
        const size_t smallest_aligned = 16 / sizeof(uint32_t);
        const size_t under_one_packet = 256;
        const size_t several_packets_partial_last = 5 * max_payload_words + 12;
        const std::vector<size_t> sizes = {
            smallest_aligned, under_one_packet, max_payload_words, several_packets_partial_last};
        uint32_t seed = 1;
        size_t pairs = 0;
        for (auto& src : chips_) {
            for (const auto& dst : chips_) {
                if (src.chip == dst.chip) {
                    continue;
                }
                if (neighbours_only && !neighbours(src, dst)) {
                    continue;
                }
                for (const size_t words : sizes) {
                    write_and_check(src, dst, words, seed++);
                    if (HasFatalFailure() || HasFailure()) {
                        return;
                    }
                }
                pairs++;
            }
        }
        log_info(tt::LogTest, "host_rdma A->B: {} chip pairs, {} sizes each", pairs, sizes.size());
        EXPECT_GT(pairs, 0u);
    }

    void run_all_gather(size_t shard_words, uint32_t rounds) {
        std::vector<Chip*> group;
        group.reserve(chips_.size());
        for (auto& c : chips_) {
            group.push_back(&c);
        }
        const size_t n = group.size();
        ASSERT_GE(n, 2u);
        log_info(tt::LogTest, "host_rdma all-gather over {} chips", n);
        for (uint32_t round = 0; round < rounds; ++round) {
            std::vector<std::vector<uint32_t>> shards;
            shards.reserve(n);
            for (size_t i = 0; i < n; ++i) {
                shards.push_back(pattern(shard_words, 1000 * (round + 1) + static_cast<uint32_t>(i)));
            }
            std::vector<uint32_t> before(n);
            for (size_t d = 0; d < n; ++d) {
                before[d] = counter(*group[d]);
                reset_destination(*group[d], n * shard_words);
                write_l1(*group[d], l1_base_ + kDataOffset + d * shard_words * sizeof(uint32_t), shards[d]);
            }
            for (size_t s = 0; s < n; ++s) {
                std::vector<WriteRequest> batch;
                for (size_t d = 0; d < n; ++d) {
                    if (s == d) {
                        continue;
                    }
                    const uint32_t slot =
                        l1_base_ + kDataOffset + static_cast<uint32_t>(s * shard_words * sizeof(uint32_t));
                    batch.push_back(WriteRequest{
                        .src = {group[s]->core, slot},
                        .dst = group[d]->node,
                        .dst_at = {group[d]->core, slot},
                        .size = static_cast<uint32_t>(shard_words * sizeof(uint32_t))});
                }
                service(*group[s]).write_batch(batch);
            }
            for (size_t d = 0; d < n; ++d) {
                wait_for_counter(*group[d], before[d] + static_cast<uint32_t>(n - 1));
                if (HasFatalFailure() || HasFailure()) {
                    return;
                }
                const auto gathered = read_l1(*group[d], l1_base_ + kDataOffset, n * shard_words);
                for (size_t s = 0; s < n; ++s) {
                    const std::vector<uint32_t> got(
                        gathered.begin() + s * shard_words, gathered.begin() + (s + 1) * shard_words);
                    EXPECT_EQ(got, shards[s]) << "round " << round << ": chip " << group[d]->chip << " shard " << s;
                }
            }
        }
    }

    // A client attached over a UMD cluster of its own, as a process without a Metal device would, posts through
    // every channel the owner opened toward every other chip while the owner's service keeps running.
    void run_attached_client(size_t words) {
        Chip& src = chips_.front();
        std::vector<FabricNodeId> destinations;
        destinations.reserve(chips_.size());
        for (const auto& chip : chips_) {
            destinations.push_back(chip.node);
        }
        auto& owner = service(src);
        owner.open_channels_toward(destinations);
        owner.drain();
        const auto info = owner.info();
        tt::umd::Cluster cluster(tt::umd::ClusterOptions{.num_host_mem_ch_per_mmio_device = 0});
        const uint64_t asic = tt::tt_metal::MetalContext::instance().get_cluster().get_unique_chip_ids().at(src.chip);
        const auto& ids = cluster.get_cluster_description()->get_chip_unique_ids();
        const auto umd_chip = std::find_if(ids.begin(), ids.end(), [&](const auto& id) { return id.second == asic; });
        ASSERT_NE(umd_chip, ids.end()) << "chip " << src.chip << " is not in the client's cluster";
        tt::tt_fabric::host_rdma::HostRdmaClient client(
            std::make_unique<tt::tt_fabric::host_rdma::UmdServiceL1>(cluster, umd_chip->first, info), info);
        uint32_t seed = 7;
        size_t writes = 0;
        for (const auto& dst : chips_) {
            if (dst.chip == src.chip) {
                continue;
            }
            const auto channels = info.channels_toward.find(dst.node);
            ASSERT_NE(channels, info.channels_toward.end()) << "no channel toward chip " << dst.chip;
            for (uint32_t flow = 0; flow < channels->second.size(); ++flow) {
                reset_destination(dst, words);
                const auto data = pattern(words, seed++);
                const uint32_t before = counter(dst, flow);
                write_l1(src, l1_base_ + kSrcOffset, data);
                const WriteRequest request{
                    .src = {src.core, l1_base_ + kSrcOffset},
                    .dst = dst.node,
                    .dst_at = {dst.core, l1_base_ + kDataOffset},
                    .size = static_cast<uint32_t>(words * sizeof(uint32_t)),
                    .flow = flow,
                    .link = flow};
                client.write_batch(std::span<const WriteRequest>(&request, 1));
                wait_for_counter(dst, before + 1, flow);
                if (HasFatalFailure() || HasFailure()) {
                    return;
                }
                EXPECT_EQ(read_l1(dst, l1_base_ + kDataOffset, words), data)
                    << "chip " << src.chip << " -> chip " << dst.chip << " over channel " << channels->second[flow];
                writes++;
            }
        }
        client.drain();
        log_info(tt::LogTest, "host_rdma attached client: {} writes", writes);
        EXPECT_GT(writes, 0u);
    }

    // A DRAM source on `chip`: the endpoint of DRAM view 0 that the service reaches on its NoC, and an address in the
    // unreserved DRAM at the DRAM read alignment.
    DeviceSource dram_source(const Chip& chip) const {
        auto& context = tt::tt_metal::MetalContext::instance();
        const auto& soc_desc = context.get_cluster().get_soc_desc(chip.chip);
        const uint64_t addr = tt::align(
            context.hal().get_dev_addr(tt::tt_metal::HalDramMemAddrType::UNRESERVED),
            context.hal().get_read_alignment(tt::tt_metal::HalMemType::DRAM));
        const uint64_t noc_addr = addr + soc_desc.get_address_offset(0);
        TT_FATAL(noc_addr <= UINT32_MAX, "DRAM view 0's unreserved space is past a 32-bit address");
        return DeviceSource{
            .core = soc_desc.get_preferred_worker_core_for_dram_view(0, static_cast<uint8_t>(service_noc())),
            .view_addr = addr,
            .noc_addr = static_cast<uint32_t>(noc_addr)};
    }

    // Writes enough packets from DRAM to cycle the service's staging window several times, the last partial, and
    // checks the destination byte for byte, including that nothing past the end was written.
    void run_dram_source() {
        auto& context = tt::tt_metal::MetalContext::instance();
        const size_t max_payload_words =
            context.get_control_plane().get_fabric_context().get_fabric_max_payload_size_bytes() / sizeof(uint32_t);
        const size_t words = (3 * sabi::WINDOW + 1) * max_payload_words + 12;
        constexpr size_t guard_words = 16;
        Chip& src = chips_.front();
        const DeviceSource dram = dram_source(src);
        uint32_t seed = 21;
        size_t writes = 0;
        for (const auto& dst : chips_) {
            if (dst.chip == src.chip) {
                continue;
            }
            reset_destination(dst, words + guard_words);
            const auto data = pattern(words, seed++);
            context.get_cluster().write_dram_vec(
                data.data(), static_cast<uint32_t>(data.size() * sizeof(uint32_t)), src.chip, 0, dram.view_addr);
            context.get_cluster().dram_barrier(src.chip);
            const uint32_t before = counter(dst);
            service(src).write(WriteRequest{
                .src = {dram.core, dram.noc_addr},
                .dst = dst.node,
                .dst_at = {dst.core, l1_base_ + kDataOffset},
                .size = static_cast<uint32_t>(words * sizeof(uint32_t))});
            wait_for_counter(dst, before + 1);
            if (HasFatalFailure() || HasFailure()) {
                return;
            }
            const auto landed = read_l1(dst, l1_base_ + kDataOffset, words + guard_words);
            EXPECT_EQ(std::vector<uint32_t>(landed.begin(), landed.begin() + words), data)
                << "DRAM core " << dram.core.str() << " on chip " << src.chip << " -> chip " << dst.chip << ", "
                << words * sizeof(uint32_t) << " B";
            EXPECT_EQ(
                std::vector<uint32_t>(landed.begin() + words, landed.end()),
                std::vector<uint32_t>(guard_words, 0xDEADBEEF))
                << "chip " << dst.chip << " was written past the end of the transfer";
            writes++;
        }
        log_info(tt::LogTest, "host_rdma DRAM source: {} writes of {} B", writes, words * sizeof(uint32_t));
        EXPECT_GT(writes, 0u);
    }

    // Every chip posts at once: writes of random size and source to random chips, cores and flows, often in runs to one
    // counter, some on a given link. Each lands between sentinel words, so a lost, misplaced, stale or overlong packet
    // shows, and every counter must reach exactly its write count.
    void run_random_traffic(uint32_t rounds, uint32_t writes_per_source, uint32_t seed) {
        auto& context = tt::tt_metal::MetalContext::instance();
        auto& cluster = context.get_cluster();
        const uint32_t max_payload =
            context.get_control_plane().get_fabric_context().get_fabric_max_payload_size_bytes();
        const uint32_t dram_alignment = context.hal().get_read_alignment(tt::tt_metal::HalMemType::DRAM);
        constexpr uint32_t flows = 4;
        constexpr uint32_t sentinel = 0xDEADBEEF;
        constexpr uint32_t dst_bytes = kSrcOffset - kDataOffset;  // on each destination core
        constexpr uint32_t src_bytes = 512 * 1024;                // L1 sources on each source chip's core
        constexpr uint32_t dram_bytes = 1024 * 1024;              // DRAM sources on each source chip
        const size_t n = chips_.size();
        ASSERT_GE(n, 2u);
        std::vector<std::array<tt::tt_metal::CoreCoord, 2>> dst_cores;
        dst_cores.reserve(n);
        for (const auto& chip : chips_) {
            dst_cores.push_back({chip.core, devices_map_.at(chip.chip)->worker_core_from_logical_core({1, 0})});
        }
        std::vector<DeviceSource> drams;
        drams.reserve(n);
        for (const auto& chip : chips_) {
            drams.push_back(dram_source(chip));
        }
        struct Write {
            size_t src;
            bool from_dram;
            uint32_t src_offset;
            size_t dst;
            uint32_t core;
            uint32_t dst_offset;
            uint32_t size;
            uint32_t flow;
            std::optional<uint32_t> link;
            uint32_t seed;
        };
        std::mt19937 rng(seed);
        const auto pick = [&](uint32_t count) { return static_cast<uint32_t>(rng() % count); };
        const auto random_size = [&]() -> uint32_t {
            const uint32_t sizes[] = {
                16, 32, 256, max_payload - 16, max_payload, max_payload + 16, 2 * max_payload, 2 * max_payload + 16};
            switch (pick(4)) {
                case 0: return sizes[pick(std::size(sizes))];
                case 1: return 16 * (1 + pick(256));                                  // up to 4 KiB
                case 2: return 16 * (1 + pick(2048));                                 // up to 32 KiB
                default: return 16 * (1 + (pick(4) != 0 ? pick(1024) : pick(4096)));  // 16 KiB, sometimes 64 KiB
            }
        };
        size_t total_writes = 0;
        uint64_t total_bytes = 0;
        for (uint32_t round = 0; round < rounds; ++round) {
            std::vector<Write> writes;
            std::vector<std::array<uint32_t, 2>> dst_used(n, {0u, 0u});
            for (size_t s = 0; s < n; ++s) {
                uint32_t l1_used = 0;
                uint32_t dram_used = 0;
                size_t dst = s;
                uint32_t flow = 0;
                for (uint32_t i = 0; i < writes_per_source; ++i) {
                    // Half the time keep the previous destination and flow, so runs to one counter form and break.
                    if (dst == s || pick(2) != 0) {
                        dst = (s + 1 + pick(static_cast<uint32_t>(n - 1))) % n;
                        flow = pick(flows);
                    }
                    const uint32_t core = pick(2);
                    const uint32_t size = random_size();
                    const uint32_t dst_offset = dst_used[dst][core] + 16 * (1 + pick(16));
                    const bool from_dram = pick(4) == 0;
                    uint32_t& src_used = from_dram ? dram_used : l1_used;
                    const uint32_t src_offset =
                        static_cast<uint32_t>(tt::align(src_used + 16 * pick(4), from_dram ? dram_alignment : 16u));
                    if (dst_offset + size + 16 > dst_bytes ||
                        src_offset + size > (from_dram ? dram_bytes : src_bytes)) {
                        continue;
                    }
                    dst_used[dst][core] = dst_offset + size;
                    src_used = src_offset + size;
                    writes.push_back(Write{
                        .src = s,
                        .from_dram = from_dram,
                        .src_offset = src_offset,
                        .dst = dst,
                        .core = core,
                        .dst_offset = dst_offset,
                        .size = size,
                        .flow = flow,
                        .link = pick(4) == 0 ? std::optional(pick(flows)) : std::nullopt,
                        .seed = seed + round * 1000003 + static_cast<uint32_t>(writes.size())});
                }
            }

            // Sources, destination images between sentinels, and the counts each counter must reach.
            std::vector<std::vector<uint32_t>> l1_src(n, std::vector<uint32_t>(src_bytes / 4, 0));
            std::vector<std::vector<uint32_t>> dram_src(n, std::vector<uint32_t>(dram_bytes / 4, 0));
            std::vector<std::array<std::vector<uint32_t>, 2>> image(n);
            for (size_t d = 0; d < n; ++d) {
                for (uint32_t c = 0; c < 2; ++c) {
                    image[d][c].assign((dst_used[d][c] + 16) / 4 + 4, sentinel);
                }
            }
            std::vector<std::array<uint32_t, flows>> expected(n);
            for (size_t d = 0; d < n; ++d) {
                for (uint32_t f = 0; f < flows; ++f) {
                    expected[d][f] = counter(chips_[d], f);
                }
            }
            for (const Write& w : writes) {
                const auto data = pattern(w.size / 4, w.seed);
                auto& src = w.from_dram ? dram_src[w.src] : l1_src[w.src];
                std::copy(data.begin(), data.end(), src.begin() + w.src_offset / 4);
                std::copy(data.begin(), data.end(), image[w.dst][w.core].begin() + w.dst_offset / 4);
                expected[w.dst][w.flow]++;
                total_bytes += w.size;
            }
            for (size_t c = 0; c < n; ++c) {
                write_l1(chips_[c], l1_base_ + kSrcOffset, l1_src[c]);
                cluster.write_dram_vec(dram_src[c].data(), dram_bytes, chips_[c].chip, 0, drams[c].view_addr);
                cluster.dram_barrier(chips_[c].chip);
                for (uint32_t k = 0; k < 2; ++k) {
                    const std::vector<uint32_t> fill(image[c][k].size(), sentinel);
                    cluster.write_core(
                        fill.data(),
                        fill.size() * sizeof(uint32_t),
                        tt_cxy_pair(chips_[c].chip, dst_cores[c][k]),
                        l1_base_ + kDataOffset);
                    cluster.l1_barrier(chips_[c].chip, {dst_cores[c][k]});
                }
            }

            // Each source's writes in batches of 1 to 24, the sources taking turns.
            std::vector<std::vector<WriteRequest>> requests(n);
            for (const Write& w : writes) {
                const auto& src = chips_[w.src];
                requests[w.src].push_back(WriteRequest{
                    .src =
                        w.from_dram
                            ? tt::tt_fabric::host_rdma::
                                  DeviceEndpoint{drams[w.src].core, drams[w.src].noc_addr + w.src_offset}
                            : tt::tt_fabric::host_rdma::DeviceEndpoint{src.core, l1_base_ + kSrcOffset + w.src_offset},
                    .dst = chips_[w.dst].node,
                    .dst_at = {dst_cores[w.dst][w.core], l1_base_ + kDataOffset + w.dst_offset},
                    .size = w.size,
                    .flow = w.flow,
                    .link = w.link});
            }
            std::vector<size_t> posted(n, 0);
            for (bool more = true; more;) {
                more = false;
                for (size_t s = 0; s < n; ++s) {
                    const size_t left = requests[s].size() - posted[s];
                    if (left == 0) {
                        continue;
                    }
                    const size_t count = std::min<size_t>(left, 1 + pick(24));
                    service(chips_[s]).write_batch(std::span(requests[s]).subspan(posted[s], count));
                    posted[s] += count;
                    more = true;
                }
            }

            for (size_t d = 0; d < n; ++d) {
                for (uint32_t f = 0; f < flows; ++f) {
                    wait_for_counter(chips_[d], expected[d][f], f);
                    if (HasFatalFailure() || HasFailure()) {
                        return;
                    }
                }
            }
            for (size_t d = 0; d < n; ++d) {
                for (uint32_t k = 0; k < 2; ++k) {
                    std::vector<uint32_t> landed(image[d][k].size());
                    cluster.read_core(
                        landed.data(),
                        landed.size() * sizeof(uint32_t),
                        tt_cxy_pair(chips_[d].chip, dst_cores[d][k]),
                        l1_base_ + kDataOffset);
                    const auto wrong = std::mismatch(landed.begin(), landed.end(), image[d][k].begin());
                    if (wrong.first == landed.end()) {
                        continue;
                    }
                    const uint32_t offset = static_cast<uint32_t>(wrong.first - landed.begin()) * sizeof(uint32_t);
                    std::string owner = "a sentinel between writes";
                    for (const Write& w : writes) {
                        if (w.dst == d && w.core == k && offset >= w.dst_offset && offset < w.dst_offset + w.size) {
                            owner = fmt::format(
                                "the write of {} B from chip {} ({} source), {} B in, flow {}",
                                w.size,
                                chips_[w.src].chip,
                                w.from_dram ? "DRAM" : "L1",
                                offset - w.dst_offset,
                                w.flow);
                        }
                    }
                    FAIL() << fmt::format(
                        "seed {} round {}: chip {} core {} offset {} holds {:#010x}, expected {:#010x}, in {}",
                        seed,
                        round,
                        chips_[d].chip,
                        dst_cores[d][k].str(),
                        offset,
                        *wrong.first,
                        *wrong.second,
                        owner);
                }
            }
            total_writes += writes.size();
        }
        log_info(
            tt::LogTest,
            "host_rdma random traffic: {} chips, {} writes, {} B, all landed whole (seed {})",
            n,
            total_writes,
            total_bytes,
            seed);
    }

    void run_misaligned_dram_source_rejected() {
        const uint32_t dram_read_alignment =
            tt::tt_metal::MetalContext::instance().hal().get_read_alignment(tt::tt_metal::HalMemType::DRAM);
        if (dram_read_alignment <= sabi::NOC_ALIGNMENT) {
            GTEST_SKIP() << "Every 16 B aligned DRAM address is aligned for a read";
        }
        ASSERT_GE(chips_.size(), 2u);
        Chip& src = chips_.front();
        const Chip& dst = chips_.at(1);
        const DeviceSource dram = dram_source(src);
        EXPECT_ANY_THROW(service(src).write(WriteRequest{
            .src = {dram.core, dram.noc_addr + sabi::NOC_ALIGNMENT},
            .dst = dst.node,
            .dst_at = {dst.core, l1_base_ + kDataOffset},
            .size = 1024}));
        // An L1 source keeps the 16 B rule, and the service still takes writes after the rejection.
        write_and_check(src, dst, 256, 31, kSrcOffset + sabi::NOC_ALIGNMENT);
    }

    std::vector<Chip> chips_;
    uint32_t l1_base_ = 0;
    std::map<ChipId, std::shared_ptr<tt::tt_fabric::host_rdma::HostRdmaService>> services_;
};

using HostRdmaFabric2DFixture = HostRdmaFixture<tt_fabric::FabricConfig::FABRIC_2D>;
using HostRdmaSmallPackets2DFixture = HostRdmaFixture<tt_fabric::FabricConfig::FABRIC_2D, /*PACKET_BYTES=*/1024>;
using HostRdmaLargePackets2DFixture = HostRdmaFixture<tt_fabric::FabricConfig::FABRIC_2D, /*PACKET_BYTES=*/14336>;
// The smallest packets the service takes, one DRAM read's alignment, and the size below, which the fabric does take.
using HostRdmaSmallestPackets2DFixture = HostRdmaFixture<tt_fabric::FabricConfig::FABRIC_2D, /*PACKET_BYTES=*/64>;
using HostRdmaTooSmallPackets2DFixture = HostRdmaFixture<tt_fabric::FabricConfig::FABRIC_2D, /*PACKET_BYTES=*/32>;

// A service core's L1 in host memory, with every channel open and no kernel taking requests.
class HostMemoryServiceL1 final : public tt::tt_fabric::host_rdma::ServiceL1 {
public:
    explicit HostMemoryServiceL1(uint32_t layout_addr) :
        layout_addr_(layout_addr), layout_(std::make_unique<sabi::Layout>()) {
        layout_->header.active_channels = (1u << sabi::MAX_CHANNELS) - 1;
    }
    void write(uint32_t addr, const void* src, size_t bytes) override {
        std::memcpy(at(addr), src, bytes);
        ++writes_;
        const uint32_t posted_counts = layout_addr_ + offsetof(sabi::Layout, header) + offsetof(sabi::Header, posted);
        order += addr >= posted_counts && addr < posted_counts + sabi::MAX_CHANNELS ? 'c' : 'w';
    }
    void read(uint32_t addr, void* dst, size_t bytes) const override {
        reads.insert(addr);
        std::memcpy(dst, at(addr), bytes);
    }
    void fence() override { order += '|'; }
    const sabi::Layout& layout() const { return *layout_; }
    uint32_t writes() const { return writes_; }
    // All requests posted on `channel`, from the low byte that the service gets.
    uint32_t posted(uint32_t channel) const {
        const uint32_t consumed = layout_->channels[channel].consumed;
        return consumed + static_cast<uint8_t>(layout_->header.posted[channel] - consumed);
    }
    // Plays the service taking requests.
    void take(uint32_t channel, uint32_t requests) { layout_->channels[channel].consumed += requests; }

    mutable std::set<uint32_t> reads;  // the addresses read
    std::string order;                 // c: a posted count written, w: anything else, |: a fence

private:
    uint8_t* at(uint32_t addr) const { return reinterpret_cast<uint8_t*>(layout_.get()) + (addr - layout_addr_); }
    uint32_t layout_addr_;
    uint32_t writes_ = 0;
    std::unique_ptr<sabi::Layout> layout_;
};

constexpr uint32_t kHostMemoryLayout = 0x1000;

// What a client is told of a service in host memory.
ServiceInfo host_memory_service(std::unordered_map<FabricNodeId, std::vector<uint32_t>> channels_toward) {
    return ServiceInfo{
        .node = FabricNodeId{MeshId{0}, 0},
        .layout_addr = kHostMemoryLayout,
        .channels_toward = std::move(channels_toward),
        .dram_read_alignment = 64,
        .dram_cores = {{17, 12}}};
}

}  // namespace

TEST(HostRdmaClient, DramSourceAlignment) {
    using tt::tt_fabric::host_rdma::HostRdmaClient;
    using tt::tt_fabric::host_rdma::ServiceInfo;
    constexpr uint32_t layout_addr = 0x1000;
    const FabricNodeId dst{MeshId{0}, 1};
    const tt::tt_metal::CoreCoord dram_a{17, 12};
    const tt::tt_metal::CoreCoord dram_b{18, 20};
    const tt::tt_metal::CoreCoord worker{1, 2};
    const ServiceInfo info{
        .node = FabricNodeId{MeshId{0}, 0},
        .layout_addr = layout_addr,
        .channels_toward = {{dst, {0}}},
        .dram_read_alignment = 64,
        .dram_cores = {dram_a, dram_b}};
    HostRdmaClient client(std::make_unique<HostMemoryServiceL1>(layout_addr), info);
    const auto request = [&](tt::tt_metal::CoreCoord core, uint32_t addr) {
        return WriteRequest{.src = {core, addr}, .dst = dst, .dst_at = {worker, 0x20000}, .size = 1024};
    };
    const auto post = [&](const WriteRequest& r) {
        return client.try_write_batch(std::span<const WriteRequest>(&r, 1));
    };

    EXPECT_EQ(post(request(worker, 0x10010)), 1u);
    EXPECT_EQ(post(request(dram_a, 0x10040)), 1u);
    EXPECT_EQ(post(request(dram_b, 0x10000)), 1u);
    EXPECT_ANY_THROW(post(request(dram_a, 0x10010)));
    EXPECT_ANY_THROW(post(request(dram_b, 0x10020)));
    EXPECT_ANY_THROW(post(request(dram_b, 0x10030)));
    // A core outside the DRAM cores' bounding box, and one inside it, are not DRAM cores.
    EXPECT_EQ(post(request({30, 30}, 0x10010)), 1u);
    EXPECT_EQ(post(request({17, 20}, 0x10010)), 1u);

    ServiceInfo no_alignment = info;
    no_alignment.dram_read_alignment = 0;
    EXPECT_ANY_THROW(HostRdmaClient(std::make_unique<HostMemoryServiceL1>(layout_addr), no_alignment));
    ServiceInfo no_dram_cores = info;
    no_dram_cores.dram_cores.clear();
    EXPECT_ANY_THROW(HostRdmaClient(std::make_unique<HostMemoryServiceL1>(layout_addr), no_dram_cores));
}

// Consecutive writes to one chip and counter that are posted together count once, with the last of them.
TEST(HostRdmaClient, CountsEachRunOnce) {
    const FabricNodeId a{MeshId{0}, 1};
    const FabricNodeId b{MeshId{0}, 2};
    const tt::tt_metal::CoreCoord worker{1, 2};
    const ServiceInfo info = host_memory_service({{a, {0}}, {b, {0}}});
    auto memory = std::make_unique<HostMemoryServiceL1>(kHostMemoryLayout);
    const auto& queue = memory->layout().channels[0].queue;
    HostRdmaClient client(std::move(memory), info);
    const auto write = [&](FabricNodeId dst, uint32_t flow) {
        return WriteRequest{
            .src = {worker, 0x10000}, .dst = dst, .dst_at = {worker, 0x20000}, .size = 1024, .flow = flow};
    };
    const std::vector<WriteRequest> first{write(a, 0), write(a, 0), write(a, 0), write(b, 0), write(b, 1), write(b, 1)};
    client.write_batch(first);
    const std::vector<WriteRequest> second{write(b, 1), write(a, 0)};
    client.write_batch(second);
    const std::vector<uint8_t> expected{0, 0, 3, 1, 0, 2, 1, 1};
    for (size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(queue[i].target.increment, expected[i]) << "request " << i;
    }
}

// A batch with a write to a chip that has no channel posts nothing, so no run is left without its last write's count.
TEST(HostRdmaClient, MissingChannelPostsNothing) {
    const FabricNodeId a{MeshId{0}, 1}, b{MeshId{0}, 2}, missing{MeshId{0}, 3};
    auto memory = std::make_unique<HostMemoryServiceL1>(kHostMemoryLayout);
    const auto& header = memory->layout().header;
    HostRdmaClient client(std::move(memory), host_memory_service({{a, {0}}, {b, {1}}}));
    std::vector<WriteRequest> writes;
    for (const FabricNodeId dst : {a, b, missing}) {
        writes.push_back({.src = {{1, 2}, 0x10000}, .dst = dst, .dst_at = {{1, 2}, 0x20000}, .size = 1024});
    }
    EXPECT_ANY_THROW(client.write_batch(writes));
    EXPECT_EQ(header.posted[0], 0);
    EXPECT_EQ(header.posted[1], 0);
}

// A client that attaches works out the full count from the channel's posted byte, however often that has wrapped, and
// writes no other channel's byte.
TEST(HostRdmaClient, PostedCountIsOneByte) {
    constexpr uint32_t entry = 5;
    const FabricNodeId dst{MeshId{0}, 1};
    const tt::tt_metal::CoreCoord worker{1, 2};
    const ServiceInfo info = host_memory_service({{dst, {entry}}});
    const WriteRequest write{.src = {worker, 0x10000}, .dst = dst, .dst_at = {worker, 0x20000}, .size = 1024};
    // Four requests are waiting, the count has wrapped many times, and other posters have written the bytes around.
    const uint32_t consumed = 1000 * 256 + 250;
    auto memory = std::make_unique<HostMemoryServiceL1>(kHostMemoryLayout);
    HostMemoryServiceL1& l1 = *memory;
    const auto put = [&](size_t offset, const auto& value) {
        l1.write(kHostMemoryLayout + static_cast<uint32_t>(offset), &value, sizeof(value));
    };
    put(offsetof(sabi::Layout, channels) + entry * sizeof(sabi::ChannelEntry) + offsetof(sabi::ChannelEntry, consumed),
        consumed);
    std::array<uint8_t, sabi::MAX_CHANNELS> posted{};
    posted.fill(0xEE);
    posted[entry] = 254;
    put(offsetof(sabi::Layout, header) + offsetof(sabi::Header, posted), posted);

    HostRdmaClient client(std::move(memory), info);
    const std::vector<WriteRequest> writes(sabi::QUEUE_DEPTH, write);
    EXPECT_EQ(client.try_write_batch(writes), sabi::QUEUE_DEPTH - 4);
    posted[entry] = static_cast<uint8_t>(consumed + sabi::QUEUE_DEPTH);
    for (uint32_t c = 0; c < sabi::MAX_CHANNELS; ++c) {
        EXPECT_EQ(l1.layout().header.posted[c], posted[c]) << "channel " << c;
    }
    EXPECT_FALSE(client.drained());
    put(offsetof(sabi::Layout, channels) + entry * sizeof(sabi::ChannelEntry) + offsetof(sabi::ChannelEntry, consumed),
        consumed + sabi::QUEUE_DEPTH);
    EXPECT_TRUE(client.drained());
}

// drain() gives up when nothing is taken for a while, so a stuck channel must not hide another's progress.
TEST(HostRdmaClient, DrainedLooksAtEveryChannel) {
    const FabricNodeId first{MeshId{0}, 1};
    const FabricNodeId second{MeshId{0}, 2};
    const tt::tt_metal::CoreCoord worker{1, 2};
    const ServiceInfo info = host_memory_service({{first, {0}}, {second, {1}}});
    auto memory = std::make_unique<HostMemoryServiceL1>(kHostMemoryLayout);
    HostMemoryServiceL1& l1 = *memory;
    HostRdmaClient client(std::move(memory), info);
    for (const auto& dst : {first, second}) {
        const WriteRequest write{
            .src = {worker, 0x10000}, .dst = dst, .dst_at = {worker, 0x20000}, .size = 1024, .flow = 0};
        ASSERT_EQ(client.try_write_batch(std::span(&write, 1)), 1u);
    }
    const auto consumed = [&](uint32_t entry) {
        return kHostMemoryLayout + static_cast<uint32_t>(
                                       offsetof(sabi::Layout, channels) + entry * sizeof(sabi::ChannelEntry) +
                                       offsetof(sabi::ChannelEntry, consumed));
    };
    for (const uint32_t entry : {0u, 1u}) {
        l1.reads.clear();
        EXPECT_FALSE(client.drained());
        EXPECT_TRUE(l1.reads.contains(consumed(entry))) << "channel " << entry << " was not looked at";
    }
}

// A client of a service in host memory with two channels toward `far` and one toward `near`, and writes to post.
class HostRdmaClientLinks : public ::testing::Test {
protected:
    const FabricNodeId far{MeshId{0}, 1};
    const FabricNodeId near{MeshId{0}, 2};
    HostMemoryServiceL1* memory = nullptr;
    std::unique_ptr<HostRdmaClient> client;

    void SetUp() override { attach({{far, {2, 5}}, {near, {3}}}); }
    void attach(std::unordered_map<FabricNodeId, std::vector<uint32_t>> channels_toward) {
        auto l1 = std::make_unique<HostMemoryServiceL1>(kHostMemoryLayout);
        memory = l1.get();
        client = std::make_unique<HostRdmaClient>(std::move(l1), host_memory_service(std::move(channels_toward)));
    }

    static WriteRequest write(FabricNodeId dst, uint32_t size, std::optional<uint32_t> link = std::nullopt) {
        return WriteRequest{
            .src = {{1, 2}, 0x10000}, .dst = dst, .dst_at = {{1, 2}, 0x20000}, .size = size, .flow = 7, .link = link};
    }

    // The requests posted on a channel, from number `from` on.
    std::vector<sabi::Request> posted(uint32_t channel, uint32_t from = 0) const {
        const auto& ch = memory->layout().channels[channel];
        std::vector<sabi::Request> out;
        for (uint32_t i = from; i != memory->posted(channel); ++i) {
            out.push_back(ch.queue[i % sabi::QUEUE_DEPTH]);
        }
        return out;
    }
    static uint64_t bytes(const std::vector<sabi::Request>& requests) {
        uint64_t total = 0;
        for (const auto& r : requests) {
            total += r.source.size;
        }
        return total;
    }
    // The last request counts for all of them.
    static void expect_counted_on_last(const std::vector<sabi::Request>& requests) {
        for (size_t i = 0; i < requests.size(); ++i) {
            EXPECT_EQ(requests[i].target.increment, i + 1 == requests.size() ? requests.size() : 0) << "request " << i;
        }
    }
};

// Each link gets about half the bytes, and all of them count on the one flow.
TEST_F(HostRdmaClientLinks, BatchBalancesBytes) {
    const uint32_t large = 36864;
    // If the links just took turns, one would get all the large writes.
    std::vector<WriteRequest> batch(48, write(far, 4352));
    for (size_t i = 0; i < batch.size(); i += 2) {
        batch[i].size = large;
    }
    for (const bool try_once : {false, true}) {
        const uint32_t from_a = memory->posted(2);
        const uint32_t from_b = memory->posted(5);
        const uint32_t writes = memory->writes();
        if (try_once) {
            ASSERT_EQ(client->try_write_batch(batch), batch.size());
        } else {
            client->write_batch(batch);
        }
        EXPECT_EQ(memory->writes() - writes, 4u) << "one queue write and one posted count per link";
        const std::array share{posted(2, from_a), posted(5, from_b)};
        ASSERT_EQ(share[0].size() + share[1].size(), batch.size());
        EXPECT_LE(std::max(bytes(share[0]), bytes(share[1])) - std::min(bytes(share[0]), bytes(share[1])), large);
        for (const auto& requests : share) {
            expect_counted_on_last(requests);
            for (const auto& r : requests) {
                EXPECT_EQ(r.target.counter_addr, client->info().completions().addr + 7 * 4);
            }
        }
        EXPECT_TRUE(posted(3).empty());
        memory->take(2, share[0].size());
        memory->take(5, share[1].size());
    }
}

// Even with writes to another chip between them.
TEST_F(HostRdmaClientLinks, SingleWritesTakeTurns) {
    for (uint32_t i = 0; i < 10; ++i) {
        for (const FabricNodeId dst : {far, near}) {
            const auto one = write(dst, 4352);
            client->write_batch(std::span(&one, 1));
        }
        EXPECT_EQ(posted(2).size(), i / 2 + 1);
        EXPECT_EQ(posted(5).size(), (i + 1) / 2);
    }
    EXPECT_EQ(posted(3).size(), 10u);
}

TEST_F(HostRdmaClientLinks, BatchUsesEveryLink) {
    attach({{far, {1, 4, 6}}});
    client->write_batch(std::vector<WriteRequest>(9, write(far, 16384)));
    for (const uint32_t channel : {1u, 4u, 6u}) {
        EXPECT_EQ(posted(channel).size(), 3u) << "channel " << channel;
    }
}

// The given link counts round. The writes beside them make up for what it got.
TEST_F(HostRdmaClientLinks, WritesKeepTheirLink) {
    std::vector<WriteRequest> batch;
    for (const std::optional<uint32_t> link : {std::optional(1u), std::optional(3u), std::optional(1u)}) {
        batch.push_back(write(far, 16384, link));
    }
    client->write_batch(batch);
    EXPECT_TRUE(posted(2).empty());
    EXPECT_EQ(posted(5).size(), 3u);

    batch.insert(batch.end(), 3, write(far, 16384));
    client->write_batch(batch);
    EXPECT_EQ(posted(2).size(), 3u);
    EXPECT_EQ(posted(5).size(), 6u);
}

// A batch moves on to the link that still has room, but a write whose given link is full stops it.
TEST_F(HostRdmaClientLinks, TryPostsWhatFits) {
    const std::vector<WriteRequest> fill(sabi::QUEUE_DEPTH - 3, write(far, 1024, 0));
    ASSERT_EQ(client->try_write_batch(fill), fill.size());  // three left on channel 2, all of channel 5

    const std::vector<WriteRequest> batch(100, write(far, 1024));
    ASSERT_EQ(client->try_write_batch(batch), 3u + sabi::QUEUE_DEPTH);
    const auto a = posted(2, sabi::QUEUE_DEPTH - 3);
    const auto b = posted(5);
    ASSERT_EQ(a.size(), 3u);
    ASSERT_EQ(b.size(), sabi::QUEUE_DEPTH);
    expect_counted_on_last(a);
    expect_counted_on_last(b);
    const auto rest = std::span(batch).subspan(3 + sabi::QUEUE_DEPTH);
    EXPECT_EQ(client->try_write_batch(rest), 0u);
    memory->take(5, 10);
    EXPECT_EQ(client->try_write_batch(rest), 10u);

    const std::vector<WriteRequest> on_each{write(far, 1024, 0), write(far, 1024, 1)};
    memory->take(5, 1);
    EXPECT_EQ(client->try_write_batch(on_each), 0u);
    memory->take(2, 1);
    EXPECT_EQ(client->try_write_batch(on_each), 2u);
}

// Up to 32 KiB go over one link with one queue update, even with writes to another chip between them. The next call
// takes the other link.
TEST_F(HostRdmaClientLinks, SmallBatchStaysOnOneLink) {
    std::vector<WriteRequest> batch(8, write(far, 4096));
    client->write_batch(batch);
    EXPECT_EQ(memory->order, "w|c|") << "the requests, then their count";
    EXPECT_EQ(posted(2).size(), 8u);
    EXPECT_EQ(client->try_write_batch(batch), batch.size());
    EXPECT_EQ(posted(5).size(), 8u);

    batch.push_back(write(far, 4096));
    client->write_batch(batch);
    EXPECT_EQ(posted(2).size(), 16u);
    EXPECT_EQ(posted(5).size(), 9u);

    client->write_batch(std::vector<WriteRequest>{
        write(far, 1024), write(near, 1024), write(far, 1024), write(near, 1024), write(far, 1024)});
    EXPECT_EQ(posted(2).size(), 19u);
    EXPECT_EQ(posted(5).size(), 9u);
    EXPECT_EQ(posted(3).size(), 2u);
}

TEST_F(HostRdmaClientLinks, ShareWrapsAroundTheQueue) {
    const std::vector<WriteRequest> fill(sabi::QUEUE_DEPTH - 3, write(near, 1024));
    client->write_batch(fill);
    memory->take(3, fill.size());
    std::vector<WriteRequest> batch;
    for (uint32_t i = 0; i < 10; ++i) {
        batch.push_back(write(near, 1024));
        batch.back().src.addr += i * 1024;
    }
    client->write_batch(batch);
    const auto requests = posted(3, fill.size());
    ASSERT_EQ(requests.size(), batch.size());
    for (size_t i = 0; i < batch.size(); ++i) {
        EXPECT_EQ(requests[i].source.addr, batch[i].src.addr) << "request " << i;
    }
    expect_counted_on_last(requests);
}

// Cores as the NoC encodes them, the counter by address: in this domain's row, or one another domain gave it.
TEST(HostRdmaClient, EncodesCoresAndCounters) {
    using tt::tt_fabric::host_rdma::CompletionRegion;
    using tt::tt_fabric::host_rdma::DomainCompletions;
    const FabricNodeId dst{MeshId{2}, 5};
    const ServiceInfo info{
        .node = FabricNodeId{MeshId{0}, 0},
        .domain = 3,
        .virtual_core = {17, 13},
        .layout_addr = kHostMemoryLayout,
        .channels_toward = {{dst, {0}}},
        .dram_read_alignment = 64,
        .dram_cores = {{17, 12}},
        .domains = {{7, DomainCompletions{.region = CompletionRegion{{18, 14}, 0x8000}, .slot = 4}}}};
    auto memory = std::make_unique<HostMemoryServiceL1>(kHostMemoryLayout);
    const auto& queue = memory->layout().channels[0].queue;
    HostRdmaClient client(std::move(memory), info);
    WriteRequest write{.src = {{1, 2}, 0x10000}, .dst = dst, .dst_at = {{3, 4}, 0x20000}, .size = 1024, .flow = 6};
    client.write_batch(std::span<const WriteRequest>(&write, 1));
    write.dst_domain = 7;
    client.write_batch(std::span<const WriteRequest>(&write, 1));
    for (const auto* request : {&queue[0], &queue[1]}) {
        EXPECT_EQ(request->source.addr, 0x10000u);
        EXPECT_EQ(request->source.core, (2u << 6) | 1u);
        EXPECT_EQ(request->source.size, 1024u);
        EXPECT_EQ(request->target.addr, 0x20000u);
        EXPECT_EQ(request->target.core, (4u << 6) | 3u);
        EXPECT_EQ(request->target.node, (2u << 16) | 5u);
        EXPECT_EQ(request->target.increment, 1u);
    }
    EXPECT_EQ(queue[0].target.counter_core, (13u << 6) | 17u);
    EXPECT_EQ(queue[0].target.counter_addr, info.completions().addr + 6 * 4);
    EXPECT_EQ(queue[1].target.counter_core, (14u << 6) | 18u);
    EXPECT_EQ(queue[1].target.counter_addr, 0x8000u + 4 * sizeof(sabi::CompletionRow) + 6 * 4);

    write.dst_domain = 8;
    EXPECT_ANY_THROW(client.write_batch(std::span<const WriteRequest>(&write, 1)));
}

// The service keeps packet addresses in 32 bits: a range may end at 4 GiB but not cross it.
TEST(HostRdmaClient, RejectsRangesPast4GiB) {
    const FabricNodeId dst{MeshId{0}, 1};
    const tt::tt_metal::CoreCoord worker{1, 2};
    const ServiceInfo info = host_memory_service({{dst, {0}}});
    HostRdmaClient client(std::make_unique<HostMemoryServiceL1>(kHostMemoryLayout), info);
    const auto post = [&](uint32_t src, uint32_t dst_addr, uint32_t size) {
        const WriteRequest r{.src = {worker, src}, .dst = dst, .dst_at = {worker, dst_addr}, .size = size};
        return client.try_write_batch(std::span<const WriteRequest>(&r, 1));
    };
    EXPECT_EQ(post(0xFFFFFC00u, 0x20000, 1024), 1u);
    EXPECT_EQ(post(0x10000, 0xFFFFFC00u, 1024), 1u);
    EXPECT_ANY_THROW(post(0xFFFFFC00u, 0x20000, 1040));
    EXPECT_ANY_THROW(post(0x10000, 0xFFFFFC00u, 1040));
}

TEST_F(HostRdmaFabric2DFixture, AToBNeighbours) { run_a_to_b(/*neighbours_only=*/true); }
TEST_F(HostRdmaFabric2DFixture, AToBAllPairs) { run_a_to_b(/*neighbours_only=*/false); }
TEST_F(HostRdmaFabric2DFixture, AllGather) { run_all_gather(/*shard_words=*/4096, /*rounds=*/3); }
TEST_F(HostRdmaFabric2DFixture, AttachedClient) { run_attached_client(/*words=*/4096); }

TEST_F(HostRdmaFabric2DFixture, DramSource) { run_dram_source(); }
TEST_F(HostRdmaFabric2DFixture, MisalignedDramSourceRejected) { run_misaligned_dram_source_rejected(); }

TEST_F(HostRdmaFabric2DFixture, OneWorkerChannelPerRoutingPlane) { check_one_worker_channel_per_routing_plane(); }

// A run's counter must go straight from before the run to after it, and every write of the run must be whole once it
// does. Each run is seven 64 KiB writes and then a 16 B one. The host polls microseconds apart, so it would miss a
// count that beats its data by less.
TEST_F(HostRdmaFabric2DFixture, RunCountsOnceWhenLanded) {
    constexpr uint32_t big = 64 * 1024;
    constexpr uint32_t tiny = 16;
    constexpr uint32_t run_writes = 8;
    constexpr uint32_t region = (run_writes - 1) * big + tiny;
    auto& src = chips_[0];
    const Chip* near = nullptr;
    const Chip* far = nullptr;
    for (const auto& c : chips_) {
        if (c.chip == src.chip) {
            continue;
        }
        const Chip*& slot = neighbours(src, c) ? near : far;
        if (slot == nullptr) {
            slot = &c;
        }
    }
    ASSERT_NE(near, nullptr);
    auto& svc = service(src);
    for (const Chip* dst : {near, far}) {
        if (dst == nullptr) {
            continue;
        }
        uint32_t before = counter(*dst);
        for (uint32_t round = 0; round < 20; ++round) {
            const auto data = pattern(region / sizeof(uint32_t), 100 + round);
            write_l1(src, l1_base_ + kSrcOffset, data);
            std::vector<WriteRequest> run;
            run.reserve(run_writes);
            for (uint32_t i = 0; i < run_writes; ++i) {
                run.push_back(WriteRequest{
                    .src = {src.core, l1_base_ + kSrcOffset + i * big},
                    .dst = dst->node,
                    .dst_at = {dst->core, l1_base_ + kDataOffset + i * big},
                    .size = i + 1 < run_writes ? big : tiny,
                    .link = 0});
            }
            svc.write_batch(run);
            const uint32_t after = before + run_writes;
            // Polls without sleeping, so the data is read as close behind the count as the host can.
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            for (uint32_t value = before; value != after; value = counter(*dst)) {
                ASSERT_EQ(value, before) << "chip " << dst->chip << " round " << round << " counted part of a run";
                ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "chip " << dst->chip << " round " << round;
            }
            const auto landed = read_l1(*dst, l1_base_ + kDataOffset, region / sizeof(uint32_t));
            const auto wrong = std::mismatch(landed.begin(), landed.end(), data.begin());
            ASSERT_TRUE(wrong.first == landed.end())
                << "chip " << dst->chip << " round " << round << ": first wrong byte at offset "
                << (wrong.first - landed.begin()) * sizeof(uint32_t);
            before = after;
        }
    }
}

// Many transfers in flight to one chip, several from each source, some sharing a flow and some with one of their own:
// when FlowTracker reports one, every byte of it must be there. Sizes vary so that links finish at different times; one
// transfer is many small writes, several queues deep. Every chip takes its turn as the destination.
TEST_F(HostRdmaFabric2DFixture, OverlappingTransfersLandWhole) {
    constexpr uint32_t transfers = 4;  // of each source
    // Every region holds several packets, so a mesh of many chips sends to each one from some of the others only.
    const auto sources = static_cast<uint32_t>(std::min<size_t>(chips_.size() - 1, 8));
    const uint32_t region = (kSrcOffset - kDataOffset) / (transfers * sources) / 64 * 64;
    ASSERT_GE(region, 16u * 1024);
    const std::array<std::vector<uint32_t>, transfers> sizes{
        std::vector<uint32_t>{4352, 64, 1024},
        std::vector<uint32_t>{64},
        std::vector<uint32_t>{8704, 320},
        std::vector<uint32_t>{16}};
    struct Transfer {
        const Chip* src;
        uint32_t offset;
        std::vector<uint32_t> data;
    };
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    // Start them all before the first write: a service zeroes its chip's counters as it starts.
    for (const auto& chip : chips_) {
        service(chip);
    }
    for (size_t d = 0; d < chips_.size(); ++d) {
        const Chip& dst = chips_[d];
        std::vector<const Chip*> senders;
        for (uint32_t s = 1; s <= sources; ++s) {
            senders.push_back(&chips_[(d + s) % chips_.size()]);
        }
        // Few flows, so that transfers share them, and many.
        constexpr uint32_t shared_flows = 4;
        std::array<FlowTracker, 2> trackers{
            FlowTracker(0, shared_flows), FlowTracker(shared_flows, sabi::FLOWS_PER_DOMAIN - shared_flows)};
        for (uint32_t round = 0; round < 4; ++round) {
            FlowTracker& tracker = trackers[round % trackers.size()];
            reset_destination(dst, transfers * sources * region / sizeof(uint32_t));
            std::vector<Transfer> all;
            for (const Chip* src : senders) {
                std::vector<uint32_t> source;
                for (uint32_t t = 0; t < transfers; ++t) {
                    const auto data = pattern(region / sizeof(uint32_t), 900 + round * 1000 + all.size());
                    source.insert(source.end(), data.begin(), data.end());
                    all.push_back(
                        Transfer{.src = src, .offset = static_cast<uint32_t>(all.size()) * region, .data = data});
                }
                write_l1(*src, l1_base_ + kSrcOffset, source);
            }
            std::map<FlowTracker::TransferId, const Transfer*> outstanding;
            for (uint32_t t = 0; t < transfers; ++t) {
                for (uint32_t s = 0; s < sources; ++s) {
                    const Transfer& transfer = all[s * transfers + t];
                    const uint32_t flow = tracker.pick_flow(/*domain=*/0);
                    std::vector<WriteRequest> writes;
                    for (uint32_t i = 0, at = 0; at < region; ++i) {
                        const uint32_t size = std::min(sizes[t][i % sizes[t].size()], region - at);
                        writes.push_back(WriteRequest{
                            .src = {transfer.src->core, l1_base_ + kSrcOffset + t * region + at},
                            .dst = dst.node,
                            .dst_at = {dst.core, l1_base_ + kDataOffset + transfer.offset + at},
                            .size = size,
                            .flow = flow});
                        at += size;
                    }
                    outstanding[tracker.submit(/*domain=*/0, flow, writes.size())] = &transfer;
                    service(*transfer.src).write_batch(writes);
                }
            }
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!outstanding.empty()) {
                ASSERT_LT(std::chrono::steady_clock::now(), deadline)
                    << outstanding.size() << " transfers to chip " << dst.chip << " never landed\n"
                    << service(dst).describe();
                const auto [first, last] = round % trackers.size() == 0
                                               ? std::pair(0u, shared_flows)
                                               : std::pair(shared_flows, sabi::FLOWS_PER_DOMAIN);
                for (uint32_t flow = first; flow < last; ++flow) {
                    for (const auto id : tracker.on_landed(/*domain=*/0, flow, /*reporter=*/0, counter(dst, flow))) {
                        const Transfer& transfer = *outstanding.at(id);
                        const auto arrived =
                            read_l1(dst, l1_base_ + kDataOffset + transfer.offset, transfer.data.size());
                        const auto wrong = std::mismatch(arrived.begin(), arrived.end(), transfer.data.begin());
                        ASSERT_TRUE(wrong.first == arrived.end())
                            << "chip " << transfer.src->chip << " -> " << dst.chip << " round " << round
                            << ": reported landed with a wrong byte at offset "
                            << (wrong.first - arrived.begin()) * sizeof(uint32_t) << " of " << region;
                        outstanding.erase(id);
                    }
                }
            }
        }
        for (const Chip* src : senders) {
            EXPECT_EQ(
                service(*src).info().channels_toward.at(dst.node).size(),
                control_plane.get_forwarding_eth_chans_to_chip(src->node, dst.node).size())
                << "chip " << src->chip << " -> " << dst.chip << ": not every link was open";
        }
    }
}

// Every chip of two meshes, each opened by a process of its own (tt-run), writes to every other chip over all links:
// the data lands whole, and each source's flow counts exactly its writes.
TEST_F(HostRdmaFabric2DFixture, WritesBetweenMeshesLandWhole) {
    using tt::tt_metal::distributed::multihost::DistributedContext;
    const auto& world = DistributedContext::get_current_world();
    const auto ranks = static_cast<size_t>(*world->size());
    if (ranks < 2) {
        GTEST_SKIP() << "Needs a process for each mesh";
    }
    constexpr uint32_t writes = 16;  // from each source to each destination, in one batch
    constexpr uint32_t write_bytes = 4352;
    constexpr uint32_t words = writes * write_bytes / sizeof(uint32_t);
    struct Peer {
        FabricNodeId node{MeshId{0}, 0};
        tt::tt_metal::CoreCoord core;
    };
    static_assert(std::is_trivially_copyable_v<Peer>);

    std::vector<Peer> mine;
    for (const auto& chip : chips_) {
        service(chip);
        mine.push_back({chip.node, chip.core});
    }
    const size_t local = mine.size();
    std::vector<Peer> all(local * ranks);  // the chips of rank 0, then of rank 1, ...
    world->all_gather(ttsl::make_span(mine), ttsl::make_span(all));
    const size_t first = static_cast<size_t>(*world->rank()) * local;
    ASSERT_LE(all.size(), sabi::FLOWS_PER_DOMAIN) << "a flow for each source";
    ASSERT_LE(all.size() * writes * write_bytes, kSrcOffset - kDataOffset);

    const auto offset = [&](size_t src) { return kDataOffset + static_cast<uint32_t>(src) * writes * write_bytes; };
    for (uint32_t round = 0; round < 8; ++round) {
        const auto data = [&](size_t src) { return pattern(words, round * 1000 + src); };
        for (size_t c = 0; c < local; ++c) {
            reset_destination(chips_[c], all.size() * words);
            write_l1(chips_[c], l1_base_ + kSrcOffset, data(first + c));
        }
        world->barrier();
        for (size_t c = 0; c < local; ++c) {
            for (size_t d = 0; d < all.size(); ++d) {
                if (d == first + c) {
                    continue;
                }
                std::vector<WriteRequest> batch;
                for (uint32_t at = 0; at < writes * write_bytes; at += write_bytes) {
                    batch.push_back(WriteRequest{
                        .src = {chips_[c].core, l1_base_ + kSrcOffset + at},
                        .dst = all[d].node,
                        .dst_at = {all[d].core, l1_base_ + offset(first + c) + at},
                        .size = write_bytes,
                        .flow = static_cast<uint32_t>(first + c)});
                }
                service(chips_[c]).write_batch(batch);
            }
        }
        for (size_t c = 0; c < local; ++c) {
            for (size_t src = 0; src < all.size(); ++src) {
                if (src == first + c) {
                    continue;
                }
                wait_for_counter(chips_[c], (round + 1) * writes, static_cast<uint32_t>(src));
                if (HasFatalFailure()) {
                    return;
                }
                EXPECT_EQ(read_l1(chips_[c], l1_base_ + offset(src), words), data(src))
                    << all[src].node << " -> " << chips_[c].node << " round " << round;
            }
        }
        world->barrier();
    }
}

// Small writes on the other link and from another chip land before a large one, all on one flow: the count must wait
// for the large one's last byte. It takes over 100 us, so the host can catch a premature count.
TEST_F(HostRdmaFabric2DFixture, CountWaitsForTheSlowestLink) {
    constexpr uint32_t large_bytes = 4 * 1024 * 1024;
    constexpr uint32_t small_bytes = 64;
    constexpr uint32_t all_bytes = large_bytes + 2 * small_bytes;
    if (chips_.size() < 3) {
        GTEST_SKIP() << "Needs two chips that write to a third";
    }
    const auto& dst = chips_[0];
    const auto& src = chips_[1];
    const auto& other = chips_[2];
    // Start them all before the first write: a service zeroes its chip's counters as it starts.
    for (const Chip* chip : {&dst, &src, &other}) {
        service(*chip);
    }
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const auto fill = [&](const Chip& chip, const std::vector<uint32_t>& words) {
        cluster.write_dram_vec(words.data(), all_bytes, chip.chip, 0, dram_source(chip).view_addr);
        cluster.dram_barrier(chip.chip);
    };
    const auto landed_words = [&](uint32_t offset, uint32_t bytes) {
        std::vector<uint32_t> words(bytes / sizeof(uint32_t));
        cluster.read_dram_vec(words.data(), bytes, dst.chip, 0, dram_source(dst).view_addr + offset);
        return words;
    };
    const auto write = [&](const Chip& from, uint32_t offset, uint32_t size) {
        const DeviceSource src_dram = dram_source(from);
        const DeviceSource dst_dram = dram_source(dst);
        return WriteRequest{
            .src = {src_dram.core, src_dram.noc_addr + offset},
            .dst = dst.node,
            .dst_at = {dst_dram.core, dst_dram.noc_addr + offset},
            .size = size};
    };
    for (uint32_t round = 0; round < 4; ++round) {
        const auto data = pattern(all_bytes / sizeof(uint32_t), 500 + round);
        fill(src, data);
        fill(other, data);
        fill(dst, std::vector<uint32_t>(data.size(), 0xDEADBEEF));

        service(src).write_batch(
            std::vector<WriteRequest>{write(src, 0, large_bytes), write(src, large_bytes, small_bytes)});
        service(other).write(write(other, large_bytes + small_bytes, small_bytes));
        wait_for_counter(dst, 3 * (round + 1));
        ASSERT_FALSE(HasFailure());
        const auto end = landed_words(large_bytes - small_bytes, small_bytes);
        ASSERT_TRUE(std::equal(end.begin(), end.end(), data.begin() + (large_bytes - small_bytes) / sizeof(uint32_t)))
            << "round " << round << ": reported landed with a wrong byte at its end";
        ASSERT_TRUE(landed_words(0, all_bytes) == data) << "round " << round << ": wrong bytes at the destination";
    }
}

// On a Tensix core too the service's sends skip the NoC's software counters, so it must make up for them or its
// barriers wait forever: when a second channel opens, and at shutdown. The three services share one core, and so one
// completion region.
TEST_F(HostRdmaFabric2DFixture, TensixServiceOpensChannelsAndShutsDown) {
    const tt::tt_metal::CoreCoord service_core{1, 1};  // the data lives on (0, 0)
    auto& src = chips_[0];
    const Chip* near = nullptr;
    const Chip* other = nullptr;
    for (const auto& c : chips_) {
        if (c.chip == src.chip) {
            continue;
        }
        if (near == nullptr && neighbours(src, c)) {
            near = &c;
        } else if (other == nullptr) {
            other = &c;
        }
    }
    ASSERT_NE(near, nullptr);
    if (other == nullptr) {
        GTEST_SKIP() << "Needs a second chip to write to from chip " << src.chip;
    }
    std::map<ChipId, std::shared_ptr<tt::tt_fabric::host_rdma::HostRdmaService>> tensix;
    for (const Chip* chip : {static_cast<const Chip*>(&src), near, other}) {
        tensix[chip->chip] = tt::tt_fabric::host_rdma::HostRdmaService::create(
                                 devices_map_.at(chip->chip),
                                 tt::tt_fabric::host_rdma::ServiceCore::Tensix,
                                 /*domain=*/0,
                                 service_core)
                                 .at(chip->chip);
    }
    constexpr size_t words = 3 * 1024 + 4;  // several packets, the last partial
    uint32_t seed = 300;
    for (int round = 0; round < 2; ++round) {
        for (const Chip* dst : {near, other}) {
            reset_destination(*dst, words);
            const auto data = pattern(words, seed++);
            write_l1(src, l1_base_ + kSrcOffset, data);
            auto& dst_service = *tensix.at(dst->chip);
            const uint32_t before = dst_service.completions(/*source=*/0, /*flow=*/0);
            tensix.at(src.chip)->write(WriteRequest{
                .src = {src.core, l1_base_ + kSrcOffset},
                .dst = dst->node,
                .dst_at = {dst->core, l1_base_ + kDataOffset},
                .size = static_cast<uint32_t>(words * sizeof(uint32_t))});
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (dst_service.completions(0, 0) != before + 1) {
                ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "chip " << dst->chip << " round " << round;
            }
            EXPECT_EQ(read_l1(*dst, l1_base_ + kDataOffset, words), data) << "chip " << dst->chip << " round " << round;
        }
    }
    // Shutdown waits for every write to leave before the teardown handshakes.
    for (auto& [chip, service] : tensix) {
        service->drain();
    }
    tensix.clear();
}

// A channel without work gets no turns. A request it then gets must bring it back while the other is still busy. The
// host can sleep through the busy stream, about a millisecond, so one round that shows it is enough.
TEST_F(HostRdmaFabric2DFixture, QuietChannelIsServedBesideABusyOne) {
    constexpr uint32_t busy_bytes = 512 * 1024;
    constexpr uint32_t busy_writes = tt::tt_fabric::host_rdma::service_abi::QUEUE_DEPTH;
    constexpr uint32_t small_bytes = 64;
    constexpr uint32_t rounds = 20;
    auto& src = chips_[0];
    const auto near = neighbours_of(src);
    if (near.size() < 2) {
        GTEST_SKIP() << "Needs two neighbours of chip " << src.chip;
    }
    const Chip& busy = *near[0];
    const Chip& quiet = *near[1];
    // Opens both channels.
    write_and_check(src, busy, 16, 540);
    write_and_check(src, quiet, 16, 541);
    ASSERT_FALSE(HasFailure());
    auto& svc = service(src);
    const std::vector<WriteRequest> stream(
        busy_writes,
        WriteRequest{
            .src = {src.core, l1_base_ + kSrcOffset},
            .dst = busy.node,
            .dst_at = {busy.core, l1_base_ + kDataOffset},
            .size = busy_bytes,
            .link = 0});
    uint32_t served_beside = 0;
    for (uint32_t round = 0; round < rounds; ++round) {
        const uint32_t busy_before = counter(busy);
        const uint32_t quiet_before = counter(quiet);
        svc.write_batch(stream);  // counts once, when the last write lands
        // Long enough for the quiet channel to lose its turns, short against the stream's 32 MiB.
        std::this_thread::sleep_for(std::chrono::microseconds(100));
        svc.write(WriteRequest{
            .src = {src.core, l1_base_ + kSrcOffset},
            .dst = quiet.node,
            .dst_at = {quiet.core, l1_base_ + kDataOffset},
            .size = small_bytes,
            .link = 0});
        wait_for_counter(quiet, quiet_before + 1);
        served_beside += counter(busy) == busy_before;
        wait_for_counter(busy, busy_before + busy_writes);
        ASSERT_FALSE(HasFailure());
    }
    log_info(tt::LogTest, "The quiet channel was served beside the busy one in {} of {} rounds", served_beside, rounds);
    EXPECT_GT(served_beside, 0u) << "the quiet channel waited for the busy one in every round";
}

// A channel gets no more turns once its last packet is sent. A request posted around that moment must be carried whole:
// each one here follows the landing of the one before by a delay that sweeps past it.
TEST_F(HostRdmaFabric2DFixture, RequestsMeetALeavingChannel) {
    constexpr uint32_t busy_bytes = 512 * 1024;
    constexpr uint32_t busy_writes = sabi::QUEUE_DEPTH;
    constexpr uint32_t requests = 3000;
    constexpr uint32_t max_packets = 3;
    constexpr uint32_t packet_bytes = 4096;
    constexpr std::chrono::nanoseconds step{37};
    constexpr uint32_t steps = 100;
    auto& src = chips_[0];
    const auto near = neighbours_of(src);
    if (near.size() < 2) {
        GTEST_SKIP() << "Needs two neighbours of chip " << src.chip;
    }
    const Chip& busy = *near[0];
    const Chip& other = *near[1];
    write_and_check(src, busy, 16, 550);
    write_and_check(src, other, 16, 551);
    ASSERT_FALSE(HasFailure());
    auto& svc = service(src);
    const std::vector<WriteRequest> stream(
        busy_writes,
        WriteRequest{
            .src = {src.core, l1_base_ + kSrcOffset},
            .dst = busy.node,
            .dst_at = {busy.core, l1_base_ + kDataOffset},
            .size = busy_bytes,
            .link = 0});
    uint32_t busy_expected = counter(busy);
    uint32_t expected = counter(other);
    for (uint32_t i = 0; i < requests; ++i) {
        if (counter(busy) == busy_expected) {
            svc.write_batch(stream);
            busy_expected += busy_writes;
        }
        svc.write(WriteRequest{
            .src = {src.core, l1_base_ + kSrcOffset},
            .dst = other.node,
            .dst_at = {other.core, l1_base_ + kDataOffset},
            .size = (1 + i % max_packets) * packet_bytes,
            .link = 0});
        ++expected;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (counter(other) != expected) {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline) << "request " << i << "\n  " << svc.describe();
        }
        const auto resume = std::chrono::steady_clock::now() + step * (i % steps);
        while (std::chrono::steady_clock::now() < resume) {
        }
    }
    wait_for_counter(busy, busy_expected);
}

// A channel the host deactivates tears down its router connection, as the router's connection word shows. Reactivated,
// it connects again and carries writes as before.
TEST_F(HostRdmaFabric2DFixture, ChannelClosesAndReopens) {
    auto& src = chips_[0];
    const auto near = neighbours_of(src);
    ASSERT_FALSE(near.empty());
    write_and_check(src, *near[0], 3 * 1024 + 4, 500);  // opens the channels toward `near`, then drains
    ASSERT_FALSE(HasFailure());
    const auto info = service(src).info();
    const auto& entries = info.channels_toward.at(near[0]->node);
    ASSERT_FALSE(entries.empty());
    for (int cycle = 0; cycle < 2; ++cycle) {
        for (const uint32_t entry : entries) {
            set_channel_active(src, entry, false);
        }
        for (const uint32_t entry : entries) {
            set_channel_active(src, entry, true);
        }
        ASSERT_FALSE(HasFailure());
        write_and_check(src, *near[0], 16, 510 + cycle);
        write_and_check(src, *near[0], 3 * 1024 + 4, 520 + cycle);
    }
}

// Posters on different channels write neighbouring bytes of the posted counts without coordinating. Checked in the
// header's padding, on both ways a host writes.
TEST_F(HostRdmaFabric2DFixture, OneByteWritesLeaveTheirNeighboursAlone) {
    auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const Chip& chip = chips_[0];
    const auto info = service(chip).info();
    const uint32_t scratch = info.layout_addr + static_cast<uint32_t>(offsetof(sabi::Layout, header)) +
                             static_cast<uint32_t>(offsetof(sabi::Header, pad));
    const tt::tt_metal::distributed::CoreWriter window(
        cluster, chip.chip, info.virtual_core, 128 * 1024, info.l1_noc_offset, "one-byte write test");
    tt::tt_fabric::host_rdma::UmdServiceL1 driver(*cluster.get_driver(), chip.chip, info);
    const std::array<uint8_t, 8> before{0xA0, 0, 0xA2, 0, 0xA4, 0xA5, 0xA6, 0xA7};
    driver.write(scratch, before.data(), before.size());
    constexpr uint32_t writes = 20000;
    std::array<uint32_t, 2> lost{};
    const auto post = [&](uint32_t poster) {
        const uint32_t addr = scratch + 1 + 2 * poster;
        const auto read = [&] {
            uint8_t value = 0;
            driver.read(addr, &value, sizeof(value));
            return value;
        };
        for (uint32_t i = 1; i <= writes; ++i) {
            const auto value = static_cast<uint8_t>(i);
            if (poster == 0) {
                window.write(&value, sizeof(value), addr);
            } else {
                driver.write(addr, &value, sizeof(value));
            }
            tt_driver_atomics::sfence();
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(10);
            while (read() != value && std::chrono::steady_clock::now() < deadline) {
            }
            lost[poster] += read() != value;  // still there while the other poster goes on
        }
    };
    std::thread other(post, 1);
    post(0);
    other.join();
    EXPECT_EQ(lost[0], 0u) << "through a window of its own";
    EXPECT_EQ(lost[1], 0u) << "through the driver";
    auto expected = before;
    expected[1] = expected[3] = static_cast<uint8_t>(writes);
    std::array<uint8_t, 8> after{};
    driver.read(scratch, after.data(), after.size());
    EXPECT_EQ(after, expected);
    const std::array<uint8_t, 8> zeros{};
    driver.write(scratch, zeros.data(), zeros.size());
}

TEST_F(HostRdmaFabric2DFixture, RandomTrafficLandsWhole) {
    run_random_traffic(/*rounds=*/4, /*writes_per_source=*/64, /*seed=*/20261221);
}

// The largest packets leave room for four staging slots.
TEST_F(HostRdmaLargePackets2DFixture, RandomTrafficLandsWhole) {
    run_random_traffic(/*rounds=*/4, /*writes_per_source=*/64, /*seed=*/20261229);
}

// Links that all have work share the staging slots, and one that holds none must still get some. Every queue is kept as
// full as the host can, and no link may be served less than a third as fast as another. (One alone in its direction
// gets twice what each of two gets.)
TEST_F(HostRdmaSmallPackets2DFixture, EveryBusyLinkIsServed) {
    constexpr uint32_t request_bytes = 36 * 1024;
    constexpr std::chrono::milliseconds span{20};
    struct Link {
        const Chip* dst;
        uint32_t flow;
        std::vector<WriteRequest> load;  // a queue's worth
        uint32_t posted = 0;
    };
    // The chip with the most links to its neighbours, a flow for each.
    const Chip* src = nullptr;
    std::vector<Link> links;
    for (const auto& chip : chips_) {
        const auto near = neighbours_of(chip);
        std::vector<FabricNodeId> nodes;
        nodes.reserve(near.size());
        for (const Chip* c : near) {
            nodes.push_back(c->node);
        }
        service(chip).open_channels_toward(nodes);
        const auto info = service(chip).info();
        std::vector<Link> found;
        for (const Chip* c : near) {
            for (uint32_t flow = 0; flow < info.channels_toward.at(c->node).size(); ++flow) {
                found.push_back(Link{.dst = c, .flow = flow, .load = {}});
            }
        }
        if (found.size() > links.size()) {
            src = &chip;
            links = std::move(found);
        }
    }
    if (links.size() < 3) {
        GTEST_SKIP() << "Needs a chip with three links to its neighbours";
    }
    const auto info = service(*src).info();
    auto& driver = *tt::tt_metal::MetalContext::instance().get_cluster().get_driver();
    tt::tt_fabric::host_rdma::HostRdmaClient client(
        std::make_unique<tt::tt_fabric::host_rdma::UmdServiceL1>(driver, src->chip, info), info);
    for (auto& link : links) {
        link.load.assign(
            sabi::QUEUE_DEPTH,
            WriteRequest{
                .src = {src->core, l1_base_ + kSrcOffset},
                .dst = link.dst->node,
                .dst_at = {link.dst->core, l1_base_ + kDataOffset + link.flow * request_bytes},
                .size = request_bytes,
                .flow = link.flow,
                .link = link.flow});
    }
    // Keeps the first `busy` links' queues full for a while, then waits until all has landed. Returns how many requests
    // the service took from each meanwhile.
    const auto drive = [&](size_t busy) {
        const auto now = std::span(links).first(busy);
        std::vector<uint32_t> before;
        for (auto& link : now) {
            before.push_back(counter(*link.dst, link.flow));
            link.posted = 0;
        }
        const auto end = std::chrono::steady_clock::now() + span;
        do {
            for (auto& link : now) {
                link.posted += client.try_write_batch(link.load);
            }
        } while (std::chrono::steady_clock::now() < end);
        std::vector<uint32_t> served;
        for (size_t i = 0; i < busy; ++i) {
            served.push_back(now[i].posted - sabi::QUEUE_DEPTH);  // the rest may still be in the queue
            wait_for_counter(*now[i].dst, before[i] + now[i].posted, now[i].flow);
        }
        return served;
    };
    // Not judged: just after the fabric comes up a link can stall for about 3 s (tt-metal PR 70041).
    drive(links.size());
    ASSERT_FALSE(HasFatalFailure());
    // Each round starts with the links idle and gives them work one at a time, so the last finds the slots taken.
    for (size_t busy = 3; busy <= links.size(); ++busy) {
        const auto served = drive(busy);
        ASSERT_FALSE(HasFatalFailure());
        const auto [fewest, most] = std::minmax_element(served.begin(), served.end());
        const auto result = fmt::format("{} busy links, requests served: {}", busy, fmt::join(served, " "));
        log_info(tt::LogTest, "{}", result);
        EXPECT_GT(*fewest, 0) << result;
        EXPECT_GE(3 * *fewest, *most) << result;
    }
}

TEST_F(HostRdmaSmallestPackets2DFixture, WritesLand) {
    ASSERT_GE(chips_.size(), 2u);
    write_and_check(chips_[0], chips_[1], /*num_words=*/256, /*seed=*/41);
}
TEST_F(HostRdmaTooSmallPackets2DFixture, ServiceIsRejected) { EXPECT_ANY_THROW(service(chips_.at(0))); }

// A benchmark: writes to a neighbour, DRAM to DRAM, over one link and over all of them.
// --gtest_also_run_disabled_tests --gtest_filter=*HostRdma*.DISABLED_Bandwidth, packet size from
// HOST_RDMA_PACKET_PAYLOAD
TEST_F(HostRdmaFabric2DFixture, DISABLED_Bandwidth) {
    constexpr uint32_t window_bytes = 256 * 1024;
    constexpr uint32_t total_bytes = 256 * 1024 * 1024;
    constexpr size_t rounds = 5;
    const auto& src = chips_[0];
    const auto near = neighbours_of(src);
    ASSERT_FALSE(near.empty());
    const Chip& dst = *near.front();
    auto& svc = service(src);
    svc.open_channels_toward(std::span<const FabricNodeId>(&dst.node, 1));
    ASSERT_GE(svc.info().channels_toward.at(dst.node).size(), 2u) << "too few links";
    const DeviceSource from = dram_source(src);
    const DeviceSource to = dram_source(dst);

    struct Sample {
        double gb_per_s;
        double host_us;  // per write
    };
    uint32_t landed = counter(dst);
    const auto measure = [&](uint32_t write_bytes, uint32_t batch_size, bool all_links) {
        const uint32_t writes = total_bytes / write_bytes;
        std::vector<WriteRequest> batch(batch_size);
        uint32_t offset = 0;
        const auto start = std::chrono::steady_clock::now();
        for (uint32_t posted = 0; posted < writes; posted += batch_size) {
            for (auto& write : batch) {
                write = WriteRequest{
                    .src = {from.core, from.noc_addr + offset},
                    .dst = dst.node,
                    .dst_at = {to.core, to.noc_addr + offset},
                    .size = write_bytes,
                    .link = all_links ? std::nullopt : std::optional(0u)};
                offset = (offset + write_bytes) % window_bytes;
            }
            svc.write_batch(batch);
            landed += batch_size;
        }
        const std::chrono::duration<double> issued = std::chrono::steady_clock::now() - start;
        wait_for_counter(dst, landed);
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - start;
        return Sample{total_bytes / elapsed.count() / 1e9, issued.count() * 1e6 / writes};
    };

    measure(1024, 32, false);  // warm-up: the first measurement reads about 40% low
    for (const uint32_t write_bytes : {1024u, 4096u, 16384u, 65536u}) {
        for (const uint32_t batch_size : {1u, 8u, 32u}) {
            std::array<std::vector<Sample>, 2> samples;
            for (size_t round = 0; round < rounds; ++round) {
                for (const bool all_links : {false, true}) {
                    samples[all_links].push_back(measure(write_bytes, batch_size, all_links));
                    ASSERT_FALSE(HasFailure());
                }
            }
            const auto median = [](std::vector<Sample>& s) {
                std::sort(s.begin(), s.end(), [](const auto& a, const auto& b) { return a.gb_per_s < b.gb_per_s; });
                return s[s.size() / 2];
            };
            const Sample one = median(samples[0]);
            const Sample all = median(samples[1]);
            log_info(
                tt::LogTest,
                "host_rdma bandwidth: write {:5} B batch {:2}: one link {:5.1f} GB/s, all {:5.1f} GB/s ({:4.2f}x); "
                "host {:4.2f} and {:4.2f} us per write",
                write_bytes,
                batch_size,
                one.gb_per_s,
                all.gb_per_s,
                all.gb_per_s / one.gb_per_s,
                one.host_us,
                all.host_us);
        }
    }
}

}  // namespace tt::tt_fabric::fabric_router_tests
