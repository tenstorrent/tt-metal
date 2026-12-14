// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <random>
#include <thread>
#include <vector>

#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/math.hpp>

#include "fabric_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/erisc_datamover_builder.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"
#include <tt-umd-workload/cluster.hpp>

namespace tt::tt_fabric::fabric_router_tests {

namespace {

using tt::tt_fabric::host_rdma::Completion;
using tt::tt_fabric::host_rdma::WriteRequest;
namespace sabi = tt::tt_fabric::host_rdma::service_abi;

constexpr uint32_t kCounterOffset = 0;
constexpr uint32_t kDataOffset = 64;
constexpr uint32_t kSrcOffset = 768 * 1024;

template <tt_fabric::FabricConfig CONFIG>
class HostRdmaFixture : public BaseFabricFixture {
public:
    static void SetUpTestSuite() {
        tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_host_rdma(true);
        BaseFabricFixture::DoSetUpTestSuite(CONFIG);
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

    // The first DRAM core metal takes on `chip` whose NIU is in stream mode on the NoC the fabric routers credit the
    // service on. Under TT_METAL_DRAM_KERNEL_SEATS, metal takes only the seats that names.
    tt::tt_metal::CoreCoord service_core(const Chip& chip) {
        auto& context = tt::tt_metal::MetalContext::instance();
        const auto& soc_desc = context.get_cluster().get_soc_desc(chip.chip);
        const uint32_t credit_noc = service_noc();
        for (const tt::tt_metal::CoreCoord& logical : soc_desc.get_metal_dram_cores(tt::CoordSystem::LOGICAL)) {
            const uint8_t noc2axi_nius =
                soc_desc.get_dram_endpoint_noc_mask(soc_desc.get_physical_dram_core_from_logical(logical));
            if (((noc2axi_nius >> credit_noc) & 1u) == 0) {
                return logical;
            }
        }
        TT_THROW("Chip {} has no DRAM core for the host_rdma service on NOC{}", chip.chip, credit_noc);
    }

    tt::tt_fabric::host_rdma::HostRdmaService& service(const Chip& chip) {
        auto it = services_.find(chip.chip);
        if (it == services_.end()) {
            it = services_
                     .emplace(
                         chip.chip,
                         tt::tt_fabric::host_rdma::HostRdmaService::create(
                             devices_map_.at(chip.chip),
                             service_core(chip),
                             tt::tt_fabric::host_rdma::ServiceCore::Dram))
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

    void wait_for_counter(const Chip& chip, uint32_t expected) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        uint32_t value = 0;
        while (std::chrono::steady_clock::now() < deadline) {
            value = read_l1(chip, l1_base_ + kCounterOffset, 1)[0];
            if (value == expected) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        std::string service_states;
        for (const auto& [service_chip, svc] : services_) {
            service_states += "\n  " + svc->describe();
        }
        FAIL() << "Completion counter on chip " << chip.chip << " is " << value << ", expected " << expected
               << service_states;
    }

    void reset_destination(const Chip& chip, size_t data_words) {
        write_l1(chip, l1_base_ + kCounterOffset, {0});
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
        const Completion completion{.virtual_core = dst.core, .addr = l1_base_ + kCounterOffset, .increment = 1};
        write_l1(src, l1_base_ + src_offset, data);
        service(src).write(WriteRequest{
            .src = {src.core, l1_base_ + src_offset},
            .dst = dst.node,
            .dst_at = {dst.core, l1_base_ + kDataOffset},
            .size = static_cast<uint32_t>(num_words * sizeof(uint32_t)),
            .completion = completion});
        wait_for_counter(dst, 1);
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
            for (size_t d = 0; d < n; ++d) {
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
                    const Completion completion{
                        .virtual_core = group[d]->core, .addr = l1_base_ + kCounterOffset, .increment = 1};
                    batch.push_back(WriteRequest{
                        .src = {group[s]->core, slot},
                        .dst = group[d]->node,
                        .dst_at = {group[d]->core, slot},
                        .size = static_cast<uint32_t>(shard_words * sizeof(uint32_t)),
                        .completion = completion});
                }
                service(*group[s]).write_batch(batch);
            }
            for (size_t d = 0; d < n; ++d) {
                wait_for_counter(*group[d], static_cast<uint32_t>(n - 1));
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
                write_l1(src, l1_base_ + kSrcOffset, data);
                const WriteRequest request{
                    .src = {src.core, l1_base_ + kSrcOffset},
                    .dst = dst.node,
                    .dst_at = {dst.core, l1_base_ + kDataOffset},
                    .size = static_cast<uint32_t>(words * sizeof(uint32_t)),
                    .completion =
                        Completion{.virtual_core = dst.core, .addr = l1_base_ + kCounterOffset, .increment = 1}};
                client.write_batch(std::span<const WriteRequest>(&request, 1), flow);
                wait_for_counter(dst, 1);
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
            service(src).write(WriteRequest{
                .src = {dram.core, dram.noc_addr},
                .dst = dst.node,
                .dst_at = {dst.core, l1_base_ + kDataOffset},
                .size = static_cast<uint32_t>(words * sizeof(uint32_t)),
                .completion = Completion{.virtual_core = dst.core, .addr = l1_base_ + kCounterOffset, .increment = 1}});
            wait_for_counter(dst, 1);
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

// A service core's L1 in host memory, with every channel open and no kernel taking requests.
class HostMemoryServiceL1 final : public tt::tt_fabric::host_rdma::ServiceL1 {
public:
    explicit HostMemoryServiceL1(uint32_t layout_addr) :
        layout_addr_(layout_addr), layout_(std::make_unique<sabi::Layout>()) {
        for (auto& ch : layout_->channels) {
            ch.active = 1;
        }
    }
    void write(uint32_t addr, const void* src, size_t bytes) override { std::memcpy(at(addr), src, bytes); }
    void read(uint32_t addr, void* dst, size_t bytes) const override { std::memcpy(dst, at(addr), bytes); }
    void fence() override {}

private:
    uint8_t* at(uint32_t addr) const { return reinterpret_cast<uint8_t*>(layout_.get()) + (addr - layout_addr_); }
    uint32_t layout_addr_;
    std::unique_ptr<sabi::Layout> layout_;
};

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

TEST_F(HostRdmaFabric2DFixture, AToBNeighbours) { run_a_to_b(/*neighbours_only=*/true); }
TEST_F(HostRdmaFabric2DFixture, AToBAllPairs) { run_a_to_b(/*neighbours_only=*/false); }
TEST_F(HostRdmaFabric2DFixture, AllGather) { run_all_gather(/*shard_words=*/4096, /*rounds=*/3); }
TEST_F(HostRdmaFabric2DFixture, AttachedClient) { run_attached_client(/*words=*/4096); }

TEST_F(HostRdmaFabric2DFixture, DramSource) { run_dram_source(); }
TEST_F(HostRdmaFabric2DFixture, MisalignedDramSourceRejected) { run_misaligned_dram_source_rejected(); }

TEST_F(HostRdmaFabric2DFixture, OneWorkerChannelPerRoutingPlane) { check_one_worker_channel_per_routing_plane(); }

// A benchmark: --gtest_also_run_disabled_tests --gtest_filter=*HostRdma*Bandwidth*
TEST_F(HostRdmaFabric2DFixture, DISABLED_Bandwidth) {
    auto& src = chips_[0];
    const Chip* dst = nullptr;
    for (const auto& c : chips_) {
        if (c.chip != src.chip && neighbours(src, c)) {
            dst = &c;
            break;
        }
    }
    ASSERT_NE(dst, nullptr);
    {
        constexpr uint32_t window_bytes = 256 * 1024;
        constexpr size_t total_bytes = 64ull * 1024 * 1024;
        write_l1(src, l1_base_ + kSrcOffset, pattern(window_bytes / sizeof(uint32_t), 11));
        auto& svc = service(src);
        // Without a warm-up the first measurement reads about 40% low.
        reset_destination(*dst, 1);
        constexpr uint32_t warmup_requests = total_bytes / 1024;
        for (uint32_t i = 0; i < warmup_requests; ++i) {
            const bool last = i + 1 == warmup_requests;
            svc.write(WriteRequest{
                .src = {src.core, l1_base_ + kSrcOffset},
                .dst = dst->node,
                .dst_at = {dst->core, l1_base_ + kDataOffset},
                .size = 1024,
                .completion = last ? std::optional<Completion>(
                                         Completion{.virtual_core = dst->core, .addr = l1_base_ + kCounterOffset})
                                   : std::nullopt});
        }
        wait_for_counter(*dst, 1);
        for (const uint32_t request_bytes : {1024u, 4096u, 16384u, 65536u}) {
            for (const size_t batch_size : {size_t{1}, size_t{8}, size_t{32}}) {
                reset_destination(*dst, 1);
                const size_t num_requests = total_bytes / request_bytes;
                std::vector<WriteRequest> batch;
                batch.reserve(batch_size);
                const auto t0 = std::chrono::steady_clock::now();
                uint32_t offset = 0;
                for (size_t i = 0; i < num_requests; ++i) {
                    if (offset + request_bytes > window_bytes) {
                        offset = 0;
                    }
                    const bool last = i + 1 == num_requests;
                    batch.push_back(WriteRequest{
                        .src = {src.core, l1_base_ + kSrcOffset + offset},
                        .dst = dst->node,
                        .dst_at = {dst->core, l1_base_ + kDataOffset + offset},
                        .size = request_bytes,
                        .completion = last ? std::optional<Completion>(Completion{
                                                 .virtual_core = dst->core, .addr = l1_base_ + kCounterOffset})
                                           : std::nullopt});
                    if (batch.size() == batch_size || last) {
                        svc.write_batch(batch);
                        batch.clear();
                    }
                    offset += request_bytes;
                }
                const auto t_issued = std::chrono::steady_clock::now();
                wait_for_counter(*dst, 1);
                const auto t1 = std::chrono::steady_clock::now();
                ASSERT_FALSE(HasFailure());
                const double secs = std::chrono::duration<double>(t1 - t0).count();
                log_info(
                    tt::LogTest,
                    "host_rdma bw service: request {:6} B batch {:2}: {:6.3f} GB/s ({:7.1f} K req/s); host {:6.2f} us "
                    "per request",
                    request_bytes,
                    batch_size,
                    total_bytes / secs / 1e9,
                    num_requests / secs / 1e3,
                    std::chrono::duration<double, std::micro>(t_issued - t0).count() / num_requests);
            }
        }
    }
}

}  // namespace tt::tt_fabric::fabric_router_tests
