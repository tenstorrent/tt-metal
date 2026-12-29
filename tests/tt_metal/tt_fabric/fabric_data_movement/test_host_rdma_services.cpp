// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// HostRdmaServices, the host RDMA service on every chip of a mesh as a model runner starts it: what it publishes, and
// a write posted by a client that attaches from that alone, counted in the service-owned completion counters.

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <vector>

#include <fmt/format.h>
#include <internal/host_rdma_services.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-umd-workload/cluster.hpp>

#include "fabric_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/fabric/control_plane.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma.hpp"
#include "tt_metal/fabric/host_rdma/host_rdma_client.hpp"
#include "tt_metal/llrt/tt_cluster.hpp"

namespace tt::tt_fabric::fabric_router_tests::host_rdma_services_test {

namespace {

using tt::tt_fabric::host_rdma::FLOWS_PER_DOMAIN;
using tt::tt_fabric::host_rdma::HostRdmaClient;
using tt::tt_fabric::host_rdma::LinkFence;
using tt::tt_fabric::host_rdma::OWN_DOMAIN_SLOT;
using tt::tt_fabric::host_rdma::ServiceInfo;
using tt::tt_fabric::host_rdma::WriteRequest;
using tt::tt_metal::internal::HostRdmaChipService;
using tt::tt_metal::internal::HostRdmaServices;

constexpr uint32_t kDomain = 3;
constexpr uint32_t kDataOffset = 64;
constexpr uint32_t kSrcOffset = 768 * 1024;
constexpr size_t kWords = 4096;

// What a client attaching from a published HostRdmaChipService (or its map) rebuilds.
ServiceInfo service_info(const HostRdmaChipService& chip) {
    ServiceInfo info{
        .node = FabricNodeId(MeshId{chip.mesh_id}, chip.chip_id),
        .domain = chip.domain,
        .virtual_core = {chip.service_x, chip.service_y},
        .on_dram = chip.service_on_dram,
        .l1_noc_offset = chip.service_l1_noc_offset,
        .layout_addr = chip.layout_addr,
        .dram_read_alignment = chip.dram_read_alignment};
    for (const auto& [x, y] : chip.dram_cores) {
        info.dram_cores.emplace_back(x, y);
    }
    for (const auto& [name, entries] : chip.entries) {
        const auto colon = name.find(':');
        const FabricNodeId node(
            MeshId{static_cast<uint32_t>(std::stoul(name.substr(0, colon)))},
            static_cast<uint32_t>(std::stoul(name.substr(colon + 1))));
        info.channels_toward[node] = entries;
    }
    for (const auto& [domain, slot] : chip.sources) {
        info.sources[domain] = slot;
    }
    info.link_row = chip.link_row;
    return info;
}

std::vector<uint32_t> pattern(size_t words, uint32_t seed) {
    std::vector<uint32_t> data(words);
    for (size_t i = 0; i < words; ++i) {
        data[i] = (seed << 24) ^ static_cast<uint32_t>(i * 2654435761u);
    }
    return data;
}

class HostRdmaServicesFixture : public BaseFabricFixture {
public:
    static void SetUpTestSuite() {
        tt::tt_metal::MetalContext::instance().rtoptions().set_enable_fabric_host_rdma(true);
        BaseFabricFixture::DoSetUpTestSuite(tt_fabric::FabricConfig::FABRIC_2D);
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
        l1_base_ = static_cast<uint32_t>(context.hal().get_dev_addr(
            tt::tt_metal::HalProgrammableCoreType::TENSIX, tt::tt_metal::HalL1MemAddrType::DEFAULT_UNRESERVED));
        // The fixture's unit meshes share one parent, the mesh of every chip, as a runner holds it. Each test starts
        // its own services on it, so no test depends on another's.
        mesh_ = devices_map_.begin()->second->get_parent_mesh();
        ASSERT_NE(mesh_, nullptr);
        services_ = HostRdmaServices::start(mesh_, kDomain);
    }

    void TearDown() override {
        services_.reset();
        mesh_.reset();
        BaseFabricFixture::TearDown();
    }

protected:
    // The index in services_->chips() of `chip_id`.
    size_t index_of(ChipId chip_id) const {
        const uint64_t asic = tt::tt_metal::MetalContext::instance().get_cluster().get_unique_chip_ids().at(chip_id);
        const auto& chips = services_->chips();
        const auto it = std::find_if(chips.begin(), chips.end(), [&](const auto& c) { return c.asic_id == asic; });
        TT_FATAL(it != chips.end(), "chip {} has no host_rdma service", chip_id);
        return static_cast<size_t>(it - chips.begin());
    }

    uint32_t counter(ChipId chip_id, uint32_t flow) const {
        return services_->read_completions(kDomain).at(index_of(chip_id)).at(flow);
    }

    void wait_for_counter(ChipId chip_id, uint32_t flow, uint32_t expected) const {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        uint32_t value = 0;
        while (std::chrono::steady_clock::now() < deadline) {
            value = counter(chip_id, flow);
            if (value == expected) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        FAIL() << "Completion counter of flow " << flow << " on chip " << chip_id << " is " << value << ", expected "
               << expected << "\n  " << services_->describe();
    }

    // A client of `chip_id`'s service, over the caller's own cluster, from what the services publish.
    HostRdmaClient attach(tt::umd::Cluster& umd, ChipId chip_id) const {
        const HostRdmaChipService& published = services_->chips().at(index_of(chip_id));
        const auto& ids = umd.get_cluster_description()->get_chip_unique_ids();
        const auto umd_chip =
            std::find_if(ids.begin(), ids.end(), [&](const auto& id) { return id.second == published.asic_id; });
        TT_FATAL(umd_chip != ids.end(), "chip {} is not in the client's cluster", chip_id);
        const ServiceInfo info = service_info(published);
        return HostRdmaClient(
            std::make_unique<tt::tt_fabric::host_rdma::UmdServiceL1>(umd, umd_chip->first, info), info);
    }

    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> mesh_;
    std::unique_ptr<HostRdmaServices> services_;
    uint32_t l1_base_ = 0;
};

}  // namespace

TEST_F(HostRdmaServicesFixture, PublishesEveryChip) {
    auto& context = tt::tt_metal::MetalContext::instance();
    const auto& control_plane = context.get_control_plane();
    const auto& chips = services_->chips();
    ASSERT_EQ(chips.size(), devices_map_.size());

    std::set<std::string> nodes;
    for (const auto& [chip_id, mesh] : devices_map_) {
        const FabricNodeId node = control_plane.get_fabric_node_id_from_physical_chip_id(chip_id);
        nodes.insert(fmt::format("{}:{}", *node.mesh_id, node.chip_id));
    }
    const auto devices = mesh_->get_devices();
    ASSERT_EQ(chips.size(), devices.size());
    const HostRdmaChipService& first = chips.front();
    for (size_t i = 0; i < chips.size(); ++i) {
        const auto& chip = chips[i];
        EXPECT_EQ(chip.asic_id, context.get_cluster().get_unique_chip_ids().at(devices[i]->id()));
        const std::string self = fmt::format("{}:{}", chip.mesh_id, chip.chip_id);
        EXPECT_EQ(chip.domain, kDomain);
        EXPECT_TRUE(chip.service_on_dram);
        EXPECT_EQ(chip.sources, (std::map<uint32_t, uint32_t>{{kDomain, OWN_DOMAIN_SLOT}})) << self;
        // A channel toward every other chip, none toward itself.
        EXPECT_FALSE(chip.entries.contains(self));
        for (const std::string& node : nodes) {
            if (node != self) {
                ASSERT_TRUE(chip.entries.contains(node)) << self << " has no channel toward " << node;
                EXPECT_FALSE(chip.entries.at(node).empty());
            }
        }
        // The service owns its completion counters: on its own core, at the same address on every chip.
        EXPECT_EQ(chip.completions_x, chip.service_x);
        EXPECT_EQ(chip.completions_y, chip.service_y);
        EXPECT_EQ(chip.completions_x, first.completions_x);
        EXPECT_EQ(chip.completions_y, first.completions_y);
        EXPECT_EQ(chip.completions_addr, first.completions_addr);
        EXPECT_GT(chip.completions_addr, chip.layout_addr);
        EXPECT_EQ(chip.completion_slots, tt::tt_fabric::host_rdma::MAX_DOMAINS);
        EXPECT_EQ(chip.flows_per_slot, FLOWS_PER_DOMAIN);
        EXPECT_EQ(chip.own_domain_slot, OWN_DOMAIN_SLOT);
    }
    // Zeroed as the services start.
    for (const auto& row : services_->read_completions(kDomain)) {
        EXPECT_TRUE(std::all_of(row.begin(), row.end(), [](uint32_t v) { return v == 0; }));
    }
}

// A client that attaches from what the services publish, as a KV manager does from the map, writes from the first
// chip to every other on its own flow; each write lands and counts once in the destination's own-domain row.
TEST_F(HostRdmaServicesFixture, AttachedClientCountsPerFlow) {
    auto& context = tt::tt_metal::MetalContext::instance();
    auto& cluster = context.get_cluster();
    const auto& control_plane = context.get_control_plane();
    const ChipId src = devices_map_.begin()->first;
    const auto src_core = devices_map_.at(src)->worker_core_from_logical_core({0, 0});
    tt::umd::Cluster umd(tt::umd::ClusterOptions{.num_host_mem_ch_per_mmio_device = 0});
    HostRdmaClient client = attach(umd, src);

    uint32_t flow = 0;
    std::vector<std::pair<ChipId, uint32_t>> written;
    for (const auto& [dst, mesh] : devices_map_) {
        if (dst == src) {
            continue;
        }
        const auto dst_core = mesh->worker_core_from_logical_core({0, 0});
        const std::vector<uint32_t> zeros(kWords, 0);
        cluster.write_core(zeros.data(), kWords * sizeof(uint32_t), tt_cxy_pair(dst, dst_core), l1_base_ + kDataOffset);
        cluster.l1_barrier(dst, {dst_core});
        const auto data = pattern(kWords, flow + 1);
        cluster.write_core(data.data(), kWords * sizeof(uint32_t), tt_cxy_pair(src, src_core), l1_base_ + kSrcOffset);
        cluster.l1_barrier(src, {src_core});

        const WriteRequest request{
            .src = {src_core, l1_base_ + kSrcOffset},
            .dst = control_plane.get_fabric_node_id_from_physical_chip_id(dst),
            .dst_at = {dst_core, l1_base_ + kDataOffset},
            .size = static_cast<uint32_t>(kWords * sizeof(uint32_t)),
            .flow = flow};
        // Wrap the first channel twice. Every write, even to the same bytes, must count exactly once.
        const uint32_t count = written.empty() ? 2 * host_rdma::service_abi::QUEUE_DEPTH + 1 : 1;
        client.write_batch(std::vector<WriteRequest>(count, request));
        wait_for_counter(dst, flow, count);
        if (HasFatalFailure() || HasFailure()) {
            return;
        }
        std::vector<uint32_t> got(kWords);
        cluster.read_core(got.data(), kWords * sizeof(uint32_t), tt_cxy_pair(dst, dst_core), l1_base_ + kDataOffset);
        EXPECT_EQ(got, data) << "chip " << src << " -> chip " << dst << " on flow " << flow;
        written.insert(written.end(), count, {dst, flow});
        flow = (flow + 1) % FLOWS_PER_DOMAIN;
    }
    client.drain();
    ASSERT_FALSE(written.empty());

    // Each write counted once, on its own flow, and nowhere else.
    const auto rows = services_->read_completions(kDomain);
    for (const auto& [dst, mesh] : devices_map_) {
        std::array<uint32_t, FLOWS_PER_DOMAIN> want{};
        for (const auto& [chip, f] : written) {
            if (chip == dst) {
                want[f]++;
            }
        }
        EXPECT_EQ(rows.at(index_of(dst)), want) << "chip " << dst;
    }

    // Reuse the same open mesh after traffic. No completion credit may leak into the new service.
    services_->stop();
    services_ = HostRdmaServices::start(mesh_, kDomain);
    const auto restarted = services_->read_completions(kDomain);
    ASSERT_EQ(restarted.size(), rows.size());
    for (const auto& row : restarted) {
        EXPECT_EQ(row, (std::array<uint32_t, FLOWS_PER_DOMAIN>{}));
    }
}

// A client that takes over from another counts its transfers from 0 again. Once the counters are cleared, nothing it is
// about to post counts as landed, and what it posts is counted.
TEST_F(HostRdmaServicesFixture, NewClientTransfersAfterClear) {
    if (devices_map_.size() < 2) {
        GTEST_SKIP() << "Requires multiple devices";
    }
    auto& context = tt::tt_metal::MetalContext::instance();
    auto& cluster = context.get_cluster();
    const ChipId src = devices_map_.begin()->first;
    const ChipId dst = std::next(devices_map_.begin())->first;
    const tt_cxy_pair src_core(src, devices_map_.at(src)->worker_core_from_logical_core({0, 0}));
    const tt_cxy_pair dst_core(dst, devices_map_.at(dst)->worker_core_from_logical_core({0, 0}));
    const uint32_t bytes = kWords * sizeof(uint32_t);
    const WriteRequest write{
        .src = {src_core, l1_base_ + kSrcOffset},
        .dst = context.get_control_plane().get_fabric_node_id_from_physical_chip_id(dst),
        .dst_at = {dst_core, l1_base_ + kDataOffset},
        .size = bytes};

    tt::umd::Cluster umd(tt::umd::ClusterOptions{.num_host_mem_ch_per_mmio_device = 0});
    const HostRdmaClient receiver = attach(umd, dst);
    const auto all_landed = [&](const std::vector<LinkFence>& fences) {
        return std::all_of(fences.begin(), fences.end(), [&](const LinkFence& f) { return receiver.landed(f); });
    };
    for (uint32_t round = 0; round < 3; ++round) {
        const auto data = pattern(kWords, round + 1);
        cluster.write_core(data.data(), bytes, src_core, l1_base_ + kSrcOffset);
        cluster.l1_barrier(src, {src_core});

        HostRdmaClient sender = attach(umd, src);
        const auto fences = sender.write_transfer(std::vector<WriteRequest>(8, write));
        EXPECT_ANY_THROW(attach(umd, src).write_transfer(std::vector<WriteRequest>(1, write)))
            << "a second client before a clear";
        uint32_t counted = 0;
        for (const LinkFence& fence : fences) {
            counted += fence.target;
        }
        EXPECT_EQ(counted, 8u);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while (!all_landed(fences) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
        ASSERT_TRUE(all_landed(fences)) << "round " << round;
        std::vector<uint32_t> got(kWords);
        cluster.read_core(got.data(), bytes, dst_core, l1_base_ + kDataOffset);
        EXPECT_EQ(got, data) << "round " << round;

        services_->clear_transfers();
        for (LinkFence fence : fences) {
            fence.target = 1;  // the next client's first write
            EXPECT_FALSE(receiver.landed(fence)) << "round " << round;
        }
    }
}

TEST_F(HostRdmaServicesFixture, RejectsMultiDeviceTensixBeforeLaunch) {
    if (mesh_->num_devices() < 2) {
        GTEST_SKIP() << "Requires multiple devices";
    }
    services_->stop();
    EXPECT_ANY_THROW(host_rdma::HostRdmaService::create(mesh_, host_rdma::ServiceCore::Tensix));
}

TEST_F(HostRdmaServicesFixture, StopIsIdempotent) {
    EXPECT_FALSE(services_->chips().empty());
    services_->stop();
    EXPECT_TRUE(services_->chips().empty());
    services_->stop();
}

}  // namespace tt::tt_fabric::fabric_router_tests::host_rdma_services_test
